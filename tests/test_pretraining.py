from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from Utils.config import get_config, config_from_dict
from Models import PRISMEEGEncoder, PRISMPretrainModel
from Pretrain.pretrain_PRISM import SyntheticSource, load_config, run_pretraining, restore_run
from Pretrain import PretrainingTrainer
from Utils import seed_everything

torch.set_num_threads(1)


def debug_config(output):
    cfg = get_config("debug")
    cfg.runtime.output_dir = str(output)
    cfg.runtime.device = "cpu"
    cfg.runtime.deterministic = True
    cfg.training.effective_global_batch_size = 4
    return cfg


def assert_state_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_state_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_state_equal(x, y)
    else:
        assert a == b


def test_default_encoder_has_only_fast_bands_and_spatial_readout():
    cfg = get_config()
    recipe = Path(__file__).resolve().parents[1] / "Pretrain" / "pretrain.json"
    assert cfg == load_config() == get_config("shared_private_lite")
    assert load_config(str(recipe)).model == cfg.model
    assert cfg.training.stage == "full_ssl"
    assert cfg.loss.hpd_weight == cfg.loss.hpd_fast_weight == 0
    assert not cfg.model.hpd.enabled
    assert cfg.model.spatial_covariance and cfg.model.log_amplitude_side_channel
    assert cfg.model.ssm.shared_private and not cfg.model.ssm.late_fusion
    assert not cfg.model.ssm.coupling_rank
    model = PRISMPretrainModel(cfg.model, cfg.loss)
    encoder = model.encoder
    assert encoder.hpd_module is None and not encoder.slow_gates
    assert not any(isinstance(module, torch.nn.GRU) for module in model.modules())
    assert not any("hpd" in key or "slow_gates" in key for key in model.state_dict())
    assert len(encoder.fast_backbone.bands) == 5
    assert not encoder.fast_backbone.memories
    assert encoder.pooling_head[0].weight.shape == (256, 5 * 192 + 1 + 950)
    assert sum(p.numel() for p in encoder.parameters()) == 10_449_256


@pytest.mark.parametrize("key", ["hpd_weight", "hpd_fast_weight"])
def test_hpd_losses_require_the_slow_path(key):
    cfg = get_config()
    setattr(cfg.loss, key, 0.2)
    with pytest.raises(ValueError, match="(?i)hpd"):
        cfg.validate()


def test_previous_covariance_profile_retains_hpd_and_late_fusion():
    cfg = get_config("shared_private_cov")
    assert cfg.model.spatial_covariance and cfg.model.ssm.late_fusion
    assert cfg.model.hpd.enabled and not cfg.model.ssm.coupling_rank
    assert config_from_dict(cfg.to_dict()) == cfg
    encoder = PRISMEEGEncoder(cfg.model)
    assert encoder.pooling_head[0].in_features == 2_871
    assert sum(p.numel() for p in encoder.parameters()) == 11_628_136


def test_original_profile_has_no_task_head_or_x_mixer():
    cfg = get_config("original")
    encoder = PRISMEEGEncoder(cfg.model)
    assert cfg.training.stage == "full_ssl"
    assert not cfg.model.cross_scale.enabled
    assert not cfg.model.ssm.adjacent_band_mixing
    assert cfg.model.hpd.enabled
    assert not any("classifier" in key for key in encoder.state_dict())


def test_original_10m_is_available_explicitly():
    cfg = get_config("original_10m")
    encoder = PRISMEEGEncoder(cfg.model)
    assert sum(p.numel() for p in encoder.parameters()) == 12556904
    assert not cfg.model.ssm.adjacent_band_mixing
    assert not cfg.model.cross_scale.enabled
    assert cfg.model.hpd.rank == 8
    assert cfg.model.hpd.slow_dim == 192
    assert sum(p.numel() for p in encoder.hpd_module.parameters()) == 747840
    assert cfg.model.ssm.model_dim == 192
    assert cfg.model.ssm.state_dim == 64
    assert cfg.model.ssm.num_layers == 12
    assert cfg.model.ssm.gradient_checkpointing
    assert cfg.training.batch_size_per_device == 1
    assert cfg.training.effective_global_batch_size == 32
    assert not get_config("debug").model.ssm.adjacent_band_mixing
    assert not any("classifier" in name for name in encoder.state_dict())


def test_full_size_original_forward_and_backward(tmp_path):
    cfg = get_config("original_10m")
    cfg.runtime.device = "cpu"
    cfg.runtime.precision = "fp32"
    cfg.runtime.output_dir = str(tmp_path)
    cfg.runtime.log_every_steps = 1
    cfg.training.batch_size_per_device = 2
    cfg.training.effective_global_batch_size = 2
    cfg.training.max_steps = 2
    cfg.loss.hpd_warmup_steps = 0
    seed_everything(cfg.runtime.seed, True)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    before = {k: v.clone() for k, v in trainer.student_encoder.named_parameters()}
    result = trainer.train_step(SyntheticSource(cfg).next_batch())
    assert result.optimizer_updated and torch.isfinite(result.total)
    assert any(not torch.equal(v, before[k]) for k, v in trainer.student_encoder.named_parameters())
    assert sum(p.numel() for p in trainer.student_encoder.parameters()) == 12556904
    assert sum(p.numel() for p in trainer.model.parameters()) == 13316914
    assert any(
        not torch.equal(v, before[k])
        for k, v in trainer.student_encoder.named_parameters()
        if k.startswith("hpd_module.slow_encoders.")
    )


def test_accumulation_updates_student_and_teacher_at_optimizer_boundary(tmp_path):
    cfg = debug_config(tmp_path)
    seed_everything(cfg.runtime.seed, True)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    source = SyntheticSource(cfg)
    student_before = {k: v.clone() for k, v in trainer.model.named_parameters()}
    teacher_before = {k: v.clone() for k, v in trainer.teacher.named_parameters()}
    first = trainer.train_step(source.next_batch())
    assert not first.optimizer_updated
    assert trainer.global_step == 0
    assert all(torch.equal(v, student_before[k]) for k, v in trainer.model.named_parameters())
    assert all(torch.equal(v, teacher_before[k]) for k, v in trainer.teacher.named_parameters())
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in trainer.model.parameters())
    second = trainer.train_step(source.next_batch())
    assert second.optimizer_updated and trainer.global_step == 1
    assert torch.isfinite(second.total)
    assert any(not torch.equal(v, student_before[k]) for k, v in trainer.model.named_parameters())
    assert any(not torch.equal(v, teacher_before[k]) for k, v in trainer.teacher.named_parameters())
    assert all(p.grad is None for p in trainer.teacher.parameters())
    assert "raw/hpd" in second.metrics


def test_resume_matches_uninterrupted_training_and_exports_only_encoder(tmp_path):
    full = debug_config(tmp_path / "full")
    run_pretraining(full, SyntheticSource(full), smoke_test=True)
    split = debug_config(tmp_path / "split")
    run_pretraining(split, SyntheticSource(split), smoke_test=True, stop_after_step=1)
    resume = Path(split.runtime.output_dir) / "latest.pt"
    summary = run_pretraining(split, SyntheticSource(split), smoke_test=True, resume=resume)
    assert summary["completed"] and summary["step"] == 2
    a = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    b = torch.load(resume, weights_only=True)
    for key in ("model", "teacher", "optimizer", "scheduler", "scaler", "trainer", "source_state", "rng"):
        assert_state_equal(a[key], b[key])
    assert (tmp_path / "full/metrics.jsonl").read_text() == (tmp_path / "split/metrics.jsonl").read_text()
    export = torch.load(tmp_path / "split/encoder.pt", weights_only=True)
    assert "optimizer" not in export and export["smoke_test"]
    encoder = PRISMEEGEncoder(split.model)
    encoder.load_state_dict(export["encoder"], strict=True)
    assert not any("predictor" in k for k in export["encoder"])


def test_refuse_labeled_inputs_and_unaudited_real_sources(tmp_path):
    cfg = debug_config(tmp_path)
    source = SyntheticSource(cfg)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    batch = source.next_batch()
    batch["labels"] = torch.zeros(cfg.training.batch_size_per_device)
    with pytest.raises(ValueError, match="label-free"):
        trainer.train_step(batch)
    assert trainer.global_step == 0
    with pytest.raises(ValueError, match="explicit --smoke-test"):
        run_pretraining(cfg, source)

    class UnconfiguredSource:
        identity = "unconfigured-real-source"
        provenance = None
        next_batch = source.next_batch
        state_dict = source.state_dict
        load_state_dict = source.load_state_dict

    with pytest.raises(ValueError):
        run_pretraining(cfg, UnconfiguredSource())
    assert not (tmp_path / "latest.pt").exists()


def test_resume_rejects_changed_schedule_source_or_run_kind(tmp_path):
    cfg = debug_config(tmp_path / "run")
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    path = tmp_path / "run/latest.pt"
    changed = deepcopy(cfg)
    changed.training.max_steps += 1
    with pytest.raises(ValueError, match="configuration differs"):
        run_pretraining(changed, SyntheticSource(changed), smoke_test=True, resume=path)
    source = SyntheticSource(cfg)
    source.identity = "different-source"
    with pytest.raises(ValueError, match="source identity"):
        run_pretraining(cfg, source, smoke_test=True, resume=path)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    with pytest.raises(ValueError, match="cannot share checkpoints"):
        restore_run(path, trainer, SyntheticSource(cfg), smoke_test=False)
    with pytest.raises(FileExistsError):
        run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True)


def test_configuration_typos_and_missing_source_fail(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"training": {"max_step": 3}}')
    with pytest.raises(ValueError, match="Unknown configuration key"):
        load_config(str(bad))
    result = subprocess.run([sys.executable, "-m", "Pretrain.pretrain_PRISM",
                             "--output", str(tmp_path / "nothing")], capture_output=True, text=True)
    assert result.returncode != 0
    assert not (tmp_path / "nothing").exists()


def test_xl_is_explicit_only():
    cfg = get_config("prism_xl")
    assert sum(p.numel() for p in PRISMEEGEncoder(cfg.model).parameters()) == 2362216
    assert get_config().to_dict()["model"] != cfg.to_dict()["model"]


def test_core_ssl_export_describes_actual_encoder(tmp_path):
    cfg = debug_config(tmp_path)
    cfg.training.stage = "core_ssl"
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True)
    export = torch.load(tmp_path / "encoder.pt", weights_only=True)
    assert not export["config"]["hpd"]["enabled"]
    # The resumable checkpoint retains the original training configuration.
    assert cfg.model.hpd.enabled
    checkpoint = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert checkpoint["config"]["model"]["hpd"]["enabled"]
    payload = cfg.to_dict()
    payload["model"] = export["config"]
    # Historical core_ssl exports omit the flag and retain the slow columns.
    assert "legacy_slow_pool" not in payload["model"]["hpd"]
    encoder = PRISMEEGEncoder(config_from_dict(payload).model)
    encoder.load_state_dict(export["encoder"], strict=True)
    assert encoder.pooling_head[0].in_features == 3 * (8 + 16) + 1
    with torch.no_grad():
        output = encoder(SyntheticSource(cfg).next_batch())
    assert output.hpd is None
    assert torch.isfinite(output.pooled).all()


def test_resume_does_not_overwrite_another_run(tmp_path):
    first = debug_config(tmp_path / "first")
    second = debug_config(tmp_path / "second")
    second.runtime.seed += 1
    for cfg in (first, second):
        run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    destination = Path(second.runtime.output_dir)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir()}
    resume = Path(first.runtime.output_dir) / "latest.pt"
    first.runtime.output_dir = str(destination)
    with pytest.raises(FileExistsError, match="another run"):
        run_pretraining(first, SyntheticSource(first), smoke_test=True, resume=resume)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in destination.iterdir()}
    # Resuming to an unused location remains supported.
    first.runtime.output_dir = str(tmp_path / "new")
    result = run_pretraining(first, SyntheticSource(first), smoke_test=True, resume=resume)
    assert result["completed"]


@pytest.mark.parametrize("profile", ["shared_private_lite", "shared_private_cov"])
def test_full_size_batch_one_warmup_and_wavelet_unfreeze(tmp_path, profile):
    cfg = get_config(profile)
    cfg.runtime.device = "cpu"
    cfg.runtime.log_every_steps = 1
    cfg.training.effective_global_batch_size = 2
    cfg.training.max_steps = 2
    cfg.model.wavelet.initial_freeze_steps = 1
    if cfg.model.hpd.enabled:
        cfg.loss.hpd_warmup_steps = 1
    seed_everything(cfg.runtime.seed, True)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    source = SyntheticSource(cfg)
    before = {k: v.clone() for k, v in trainer.student_encoder.wavelet.named_parameters()}
    for expected_weight in (0.0, 1.0):
        assert not trainer.train_step(source.next_batch()).optimizer_updated
        result = trainer.train_step(source.next_batch())
        assert result.optimizer_updated and torch.isfinite(result.total)
        if cfg.model.hpd.enabled:
            assert result.metrics["hpd_fusion_weight"] == expected_weight
        else:
            assert not any("hpd" in key for key in result.metrics)
        changed = any(not torch.equal(v, before[k])
                      for k, v in trainer.student_encoder.wavelet.named_parameters())
        assert changed == bool(expected_weight)
    if cfg.model.hpd.enabled:
        assert result.metrics["gradient/hpd_slow_encoder"] > 0
    assert all(torch.isfinite(p).all() for p in trainer.model.parameters())


def test_nonlearnable_wavelet_stays_frozen_after_warmup(tmp_path):
    cfg = debug_config(tmp_path)
    cfg.model.wavelet.learnable = False
    cfg.model.wavelet.initial_freeze_steps = 1
    seed_everything(cfg.runtime.seed, True)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss), torch.device("cpu"),
                                allow_unprovenanced_synthetic=True)
    source = SyntheticSource(cfg)
    before = {k: v.clone() for k, v in trainer.student_encoder.wavelet.named_parameters()}
    for _ in range(2 * trainer.gradient_accumulation_steps):
        trainer.train_step(source.next_batch())
        assert all(not p.requires_grad and p.grad is None
                   for p in trainer.student_encoder.wavelet.parameters())
    assert trainer.global_step == 2
    assert all(torch.equal(v, before[k])
               for k, v in trainer.student_encoder.wavelet.named_parameters())


def test_failed_checkpoint_write_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from Pretrain.pretrain_PRISM import _atomic_save
    path = tmp_path / "latest.pt"
    _atomic_save({"step": 3, "weight": torch.arange(5)}, path)
    previous = path.read_bytes()
    def failed_save(payload, temporary):
        Path(temporary).write_bytes(b"partial checkpoint")
        raise OSError("simulated disk write failure")
    monkeypatch.setattr(torch, "save", failed_save)
    with pytest.raises(OSError, match="disk write failure"):
        _atomic_save({"step": 4}, path)
    assert path.read_bytes() == previous
    assert not (tmp_path / "latest.pt.tmp").exists()


def test_resume_rejects_log_ahead_without_modifying_files(tmp_path):
    cfg = debug_config(tmp_path)
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    with (tmp_path / "metrics.jsonl").open("a") as file:
        file.write('{"step": 2, "metrics": {}}\n')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="ahead of checkpoint"):
        run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, resume=tmp_path / "latest.pt")
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}

"""Shared/private dynamics and native-clock exchange on synthetic wavelet bands."""

from copy import deepcopy

import pytest
import torch

from Utils.config import config_from_dict, get_config
from Models import PRISMEEGEncoder, PRISMPretrainModel
from Models.coupled import MultirateMemory
from Pretrain.pretrain_PRISM import PretrainingTrainer, SyntheticSource, load_config, run_pretraining
from Pretrain.ema import EMATeacher
from Utils import seed_everything

torch.set_num_threads(1)
PROFILE = "shared_private_coupled"
STRIDES = (1, 2, 4, 8, 8)


@pytest.fixture
def bands():
    # A 65-sample input gives one more lowpass than final-detail sample.
    torch.manual_seed(14)
    xs = [torch.randn(2, 8, n, dtype=torch.complex64) for n in (32, 16, 8, 4, 5)]
    return xs, [torch.tensor([0.01, 0.02]) * s for s in STRIDES]


def backbone(**overrides):
    cfg = load_config(profile=PROFILE, smoke_test=True)
    for name, value in overrides.items():
        setattr(cfg.model.ssm, name, value)
    cfg.validate()
    torch.manual_seed(28)
    return PRISMEEGEncoder(cfg.model).fast_backbone.eval()


def test_shared_tables_private_shifts_and_ema(bands):
    net = backbone()
    teacher = EMATeacher(net)
    outputs = net(*bands)[0]
    sum(x.real.square().mean() for x in outputs).backward()
    shared_ids = set()
    for depth in range(2):
        for key in ("decay_raw", "frequency_raw"):
            groups = [b.blocks[depth].temporal.parametrizations[key] for b in net.bands]
            targets = [b.blocks[depth].temporal.parametrizations[key] for b in teacher.model.bands]
            shared = groups[0][0].shared[key]
            assert all(g[0].shared[key] is shared for g in groups)
            assert len({id(g.original) for g in groups}) == 5
            assert all(g[0].shared[key] is targets[0][0].shared[key] for g in targets)
            assert targets[0][0].shared[key] is not shared
            shared_ids.add(id(shared))
            for p in [shared, *(g.original for g in groups)]:
                assert torch.isfinite(p.grad).all() and p.grad.count_nonzero()
        assert net.memories[depth].log_rate.grad.abs().sum() > 0
    assert len(shared_ids) == 4


@pytest.mark.parametrize("target", range(5))
def test_directed_coupling_uses_only_available_messages(bands, target):
    xs, dt = bands
    for x in xs:
        x.requires_grad_()
    y = backbone()(xs, dt)[0][target]
    # Probe the same physical tick on every target clock.
    loss = y[0, :, :, 16 // STRIDES[target]].real.mean()
    for grad, stride in zip(torch.autograd.grad(loss, xs), STRIDES):
        boundary = 16 // stride + 1
        assert grad[0, :, :boundary].abs().max() > 1e-7
        assert grad[0, :, boundary:].abs().max() < 1e-6
        assert not grad[1].count_nonzero()


def test_parallel_memory_matches_recurrence():
    torch.manual_seed(18)
    memory = MultirateMemory(bands=5, width=8, rank=3)
    drive = torch.randn(2, 8, 3, 33, dtype=torch.complex64)
    dt = torch.tensor([0.01, 0.02])
    rho = torch.exp(-dt[:, None, None] * memory.log_rate.exp())
    state = torch.zeros_like(drive[..., 0])
    states = []
    for u in drive.unbind(-1):
        state = rho * state + (1 - rho) * u
        states.append(state)
    torch.testing.assert_close(memory.integrate(drive, dt), torch.stack(states, -1))


def test_disabled_exchange_matches_original_at_initialization(bands):
    baseline = backbone(shared_private=False, coupling_rank=0)
    for net in (backbone(coupling_scale=0), backbone(coupling_rank=0)):
        torch.testing.assert_close(net(*bands)[:2], baseline(*bands)[:2], rtol=0, atol=0)


def test_checkpointed_gradients_include_layer_specific_exchange(bands):
    def gradients(net):
        torch.manual_seed(36)
        out = net.train()(*bands)[0]
        return torch.autograd.grad(sum(y.real.square().mean() for y in out), tuple(net.parameters()))

    ref = gradients(backbone())
    torch.testing.assert_close(gradients(backbone(gradient_checkpointing=True)), ref)


def test_profile_restore_resume_and_strict_encoder_export(tmp_path):
    cfg = get_config(PROFILE)
    assert cfg.model.ssm.shared_private and cfg.model.ssm.coupling_rank == 8
    assert config_from_dict(cfg.to_dict()) == cfg
    cfg = load_config(profile=PROFILE, smoke_test=True)
    assert cfg.model.wavelet.levels == 4 and cfg.model.ssm.coupling_rank == 2
    cfg.runtime.device = "cpu"
    cfg.runtime.output_dir = str(tmp_path / "full")
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True)
    split = deepcopy(cfg)
    split.runtime.output_dir = str(tmp_path / "split")
    run_pretraining(split, SyntheticSource(split), smoke_test=True, stop_after_step=1)
    resume = tmp_path / "split/latest.pt"
    result = run_pretraining(split, SyntheticSource(split), smoke_test=True, resume=resume)
    assert result["completed"] and result["step"] == 2
    full = torch.load(tmp_path / "full/latest.pt", weights_only=True)
    resumed = torch.load(resume, weights_only=True)
    for key in ("model", "teacher", "optimizer"):
        torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
    export = torch.load(tmp_path / "split/encoder.pt", weights_only=True)
    assert export["config"] == split.to_dict()["model"]
    encoder = PRISMEEGEncoder(config_from_dict(resumed["config"]).model)
    encoder.load_state_dict(export["encoder"], strict=True)


def test_rejects_partial_streaming_and_invalid_sharing():
    cfg = get_config(PROFILE)
    cfg.training.carry_streaming_state = True
    with pytest.raises(ValueError, match="carry_streaming_state"):
        cfg.validate()
    cfg.training.carry_streaming_state = False
    cfg.model.ssm.shared_private = False
    with pytest.raises(ValueError, match="requires model.ssm.shared_private"):
        cfg.validate()


def test_full_size_pretrain_step_updates_all_three_paths():
    cfg = get_config(PROFILE)
    cfg.runtime.device = "cpu"
    cfg.runtime.precision = "fp32"
    cfg.training.effective_global_batch_size = cfg.training.batch_size_per_device = 2
    cfg.loss.hpd_warmup_steps = 0
    cfg.training.max_steps = 2
    seed_everything(cfg.runtime.seed, True)
    model = PRISMPretrainModel(cfg.model, cfg.loss)
    trainer = PretrainingTrainer(cfg, model, torch.device("cpu"), allow_unprovenanced_synthetic=True)
    assert sum(p.numel() for p in model.encoder.parameters()) == 11_753_672
    params = dict(model.encoder.fast_backbone.named_parameters())
    paths = ("shared.decay_raw", "decay_raw.original", "input_real",
             "memories.0.log_rate", "memories.0.write.0", "memories.0.read.0")
    names = [next(n for n in params if path in n) for path in paths]
    before = {n: params[n].detach().clone() for n in names}
    result = trainer.train_step(SyntheticSource(cfg).next_batch())
    assert result.optimizer_updated and trainer.global_step == 1
    assert torch.isfinite(result.total)
    assert all(p.isfinite().all() for p in model.parameters())
    assert all(not torch.equal(params[n], old) for n, old in before.items())

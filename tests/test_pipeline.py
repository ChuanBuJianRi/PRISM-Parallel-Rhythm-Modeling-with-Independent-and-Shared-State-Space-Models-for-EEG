"""Regression checks for the prepared-data path through both training stages."""

import json

import pytest
import torch

from Datasets.pretraining_dataset import ManifestSource
from Downstream import finetune_main
from Preprocessing.prepare import prepare
from Pretrain import pretrain_PRISM
from Utils.config import get_config


@pytest.fixture
def manifest(tmp_path):
    return prepare(tmp_path / "prepared", demo=True)


def test_manifest_requires_matching_demo_flag(manifest):
    cfg = get_config("debug_shared_private_late")
    with pytest.raises(ValueError, match="--demo"):
        ManifestSource(cfg, manifest)
    source = ManifestSource(cfg, manifest, demo=True)
    assert source.is_demo and source.provenance["consumed_partitions"] == ["pretrain_train"]
    assert source.provenance["content_files_verified"]
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    manifest.write_text("".join(json.dumps(dict(row, is_demo=False)) + "\n" for row in rows))
    with pytest.raises(ValueError, match="--demo"):
        ManifestSource(cfg, manifest, demo=True)


def test_bad_manifest_fails_without_synthetic_fallback(tmp_path):
    output = tmp_path / "pretrain"
    path = tmp_path / "missing.jsonl"
    args = ["--manifest", str(path), "--device", "cpu", "--output", str(output)]
    with pytest.raises(FileNotFoundError):
        pretrain_PRISM.main(args)
    path.write_text("\n")
    with pytest.raises(ValueError, match="nonempty"):
        pretrain_PRISM.main(args + ["--demo"])
    assert not output.exists()


def test_manifest_cursor_restores_shuffle_across_epoch(manifest):
    cfg = get_config("debug_shared_private_late")
    source = ManifestSource(cfg, manifest, demo=True)
    source.next_batch()
    saved = source.state_dict()
    resume = ManifestSource(cfg, manifest, demo=True)
    resume.next_batch()
    resume.next_batch()
    resume.load_state_dict(saved)
    for _ in range(5):
        expected, actual = source.next_batch(), resume.next_batch()
        assert expected.recording_ids == actual.recording_ids
        assert expected.metadata == actual.metadata
        torch.testing.assert_close(expected.signal, actual.signal, atol=0, rtol=0)
        assert source.state_dict() == resume.state_dict()
    assert source.epoch == 1
    with pytest.raises(ValueError, match="cursor"):
        resume.load_state_dict({"epoch": 0, "cursor": 1})


@pytest.mark.parametrize("profile", [None, "shared_private_cov"])
def test_demo_pretraining_resume_export_and_finetuning(manifest, tmp_path, profile):
    """Step four ends the first pass through eight windows with batch size two."""
    data = ["--manifest", str(manifest), "--demo", "--device", "cpu", "--batch-size", "2"]
    pretrain = data + ["--steps", "5", "--effective-batch-size", "2"]
    if profile:
        pretrain.extend(["--profile", profile])
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    pretrain_PRISM.main(pretrain + ["--output", str(full)])
    args = pretrain + ["--output", str(resumed)]
    pretrain_PRISM.main(args + ["--stop-after-step", "4"])
    latest = resumed / "latest.pt"
    assert torch.load(latest, weights_only=True)["source_state"] == {"epoch": 0, "cursor": 8}
    pretrain_PRISM.main(args + ["--resume", str(latest)])
    checkpoint = torch.load(latest, weights_only=True)
    assert checkpoint["source_state"] == {"epoch": 1, "cursor": 2}
    reference = torch.load(full / "latest.pt", weights_only=True)
    for key in ("model", "teacher", "optimizer"):
        torch.testing.assert_close(checkpoint[key], reference[key], atol=0, rtol=0)

    path = resumed / "encoder.pt"
    encoder = torch.load(path, weights_only=True)
    assert encoder["demo"] and encoder["smoke_test"] and encoder["step"] == 5
    if profile is None:
        assert encoder["config"] == get_config("debug_shared_private_lite").to_dict()["model"]
        assert not encoder["config"]["hpd"]["enabled"]
        assert not encoder["config"]["ssm"].get("late_fusion", False)
        for key in ("model", "teacher"):
            assert not any("hpd" in k or "slow_gates" in k for k in checkpoint[key])
    else:
        assert encoder["config"]["ssm"]["late_fusion"]
        assert encoder["config"]["hpd"]["enabled"]
    assert encoder["config"]["spatial_covariance"]
    assert encoder["data_provenance"] == checkpoint["data_provenance"]
    output = tmp_path / "classifier"
    metrics = finetune_main.main(
        data + ["--encoder", str(path), "--output", str(output), "--epochs", "1"]
    )
    assert metrics["demo"] and metrics["split"] == "test" and metrics["windows"] == 8
    assert metrics["classes"] == [0, 1]
    assert json.loads((output / "test_metrics.json").read_text()) == metrics

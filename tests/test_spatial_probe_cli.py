"""End-to-end checks for the subject-disjoint binary spatial probe."""

import json

import pytest
import torch

from Datasets.leakage import LeakageAuditError
from Datasets.npz_dataset import build_npz_dataset
from Downstream import spatial_probe
from Models import PRISMEEGEncoder
from Preprocessing.prepare import prepare
from Utils.config import get_config


def demo_args(tmp_path, profile="debug_shared_private_late", *, single_class=False, leaked=False):
    manifest = prepare(tmp_path / "data", demo=True)
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        if "labels" in row:
            row["labels"] = [3 if single_class else 3 + 6 * label for label in row["labels"]]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    audit = build_npz_dataset(manifest, "pretrain_train").audit_certificate
    cfg = get_config(profile)
    path = tmp_path / "encoder.pt"
    torch.save({
        "format": "prism-original-encoder-v1", "demo": True, "step": 1,
        "config": cfg.to_dict()["model"], "encoder": PRISMEEGEncoder(cfg.model).state_dict(),
        "data_provenance": dict(audit.to_dict(), consumed_partitions=[
            "downstream_test" if leaked else "pretrain_train"
        ]),
    }, path)
    return ["--manifest", str(manifest), "--encoder", str(path), "--device", "cpu", "--demo"]


@pytest.mark.parametrize("profile", [
    "debug_shared_private_late", "debug_shared_private_cov", "debug_shared_private_lite",
])
def test_probe_scores_only_after_fitting_on_train(tmp_path, profile, capsys, monkeypatch):
    args = demo_args(tmp_path, profile)
    original = spatial_probe.SpatialProbe.fit
    calls = []

    def fit(self, x, y):
        calls.append((tuple(x.shape), y.bincount().tolist()))
        return original(self, x, y)

    monkeypatch.setattr(spatial_probe.SpatialProbe, "fit", fit)
    if profile != "debug_shared_private_late":
        def unexpected_fallback(*args):
            raise AssertionError("The encoder already returned the covariance")
        monkeypatch.setattr(spatial_probe, "fast_cov_features", unexpected_fallback)
    result = spatial_probe.main(args)
    assert json.loads(capsys.readouterr().out) == result
    assert calls == [((8, 950), [4, 4])]
    assert result["classes"] == [3, 9] and result["demo"]
    assert result["validation"]["windows"] == result["test"]["windows"] == 8
    with pytest.raises(ValueError, match="demo"):
        spatial_probe.main(args[:-1])


def test_probe_rejects_nonbinary_training_data(tmp_path):
    args = demo_args(tmp_path, single_class=True)
    with pytest.raises(ValueError, match="two training classes"):
        spatial_probe.main(args)


def test_probe_rejects_holdout_overlap(tmp_path):
    args = demo_args(tmp_path, leaked=True)
    with pytest.raises(LeakageAuditError, match="checkpoint consumed downstream_test"):
        spatial_probe.main(args)


def test_ridge_can_score_the_pooled_representation(tmp_path):
    args = demo_args(tmp_path, "debug_shared_private_cov")
    result = spatial_probe.main(args + ["--features", "pooled"])
    assert result["representation"] == "pooled"
    assert result["features"] == 256 and result["test"]["windows"] == 8

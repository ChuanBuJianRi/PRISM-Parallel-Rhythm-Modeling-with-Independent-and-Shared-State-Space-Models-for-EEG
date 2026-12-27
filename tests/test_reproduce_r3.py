"""Check the pinned protocol without shipping EEG or trained weights."""

import json

import pytest

from Datasets.eegmmidb.montages import STANDARD19_CHANNELS
from Downstream.native_rhythm import NativeClassifier
from Pretrain.native_rhythm import make_model
from Utils import reproduce_r3 as r3


def test_r3_backbone_and_transfer():
    model = make_model()
    cfg = model.encoder.config
    assert cfg.spatial.num_modes == 8
    assert (cfg.ssm.model_dim, cfg.ssm.state_dim, cfg.ssm.num_layers) == (8, 4, 2)
    assert (cfg.ssm.coupling_rank, cfg.ssm.coupling_scale) == (2, 3.0)
    assert cfg.ssm.shared_private and cfg.ssm.coupling_energy
    assert not cfg.ssm.rms_scaled_residual and not cfg.ssm.learnable_residual_gain
    classifier = NativeClassifier(STANDARD19_CHANNELS)
    classifier.encoder.load_state_dict(model.encoder.state_dict(), strict=True)
    assert model.input_norm == classifier.input_norm == "raw"
    assert sum(p.numel() for p in classifier.parameters() if p.requires_grad) == 10204


def test_r3_uses_all_seeds_and_validation_blend(monkeypatch, tmp_path):
    root = tmp_path / "run"
    seen = []

    def pretrain(cache, pre, **options):
        assert cache == root / "cache"
        seed = options.pop("seed")
        assert pre == root / f"pre_raw_{seed}"
        assert options == dict(steps=320, policy="standard19", validation_montage="standard19",
                               input_norm="raw", dropout=0.0, radius_deg=25.0)
        seen.append(seed)
        return {"best_step": 160}

    def finetune(cache, weights, montage, output):
        assert weights == root / f"pre_raw_{seen[-1]}" / "best.pt"
        assert montage == "standard19" and output == root / f"ft_raw_{seen[-1]}"
        return dict(best_step=64, validation_alpha=0.35, calibrated=[0.5, 1.0], fixed=[0.5, 0.5])

    monkeypatch.setattr(r3, "prepare", lambda archive, cache: cache.mkdir())
    monkeypatch.setattr(r3, "pretrain", pretrain)
    monkeypatch.setattr(r3, "finetune", finetune)
    monkeypatch.setattr(r3, "evaluate", lambda cache, weights: {"mean_r2_pct": seen[-1] - 7400})
    summary = r3.reproduce(tmp_path / "data.zip", root)
    assert seen == [7401, 7402, 7403]
    assert summary["mean_ba_pct"] == 75 and summary["mean_forecast_r2_x100"] == 2
    assert json.loads((root / "summary.json").read_text()) == summary
    with pytest.raises(FileExistsError):
        r3.reproduce(tmp_path / "data.zip", root)

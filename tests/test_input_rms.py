"""Matched input-scale controls for the 19-channel rhythm experiment."""

import pytest
import torch

from Datasets.eegmmidb.electrodes import _ELECTRODE_POSITIONS
from Datasets.eegmmidb.montages import STANDARD19_CHANNELS
from Downstream import native_rhythm
from Downstream.native_rhythm import NativeClassifier
from Downstream.native_transfer import restore
from Models.input_rms import normalize_input
from Pretrain.native_rhythm import Predictor, make_model
from Pretrain.rhythm_mask import RhythmMask
from Utils.check_input_gain import check


def test_one_rms_per_window_uses_only_visible_channels():
    x = torch.zeros(3, 19, 400)
    x[:2, 0] = 3
    x[:2, 1] = -4
    x[1] *= 2
    x[:, 2:] = 1e5
    visible = torch.arange(19).expand(3, -1) < 2
    batch = {"signal": x.clone(), "channel_mask": visible}
    out = normalize_input(batch, "rms_log")
    s = out["amplitude_scales"]
    assert s.shape == (3,) and (s > 0).all() and s.isfinite().all()
    torch.testing.assert_close(s[:2], torch.tensor([12.5, 50.]).sqrt())
    torch.testing.assert_close(out["signal"][:2, :2], x[:2, :2] / s[:2, None, None])
    assert not out["signal"][~visible].any()
    assert not out["signal"][2, :2].any()
    torch.testing.assert_close(batch["signal"], x)


def test_side_channel_excludes_future_and_masked_inputs():
    mask = RhythmMask(STANDARD19_CHANNELS)
    observed = torch.ones(1, 19, dtype=torch.bool)
    zero = torch.zeros(1, dtype=torch.long)
    x = torch.randn(1, 19, 560, generator=torch.Generator().manual_seed(12))
    clean = normalize_input(mask.prefix(x, zero, zero, observed), "rms_log")
    x[:, :, 320:] = torch.nan
    x[:, STANDARD19_CHANNELS.index("F3"), :320] += 1e5  # entire site hidden
    alpha = torch.cos(2 * torch.pi * 10 * torch.arange(320, dtype=torch.float64) / 160)
    x[:, STANDARD19_CHANNELS.index("C3"), :320] += 3 * alpha  # alpha hidden
    changed = normalize_input(mask.prefix(x, zero, zero, observed), "rms_log")
    for key in ("signal", "amplitude_scales"):
        torch.testing.assert_close(changed[key], clean[key], atol=1e-6, rtol=1e-5)


@torch.no_grad()
def test_classification_reuses_one_amplitude_slot_without_changing_initialization():
    x = torch.randn(2, 19, 400, generator=torch.Generator().manual_seed(17)) * 8
    x -= x.mean(1, keepdim=True)
    rms = x.square().mean((1, 2)).sqrt()
    values = {"raw": x.abs().flatten(1).median(1).values.log(),
              "rms": torch.zeros(2), "rms_log": rms.log(), "raw_log": rms.log()}
    features, weights = {}, []
    for mode, expected in values.items():
        torch.manual_seed(7401)
        net = NativeClassifier(STANDARD19_CHANNELS, input_norm=mode).eval()
        weights.append(net.head.weight)
        z = net.encode(x)
        assert z.shape == (2, 3551)
        torch.testing.assert_close(z[:, 40], expected)
        features[mode] = torch.cat([z[:, :40], z[:, 41:]], dim=1)
    for w in weights[1:]:
        torch.testing.assert_close(w, weights[0], rtol=0, atol=0)
    torch.testing.assert_close(features["rms_log"], features["rms"])
    torch.testing.assert_close(features["raw_log"], features["raw"])


@pytest.mark.parametrize("mode", ["rms_log", "raw_log"])
def test_pretrain_log_scale_reaches_both_roles_and_bands(mode):
    mask = RhythmMask(STANDARD19_CHANNELS)
    x = 6 * torch.randn(3, 19, 560, generator=torch.Generator().manual_seed(15))
    batch = mask.prefix(x, torch.arange(3), torch.arange(3), torch.ones(3, 19, dtype=torch.bool))
    log_s = normalize_input(batch, mode)["amplitude_scales"].log()
    net = make_model().eval()
    head = Predictor(input_norm=mode)
    slopes = torch.tensor([[1., 2.], [3., 4.]])
    with torch.no_grad():
        head.coef.zero_()
        head.scale_coef.copy_(slopes)
    pred = head(net, batch, mask.roles)
    expected = log_s[:, None, None] * slopes[(mask.roles != 0).long()]
    torch.testing.assert_close(pred, expected)
    pred[mask.scored].mean().backward()
    assert head.scale_coef.shape == (2, 2) and (head.scale_coef.grad.abs() > 0).all()


@torch.no_grad()
def test_normalization_survives_classifier_reload(tmp_path):
    names = list(_ELECTRODE_POSITIONS)
    model = NativeClassifier(names, input_norm="rms_log").eval()
    path = tmp_path / "classifier.pt"
    torch.save(dict(names=names, montage="full64", model=model.state_dict(), coupling_scale=3.,
                    input_norm="rms_log", validation_alpha=0.5), path)
    sparse, _ = restore(path, STANDARD19_CHANNELS)
    x = 5 * torch.randn(2, 19, 400)
    expected = x.square().mean((1, 2)).sqrt().log()
    torch.testing.assert_close(sparse.encode(x)[:, 40], expected)


def test_late_scaling_is_opt_in(monkeypatch):
    monkeypatch.setattr(native_rhythm, "run", lambda **kwargs: kwargs["input_norm"])
    base = ["--cache", "cache", "--weights", "best.pt", "--output", "run"]
    assert native_rhythm.main(base) is None
    assert native_rhythm.main(base + ["--input-norm", "rms_log"]) == "rms_log"


def test_gain_check_verifies_training_mode_and_preserves_scaled_waveform(tmp_path):
    names = list(STANDARD19_CHANNELS)
    net = NativeClassifier(names, input_norm="rms")
    x = 5 * torch.randn(4, 19, 400, generator=torch.Generator().manual_seed(1))
    net.calibrate(x)
    path = tmp_path / "classifier.pt"
    torch.save(dict(names=names, montage="standard19", seed=7401, model=net.state_dict(),
                    coupling_scale=3., input_norm="rms", validation_alpha=0.45), path)
    val = (x, torch.tensor([0, 1, 1, 0]), torch.tensor([1, 1, 2, 2]))
    for scores in check(path, "rms", 7401, names, val).values():
        assert scores["mean_abs_logit_change"] < 1e-5
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        check(path, "late", 7401, names, val)

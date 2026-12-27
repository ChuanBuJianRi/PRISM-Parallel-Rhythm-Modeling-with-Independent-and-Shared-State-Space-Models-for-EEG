"""Native montage adaptation and train-only readout calibration."""

import numpy as np
import pytest
import torch

from Datasets.eegmmidb.electrodes import _ELECTRODE_POSITIONS
from Datasets.eegmmidb.montages import STANDARD19_CHANNELS, SUBSET32_CHANNELS
from Downstream import native_rhythm
from Downstream.four_segment_data import _resample
from Downstream.native_rhythm import NativeClassifier, load_split
from Downstream.native_transfer import restore


@pytest.mark.parametrize("args,expected", [
    ([], "standard19"),
    (["--montage", "subset32"], "subset32"),
    (["--montage", "full64"], "full64"),
])
def test_classifier_layout_options(monkeypatch, args, expected):
    monkeypatch.setattr(native_rhythm, "run", lambda **kwargs: kwargs["montage"])
    base = ["--cache", "cache", "--weights", "best.pt", "--output", "run"]
    assert native_rhythm.main(base + args) == expected


def test_imagery_only_with_named_electrodes_and_a_strict_prefix(tmp_path):
    source = list(reversed(_ELECTRODE_POSITIONS))
    x = np.random.default_rng(12).standard_normal((4, 15, 64, 560), dtype=np.float32)
    x[..., 320:] = np.nan
    x[1] = np.nan  # Non-imagery recording
    path = tmp_path / "data.npz"
    y = np.tile(np.arange(15) % 2, (4, 1))
    np.savez(path, x=x, names=source, y=y, ids=[1] * 4, runs=[4, 7, 8, 12])
    _, default_names = load_split(path, [1])
    assert default_names == list(STANDARD19_CHANNELS)
    for key, requested in (("standard19", list(STANDARD19_CHANNELS)),
                           ("subset32", list(SUBSET32_CHANNELS)), ("full64", source)):
        (signal, labels, ids), names = load_split(path, [1], key)
        assert names == requested
        idx = [source.index(n) for n in requested]
        raw = torch.from_numpy(x[[0, 2, 3], :, :, :320]).flatten(0, 1)
        torch.testing.assert_close(signal, _resample(raw[:, idx]))
        np.testing.assert_array_equal(labels.numpy(), y[[0, 2, 3]].ravel())
        assert (ids == 1).all()
    with pytest.raises(ValueError, match="split"):
        load_split(path, [2], "full64")


@pytest.mark.parametrize("names", [STANDARD19_CHANNELS, SUBSET32_CHANNELS, list(_ELECTRODE_POSITIONS)])
def test_classifier_fixed_feature_count_and_calibration(names):
    net = NativeClassifier(names)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 10204
    x = torch.randn(4, len(names), 400)
    with pytest.raises(RuntimeError, match="statistics"):
        net(x)
    net.calibrate(x)
    with pytest.raises(RuntimeError, match="already"):
        net.calibrate(x)
    with torch.no_grad():
        features = net.encode(x)
        normalized = (features - net.center) / net.scale
        spatial, temporal = net.parts(normalized)
        assert spatial.shape == (4, 950) and temporal.shape == (4, 2601)
        torch.testing.assert_close(temporal, net.parts(features)[1])
        torch.testing.assert_close(net.center[41:991], features[:, 41:991].mean(0))
        torch.testing.assert_close(net(x), net.head(normalized).flatten())
        s, t = net.collect(x)
        torch.testing.assert_close(net(x, 1.0), 2 * s + net.head.bias)
        torch.testing.assert_close(net(x, 0.0), 2 * t + net.head.bias)


def test_switch_layout_without_changing_trained_parameters(tmp_path):
    names = list(_ELECTRODE_POSITIONS)
    net = NativeClassifier(names)
    net.calibrate(torch.randn(3, 64, 400))
    path = tmp_path / "full.pt"
    torch.save(dict(model=net.state_dict(), names=names, montage="full64",
                    coupling_scale=3., validation_alpha=0.4), path)
    sparse, alpha = restore(path, list(STANDARD19_CHANNELS))
    assert not sparse.training and alpha == 0.4 and sparse.xyz.shape == (19, 3)
    for k, weight in net.state_dict().items():
        if k != "xyz":
            assert torch.equal(sparse.state_dict()[k], weight)
    reordered, _ = restore(path, list(reversed(STANDARD19_CHANNELS)))
    x = torch.randn(2, 19, 400)
    torch.testing.assert_close(sparse(x, alpha), reordered(x.flip(1), alpha), atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="distinct"):
        restore(path, ["T3", "T7"])

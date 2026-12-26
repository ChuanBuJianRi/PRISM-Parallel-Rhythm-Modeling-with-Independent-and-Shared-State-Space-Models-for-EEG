"""Synthetic checks for the offline four-segment backbone controls."""

import pytest
import torch

from Models import PRISMEEGEncoder
from Models.temporal_controls import make_temporal_control
from Utils import make_synthetic_batch
from Utils.config import get_config


KINDS = ("no_backbone", "cnn", "transformer")
CLOCK = (0.01, 0.02, 0.04, 0.08, 0.08)


@pytest.fixture
def inputs():
    torch.manual_seed(249)
    return [torch.randn(2, 8, t, dtype=torch.cfloat) for t in (32, 16, 8, 4, 5)]


@pytest.mark.parametrize("kind", KINDS)
def test_native_band_outputs_and_pre_norm_features(kind, inputs):
    control = make_temporal_control(kind).eval()
    count = sum(p.numel() for p in control.parameters() if p.requires_grad)
    assert count == (0 if kind == "no_backbone" else 5880)
    normalized, raw, states = control(inputs, time_steps=CLOCK)
    assert len(normalized) == len(raw) == len(states) == 5
    for x, y, h, state in zip(inputs, normalized, raw, states, strict=True):
        assert not state.layers
        assert y.shape == h.shape == (2, 8, 8, x.size(-1))
        assert y.is_complex() and h.is_complex()
        expected = h * torch.rsqrt(h.abs().square().mean(dim=2, keepdim=True) + 1e-6)
        torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("kind", KINDS)
def test_controls_are_causal_within_each_native_band(kind, inputs):
    control = make_temporal_control(kind).eval()
    inputs = [x.requires_grad_() for x in inputs]
    _, raw, _ = control(inputs, CLOCK)
    derivative, = torch.autograd.grad(raw[0][0, 0, 0, 10].real, inputs[0])
    assert derivative[0, 0, 10].abs() > 0
    assert not derivative[:, :, 11:].count_nonzero()
    assert not derivative[1].count_nonzero()
    if kind == "no_backbone":
        assert derivative.count_nonzero() == 1
    else:
        assert derivative[0, :, :10].abs().max() > 1e-7


@pytest.mark.parametrize("kind", KINDS)
def test_controls_preserve_global_phase_on_each_band(kind, inputs):
    control = make_temporal_control(kind).eval()
    rotation = torch.polar(torch.tensor(1.), torch.tensor(0.61))
    original = control(inputs, CLOCK)[1]
    changed = control([x * rotation for x in inputs], CLOCK)[1]
    for a, b in zip(original, changed, strict=True):
        torch.testing.assert_close(a * rotation, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_accepts_control_and_backpropagates(kind):
    torch.manual_seed(223)
    encoder = PRISMEEGEncoder(get_config("debug_shared_private_lite").model)
    encoder.fast_backbone = make_temporal_control(kind)
    batch = make_synthetic_batch(channels=19, seconds=2)
    output = encoder(batch)
    assert output.pooled.shape == (2, 256)
    assert output.spatial_covariance.shape == (2, 950)
    assert torch.isfinite(output.spatial_covariance).all()
    output.pooled[:, 0].sum().backward()
    for group in (encoder.wavelet, encoder.fast_backbone):
        for p in group.parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all()


def test_controls_reject_invalid_shapes_clocks_and_state(inputs):
    with pytest.raises(ValueError, match="Expected no_backbone"):
        make_temporal_control("unknown")
    control = make_temporal_control("cnn")
    with pytest.raises(ValueError, match="five wavelet bands"):
        control(inputs[:-1], CLOCK[:-1])
    with pytest.raises(ValueError, match="8, native time"):
        control([x[:, :7] for x in inputs], CLOCK)
    with pytest.raises(ValueError, match="dyadic"):
        control(inputs, (0.01,) * 5)
    with pytest.raises(ValueError, match="offline windows"):
        control(inputs, CLOCK, states=[object()] * 5)

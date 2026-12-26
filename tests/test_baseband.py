"""Frequency orientation and compatibility of the optional detail demodulator."""
import math

import pytest
import torch

from Models import PRISMEEGEncoder
from Models.wavelet import AnalyticLiftingWavelet, analytic_signal
from Utils.config import config_from_dict, get_config


@pytest.mark.parametrize("rate", [128, 200, 256])
@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_physical_center_and_both_sidebands(rate, level):
    bank = AnalyticLiftingWavelet(4, 5, correct_detail_aliasing=True)
    center = 0.75 * rate / 2**level
    offsets = torch.tensor([-1., 0., 1.], dtype=torch.float64)
    start = torch.tensor(2.375, dtype=torch.float64)
    t = start + torch.arange(8 * rate, dtype=torch.float64) / rate
    x = torch.cos(2 * math.pi * (center + offsets[:, None]) * t)
    output = bank(x[None].float(), rate, start)
    band = output.bands[level - 1]
    assert band.center_frequency_hz.item() == center
    peaks = torch.fft.fft(band.analytic[0]).abs().argmax(-1)
    freqs = torch.fft.fftfreq(band.real.shape[-1], d=2**level / rate)
    torch.testing.assert_close(freqs[peaks], offsets.float(), rtol=0, atol=1e-5)


def test_long_start_times_keep_absolute_carrier_phase_and_mixed_rates():
    bank = AnalyticLiftingWavelet(4, 5, correct_detail_aliasing=True)
    starts = torch.tensor([172800.00390625, 2**28 + 0.015625], dtype=torch.float64)
    rates = torch.tensor([128., 200.])
    x = torch.randn(2, 3, 257)
    reference = bank(x, rates)
    shifted = bank(x, rates, starts)
    for before, after in zip(reference.bands, shifted.bands):
        # An absolute time offset rotates each detail by its physical carrier.
        # The integer parts contribute whole cycles at both chosen rates.
        phase = -2 * math.pi * starts.frac() * before.center_frequency_hz
        rotation = torch.exp(1j * phase).to(torch.complex64)[:, None, None]
        assert after.analytic.dtype == torch.complex64
        torch.testing.assert_close(after.analytic, before.analytic * rotation,
                                   rtol=2e-6, atol=1e-6)


def test_legacy_formula_lowpass_and_lifting_reconstruction():
    x = torch.randn(2, 3, 257)
    start = torch.tensor([0.375, 0.75])
    old = AnalyticLiftingWavelet(4, 5)
    new = AnalyticLiftingWavelet(4, 5, correct_detail_aliasing=True)
    new.load_state_dict(old.state_dict(), strict=True)
    baseline, corrected = old(x, 128, start), new(x, 128, start)
    for before, after in zip(baseline.bands, corrected.bands):
        torch.testing.assert_close(before.real, after.real, rtol=0, atol=0)
        legacy = analytic_signal(before.real)
        if not before.is_lowpass:
            index = torch.arange(before.real.size(-1), dtype=torch.float32)
            t = start[:, None] + before.time_step[:, None] * index
            phase = -2 * math.pi * before.center_frequency_hz[:, None] * t
            legacy = legacy * torch.polar(torch.ones_like(phase), phase)[:, None]
        else:
            torch.testing.assert_close(before.analytic, after.analytic, rtol=0, atol=0)
        torch.testing.assert_close(before.analytic, legacy, rtol=0, atol=0)
    torch.testing.assert_close(new.reconstruct(corrected), x, rtol=0, atol=1e-5)
    new.demodulate_to_baseband = False
    for band in new(x, 128, start).bands:
        torch.testing.assert_close(band.analytic, analytic_signal(band.real), rtol=0, atol=0)


def test_detail_gradients_and_config_round_trip():
    cfg = get_config("debug_shared_private_late")
    old = cfg.to_dict()
    assert "correct_detail_aliasing" not in old["model"]["wavelet"]
    assert config_from_dict(old).to_dict() == old
    cfg.model.wavelet.correct_detail_aliasing = True
    restored = config_from_dict(cfg.to_dict())
    bank = PRISMEEGEncoder(restored.model).wavelet
    assert bank.correct_detail_aliasing
    signal = torch.randn(2, 3, 257, requires_grad=True)
    out = bank(signal, 128.)
    loss = sum(z.real.square().mean() + 0.25 * z.imag.square().mean()
               for z in out.analytic_bands)
    loss.backward()
    for p in [signal, *bank.parameters()]:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    cfg.model.wavelet.correct_detail_aliasing = "yes"
    with pytest.raises(ValueError, match="correct_detail_aliasing"):
        cfg.validate()

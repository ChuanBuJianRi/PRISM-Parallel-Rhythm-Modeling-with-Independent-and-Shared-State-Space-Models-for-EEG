"""Learnable perfect-reconstruction lifting wavelet and analytic subbands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class LinearFIR(nn.Module):
    def __init__(
        self,
        kernel_size: int,
        center_value: float,
        reference_sampling_rate_hz: float,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("FIR kernel_size must be odd")
        kernel = torch.zeros(kernel_size)
        kernel[kernel_size // 2] = center_value
        self.kernel = nn.Parameter(kernel)
        self.reference_sampling_rate_hz = reference_sampling_rate_hz

    def _kernel_at_rate(self, sampling_rate_hz: Tensor) -> Tensor:
        scale = float(sampling_rate_hz.detach().cpu()) / self.reference_sampling_rate_hz
        length = max(3, int(round((self.kernel.numel() - 1) * scale)) + 1)
        if length % 2 == 0:
            length += 1
        if length == self.kernel.numel():
            return self.kernel
        return F.interpolate(
            self.kernel.view(1, 1, -1),
            size=length,
            mode="linear",
            align_corners=True,
        ).view(-1)

    def forward(self, signal: Tensor, sampling_rates_hz: Tensor) -> Tensor:
        if signal.shape[-1] == 0:
            return signal
        if signal.ndim != 3 or sampling_rates_hz.shape != (signal.shape[0],):
            raise ValueError("rate-conditioned FIR expects [B,C,T] and rates [B]")
        outputs = []
        for batch_index in range(signal.shape[0]):
            kernel = self._kernel_at_rate(sampling_rates_hz[batch_index])
            filtered = F.conv1d(
                signal[batch_index].unsqueeze(1),
                kernel.view(1, 1, -1),
                padding=kernel.numel() // 2,
            ).squeeze(1)
            outputs.append(filtered)
        return torch.stack(outputs, dim=0)


def _match_length(signal: Tensor, length: int) -> Tensor:
    if signal.shape[-1] == length:
        return signal
    if signal.shape[-1] > length:
        return signal[..., :length]
    return F.pad(signal, (0, length - signal.shape[-1]))


@dataclass(frozen=True)
class LiftingLevelMetadata:
    original_length: int
    even_length: int
    odd_length: int


class LiftingLevel(nn.Module):
    """One algebraically invertible predict/update lifting step."""

    def __init__(self, kernel_size: int, reference_sampling_rate_hz: float):
        super().__init__()
        # Haar-like initialization: d=o-e, s=e+0.5d.
        self.predict = LinearFIR(
            kernel_size,
            center_value=1.0,
            reference_sampling_rate_hz=reference_sampling_rate_hz,
        )
        self.update = LinearFIR(
            kernel_size,
            center_value=0.5,
            reference_sampling_rate_hz=reference_sampling_rate_hz,
        )

    def decompose(
        self,
        signal: Tensor,
        sampling_rates_hz: Tensor,
    ) -> tuple[Tensor, Tensor, LiftingLevelMetadata]:
        even = signal[..., 0::2]
        odd = signal[..., 1::2]
        prediction = _match_length(
            self.predict(even, sampling_rates_hz), odd.shape[-1]
        )
        detail = odd - prediction
        update_input = _match_length(detail, even.shape[-1])
        smooth = even + self.update(update_input, sampling_rates_hz)
        metadata = LiftingLevelMetadata(
            original_length=signal.shape[-1],
            even_length=even.shape[-1],
            odd_length=odd.shape[-1],
        )
        return smooth, detail, metadata

    def reconstruct(
        self,
        smooth: Tensor,
        detail: Tensor,
        metadata: LiftingLevelMetadata,
        sampling_rates_hz: Tensor,
    ) -> Tensor:
        smooth = _match_length(smooth, metadata.even_length)
        detail = _match_length(detail, metadata.odd_length)
        update_input = _match_length(detail, metadata.even_length)
        even = smooth - self.update(update_input, sampling_rates_hz)
        prediction = _match_length(
            self.predict(even, sampling_rates_hz), metadata.odd_length
        )
        odd = detail + prediction

        output = smooth.new_zeros(*smooth.shape[:-1], metadata.original_length)
        output[..., 0::2] = even
        output[..., 1::2] = odd
        return output


@dataclass
class LiftingDecomposition:
    details: List[Tensor]
    lowpass: Tensor
    metadata: List[LiftingLevelMetadata]
    sampling_rates_hz: Tensor

    @property
    def real_bands(self) -> List[Tensor]:
        return [*self.details, self.lowpass]


class LearnableLiftingWavelet(nn.Module):
    def __init__(
        self,
        levels: int,
        kernel_size: int,
        reference_sampling_rate_hz: float,
        learnable: bool = True,
    ):
        super().__init__()
        self.levels = nn.ModuleList(
            [
                LiftingLevel(kernel_size, reference_sampling_rate_hz)
                for _ in range(levels)
            ]
        )
        self.set_learnable(learnable)

    def set_learnable(self, enabled: bool) -> None:
        for parameter in self.parameters():
            parameter.requires_grad_(enabled)

    def decompose(
        self,
        signal: Tensor,
        sampling_rates_hz: Tensor,
    ) -> LiftingDecomposition:
        if signal.shape[-1] < 2 ** len(self.levels):
            raise ValueError(
                "input is too short for the configured number of lifting levels"
            )
        smooth = signal
        details, metadata = [], []
        level_rates = sampling_rates_hz
        for level in self.levels:
            smooth, detail, level_metadata = level.decompose(
                smooth, level_rates
            )
            details.append(detail)
            metadata.append(level_metadata)
            level_rates = level_rates / 2.0
        return LiftingDecomposition(
            details, smooth, metadata, sampling_rates_hz
        )

    def reconstruct(
        self,
        decomposition: LiftingDecomposition,
    ) -> Tensor:
        if len(decomposition.details) != len(self.levels):
            raise ValueError("decomposition has the wrong number of levels")
        smooth = decomposition.lowpass
        level_rates = [
            decomposition.sampling_rates_hz / float(2**index)
            for index in range(len(self.levels))
        ]
        for level, detail, metadata, rates in zip(
            reversed(self.levels),
            reversed(decomposition.details),
            reversed(decomposition.metadata),
            reversed(level_rates),
        ):
            smooth = level.reconstruct(
                smooth, detail, metadata, sampling_rates_hz=rates
            )
        return smooth


def analytic_signal(signal: Tensor) -> Tensor:
    """Differentiable FFT Hilbert transform with the original real part."""

    length = signal.shape[-1]
    spectrum = torch.fft.fft(signal.float(), dim=-1)
    multiplier = torch.zeros(length, dtype=spectrum.dtype, device=signal.device)
    multiplier[0] = 1.0
    if length % 2 == 0:
        multiplier[1 : length // 2] = 2.0
        multiplier[length // 2] = 1.0
    else:
        multiplier[1 : (length + 1) // 2] = 2.0
    return torch.fft.ifft(spectrum * multiplier, dim=-1)


@dataclass
class WaveletBand:
    real: Tensor
    analytic: Tensor
    time_step: Tensor  # [B]
    center_frequency_hz: Tensor  # [B]
    level: int
    is_lowpass: bool


@dataclass
class WaveletOutput:
    bands: List[WaveletBand]
    decomposition: LiftingDecomposition

    @property
    def real_bands(self) -> List[Tensor]:
        return [band.real for band in self.bands]

    @property
    def analytic_bands(self) -> List[Tensor]:
        return [band.analytic for band in self.bands]

    @property
    def time_steps(self) -> List[Tensor]:
        return [band.time_step for band in self.bands]

    @property
    def center_frequencies_hz(self) -> List[Tensor]:
        return [band.center_frequency_hz for band in self.bands]


class AnalyticLiftingWavelet(nn.Module):
    """PR real subbands plus complex analytic/baseband coordinates."""

    def __init__(
        self,
        levels: int,
        kernel_size: int,
        reference_sampling_rate_hz: float = 200.0,
        learnable: bool = True,
        demodulate_to_baseband: bool = True,
        correct_detail_aliasing: bool = False,
    ):
        super().__init__()
        self.lifting = LearnableLiftingWavelet(
            levels=levels,
            kernel_size=kernel_size,
            reference_sampling_rate_hz=reference_sampling_rate_hz,
            learnable=learnable,
        )
        self.demodulate_to_baseband = demodulate_to_baseband
        self.correct_detail_aliasing = correct_detail_aliasing

    @property
    def num_bands(self) -> int:
        return len(self.lifting.levels) + 1

    def freeze_lifting(self, frozen: bool = True) -> None:
        self.lifting.set_learnable(not frozen)

    @staticmethod
    def _sampling_rates(
        sampling_rates_hz: float | Tensor,
        batch: int,
        device: torch.device,
    ) -> Tensor:
        if isinstance(sampling_rates_hz, (float, int)):
            return torch.full(
                (batch,), float(sampling_rates_hz), device=device
            )
        rates = sampling_rates_hz.to(device=device, dtype=torch.float32)
        if rates.ndim == 0:
            return rates.expand(batch)
        if rates.shape != (batch,):
            raise ValueError("sampling_rates_hz must be scalar or [batch]")
        if not bool(torch.isfinite(rates).all()) or bool((rates <= 0).any()):
            raise ValueError("sampling rates must be finite and positive")
        return rates

    def _make_band(
        self,
        real: Tensor,
        rates: Tensor,
        start_times_seconds: Tensor,
        level: int,
        is_lowpass: bool,
    ) -> WaveletBand:
        downsample = float(2**level)
        time_step = downsample / rates
        if is_lowpass:
            center = torch.zeros_like(rates)
        else:
            # Midpoint of the ideal dyadic interval
            # [fs/2^(level+1), fs/2^level].
            center = 3.0 * rates / float(2 ** (level + 2))

        analytic = analytic_signal(real)
        if self.demodulate_to_baseband and not is_lowpass:
            if self.correct_detail_aliasing:
                # Decimation folds the detail center from +3/4 to -1/4
                # cycles/sample. The real-signal Hilbert transform keeps the
                # mirrored positive half. Restore the physical orientation.
                analytic = analytic.conj()
                # Reduce the absolute start phase in double precision. The
                # carrier advances by exactly three quarters of a cycle per tick.
                f0 = rates.double() * (0.75 / downsample)
                origin = (start_times_seconds * f0).remainder(1.0)
                tick = torch.arange(real.shape[-1], device=real.device)
                cycles = origin[:, None] + 0.75 * tick.remainder(4).double()
                phase = (-2.0 * math.pi * cycles.remainder(1.0)).float()
            else:
                sample_index = torch.arange(
                    real.shape[-1], device=real.device, dtype=torch.float32
                )
                time = (
                    start_times_seconds[:, None]
                    + time_step[:, None] * sample_index[None, :]
                )
                phase = -2.0 * math.pi * center[:, None] * time
            carrier = torch.polar(torch.ones_like(phase), phase)
            analytic = analytic * carrier[:, None, :]
        return WaveletBand(
            real=real,
            analytic=analytic,
            time_step=time_step,
            center_frequency_hz=center,
            level=level,
            is_lowpass=is_lowpass,
        )

    def forward(
        self,
        signal: Tensor,
        sampling_rates_hz: float | Tensor,
        start_times_seconds: Optional[Tensor] = None,
    ) -> WaveletOutput:
        with torch.autocast(device_type=signal.device.type, enabled=False):
            return self._forward_fp32(
                signal.float(),
                sampling_rates_hz=sampling_rates_hz,
                start_times_seconds=start_times_seconds,
            )

    def _forward_fp32(
        self,
        signal: Tensor,
        sampling_rates_hz: float | Tensor,
        start_times_seconds: Optional[Tensor] = None,
    ) -> WaveletOutput:
        if signal.ndim != 3:
            raise ValueError("signal must have shape [batch, channels, time]")
        rates = self._sampling_rates(
            sampling_rates_hz, signal.shape[0], signal.device
        )
        if start_times_seconds is None:
            start_times_seconds = torch.zeros_like(rates)
        else:
            start_times_seconds = torch.as_tensor(
                start_times_seconds,
                dtype=torch.float64 if self.correct_detail_aliasing else torch.float32,
                device=signal.device,
            )
            if start_times_seconds.ndim == 0:
                start_times_seconds = start_times_seconds.expand(signal.shape[0])
            if start_times_seconds.shape != (signal.shape[0],):
                raise ValueError("start_times_seconds must be scalar or [batch]")
        decomposition = self.lifting.decompose(signal, rates)
        bands: List[WaveletBand] = []
        for index, detail in enumerate(decomposition.details, start=1):
            bands.append(
                self._make_band(
                    detail,
                    rates=rates,
                    start_times_seconds=start_times_seconds,
                    level=index,
                    is_lowpass=False,
                )
            )
        bands.append(
            self._make_band(
                decomposition.lowpass,
                rates=rates,
                start_times_seconds=start_times_seconds,
                level=len(decomposition.details),
                is_lowpass=True,
            )
        )
        return WaveletOutput(bands=bands, decomposition=decomposition)

    def reconstruct(self, output: WaveletOutput | LiftingDecomposition) -> Tensor:
        decomposition = (
            output.decomposition if isinstance(output, WaveletOutput) else output
        )
        return self.lifting.reconstruct(decomposition)

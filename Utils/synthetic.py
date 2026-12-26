"""Small deterministic signals for mechanism tests only.

This is deliberately not registered as a training dataset.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def fibonacci_scalp_positions(
    batch_size: int,
    channels: int,
    *,
    device: torch.device | str = "cpu",
) -> Tensor:
    index = torch.arange(channels, dtype=torch.float32, device=device)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    # Upper-biased unit sphere used only to exercise coordinate-aware code.
    z = 0.05 + 0.90 * (index + 0.5) / channels
    radius = torch.sqrt((1.0 - z.square()).clamp_min(0.0))
    angle = golden_angle * index
    positions = torch.stack(
        [radius * torch.cos(angle), radius * torch.sin(angle), z], dim=-1
    )
    return positions.unsqueeze(0).expand(batch_size, -1, -1).clone()


def make_synthetic_batch(
    *,
    batch_size: int = 2,
    channels: int = 19,
    sampling_rate_hz: float = 128.0,
    seconds: float = 2.0,
    device: torch.device | str = "cpu",
) -> dict[str, Tensor]:
    """Create known oscillations and a transient for forward/backward tests."""

    samples = max(16, int(round(seconds * sampling_rate_hz)))
    time = torch.arange(samples, dtype=torch.float32, device=device)
    time = time / sampling_rate_hz
    positions = fibonacci_scalp_positions(
        batch_size, channels, device=device
    )

    alpha_pattern = positions[..., 0]
    beta_pattern = positions[..., 1]
    slow_pattern = positions[..., 2] - positions[..., 2].mean(1, keepdim=True)
    alpha = torch.sin(2.0 * math.pi * 10.0 * time)
    beta = torch.sin(2.0 * math.pi * 20.0 * time + 0.4)
    slow = torch.sin(2.0 * math.pi * 1.5 * time)
    transient = torch.exp(-0.5 * ((time - seconds * 0.6) / 0.04).square())

    signal = (
        15.0 * alpha_pattern[..., None] * alpha
        + 6.0 * beta_pattern[..., None] * beta
        + 20.0 * slow_pattern[..., None] * slow
        + 8.0 * alpha_pattern[..., None] * transient
    )
    phase_offsets = torch.linspace(
        0.0, 0.2, batch_size, dtype=torch.float32, device=device
    )
    signal = signal + 2.0 * torch.sin(
        2.0 * math.pi * 6.0 * time[None, None, :]
        + phase_offsets[:, None, None]
    )

    return {
        "signal": signal,
        "timestamps": time.unsqueeze(0).expand(batch_size, -1).clone(),
        "channel_positions": positions,
        "channel_mask": torch.ones(
            batch_size, channels, dtype=torch.bool, device=device
        ),
        "position_mask": torch.ones(
            batch_size, channels, dtype=torch.bool, device=device
        ),
        "time_mask": torch.ones(
            batch_size, samples, dtype=torch.bool, device=device
        ),
        "core_mask": torch.ones(
            batch_size, samples, dtype=torch.bool, device=device
        ),
        "observation_mask": torch.ones(
            batch_size, channels, samples, dtype=torch.bool, device=device
        ),
        "sampling_rates_hz": torch.full(
            (batch_size,), sampling_rate_hz, device=device
        ),
        "amplitude_scales": signal.abs().flatten(1).median(dim=-1).values,
        "already_differential": torch.zeros(
            batch_size, dtype=torch.bool, device=device
        ),
    }

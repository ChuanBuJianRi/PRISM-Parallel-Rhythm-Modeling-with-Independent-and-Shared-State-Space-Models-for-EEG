"""Parameter-free cross-band statistics for the final window representation."""
from __future__ import annotations

from collections.abc import Sequence
import math

from torch import Tensor


def _center_unit(x: Tensor, valid: Tensor) -> Tensor:
    """Center and normalize each valid time series. Empty support gives zero."""
    x = x.masked_fill(~valid, 0)
    mean = x.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    x = (x - mean).masked_fill(~valid, 0)
    return x * x.square().sum(-1, keepdim=True).clamp_min(1e-8).rsqrt()


def late_band_statistics(
    latents: Sequence[Tensor],
    observabilities: Sequence[Tensor],
    masks: Sequence[Tensor],
    strides: Sequence[int],
) -> list[Tensor]:
    """Correlate higher-band power with signed lower-band features before pooling.

    D1 ... DL, AL use the native dyadic clocks. The last two bands have the
    same stride, but can differ by one sample. Never pad a missing endpoint.
    No state, learnable parameter or extra loss is shared between the bands.
    """
    power, signed = [], []
    for x, obs in zip(latents, observabilities):
        # [batch, mode, width, time] -> one power trace and width signed traces.
        w = (obs / obs.sum(1, keepdim=True).clamp_min(1e-6))[:, :, None]
        power.append((x.abs().square().mean(2) * w).sum(1, keepdim=True))
        signed.append((x.real * w.unsqueeze(2)).sum(1))

    result = []
    for j, slower in enumerate(signed):
        summary = slower.new_zeros(slower.shape[:2])
        for i in range(j):
            step = strides[j] // strides[i]
            faster = power[i][..., ::step]
            n = min(faster.size(-1), slower.size(-1))
            valid = (masks[i][:, ::step][:, :n] & masks[j][:, :n])[:, None, :]
            a = _center_unit(faster[..., :n], valid)
            b = _center_unit(slower[..., :n], valid)
            summary = summary + (a * b).sum(-1)
        result.append(summary / math.sqrt(max(j, 1)))
    return result

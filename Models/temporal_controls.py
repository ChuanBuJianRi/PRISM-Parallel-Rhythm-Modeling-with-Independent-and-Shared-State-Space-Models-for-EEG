"""Offline backbone controls for the five-band debug_shared_private_lite encoder.

The learned controls retain the low-rank spatial mixer and the native band
lengths. Each band has two independent pre-norm blocks. They use positions
in native samples, whereas the SSM discretizes dynamics in physical time.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ssm import (
    BandSSMState,
    ComplexLinear,
    ComplexRMSNorm,
    SpatialSpectralMixer,
    _phase_preserving_dropout,
)


class _CausalConv(nn.Module):
    """Use the same temporal filters on both quadratures of each mode."""

    def __init__(self, dilation: int):
        super().__init__()
        self.left_pad = 7 * dilation
        self.depthwise = nn.Conv1d(8, 8, 8, dilation=dilation, groups=8, bias=False)
        self.pointwise = nn.Conv1d(8, 8, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, m, d, t = x.shape
        parts = torch.view_as_real(x).movedim(-1, 2).reshape(-1, d, t)
        y = self.pointwise(self.depthwise(F.pad(parts, (self.left_pad, 0))))
        y = y.view(b, m, 2, d, t)
        return torch.complex(y[:, :, 0], y[:, :, 1])


class _CausalAttention(nn.Module):
    """One head per mode with four complex query, key and value channels."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(8, 3 * 4, bias=False)
        self.out = nn.Linear(4, 8, bias=False)
        self.register_buffer("rates", 10000.0 ** (-torch.arange(4).float() / 4))

    def forward(self, x: Tensor) -> Tensor:
        b, m, _, t = x.shape
        parts = torch.view_as_real(x).permute(0, 1, 3, 4, 2)
        projected = self.qkv(parts)
        q, k, v = torch.complex(projected[..., 0, :], projected[..., 1, :]).chunk(3, -1)
        phase = torch.arange(t, device=x.device)[:, None] * self.rates
        rotation = torch.polar(torch.ones_like(phase), phase)

        # The real dot product of packed coordinates gives Re(q k*).
        def pack(z):
            return torch.view_as_real(z).reshape(b * m, 1, t, 8)

        y = F.scaled_dot_product_attention(
            pack(q * rotation), pack(k * rotation), pack(v), is_causal=True
        )
        y = self.out(y.reshape(b, m, t, 4, 2).transpose(-2, -1))
        return torch.complex(y[..., 0, :], y[..., 1, :]).transpose(-2, -1)


class _Block(nn.Module):
    def __init__(self, kind: str, depth: int):
        super().__init__()
        self.norm = ComplexRMSNorm(8)
        # The debug grid contains the three degree-1 and five degree-2 modes.
        self.spatial = SpatialSpectralMixer(8, 8, 2, torch.tensor([2.] * 3 + [6.] * 5))
        self.temporal = _CausalConv(4 ** depth) if kind == "cnn" else _CausalAttention()
        self.ff_norm = ComplexRMSNorm(8)
        self.ff_in = ComplexLinear(8, 5, bias=False)
        self.ff_out = ComplexLinear(5, 8, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        y = self.temporal(self.spatial(self.norm(x)))
        x = x + 0.5 * _phase_preserving_dropout(y, 0.1, self.training)
        hidden = self.ff_in(self.ff_norm(x).transpose(-2, -1))
        y = self.ff_out(hidden * hidden.abs().sigmoid()).transpose(-2, -1)
        return x + 0.5 * _phase_preserving_dropout(y, 0.1, self.training)


class _Band(nn.Module):
    def __init__(self, kind: str):
        super().__init__()
        if kind == "no_backbone":
            # A fixed lift of one complex scalar, with no learned filters or
            # mixing across positions. Magnitude and phase remain recoverable.
            angles = torch.arange(8) * (math.pi / 4)
            self.register_buffer("lift", torch.polar(torch.ones_like(angles), angles))
            self.output_norm = ComplexRMSNorm(8).requires_grad_(False)
        else:
            self.input_projection = ComplexLinear(1, 8, bias=False)
            self.blocks = nn.Sequential(_Block(kind, 0), _Block(kind, 1))
            self.output_norm = ComplexRMSNorm(8)

    def forward(self, x: Tensor):
        if hasattr(self, "lift"):
            hidden = x.unsqueeze(2) * self.lift[:, None]
        else:
            hidden = self.blocks(self.input_projection(x.unsqueeze(-1)).transpose(-2, -1))
        return self.output_norm(hidden), hidden


class _TemporalControl(nn.Module):
    strides = (1, 2, 4, 8, 8)

    def __init__(self, kind: str):
        super().__init__()
        self.bands = nn.ModuleList(_Band(kind) for _ in self.strides)

    def forward(self, inputs, time_steps, states=None):
        if states is not None and any(s is not None for s in states):
            raise ValueError("Temporal controls require independent offline windows")
        if len(inputs) != len(self.bands) or len(time_steps) != len(self.bands):
            raise ValueError("Expected five wavelet bands and five time steps")
        if any(x.ndim != 3 or x.shape[:2] != (inputs[0].shape[0], 8)
               or not x.is_complex() or not x.size(-1) for x in inputs):
            raise ValueError("Expected complex [batch, 8, native time] bands")
        steps = torch.stack([
            torch.as_tensor(dt, dtype=torch.float32, device=inputs[0].device).expand(len(inputs[0]))
            for dt in time_steps
        ])
        expected = steps[0] * steps.new_tensor(self.strides)[:, None]
        if not (torch.isfinite(steps).all() and (steps > 0).all() and torch.allclose(steps, expected)):
            raise ValueError("Expected a positive dyadic wavelet clock")
        with torch.autocast(device_type=inputs[0].device.type, enabled=False):
            pairs = [band(x.cfloat()) for band, x in zip(self.bands, inputs)]
        normalized, pre_norm = zip(*pairs)
        return list(normalized), list(pre_norm), [BandSSMState([]) for _ in self.bands]


def make_temporal_control(kind: str) -> nn.Module:
    """Build a drop-in fast_backbone for the small, fixed-montage comparison."""
    if kind not in ("no_backbone", "cnn", "transformer"):
        raise ValueError("Expected no_backbone, cnn or transformer")
    return _TemporalControl(kind)

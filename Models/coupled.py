"""Shared and band-specific oscillators with optional multirate state exchange."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from .ssm import BandSSMState, ComplexLinear, MultiBandSSM


class _PrivateShift(nn.Module):
    """Shared [feature, pole] logits plus a private [pole] correction.

    Apply the correction *before* DiagonalCTSSM's softplus and rate-aware
    tanh bounds. Sharing a module also preserves tying on device transfer.
    """

    def __init__(self, shared: nn.ParameterDict, key: str):
        super().__init__()
        self.shared = shared
        self.key = key

    def right_inverse(self, initial: Tensor) -> Tensor:
        # All original bands have identical deterministic initial pole tables.
        return initial.new_zeros(initial.shape[-1])

    def forward(self, private: Tensor) -> Tensor:
        return self.shared[self.key] + private.tanh()


def _share_dynamics(blocks) -> None:
    first = blocks[0].temporal
    tables = nn.ParameterDict({
        key: nn.Parameter(getattr(first, key).detach().clone())
        for key in ("decay_raw", "frequency_raw")
    })
    for block in blocks:
        for key in tables:
            parametrize.register_parametrization(
                block.temporal, key, _PrivateShift(tables, key)
            )


class MultirateMemory(nn.Module):
    """A per-example, per-spatial-mode low-rank state on the finest band clock.

    Project first, then hold the last available message from each source.
    Only rank-dimensional messages use the common grid. A target reads the
    causal state at its own timestamps. Never interpolate from future values.
    """

    def __init__(self, bands: int, width: int, rank: int, *, energy: bool = False):
        super().__init__()
        self.write = nn.ModuleList(ComplexLinear(width, rank, bias=False) for _ in range(bands))
        self.read = nn.ModuleList(ComplexLinear(rank, width, bias=False) for _ in range(bands))
        # Initial time constants from 20 ms to 1 s, in physical time.
        self.log_rate = nn.Parameter(torch.linspace(math.log(50.0), 0.0, rank))
        self.energy_write = None
        if energy:
            self._init_energy_write()

    def _init_energy_write(self) -> None:
        """Add the final column of a complex projection of [unit-RMS h, log energy]."""
        width = self.write[0].in_features
        rank = self.write[0].out_features
        self.energy_write = nn.ModuleList(
            ComplexLinear(1, rank, bias=False) for _ in self.write
        )
        # Use the scale of a width+1 projection, not the scale of a 1-D layer.
        with torch.no_grad():
            for p in self.energy_write.parameters():
                p.mul_(1.0 / math.sqrt(width + 1))

    def _message(self, band: int, x: Tensor) -> Tensor:
        # x is [batch, mode, feature, native time]. Both inputs are local to
        # one timestamp. No window statistics or other samples enter the log.
        power = x.abs().square()
        inv_rms = power.mean(dim=2, keepdim=True).add(1e-6).rsqrt()
        message = self.write[band]((x * inv_rms).transpose(2, 3))
        if self.energy_write is not None:
            log_energy = power.sum(dim=2).add(1e-6).log().unsqueeze(-1)
            # Real scalar, embedded with zero imaginary part. Splitting the
            # columns preserves the original complex weights for ablations.
            message = message + self.energy_write[band](log_energy.to(x.dtype))
        return message.transpose(2, 3)

    def integrate(self, drive: Tensor, dt: Tensor) -> Tensor:
        # g[n] = rho*g[n-1] + (1-rho)*drive[n], g[-1] = 0.
        # Use a zero-padded convolution rather than a Python loop over time.
        steps = drive.shape[-1]
        rate = self.log_rate.float().clamp(-6.0, 9.0).exp()
        decay = dt[:, None] * rate[None, :]
        lag = torch.arange(steps, device=drive.device, dtype=decay.dtype)
        kernel = (-decay).expm1().neg()[..., None] * torch.exp(-decay[..., None] * lag)
        nfft = 1 << (2 * steps - 1).bit_length()
        spectrum = torch.fft.fft(drive, n=nfft)
        response = torch.fft.fft(kernel, n=nfft)[:, None]
        return torch.fft.ifft(spectrum * response, n=nfft)[..., :steps]

    def forward(self, hidden: Sequence[Tensor], dt: Tensor, strides: Sequence[int],
                scale: float) -> list[Tensor]:
        # The final detail and lowpass can differ by one sample for odd lengths.
        length = max(1 + (x.shape[-1] - 1) * s for x, s in zip(hidden, strides))
        ticks = torch.arange(length, device=hidden[0].device)
        drive = None
        for band, (x, stride) in enumerate(zip(hidden, strides)):
            message = self._message(band, x)
            index = (ticks // stride).clamp_max(x.shape[-1] - 1)
            held = message.index_select(-1, index)
            drive = held if drive is None else drive + held
        state = self.integrate(drive / len(hidden), dt)
        result = []
        for x, read, stride in zip(hidden, self.read, strides):
            native = state[..., ::stride][..., :x.shape[-1]]
            residual = read(native.transpose(2, 3)).transpose(2, 3)
            result.append(x + scale * residual)
        return result


class SharedPrivateBackbone(nn.Module):
    """Share pole tables across PRISM's native complex blocks.

    A positive coupling rank adds layer-wise state exchange. With rank zero,
    each band advances independently and the encoder can fuse the readouts.
    """

    def __init__(self, base: MultiBandSSM, rank: int, scale: float, *, energy: bool = False):
        super().__init__()
        self.bands = base.bands
        self.coupling_scale = scale
        levels = len(self.bands) - 1
        self.strides = tuple(2 ** min(i, levels - 1) for i in range(levels + 1))
        depth = len(self.bands[0].blocks)
        width = self.bands[0].input_projection.out_features
        self.memories = nn.ModuleList()
        # Preserve initialization of the rest of the model in paired ablations.
        with torch.random.fork_rng(devices=[]):
            for i in range(depth):
                _share_dynamics([band.blocks[i] for band in self.bands])
                if rank:
                    self.memories.append(MultirateMemory(len(self.bands), width, rank))
            # Draw all additional weights last, so even the later layers of
            # the original exchange have identical weights for a matched seed.
            if energy:
                for memory in self.memories:
                    memory._init_energy_write()

    def _clock(self, inputs, time_steps):
        if len(inputs) != len(self.bands) or len(time_steps) != len(self.bands):
            raise ValueError("expected one input and time step per wavelet band")
        batch, modes = inputs[0].shape[:2]
        if any(x.ndim != 3 or x.shape[:2] != (batch, modes) or x.shape[-1] == 0
               for x in inputs):
            raise ValueError("expected nonempty bands with matching batch and mode axes")
        steps = torch.stack([
            torch.as_tensor(dt, device=inputs[0].device, dtype=torch.float32).expand(batch)
            for dt in time_steps
        ])
        expected = steps[0] * steps.new_tensor(self.strides)[:, None]
        if not (torch.isfinite(steps).all() and (steps > 0).all()
                and torch.allclose(steps, expected, atol=1e-8, rtol=1e-5)):
            raise ValueError("time steps must follow PRISM's dyadic wavelet clock")
        return steps

    def _layer(self, index: int, hidden, steps):
        values, states = [], []
        for band, x, dt in zip(self.bands, hidden, steps):
            y, state = band.blocks[index](x, dt=dt)
            values.append(y)
            states.append(state)
        if self.memories and self.coupling_scale:
            values = self.memories[index](values, steps[0], self.strides, self.coupling_scale)
        return values, states

    def forward(self, inputs, time_steps, states=None):
        if states is not None and any(s is not None for s in states):
            raise ValueError("shared multirate memory resets at each offline window")
        steps = self._clock(inputs, time_steps)
        hidden = [
            band.input_projection(x.unsqueeze(-1)).permute(0, 1, 3, 2)
            for band, x in zip(self.bands, inputs)
        ]
        final = [BandSSMState([]) for _ in self.bands]
        for i in range(len(self.bands[0].blocks)):
            if self.bands[0].gradient_checkpointing and self.training and torch.is_grad_enabled():
                # Pass the layer index explicitly for backward recomputation.
                hidden, layer_states = checkpoint(self._layer, i, hidden, steps, use_reentrant=False)
            else:
                hidden, layer_states = self._layer(i, hidden, steps)
            for state, updated in zip(final, layer_states):
                state.layers.append(updated)
        outputs = [module.output_norm(x) for module, x in zip(self.bands, hidden)]
        return outputs, hidden, final

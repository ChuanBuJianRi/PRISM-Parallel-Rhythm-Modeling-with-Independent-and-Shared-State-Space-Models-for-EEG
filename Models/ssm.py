"""Stable complex continuous-time state-space blocks.

All temporal updates use the exact zero-order-hold discretization of a stable
diagonal continuous-time system.  Complex values are retained so global phase
rotations are not destroyed by separate real/imaginary nonlinearities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ComplexLinear(nn.Module):
    """A complex-valued linear map stored as real PyTorch parameters."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        scale = 1.0 / math.sqrt(max(1, in_features))
        self.weight_real = nn.Parameter(
            torch.empty(out_features, in_features).uniform_(-scale, scale)
        )
        self.weight_imag = nn.Parameter(
            torch.empty(out_features, in_features).uniform_(-scale, scale)
        )
        if bias:
            self.bias_real = nn.Parameter(torch.zeros(out_features))
            self.bias_imag = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias_real", None)
            self.register_parameter("bias_imag", None)

    def forward(self, x: Tensor) -> Tensor:
        if not torch.is_complex(x):
            x = torch.complex(x, torch.zeros_like(x))
        # PyTorch has no broadly supported complex-bfloat16 dtype.  Keep this
        # phase-sensitive algebra in complex64 even inside a BF16 outer context.
        with torch.autocast(device_type=x.device.type, enabled=False):
            real_input = x.real.float()
            imag_input = x.imag.float()
            real = F.linear(
                real_input,
                self.weight_real.float(),
                None if self.bias_real is None else self.bias_real.float(),
            )
            real = real - F.linear(imag_input, self.weight_imag.float(), None)
            imag = F.linear(
                real_input,
                self.weight_imag.float(),
                None if self.bias_imag is None else self.bias_imag.float(),
            )
            imag = imag + F.linear(imag_input, self.weight_real.float(), None)
            return torch.complex(real, imag)


class ComplexRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(
        self, x: Tensor, *, return_rms: bool = False
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Normalize across features only, optionally returning the local input scale."""
        inv_rms = torch.rsqrt(x.abs().square().mean(dim=-2, keepdim=True) + self.eps)
        normalized = x * inv_rms * self.scale.view(1, 1, -1, 1)
        if return_rms:
            return normalized, inv_rms.reciprocal()
        return normalized


def _phase_preserving_dropout(x: Tensor, probability: float, training: bool) -> Tensor:
    if not training or probability <= 0:
        return x
    keep = 1.0 - probability
    mask = torch.empty_like(x.real).bernoulli_(keep).div_(keep)
    return x * mask


class SpatialSpectralMixer(nn.Module):
    """Laplace--Beltrami spectral multiplier plus a low-rank integral kernel."""

    def __init__(
        self,
        num_modes: int,
        model_dim: int,
        rank: int,
        eigenvalues: Optional[Tensor] = None,
    ):
        super().__init__()
        if eigenvalues is None:
            eigenvalues = torch.arange(1, num_modes + 1, dtype=torch.float32)
        if eigenvalues.numel() != num_modes:
            raise ValueError("one eigenvalue is required for every scalp mode")
        eigenvalues = eigenvalues.float()
        eigenvalues = eigenvalues / eigenvalues.max().clamp_min(1.0)
        self.register_buffer("eigenvalues", eigenvalues, persistent=True)

        self.diagonal_bias = nn.Parameter(torch.ones(model_dim))
        self.diffusion_raw = nn.Parameter(torch.zeros(model_dim))
        self.left = nn.Parameter(torch.empty(model_dim, num_modes, rank))
        self.right = nn.Parameter(torch.empty(model_dim, num_modes, rank))
        nn.init.normal_(self.left, std=0.02)
        nn.init.normal_(self.right, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        # x: [batch, scalp_mode, feature, time]
        diffusion = F.softplus(self.diffusion_raw)
        multiplier = torch.sigmoid(
            self.diagonal_bias[:, None] - diffusion[:, None] * self.eigenvalues[None, :]
        ).transpose(0, 1)
        diagonal = x * multiplier[None, :, :, None]
        right = self.right.to(x.dtype)
        left = self.left.to(x.dtype)
        compressed = torch.einsum("bsdt,dsr->brdt", x, right)
        integral = torch.einsum("brdt,dsr->bsdt", compressed, left)
        return diagonal + integral / math.sqrt(max(1, self.left.shape[-1]))


@dataclass
class CTSSMState:
    value: Tensor  # [batch, scalp_mode, model_dim, state_dim], complex

    def detach(self) -> "CTSSMState":
        return CTSSMState(self.value.detach())


class DiagonalCTSSM(nn.Module):
    """Stable diagonal oscillatory SSM with exact irregular-time updates."""

    def __init__(
        self,
        model_dim: int,
        state_dim: int,
        min_decay: float = 1e-3,
        max_pole_hz: float = 100.0,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.state_dim = state_dim
        self.min_decay = min_decay
        self.max_pole_hz = max_pole_hz
        self.state_output_enabled = True
        self.uniform_batch_time_step = False

        # Initial time constants cover roughly 20 ms to 10 s.
        taus = torch.logspace(math.log10(0.02), math.log10(10.0), state_dim)
        decay = (1.0 / taus).repeat(model_dim, 1)
        self.decay_raw = nn.Parameter(torch.log(torch.expm1(decay)))

        frequencies = torch.linspace(0.0, max_pole_hz * 0.5, state_dim)
        frequencies = frequencies.repeat(model_dim, 1)
        normalized = (frequencies / max_pole_hz).clamp(-0.99, 0.99)
        self.frequency_raw = nn.Parameter(torch.atanh(normalized))

        scale = 1.0 / math.sqrt(state_dim)
        self.input_real = nn.Parameter(torch.empty(model_dim, state_dim))
        self.input_imag = nn.Parameter(torch.empty(model_dim, state_dim))
        self.output_real = nn.Parameter(torch.empty(model_dim, state_dim))
        self.output_imag = nn.Parameter(torch.empty(model_dim, state_dim))
        nn.init.normal_(self.input_real, std=scale)
        nn.init.normal_(self.input_imag, std=scale)
        nn.init.normal_(self.output_real, std=scale)
        nn.init.normal_(self.output_imag, std=scale)
        self.skip = nn.Parameter(torch.ones(model_dim))

    def set_state_output_enabled(self, enabled: bool) -> None:
        """Control final-state materialization for stateless offline inference."""

        self.state_output_enabled = bool(enabled)

    def set_uniform_batch_time_step(self, enabled: bool) -> None:
        """Share one convolution kernel when every batch item has the same dt."""

        self.uniform_batch_time_step = bool(enabled)

    def poles(self) -> Tensor:
        decay = F.softplus(self.decay_raw) + self.min_decay
        angular_frequency = (
            2.0 * math.pi * self.max_pole_hz * torch.tanh(self.frequency_raw)
        )
        return torch.complex(-decay, angular_frequency)

    def _poles_for_time_step(self, dt_batch: Tensor) -> Tensor:
        decay = F.softplus(self.decay_raw) + self.min_decay
        safe_hz = torch.minimum(
            torch.full_like(dt_batch, self.max_pole_hz),
            0.45 / dt_batch.clamp_min(1e-8),
        )
        angular_frequency = (
            2.0
            * math.pi
            * safe_hz[:, None, None]
            * torch.tanh(self.frequency_raw)[None, :, :]
        )
        return torch.complex(
            -decay[None, :, :].expand(dt_batch.shape[0], -1, -1),
            angular_frequency,
        )

    def _time_step(
        self, dt: float | Tensor, batch: int, device: torch.device
    ) -> Tensor:
        if isinstance(dt, (float, int)):
            return torch.full((batch,), float(dt), device=device)
        dt = dt.to(device=device, dtype=torch.float32)
        if dt.ndim == 0:
            return dt.expand(batch)
        if dt.ndim == 1 and dt.numel() == batch:
            return dt
        raise ValueError("dt must be a scalar or a [batch] tensor")

    def forward(
        self,
        x: Tensor,
        dt: float | Tensor,
        state: Optional[CTSSMState] = None,
    ) -> tuple[Tensor, CTSSMState]:
        # x: [B, S, D, T], complex
        batch, modes, dim, steps = x.shape
        if dim != self.model_dim:
            raise ValueError(f"expected model_dim={self.model_dim}, got {dim}")

        if state is not None and not self.state_output_enabled:
            raise ValueError(
                "state output must be enabled when an initial state is provided"
            )
        if state is None and self.state_output_enabled:
            q = torch.zeros(
                batch,
                modes,
                dim,
                self.state_dim,
                dtype=x.dtype,
                device=x.device,
            )
        elif state is not None:
            q = state.value
            if q.shape[:3] != (batch, modes, dim):
                raise ValueError("streaming SSM state does not match the input batch")
        else:
            q = None

        input_gain = torch.complex(self.input_real, self.input_imag).to(x.dtype)
        output_gain = torch.complex(self.output_real, self.output_imag).to(x.dtype)
        shared_time_step = (
            self.uniform_batch_time_step
            or isinstance(dt, (float, int))
            or (isinstance(dt, Tensor) and dt.ndim == 0)
        )
        if self.uniform_batch_time_step and isinstance(dt, Tensor) and dt.ndim == 1:
            dt = dt[:1]
        dt_batch = self._time_step(dt, 1 if shared_time_step else batch, x.device)
        poles = self._poles_for_time_step(dt_batch).to(dtype=x.dtype)
        scaled_poles = poles * dt_batch[:, None, None]
        transition = torch.exp(scaled_poles)
        integral = torch.expm1(scaled_poles) / poles
        drive_gain = integral * input_gain[None, :, :]

        # Exact parallel form of the diagonal recurrence.  It is algebraically
        # identical to the streaming update but avoids one Python/GPU launch
        # per EEG sample during pretraining.
        lags = torch.arange(steps, dtype=scaled_poles.real.dtype, device=x.device)
        powers = torch.exp(scaled_poles[..., None] * lags)
        impulse = torch.einsum(
            "bdnt,bdn,dn->bdt",
            powers,
            drive_gain,
            output_gain,
        )
        fft_length = 1 << max(1, (2 * steps - 1).bit_length())
        signal_spectrum = torch.fft.fft(x, n=fft_length, dim=-1)
        impulse_spectrum = torch.fft.fft(impulse, n=fft_length, dim=-1)
        driven_output = torch.fft.ifft(
            signal_spectrum * impulse_spectrum[:, None, :, :],
            n=fft_length,
            dim=-1,
        )[..., :steps]

        if state is None:
            # The initial-state contribution is exactly zero. Avoid materializing
            # a full [B,S,D,T] complex tensor for this common offline path.
            output = driven_output + self.skip[None, None, :, None] * x
        else:
            initial_powers = transition[..., None] * powers
            initial_output = torch.einsum(
                "bsdn,bdnt,dn->bsdt",
                q,
                initial_powers,
                output_gain,
            )
            output = driven_output + initial_output + self.skip[None, None, :, None] * x

        if self.state_output_enabled:
            assert q is not None
            final_input = torch.einsum(
                "bsdt,bdnt,bdn->bsdn",
                x,
                powers.flip(-1),
                drive_gain,
            )
            final_state = q * torch.exp(scaled_poles * steps)[:, None, :, :]
            final_state = final_state + final_input
        else:
            final_state = x.new_empty(0)
        return output, CTSSMState(final_state)

    def step(
        self,
        x: Tensor,
        dt: float | Tensor,
        state: Optional[CTSSMState] = None,
    ) -> tuple[Tensor, CTSSMState]:
        """O(1)-memory recurrent update for real-time/streaming inference."""

        if x.ndim != 3:
            raise ValueError("step input must have shape [B,S,D]")
        batch, modes, dim = x.shape
        if state is None:
            q = torch.zeros(
                batch,
                modes,
                dim,
                self.state_dim,
                dtype=x.dtype,
                device=x.device,
            )
        else:
            q = state.value
        dt_batch = self._time_step(dt, batch, x.device)
        poles = self._poles_for_time_step(dt_batch).to(dtype=x.dtype)
        scaled = poles * dt_batch[:, None, None]
        transition = torch.exp(scaled)
        integral = torch.expm1(scaled) / poles
        input_gain = torch.complex(self.input_real, self.input_imag).to(x.dtype)
        output_gain = torch.complex(self.output_real, self.output_imag).to(x.dtype)
        q = (
            transition[:, None, :, :] * q
            + integral[:, None, :, :] * input_gain[None, None, :, :] * x[..., None]
        )
        y = (q * output_gain[None, None, :, :]).sum(-1)
        y = y + self.skip[None, None, :] * x
        return y, CTSSMState(q)


class OscillatorySSMBlock(nn.Module):
    def __init__(
        self,
        num_modes: int,
        model_dim: int,
        state_dim: int,
        spatial_rank: int,
        dropout: float,
        min_decay: float,
        max_pole_hz: float,
        residual_scale: float,
        eigenvalues: Optional[Tensor] = None,
        rms_scaled_residual: bool = False,
        learnable_residual_gain: bool = False,
    ):
        super().__init__()
        self.norm = ComplexRMSNorm(model_dim)
        self.spatial = SpatialSpectralMixer(
            num_modes, model_dim, spatial_rank, eigenvalues=eigenvalues
        )
        self.temporal = DiagonalCTSSM(
            model_dim, state_dim, min_decay=min_decay, max_pole_hz=max_pole_hz
        )
        self.gate = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
            nn.Sigmoid(),
        )
        self.dropout = dropout
        self.residual_scale = residual_scale
        self.rms_scaled_residual = rms_scaled_residual
        self.residual_gain = nn.Parameter(torch.ones(())) if learnable_residual_gain else None

    def forward(
        self,
        x: Tensor,
        dt: float | Tensor,
        state: Optional[CTSSMState] = None,
    ) -> tuple[Tensor, CTSSMState]:
        # One scale per example, spatial mode and native timestamp. Keep the
        # recurrence in normalized units and the identity path exactly intact.
        if self.rms_scaled_residual:
            normalized, rms = self.norm(x, return_rms=True)
        else:
            normalized, rms = self.norm(x), None
        y = self.spatial(normalized)
        y, new_state = self.temporal(y, dt=dt, state=state)
        log_amplitude = torch.log(y.abs().clamp_min(1e-6))
        gate = self.gate(log_amplitude.permute(0, 1, 3, 2))
        gate = gate.permute(0, 1, 3, 2)
        y = _phase_preserving_dropout(y, self.dropout, self.training)
        update = self.residual_scale * gate * y
        if rms is not None:
            update = update * rms
        if self.residual_gain is not None:
            update = update * self.residual_gain
        return x + update, new_state


@dataclass
class BandSSMState:
    layers: List[CTSSMState]

    def detach(self) -> "BandSSMState":
        return BandSSMState([state.detach() for state in self.layers])


class BandSSMEncoder(nn.Module):
    def __init__(
        self,
        num_modes: int,
        model_dim: int,
        state_dim: int,
        num_layers: int,
        spatial_rank: int,
        dropout: float,
        min_decay: float,
        max_pole_hz: float,
        residual_scale: float,
        gradient_checkpointing: bool = False,
        local_amplitude_modulation: bool = False,
        eigenvalues: Optional[Tensor] = None,
        rms_scaled_residual: bool = False,
        learnable_residual_gain: bool = False,
    ):
        super().__init__()
        self.input_projection = ComplexLinear(1, model_dim, bias=False)
        self.blocks = nn.ModuleList(
            [
                OscillatorySSMBlock(
                    num_modes=num_modes,
                    model_dim=model_dim,
                    state_dim=state_dim,
                    spatial_rank=spatial_rank,
                    dropout=dropout,
                    min_decay=min_decay,
                    max_pole_hz=max_pole_hz,
                    residual_scale=residual_scale,
                    eigenvalues=eigenvalues,
                    rms_scaled_residual=rms_scaled_residual,
                    learnable_residual_gain=learnable_residual_gain,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = ComplexRMSNorm(model_dim)
        self.gradient_checkpointing = gradient_checkpointing
        self.local_amplitude_modulation = local_amplitude_modulation

    def forward(
        self,
        x: Tensor,
        dt: float | Tensor,
        state: Optional[BandSSMState] = None,
    ) -> tuple[Tensor, Tensor, BandSSMState]:
        # [B,S,T] -> [B,S,D,T]
        hidden = self.input_projection(x.unsqueeze(-1)).permute(0, 1, 3, 2)
        old_states: Sequence[Optional[CTSSMState]]
        if state is None:
            old_states = [None] * len(self.blocks)
        else:
            if len(state.layers) != len(self.blocks):
                raise ValueError("wrong number of streaming layer states")
            old_states = state.layers

        new_states = []
        for block, old_state in zip(self.blocks, old_states):
            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
                and old_state is None
            ):
                checkpoint_dt = torch.as_tensor(
                    dt,
                    device=hidden.device,
                    dtype=torch.float32,
                )

                def checkpointed_block(
                    values: Tensor,
                    time_step: Tensor,
                    current_block: OscillatorySSMBlock = block,
                ) -> tuple[Tensor, Tensor]:
                    output, output_state = current_block(
                        values,
                        dt=time_step,
                        state=None,
                    )
                    return output, output_state.value

                hidden, state_value = checkpoint(
                    checkpointed_block,
                    hidden,
                    checkpoint_dt,
                    use_reentrant=False,
                )
                layer_state = CTSSMState(state_value)
            else:
                hidden, layer_state = block(hidden, dt=dt, state=old_state)
            new_states.append(layer_state)
        output = self.output_norm(hidden)
        if self.local_amplitude_modulation:
            amplitude_scale = torch.sqrt(
                x.abs().square().mean(dim=(1, 2), keepdim=True) + 1e-6
            )
            modulation = 0.25 + torch.log1p(x.abs() / amplitude_scale)
            output = output * modulation.unsqueeze(-2)
        return output, hidden, BandSSMState(new_states)


class LowRankComplexResidual(nn.Module):
    """Phase-equivariant low-rank map with an exact zero-output start."""

    def __init__(self, model_dim: int, rank: int):
        super().__init__()
        self.down = ComplexLinear(model_dim, rank, bias=False)
        self.up = ComplexLinear(rank, model_dim, bias=False)
        nn.init.zeros_(self.up.weight_real)
        nn.init.zeros_(self.up.weight_imag)

    def forward(self, values: Tensor) -> Tensor:
        # [B, mode, feature, time] -> complex projections over the feature axis.
        projected = self.down(values.permute(0, 1, 3, 2))
        return self.up(projected).permute(0, 1, 3, 2)


class AdjacentBandResidualMixer(nn.Module):
    """Exchange continuous latent state only between neighboring bands.

    Each directed edge has a low-rank complex map. Linear interpolation aligns
    physical windows with different wavelet sampling grids; complex linearity
    preserves equivariance to a common analytic phase rotation.
    """

    def __init__(
        self,
        num_bands: int,
        model_dim: int,
        rank: int,
        residual_scale: float,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        if num_bands < 2:
            raise ValueError("adjacent-band mixing requires at least two bands")
        if not 1 <= rank <= model_dim:
            raise ValueError("adjacent-band rank must lie in [1, model_dim]")
        if residual_scale < 0:
            raise ValueError("adjacent-band residual scale cannot be negative")
        self.num_bands = int(num_bands)
        self.residual_scale = float(residual_scale)
        self.epsilon = float(epsilon)
        self.high_to_low = nn.ModuleList(
            [LowRankComplexResidual(model_dim, rank) for _ in range(num_bands - 1)]
        )
        self.low_to_high = nn.ModuleList(
            [LowRankComplexResidual(model_dim, rank) for _ in range(num_bands - 1)]
        )

    @staticmethod
    def _resize(values: Tensor, length: int) -> Tensor:
        if values.shape[-1] == length:
            return values
        batch, modes, features, _ = values.shape
        flattened = values.reshape(batch * modes, features, values.shape[-1])
        real = F.interpolate(
            flattened.real.float(),
            size=length,
            mode="linear",
            align_corners=False,
        )
        imag = F.interpolate(
            flattened.imag.float(),
            size=length,
            mode="linear",
            align_corners=False,
        )
        return torch.complex(real, imag).reshape(batch, modes, features, length)

    def _normalized(self, values: Tensor) -> Tensor:
        rms = values.abs().square().mean(dim=2, keepdim=True)
        return values * torch.rsqrt(rms + self.epsilon)

    def residuals(self, bands: Sequence[Tensor]) -> List[Tensor]:
        if len(bands) != self.num_bands:
            raise ValueError("adjacent-band mixer needs one tensor per band")
        normalized = [self._normalized(values) for values in bands]
        residuals: List[Tensor] = []
        for target_index, target in enumerate(bands):
            contributions = []
            if target_index > 0:
                source = self._resize(normalized[target_index - 1], target.shape[-1])
                contributions.append(self.high_to_low[target_index - 1](source))
            if target_index + 1 < self.num_bands:
                source = self._resize(normalized[target_index + 1], target.shape[-1])
                contributions.append(self.low_to_high[target_index](source))
            residual = torch.stack(contributions, dim=0).mean(dim=0)
            residuals.append(self.residual_scale * residual)
        return residuals

    def forward(self, bands: Sequence[Tensor]) -> List[Tensor]:
        return [
            values + residual for values, residual in zip(bands, self.residuals(bands))
        ]


class MultiBandSSM(nn.Module):
    def __init__(
        self,
        num_bands: int,
        num_modes: int,
        model_dim: int,
        state_dim: int,
        num_layers: int,
        spatial_rank: int,
        dropout: float,
        min_decay: float,
        max_pole_hz: float,
        residual_scale: float,
        gradient_checkpointing: bool = False,
        local_amplitude_modulation: bool = False,
        shared_low_frequency_bands: int = 1,
        adjacent_band_mixing: bool = False,
        adjacent_band_mixing_rank: int = 8,
        adjacent_band_mixing_scale: float = 0.25,
        adjacent_band_mixing_depth: int = 1,
        eigenvalues: Optional[Tensor] = None,
        rms_scaled_residual: bool = False,
        learnable_residual_gain: bool = False,
    ):
        super().__init__()
        if not 1 <= shared_low_frequency_bands <= num_bands:
            raise ValueError(
                "shared_low_frequency_bands must lie between 1 and num_bands"
            )
        if adjacent_band_mixing_depth < 1:
            raise ValueError("adjacent_band_mixing_depth must be positive")
        independent_bands = num_bands - shared_low_frequency_bands + 1
        band_modules = [
            BandSSMEncoder(
                num_modes=num_modes,
                model_dim=model_dim,
                state_dim=state_dim,
                num_layers=num_layers,
                spatial_rank=spatial_rank,
                dropout=dropout,
                min_decay=min_decay,
                max_pole_hz=max_pole_hz,
                residual_scale=residual_scale,
                gradient_checkpointing=gradient_checkpointing,
                local_amplitude_modulation=local_amplitude_modulation,
                eigenvalues=eigenvalues,
                rms_scaled_residual=rms_scaled_residual,
                learnable_residual_gain=learnable_residual_gain,
            )
            for _ in range(independent_bands)
        ]
        if shared_low_frequency_bands > 1:
            band_modules.extend([band_modules[-1]] * (shared_low_frequency_bands - 1))
        self.bands = nn.ModuleList(band_modules)
        self.adjacent_band_mixer: Optional[AdjacentBandResidualMixer] = None
        self.additional_adjacent_band_mixers = nn.ModuleList()
        if adjacent_band_mixing:
            # The zero-output mixer must not perturb augmentation/dropout RNG
            # streams in paired architecture experiments.
            with torch.random.fork_rng(devices=[]):
                self.adjacent_band_mixer = AdjacentBandResidualMixer(
                    num_bands=num_bands,
                    model_dim=model_dim,
                    rank=adjacent_band_mixing_rank,
                    residual_scale=adjacent_band_mixing_scale,
                )
                self.additional_adjacent_band_mixers.extend(
                    AdjacentBandResidualMixer(
                        num_bands=num_bands,
                        model_dim=model_dim,
                        rank=adjacent_band_mixing_rank,
                        residual_scale=adjacent_band_mixing_scale,
                    )
                    for _ in range(adjacent_band_mixing_depth - 1)
                )

    def forward(
        self,
        inputs: Sequence[Tensor],
        time_steps: Sequence[float | Tensor],
        states: Optional[Sequence[Optional[BandSSMState]]] = None,
    ) -> tuple[List[Tensor], List[Tensor], List[BandSSMState]]:
        if len(inputs) != len(self.bands) or len(time_steps) != len(self.bands):
            raise ValueError("inputs/time_steps must contain exactly one item per band")
        if states is None:
            states = [None] * len(self.bands)
        outputs, pre_norm_outputs, new_states = [], [], []
        for module, signal, dt, state in zip(self.bands, inputs, time_steps, states):
            output, pre_norm_output, new_state = module(signal, dt=dt, state=state)
            outputs.append(output)
            pre_norm_outputs.append(pre_norm_output)
            new_states.append(new_state)
        if self.adjacent_band_mixer is not None:
            mixers = (
                self.adjacent_band_mixer,
                *self.additional_adjacent_band_mixers,
            )
            for mixer in mixers:
                residuals = mixer.residuals(outputs)
                outputs = [
                    values + residual for values, residual in zip(outputs, residuals)
                ]
                pre_norm_outputs = [
                    values + residual
                    for values, residual in zip(pre_norm_outputs, residuals)
                ]
        return outputs, pre_norm_outputs, new_states

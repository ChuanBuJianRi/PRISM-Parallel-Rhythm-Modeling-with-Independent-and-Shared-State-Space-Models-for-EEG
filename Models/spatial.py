"""Reference-aware projection from arbitrary EEG montages to fixed scalp modes."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn


class ReferenceQuotient(nn.Module):
    """Remove the unidentifiable common potential using channel-quality weights."""

    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(
        self,
        signal: Tensor,
        channel_weights: Optional[Tensor] = None,
        already_differential: Optional[Tensor] = None,
    ) -> Tensor:
        if signal.ndim != 3:
            raise ValueError("signal must have shape [batch, channels, time]")
        batch, channels, _ = signal.shape
        if channel_weights is None:
            channel_weights = torch.ones(
                batch, channels, dtype=signal.real.dtype, device=signal.device
            )
        channel_weights = channel_weights.to(
            device=signal.device, dtype=signal.real.dtype
        )
        if channel_weights.shape != (batch, channels):
            raise ValueError("channel_weights must have shape [batch, channels]")
        denominator = channel_weights.sum(dim=1, keepdim=True).clamp_min(
            self.epsilon
        )
        common = (
            signal * channel_weights.unsqueeze(-1)
        ).sum(dim=1, keepdim=True) / denominator.unsqueeze(-1)
        quotient = signal - common
        quotient = quotient * (channel_weights > 0).unsqueeze(-1)

        if already_differential is None:
            return quotient
        already_differential = already_differential.to(
            device=signal.device, dtype=torch.bool
        )
        if already_differential.shape != (batch,):
            raise ValueError("already_differential must have shape [batch]")
        return torch.where(
            already_differential[:, None, None],
            signal,
            quotient,
        )


def _associated_legendre(max_degree: int, x: Tensor) -> dict[tuple[int, int], Tensor]:
    """Associated Legendre polynomials including the Condon--Shortley phase."""

    values: dict[tuple[int, int], Tensor] = {(0, 0): torch.ones_like(x)}
    root = torch.sqrt((1.0 - x.square()).clamp_min(0.0))

    for order in range(1, max_degree + 1):
        values[(order, order)] = (
            -(2 * order - 1) * root * values[(order - 1, order - 1)]
        )

    for order in range(0, max_degree):
        values[(order + 1, order)] = (
            (2 * order + 1) * x * values[(order, order)]
        )

    for order in range(0, max_degree + 1):
        for degree in range(order + 2, max_degree + 1):
            values[(degree, order)] = (
                (2 * degree - 1) * x * values[(degree - 1, order)]
                - (degree + order - 1) * values[(degree - 2, order)]
            ) / (degree - order)
    return values


class RealSphericalHarmonicBasis(nn.Module):
    """Non-constant real spherical harmonics as a fixed scalp spectral basis.

    A sphere is the practical first implementation of the scalp
    Laplace--Beltrami basis.  The constant l=0 mode is deliberately omitted
    because it is exactly the unidentifiable reference component.
    """

    def __init__(
        self,
        max_degree: int = 4,
        num_modes: Optional[int] = None,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        if max_degree < 1:
            raise ValueError("max_degree must be at least one")
        available = (max_degree + 1) ** 2 - 1
        self.max_degree = max_degree
        self.num_modes = available if num_modes is None else num_modes
        if self.num_modes > available:
            raise ValueError("num_modes exceeds available non-constant harmonics")
        self.epsilon = epsilon

        eigenvalues = []
        degrees = []
        for degree in range(1, max_degree + 1):
            for _ in range(2 * degree + 1):
                eigenvalues.append(float(degree * (degree + 1)))
                degrees.append(degree)
        self.register_buffer(
            "eigenvalues",
            torch.tensor(eigenvalues[: self.num_modes], dtype=torch.float32),
        )
        self.register_buffer(
            "degrees",
            torch.tensor(degrees[: self.num_modes], dtype=torch.long),
        )

    def forward(
        self,
        positions: Tensor,
        position_mask: Optional[Tensor] = None,
    ) -> Tensor:
        squeeze_batch = positions.ndim == 2
        if squeeze_batch:
            positions = positions.unsqueeze(0)
        if positions.ndim != 3 or positions.shape[-1] != 3:
            raise ValueError("positions must have shape [batch, electrodes, 3]")

        radius = positions.norm(dim=-1, keepdim=True).clamp_min(self.epsilon)
        unit = positions / radius
        x, y, z = unit.unbind(dim=-1)
        azimuth = torch.atan2(y, x)
        polynomials = _associated_legendre(self.max_degree, z)

        modes = []
        for degree in range(1, self.max_degree + 1):
            # m=0 real harmonic.
            normalization = math.sqrt((2 * degree + 1) / (4 * math.pi))
            modes.append(normalization * polynomials[(degree, 0)])

            for order in range(1, degree + 1):
                log_ratio = (
                    math.lgamma(degree - order + 1)
                    - math.lgamma(degree + order + 1)
                )
                normalization = math.sqrt(
                    2.0
                    * (2 * degree + 1)
                    / (4 * math.pi)
                    * math.exp(log_ratio)
                )
                base = normalization * polynomials[(degree, order)]
                modes.append(base * torch.cos(order * azimuth))
                modes.append(base * torch.sin(order * azimuth))

        basis = torch.stack(modes[: self.num_modes], dim=-1)
        if position_mask is not None:
            if position_mask.ndim == 1:
                position_mask = position_mask.unsqueeze(0)
            basis = basis * position_mask.to(basis.dtype).unsqueeze(-1)
        return basis.squeeze(0) if squeeze_batch else basis


@dataclass
class SpatialProjectionOutput:
    coefficients: Tensor  # [B, fixed_mode, time]
    observability: Tensor  # [B, fixed_mode], in [0,1]
    mode_mask: Tensor  # [B, fixed_mode]
    basis: Tensor  # [B, physical_electrode, fixed_mode]
    effective_basis: Tensor  # [B, observed_channel, fixed_mode]


class ScalpFieldProjector(nn.Module):
    """Regularized inverse problem shared by all channel counts and montages."""

    def __init__(
        self,
        basis: RealSphericalHarmonicBasis,
        regularization: float = 1e-2 / 19.0,
        smoothness_power: float = 1.0,
        observability_threshold: float = 0.05,
        normalize_channel_mass: bool = True,
        epsilon: float = 1e-6,
    ):
        super().__init__()
        self.basis_generator = basis
        self.regularization = regularization
        self.smoothness_power = smoothness_power
        self.observability_threshold = observability_threshold
        self.normalize_channel_mass = normalize_channel_mass
        self.epsilon = epsilon

    def forward(
        self,
        signal: Tensor,
        positions: Tensor,
        channel_mask: Optional[Tensor] = None,
        position_mask: Optional[Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> SpatialProjectionOutput:
        target_dtype = torch.complex64 if torch.is_complex(signal) else torch.float32
        with torch.autocast(device_type=signal.device.type, enabled=False):
            return self._project_fp32(
                signal.to(target_dtype),
                positions=positions.float(),
                channel_mask=channel_mask,
                position_mask=position_mask,
                observation_matrix=(
                    None
                    if observation_matrix is None
                    else observation_matrix.float()
                ),
            )

    def _project_fp32(
        self,
        signal: Tensor,
        positions: Tensor,
        channel_mask: Optional[Tensor] = None,
        position_mask: Optional[Tensor] = None,
        observation_matrix: Optional[Tensor] = None,
    ) -> SpatialProjectionOutput:
        if signal.ndim != 3:
            raise ValueError("signal must have shape [batch, observed_channel, time]")
        batch, observed_channels, _ = signal.shape
        if positions.ndim == 2:
            positions = positions.unsqueeze(0).expand(batch, -1, -1)
        if positions.ndim != 3 or positions.shape[0] != batch:
            raise ValueError("positions must have shape [batch, physical_electrode, 3]")

        physical_electrodes = positions.shape[1]
        if position_mask is None:
            position_mask = torch.isfinite(positions).all(dim=-1)
        position_mask = position_mask.to(device=signal.device, dtype=torch.bool)
        safe_positions = torch.where(
            position_mask.unsqueeze(-1),
            positions,
            torch.zeros_like(positions),
        )
        basis = self.basis_generator(safe_positions, position_mask=position_mask)

        if observation_matrix is None:
            if observed_channels != physical_electrodes:
                raise ValueError(
                    "without observation_matrix, signal channels and electrode "
                    "positions must have the same length"
                )
            effective_basis = basis
        else:
            if observation_matrix.ndim == 2:
                observation_matrix = observation_matrix.unsqueeze(0).expand(
                    batch, -1, -1
                )
            expected = (batch, observed_channels, physical_electrodes)
            if observation_matrix.shape != expected:
                raise ValueError(
                    f"observation_matrix must have shape {expected}, "
                    f"got {tuple(observation_matrix.shape)}"
                )
            effective_basis = observation_matrix.to(basis.dtype) @ basis

        if channel_mask is None:
            channel_mask = torch.ones(
                batch,
                observed_channels,
                device=signal.device,
                dtype=signal.real.dtype,
            )
        weights = channel_mask.to(device=signal.device, dtype=basis.dtype)
        spatially_supported = effective_basis.square().sum(dim=-1) > self.epsilon
        weights = weights * spatially_supported.to(weights.dtype)
        if self.normalize_channel_mass:
            channel_mass = weights.sum(dim=-1, keepdim=True)
            weights = torch.where(
                channel_mass > self.epsilon,
                weights / channel_mass.clamp_min(self.epsilon),
                weights,
            )
        weighted_basis = effective_basis * weights.unsqueeze(-1)
        gram = effective_basis.transpose(-1, -2) @ weighted_basis

        eigenvalues = self.basis_generator.eigenvalues.to(
            device=signal.device, dtype=gram.dtype
        )
        normalized_eigenvalues = eigenvalues / eigenvalues.max().clamp_min(1.0)
        penalty = self.regularization * normalized_eigenvalues.pow(
            self.smoothness_power
        )
        penalty = penalty + self.epsilon
        system = gram + torch.diag_embed(
            penalty.unsqueeze(0).expand(batch, -1)
        )

        signal_basis = effective_basis.to(signal.dtype)
        rhs = signal_basis.transpose(-1, -2) @ (
            signal * weights.unsqueeze(-1)
        )
        solve_system = system
        if torch.is_complex(rhs):
            solve_system = torch.complex(system, torch.zeros_like(system))
        coefficients = torch.linalg.solve(solve_system, rhs)

        posterior = torch.linalg.inv(system)
        posterior_variance = torch.diagonal(
            posterior, dim1=-2, dim2=-1
        ).clamp_min(self.epsilon)
        observability = (
            1.0 - penalty.unsqueeze(0) * posterior_variance
        ).clamp(0.0, 1.0)
        mode_mask = observability >= self.observability_threshold

        return SpatialProjectionOutput(
            coefficients=coefficients,
            observability=observability,
            mode_mask=mode_mask,
            basis=basis,
            effective_basis=effective_basis,
        )

    @staticmethod
    def reconstruct(
        coefficients: Tensor,
        effective_basis: Tensor,
    ) -> Tensor:
        return effective_basis.to(coefficients.dtype) @ coefficients

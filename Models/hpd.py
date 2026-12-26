"""Slow Hermitian positive-definite cross-spectral state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import math

import torch
from torch import Tensor, nn


def make_hermitian(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.mH)


def hermitian_matrix_log(matrix: Tensor, epsilon: float = 1e-6) -> Tensor:
    """Matrix logarithm for batched HPD matrices, intentionally in FP32."""

    original_device = matrix.device
    matrix = make_hermitian(matrix.to(torch.complex64))
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    log_values = torch.log(eigenvalues.float().clamp_min(epsilon)).to(
        eigenvectors.dtype
    )
    result = (eigenvectors * log_values.unsqueeze(-2)) @ eigenvectors.mH
    return make_hermitian(result).to(device=original_device)


def vectorize_hermitian(matrix: Tensor) -> Tensor:
    """Map an r x r Hermitian matrix to exactly r^2 real coordinates."""

    rank = matrix.shape[-1]
    diagonal = torch.diagonal(matrix, dim1=-2, dim2=-1).real
    row, col = torch.triu_indices(rank, rank, offset=1, device=matrix.device)
    upper = matrix[..., row, col]
    scale = math.sqrt(2.0)
    return torch.cat(
        [diagonal, scale * upper.real, scale * upper.imag],
        dim=-1,
    )


def unvectorize_hermitian(vector: Tensor, rank: int) -> Tensor:
    expected = rank * rank
    if vector.shape[-1] != expected:
        raise ValueError(f"expected {expected} Hermitian coordinates")
    matrix = torch.zeros(
        *vector.shape[:-1],
        rank,
        rank,
        dtype=torch.complex64,
        device=vector.device,
    )
    diagonal = vector[..., :rank]
    torch.diagonal(matrix, dim1=-2, dim2=-1).copy_(diagonal)
    count = rank * (rank - 1) // 2
    real = vector[..., rank : rank + count] / math.sqrt(2.0)
    imag = vector[..., rank + count :] / math.sqrt(2.0)
    row, col = torch.triu_indices(rank, rank, offset=1, device=vector.device)
    upper = torch.complex(real.float(), imag.float())
    matrix[..., row, col] = upper
    matrix[..., col, row] = upper.conj()
    return matrix


class _ClampedHermitianExp(torch.autograd.Function):
    """Spectral exp(clamp(lambda)) with a basis-independent first derivative."""

    @staticmethod
    def forward(ctx, matrix):
        values, vectors = torch.linalg.eigh(matrix)
        bounded = values.clamp(-20.0, 20.0)
        exponentials = bounded.exp()
        ctx.save_for_backward(values, vectors, bounded, exponentials)
        return (vectors * exponentials.unsqueeze(-2)) @ vectors.mH

    @staticmethod
    def backward(ctx, gradient):
        values, vectors, bounded, exponentials = ctx.saved_tensors
        gap = (values.unsqueeze(-1) - values.unsqueeze(-2)).abs()
        bounded_gap = (bounded.unsqueeze(-1) - bounded.unsqueeze(-2)).abs()
        low = torch.minimum(bounded.unsqueeze(-1), bounded.unsqueeze(-2))
        # expm1 avoids cancellation for nearby eigenvalues; at repeated
        # eigenvalues the divided difference is the scalar derivative f'.
        divided = low.exp() * bounded_gap.expm1() / torch.where(gap > 0, gap, torch.ones_like(gap))
        derivative = exponentials * ((values >= -20.0) & (values <= 20.0))
        divided = torch.where(gap > 0, divided, derivative.unsqueeze(-1))
        gradient = 0.5 * (gradient + gradient.mH)
        local = vectors.mH @ gradient @ vectors
        result = vectors @ (divided * local) @ vectors.mH
        return 0.5 * (result + result.mH)


def hermitian_matrix_exp(matrix: Tensor) -> Tensor:
    matrix = make_hermitian(matrix.to(torch.complex64))
    return make_hermitian(_ClampedHermitianExp.apply(matrix))


def tangent_features_to_hpd(features: Tensor, rank: int) -> Tensor:
    """Inverse of ``hpd_tangent_features`` for prediction losses."""

    if features.shape[-1] != rank * rank + 1:
        raise ValueError("wrong HPD tangent feature dimension")
    log_power = features[..., 0].clamp(-20.0, 20.0)
    log_shape = unvectorize_hermitian(features[..., 1:], rank)
    normalized = hermitian_matrix_exp(log_shape)
    return normalized * (torch.exp(log_power) / rank)[..., None, None]


def hpd_tangent_features(
    covariance: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    """Split log total power and trace-normalized HPD geometry."""

    rank = covariance.shape[-1]
    trace = torch.diagonal(covariance, dim1=-2, dim2=-1).real.sum(-1)
    normalized = rank * covariance / trace.clamp_min(epsilon)[..., None, None]
    tangent = hermitian_matrix_log(normalized, epsilon=epsilon)
    geometry = vectorize_hermitian(tangent)
    return torch.cat([torch.log(trace.clamp_min(epsilon)).unsqueeze(-1), geometry], -1)


@dataclass
class HPDState:
    covariance: Tensor

    def detach(self) -> "HPDState":
        return HPDState(self.covariance.detach())


@dataclass
class HPDBandOutput:
    covariance: Tensor  # [B, slow_time, rank, rank], complex
    tangent: Tensor  # [B, slow_time, rank^2 + 1], real
    sample_indices: Tensor  # [slow_time]
    valid_fraction: Tensor  # [B, slow_time], recency-weighted measurement quality
    state: HPDState


class HPDTracker(nn.Module):
    """Continuous exponential-memory cross-spectrum of low scalp modes."""

    def __init__(
        self,
        rank: int,
        update_rate_hz: float,
        time_constant_seconds: float,
        epsilon: float,
        shrinkage: float,
    ):
        super().__init__()
        self.rank = rank
        self.update_rate_hz = update_rate_hz
        self.time_constant_seconds = time_constant_seconds
        self.epsilon = epsilon
        self.shrinkage = shrinkage

    @staticmethod
    def _batch_dt(dt: float | Tensor, batch: int, device: torch.device) -> Tensor:
        if isinstance(dt, (float, int)):
            return torch.full((batch,), float(dt), device=device)
        dt = dt.to(device=device, dtype=torch.float32)
        if dt.ndim == 0:
            return dt.expand(batch)
        if dt.shape == (batch,):
            return dt
        raise ValueError("HPD dt must be scalar or [batch]")

    def forward(
        self,
        signal: Tensor,
        dt: float | Tensor,
        state: Optional[HPDState] = None,
        validity: Optional[Tensor] = None,
    ) -> HPDBandOutput:
        # signal: [B, scalp_mode, T], complex
        batch, modes, steps = signal.shape
        if modes < self.rank:
            raise ValueError("not enough observable scalp modes for requested HPD rank")
        values = signal[:, : self.rank].detach().to(torch.complex64)
        dt_batch = self._batch_dt(dt, batch, signal.device)
        if not bool(torch.isfinite(dt_batch).all()) or bool((dt_batch <= 0).any()):
            raise ValueError("HPD dt values must be finite and positive")
        reference_dt = dt_batch[:1].expand_as(dt_batch)
        if not torch.allclose(dt_batch, reference_dt, rtol=1e-5, atol=1e-8):
            raise ValueError(
                "HPDTracker requires a common dt within each band; "
                "bucket or resample mixed-rate examples before batching"
            )
        if validity is None:
            validity = torch.ones(
                batch,
                steps,
                dtype=torch.bool,
                device=signal.device,
            )
        else:
            validity = torch.as_tensor(validity, device=signal.device)
            if validity.shape != (batch, steps):
                raise ValueError("HPD validity must have shape [batch, time]")
            validity = validity.to(dtype=torch.bool)
        alpha = torch.exp(-dt_batch / self.time_constant_seconds)
        stride = max(
            1,
            int(
                round(
                    1.0
                    / (
                        self.update_rate_hz
                        * float(dt_batch[0].detach().cpu())
                    )
                )
            ),
        )

        identity = torch.eye(
            self.rank, dtype=torch.complex64, device=signal.device
        ).expand(batch, -1, -1)
        if state is None:
            covariance = identity.clone()
        else:
            covariance = state.covariance.to(torch.complex64)
            if covariance.shape != (batch, self.rank, self.rank):
                raise ValueError("streaming HPD state does not match the input batch")

        outputs, indices, valid_fractions = [], [], []
        for start in range(0, steps, stride):
            end = min(start + stride, steps)
            segment = values[..., start:end].transpose(1, 2)
            segment_validity = validity[:, start:end].to(alpha.dtype)
            outer = segment.unsqueeze(-1) * segment.conj().unsqueeze(-2)
            instantaneous_power = torch.diagonal(
                outer, dim1=-2, dim2=-1
            ).real.mean(-1)
            target = (1.0 - self.shrinkage) * outer
            target = target + self.shrinkage * instantaneous_power[
                :, :, None, None
            ] * identity[:, None, :, :]
            target = target + self.epsilon * identity[:, None, :, :]

            block_length = end - start
            reverse_lags = torch.arange(
                block_length - 1,
                -1,
                -1,
                dtype=alpha.dtype,
                device=alpha.device,
            )
            weights = (
                (1.0 - alpha[:, None])
                * alpha[:, None].pow(reverse_lags[None, :])
            )
            valid_weights = weights * segment_validity
            covariance = (
                alpha.pow(block_length)[:, None, None] * covariance
                + (valid_weights[:, :, None, None] * target).sum(dim=1)
            )
            covariance = make_hermitian(covariance)
            outputs.append(covariance)
            indices.append(end - 1)
            valid_fractions.append(
                valid_weights.sum(dim=1)
                / weights.sum(dim=1).clamp_min(torch.finfo(weights.dtype).eps)
            )

        stacked = torch.stack(outputs, dim=1)
        # The HPD state is an analytical statistic.  Detaching at the spectral
        # logarithm avoids unstable eigenvector gradients at repeated
        # eigenvalues; the slow GRU and its gates remain fully trainable.
        tangent = hpd_tangent_features(
            stacked, epsilon=self.epsilon
        ).detach()
        return HPDBandOutput(
            covariance=stacked,
            tangent=tangent,
            sample_indices=torch.tensor(indices, device=signal.device),
            valid_fraction=torch.stack(valid_fractions, dim=1),
            state=HPDState(covariance),
        )


@dataclass
class MultiBandHPDOutput:
    bands: List[HPDBandOutput]
    slow_embeddings: List[Tensor]

    @property
    def states(self) -> List[HPDState]:
        return [band.state for band in self.bands]


class MultiBandHPD(nn.Module):
    def __init__(
        self,
        num_bands: int,
        rank: int,
        update_rate_hz: float,
        time_constant_seconds: float,
        epsilon: float,
        shrinkage: float,
        slow_dim: int,
    ):
        super().__init__()
        feature_dim = rank * rank + 1
        self.trackers = nn.ModuleList(
            [
                HPDTracker(
                    rank=rank,
                    update_rate_hz=update_rate_hz,
                    time_constant_seconds=time_constant_seconds,
                    epsilon=epsilon,
                    shrinkage=shrinkage,
                )
                for _ in range(num_bands)
            ]
        )
        self.slow_encoders = nn.ModuleList(
            [
                nn.GRU(feature_dim, slow_dim, batch_first=True)
                for _ in range(num_bands)
            ]
        )
        self.output_norms = nn.ModuleList(
            [nn.LayerNorm(slow_dim) for _ in range(num_bands)]
        )
        self.register_buffer("fusion_weight", torch.ones(()))

    def forward(
        self,
        signals: Sequence[Tensor],
        time_steps: Sequence[float | Tensor],
        states: Optional[Sequence[Optional[HPDState]]] = None,
        validity_masks: Optional[Sequence[Tensor]] = None,
    ) -> MultiBandHPDOutput:
        if len(signals) != len(self.trackers):
            raise ValueError("one complex signal is required per HPD band")
        if states is None:
            states = [None] * len(self.trackers)
        if validity_masks is None:
            validity_masks = [None] * len(self.trackers)
        elif len(validity_masks) != len(self.trackers):
            raise ValueError("one validity mask is required per HPD band")

        band_outputs, slow_embeddings = [], []
        for signal, dt, state, validity, tracker, encoder, norm in zip(
            signals,
            time_steps,
            states,
            validity_masks,
            self.trackers,
            self.slow_encoders,
            self.output_norms,
        ):
            band = tracker(
                signal,
                dt=dt,
                state=state,
                validity=validity,
            )
            embedding, _ = encoder(band.tangent)
            band_outputs.append(band)
            slow_embeddings.append(norm(embedding))
        return MultiBandHPDOutput(band_outputs, slow_embeddings)

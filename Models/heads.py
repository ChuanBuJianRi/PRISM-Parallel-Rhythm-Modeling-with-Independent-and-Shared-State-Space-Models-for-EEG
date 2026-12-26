"""Pretraining and downstream readout heads."""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .hpd import make_hermitian, vectorize_hermitian
from .ssm import ComplexLinear


class PhaseEquivariantTemporalBlock(nn.Module):
    """Bidirectional temporal mixing that commutes with complex phase rotation."""

    def __init__(self, model_dim: int, dilation: int):
        super().__init__()
        self.depthwise = nn.Conv1d(
            model_dim,
            model_dim,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
            groups=model_dim,
            bias=False,
        )
        self.mixer = ComplexLinear(model_dim, model_dim, bias=False)
        with torch.no_grad():
            self.depthwise.weight.zero_()
            self.depthwise.weight[:, 0, 0] = 0.5
            self.depthwise.weight[:, 0, 2] = 0.5
            self.mixer.weight_real.copy_(torch.eye(model_dim))
            self.mixer.weight_imag.zero_()

    def forward(self, values: Tensor) -> Tensor:
        with torch.autocast(device_type=values.device.type, enabled=False):
            real = self.depthwise(values.real.float())
            imag = self.depthwise(values.imag.float())
            filtered = torch.complex(real, imag)
            mixed = self.mixer(filtered.transpose(1, 2)).transpose(1, 2)
            return values + 0.25 * mixed * torch.sigmoid(mixed.abs())


class PhaseEquivariantTemporalContext(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_layers: int,
        *,
        gradient_checkpointing: bool,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                PhaseEquivariantTemporalBlock(model_dim, dilation=2**index)
                for index in range(num_layers)
            ]
        )
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, values: Tensor) -> Tensor:
        batch, modes, steps, features = values.shape
        sequence = values.reshape(batch * modes, steps, features).transpose(1, 2)
        for block in self.blocks:
            if (
                self.gradient_checkpointing
                and self.training
                and torch.is_grad_enabled()
            ):
                sequence = checkpoint(block, sequence, use_reentrant=False)
            else:
                sequence = block(sequence)
        return sequence.transpose(1, 2).reshape(batch, modes, steps, features)


class ResidualComplexMLP(nn.Module):
    """Phase-preserving training head initialized as the identity map."""

    def __init__(
        self,
        model_dim: int,
        hidden_multiplier: int,
        *,
        context_layers: int = 0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        hidden_dim = model_dim * hidden_multiplier
        self.context = (
            PhaseEquivariantTemporalContext(
                model_dim,
                context_layers,
                gradient_checkpointing=gradient_checkpointing,
            )
            if context_layers > 0
            else nn.Identity()
        )
        self.input = ComplexLinear(model_dim, hidden_dim, bias=False)
        self.output = ComplexLinear(hidden_dim, model_dim, bias=False)
        nn.init.zeros_(self.output.weight_real)
        nn.init.zeros_(self.output.weight_imag)

    def forward(self, values: Tensor) -> Tensor:
        contextual = self.context(values)
        hidden = self.input(contextual)
        # The real-valued magnitude gate keeps a global complex phase rotation
        # equivariant while giving the predictor nonlinear capacity.
        hidden = hidden * torch.sigmoid(hidden.abs())
        return contextual + self.output(hidden)


class ComplexBandPredictor(nn.Module):
    def __init__(self, num_bands: int, model_dim: int, output_dim: int):
        super().__init__()
        self.predictors = nn.ModuleList(
            [
                ComplexLinear(model_dim, output_dim, bias=False)
                for _ in range(num_bands)
            ]
        )

    def forward(self, bands: Iterable[Tensor]) -> list[Tensor]:
        predictions = []
        for hidden, predictor in zip(bands, self.predictors):
            # [B,S,D,T] -> [B,S,O,T]
            prediction = predictor(hidden.permute(0, 1, 3, 2))
            predictions.append(prediction.permute(0, 1, 3, 2))
        return predictions


class MultiHorizonComplexBandPredictor(nn.Module):
    def __init__(
        self,
        num_bands: int,
        model_dim: int,
        horizons_seconds: Iterable[float],
        hidden_multiplier: int = 1,
        context_layers: int = 0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.horizons = tuple(float(value) for value in horizons_seconds)
        self.predictors = nn.ModuleDict()
        for band in range(num_bands):
            for horizon in self.horizons:
                self.predictors[self._key(band, horizon)] = (
                    ComplexLinear(model_dim, model_dim, bias=False)
                    if hidden_multiplier == 1
                    else ResidualComplexMLP(
                        model_dim,
                        hidden_multiplier,
                        context_layers=(
                            max(3, context_layers - band)
                            if context_layers > 0
                            else 0
                        ),
                        gradient_checkpointing=gradient_checkpointing,
                    )
                )

    @staticmethod
    def _key(band: int, horizon: float) -> str:
        return f"b{band}_h{str(float(horizon)).replace('.', 'p')}"

    def forward(self, bands: Iterable[Tensor]) -> Dict[str, Tensor]:
        output: Dict[str, Tensor] = {}
        for band, hidden in enumerate(bands):
            values = hidden.permute(0, 1, 3, 2)
            for horizon in self.horizons:
                key = self._key(band, horizon)
                prediction = self.predictors[key](values)
                output[key] = prediction.permute(0, 1, 3, 2)
        return output


class HPDGeometryPredictor(nn.Module):
    def __init__(
        self,
        num_bands: int,
        slow_dim: int,
        feature_dim: int,
        horizons_seconds: Iterable[float],
    ):
        super().__init__()
        self.horizons = tuple(float(value) for value in horizons_seconds)
        self.predictors = nn.ModuleDict()
        for band in range(num_bands):
            for horizon in self.horizons:
                key = self._key(band, horizon)
                self.predictors[key] = nn.Sequential(
                    nn.Linear(slow_dim, slow_dim),
                    nn.SiLU(),
                    nn.Linear(slow_dim, feature_dim),
                )

    @staticmethod
    def _key(band: int, horizon: float) -> str:
        return f"b{band}_h{str(horizon).replace('.', 'p')}"

    def forward(self, slow_embeddings: Iterable[Tensor]) -> Dict[str, Tensor]:
        output: Dict[str, Tensor] = {}
        for band, embedding in enumerate(slow_embeddings):
            for horizon in self.horizons:
                key = self._key(band, horizon)
                output[key] = self.predictors[key](embedding)
        return output


class FastHPDTangentPredictor(nn.Module):
    """Predict slow HPD tangents from fast states without spectral gradients."""

    def __init__(
        self,
        num_bands: int,
        model_dim: int,
        rank: int,
        hidden_dim: int,
        horizons_seconds: Iterable[float],
        epsilon: float,
    ):
        super().__init__()
        self.rank = rank
        self.epsilon = epsilon
        self.horizons = tuple(float(value) for value in horizons_seconds)
        feature_dim = rank * rank + 1
        self.projections = nn.ModuleList(
            [ComplexLinear(model_dim, rank, bias=False) for _ in range(num_bands)]
        )
        self.residuals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(feature_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, feature_dim),
                )
                for _ in range(num_bands)
            ]
        )
        for residual in self.residuals:
            nn.init.zeros_(residual[-1].weight)
            nn.init.zeros_(residual[-1].bias)

    @staticmethod
    def _key(band: int, horizon: float) -> str:
        return f"b{band}_h{str(horizon).replace('.', 'p')}"

    def _proxy_features(
        self,
        hidden: Tensor,
        sample_indices: Tensor,
        projection: ComplexLinear,
    ) -> Tensor:
        if hidden.ndim != 4:
            raise ValueError("fast HPD input must have shape [B, mode, D, T]")
        if hidden.shape[1] < self.rank:
            raise ValueError("fast HPD input has fewer modes than its rank")
        if sample_indices.ndim != 1 or sample_indices.numel() == 0:
            raise ValueError("fast HPD sample indices must be a non-empty vector")

        # [B, rank, D, T] -> [B, rank, T, projected_feature].
        values = hidden[:, : self.rank].permute(0, 1, 3, 2)
        projected = projection(values)
        identity = torch.eye(
            self.rank,
            dtype=projected.dtype,
            device=projected.device,
        )
        outputs = []
        start = 0
        for end_index in sample_indices.tolist():
            end = int(end_index) + 1
            if end <= start or end > projected.shape[-2]:
                raise ValueError("fast HPD sample indices must partition time")
            segment = projected[:, :, start:end]
            covariance = torch.einsum(
                "brtp,bstp->brs",
                segment,
                segment.conj(),
            ) / float(segment.shape[-2] * segment.shape[-1])
            covariance = make_hermitian(covariance) + self.epsilon * identity
            trace = torch.diagonal(
                covariance, dim1=-2, dim2=-1
            ).real.sum(-1)
            normalized = (
                self.rank
                * covariance
                / trace.clamp_min(self.epsilon)[..., None, None]
            )
            first_order_geometry = vectorize_hermitian(normalized - identity)
            outputs.append(
                torch.cat(
                    (
                        torch.log(trace.clamp_min(self.epsilon)).unsqueeze(-1),
                        first_order_geometry,
                    ),
                    dim=-1,
                )
            )
            start = end
        return torch.stack(outputs, dim=1)

    def forward(
        self,
        fast_bands: Iterable[Tensor],
        sample_indices: Sequence[Tensor],
    ) -> Dict[str, Tensor]:
        bands = tuple(fast_bands)
        if len(bands) != len(self.projections):
            raise ValueError("one fast tensor is required per HPD band")
        if len(sample_indices) != len(bands):
            raise ValueError("one sample-index vector is required per HPD band")

        output: Dict[str, Tensor] = {}
        for band, (hidden, indices, projection, residual) in enumerate(
            zip(bands, sample_indices, self.projections, self.residuals)
        ):
            with torch.autocast(device_type=hidden.device.type, enabled=False):
                proxy = self._proxy_features(
                    hidden.to(torch.complex64),
                    indices,
                    projection,
                )
                prediction = proxy + residual(proxy.float())
            for horizon in self.horizons:
                output[self._key(band, horizon)] = prediction
        return output

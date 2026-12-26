"""Dual-path cross-scale fusion for local EEG morphology and spectral state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from Utils.config import CrossScaleConfig


@dataclass
class CrossScaleOutput:
    latents: list[Tensor]
    pre_norm_latents: list[Tensor]
    pooled: Tensor
    tokens: Tensor
    token_mask: Tensor


class DualPathCrossScaleMixer(nn.Module):
    """Fuse a raw morphology path with montage-invariant spectral tokens.

    The sensor path uses shared temporal filters and coordinate-conditioned set
    attention, so channel order and padded channels do not define the model.
    The spectral path summarizes phase-invariant local energy from each PRISM
    band. A joint token mixer learns temporal and cross-frequency interactions,
    then feeds context back into the complex latents through real-valued gains.
    """

    _morphology_oversampling = 4

    def __init__(
        self,
        config: CrossScaleConfig,
        *,
        num_bands: int,
        num_modes: int,
        model_dim: int,
        pooled_dim: int,
    ):
        super().__init__()
        self.config = config
        self.num_bands = int(num_bands)
        self.num_modes = int(num_modes)
        self.model_dim = int(model_dim)
        self.num_time_tokens = int(config.num_time_tokens)
        token_dim = int(config.token_dim)

        padding = config.morphology_kernel_size // 2
        self.morphology_stem = nn.Sequential(
            nn.Conv1d(
                1,
                token_dim,
                kernel_size=config.morphology_kernel_size,
                padding=padding,
            ),
            nn.GELU(),
            nn.Conv1d(
                token_dim,
                token_dim,
                kernel_size=3,
                padding=1,
                groups=token_dim,
                bias=False,
            ),
        )
        self.coordinate_embedding = nn.Sequential(
            nn.Linear(3, token_dim),
            nn.GELU(),
            nn.Linear(token_dim, token_dim),
        )
        self.spatial_norm = nn.LayerNorm(token_dim)
        self.spatial_attention = nn.MultiheadAttention(
            token_dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.spatial_score = nn.Linear(token_dim, 1, bias=False)

        self.spectral_projections = nn.ModuleList(
            [nn.Linear(model_dim, token_dim) for _ in range(num_bands)]
        )
        self.band_embedding = nn.Parameter(torch.empty(num_bands + 1, token_dim))
        self.time_embedding = nn.Parameter(torch.empty(self.num_time_tokens, token_dim))
        nn.init.normal_(self.band_embedding, std=0.02)
        nn.init.normal_(self.time_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=config.num_heads,
            dim_feedforward=token_dim * config.feedforward_multiplier,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.token_mixer = nn.TransformerEncoder(
            layer,
            num_layers=config.num_layers,
            norm=nn.LayerNorm(token_dim),
            enable_nested_tensor=False,
        )
        self.pool_queries = nn.Parameter(
            torch.empty(config.num_pool_queries, token_dim)
        )
        nn.init.normal_(self.pool_queries, std=0.02)
        self.pool_attention = nn.MultiheadAttention(
            token_dim,
            config.num_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.pool_projection = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(config.num_pool_queries * token_dim, pooled_dim),
            nn.GELU(),
            nn.LayerNorm(pooled_dim),
        )
        self.band_modulations = nn.ModuleList(
            [nn.Linear(token_dim, model_dim) for _ in range(num_bands)]
        )
        # Start as an exact identity on the established complex backbone while
        # allowing the modulation heads to learn on the first optimizer step.
        for projection in self.band_modulations:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    @staticmethod
    def _masked_adaptive_pool(
        values: Tensor,
        mask: Tensor,
        output_size: int,
    ) -> tuple[Tensor, Tensor]:
        if values.ndim != 3 or mask.ndim != 3:
            raise ValueError("masked pooling expects [batch, feature, time] tensors")
        if values.shape[0] != mask.shape[0] or values.shape[-1] != mask.shape[-1]:
            raise ValueError("masked pooling value and mask axes must align")
        weights = mask.to(dtype=values.dtype)
        numerator = F.adaptive_avg_pool1d(values * weights, output_size)
        denominator = F.adaptive_avg_pool1d(weights, output_size)
        pooled = numerator / denominator.clamp_min(1e-6)
        return pooled, denominator > 0

    def _morphology_tokens(
        self,
        signal: Tensor,
        channel_positions: Tensor,
        channel_mask: Tensor,
        time_mask: Tensor,
        observation_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        batch, channels, steps = signal.shape
        if channel_positions.shape != (batch, channels, 3):
            raise ValueError("sensor coordinates must have shape [batch, channel, 3]")
        if channel_mask.shape != (batch, channels):
            raise ValueError("channel mask must have shape [batch, channel]")
        if time_mask.shape != (batch, steps):
            raise ValueError("time mask must have shape [batch, time]")

        visible = channel_mask[:, :, None] & time_mask[:, None, :]
        if observation_mask is not None:
            if observation_mask.shape != visible.shape:
                raise ValueError("observation mask must match the sensor signal")
            visible = visible & observation_mask
        scale = torch.sqrt(
            (signal.float().square() * visible).sum(dim=(1, 2))
            / visible.sum(dim=(1, 2)).clamp_min(1).float()
            + 1e-6
        )
        normalized = torch.asinh(signal.float() / scale[:, None, None])

        fine_steps = self.num_time_tokens * self._morphology_oversampling
        pooled, pooled_mask = self._masked_adaptive_pool(
            normalized.reshape(batch * channels, 1, steps),
            visible.reshape(batch * channels, 1, steps),
            fine_steps,
        )
        features = self.morphology_stem(pooled)
        features, coarse_mask = self._masked_adaptive_pool(
            features,
            pooled_mask,
            self.num_time_tokens,
        )
        features = features.reshape(
            batch,
            channels,
            features.shape[1],
            self.num_time_tokens,
        ).permute(0, 3, 1, 2)
        coarse_mask = (
            coarse_mask.reshape(batch, channels, 1, self.num_time_tokens)
            .permute(0, 3, 1, 2)
            .squeeze(-1)
        )

        coordinates = torch.nan_to_num(channel_positions.float())
        coordinate_tokens = self.coordinate_embedding(coordinates)
        features = features + coordinate_tokens[:, None, :, :]
        flattened = features.reshape(
            batch * self.num_time_tokens,
            channels,
            features.shape[-1],
        )
        valid_channels = coarse_mask & channel_mask[:, None, :]
        key_padding_mask = ~valid_channels.reshape(
            batch * self.num_time_tokens, channels
        )
        empty_rows = key_padding_mask.all(dim=-1)
        if bool(empty_rows.any()):
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[empty_rows, 0] = False
            flattened = flattened.clone()
            flattened[empty_rows] = 0.0

        normalized_features = self.spatial_norm(flattened)
        attended, _ = self.spatial_attention(
            normalized_features,
            normalized_features,
            normalized_features,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        attended = flattened + attended
        scores = self.spatial_score(self.spatial_norm(attended)).squeeze(-1)
        scores = scores.masked_fill(key_padding_mask, -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        tokens = torch.einsum("bc,bcd->bd", weights, attended)
        tokens = tokens.masked_fill(empty_rows[:, None], 0.0)
        return (
            tokens.reshape(batch, self.num_time_tokens, -1),
            (~empty_rows).reshape(batch, self.num_time_tokens),
        )

    def _spectral_tokens(
        self,
        latent: Tensor,
        observability: Tensor,
        time_mask: Tensor,
        projection: nn.Linear,
    ) -> tuple[Tensor, Tensor]:
        if latent.ndim != 4:
            raise ValueError("spectral latent must have shape [batch, mode, dim, time]")
        batch, modes, _, steps = latent.shape
        if observability.shape != (batch, modes):
            raise ValueError("observability must match spectral modes")
        if time_mask.shape != (batch, steps):
            raise ValueError("band time mask must match spectral time")

        mode_weight = observability.float().clamp_min(0.0)[:, :, None, None]
        mode_mass = mode_weight.sum(dim=1).clamp_min(1e-6)
        local_energy = torch.sqrt(
            (latent.abs().float().square() * mode_weight).sum(dim=1) / mode_mass + 1e-6
        )
        local_energy = torch.log1p(local_energy)
        pooled, pooled_mask = self._masked_adaptive_pool(
            local_energy,
            time_mask[:, None, :],
            self.num_time_tokens,
        )
        tokens = projection(pooled.transpose(1, 2))
        valid = pooled_mask[:, 0]
        return tokens * valid.unsqueeze(-1), valid

    def forward(
        self,
        *,
        signal: Tensor,
        channel_positions: Tensor,
        channel_mask: Tensor,
        time_mask: Tensor,
        observation_mask: Tensor | None,
        latents: Sequence[Tensor],
        pre_norm_latents: Sequence[Tensor],
        observabilities: Sequence[Tensor],
        band_time_masks: Sequence[Tensor],
    ) -> CrossScaleOutput:
        if not (
            len(latents)
            == len(pre_norm_latents)
            == len(observabilities)
            == len(band_time_masks)
            == self.num_bands
        ):
            raise ValueError("cross-scale inputs must contain one item per band")

        token_groups: list[Tensor] = []
        valid_groups: list[Tensor] = []
        for latent, observability, mask, projection in zip(
            pre_norm_latents,
            observabilities,
            band_time_masks,
            self.spectral_projections,
        ):
            tokens, valid = self._spectral_tokens(
                latent,
                observability,
                mask,
                projection,
            )
            token_groups.append(tokens)
            valid_groups.append(valid)

        morphology, morphology_valid = self._morphology_tokens(
            signal,
            channel_positions,
            channel_mask,
            time_mask,
            observation_mask,
        )
        token_groups.append(morphology)
        valid_groups.append(morphology_valid)

        typed_groups = []
        for index, tokens in enumerate(token_groups):
            typed_groups.append(
                tokens
                + self.band_embedding[index][None, None, :]
                + self.time_embedding[None, :, :]
            )
        sequence = torch.cat(typed_groups, dim=1)
        token_mask = torch.cat(valid_groups, dim=1)
        if bool((~token_mask.any(dim=-1)).any()):
            raise ValueError("each sample needs at least one valid cross-scale token")
        sequence = self.token_mixer(
            sequence,
            src_key_padding_mask=~token_mask,
        )
        sequence = sequence * token_mask.unsqueeze(-1)

        queries = self.pool_queries[None, :, :].expand(signal.shape[0], -1, -1)
        pooled_queries, _ = self.pool_attention(
            queries,
            sequence,
            sequence,
            key_padding_mask=~token_mask,
            need_weights=False,
        )
        pooled = self.pool_projection(pooled_queries)

        mixed_latents: list[Tensor] = []
        mixed_pre_norm: list[Tensor] = []
        offset = 0
        for latent, pre_norm, valid, modulation in zip(
            latents,
            pre_norm_latents,
            valid_groups[: self.num_bands],
            self.band_modulations,
        ):
            context = sequence[:, offset : offset + self.num_time_tokens]
            context = modulation(context) * valid.unsqueeze(-1)
            context = F.interpolate(
                context.transpose(1, 2),
                size=latent.shape[-1],
                mode="linear",
                align_corners=False,
            ).unsqueeze(1)
            gain = torch.exp(self.config.modulation_scale * torch.tanh(context))
            mixed_latents.append(latent * gain)
            mixed_pre_norm.append(pre_norm * gain)
            offset += self.num_time_tokens

        return CrossScaleOutput(
            latents=mixed_latents,
            pre_norm_latents=mixed_pre_norm,
            pooled=pooled,
            tokens=sequence,
            token_mask=token_mask,
        )

"""End-to-end tokenizer-free PRISM-EEG encoder."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, List, Mapping, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from Utils.config import ModelConfig

from .covariance import spatial_log_covariance
from .cross_scale import CrossScaleOutput, DualPathCrossScaleMixer
from .hpd import HPDState, MultiBandHPD, MultiBandHPDOutput
from .spatial import (
    RealSphericalHarmonicBasis,
    ReferenceQuotient,
    ScalpFieldProjector,
    SpatialProjectionOutput,
)
from .ssm import BandSSMState, MultiBandSSM
from .wavelet import AnalyticLiftingWavelet, WaveletOutput


def standard19_positions() -> Tensor:
    """Fixed output grid in PRISM head coordinates, independent of the input montage."""
    from Datasets.eegmmidb.electrodes import positions_for_channels
    from Datasets.eegmmidb.montages import STANDARD19_CHANNELS

    return torch.tensor(positions_for_channels(STANDARD19_CHANNELS), dtype=torch.float32)


def _field(batch: Any, name: str, default: Any = None) -> Any:
    if isinstance(batch, Mapping):
        return batch.get(name, default)
    return getattr(batch, name, default)


@dataclass
class PRISMEncoderState:
    ssm: List[BandSSMState]
    hpd: Optional[List[HPDState]]

    def detach(self) -> "PRISMEncoderState":
        return PRISMEncoderState(
            ssm=[state.detach() for state in self.ssm],
            hpd=(None if self.hpd is None else [state.detach() for state in self.hpd]),
        )


@dataclass
class PRISMEncoderOutput:
    reference_signal: Tensor
    pooled: Tensor
    fast_latents: List[Tensor]
    ungated_fast_latents: List[Tensor]
    pre_norm_fast_latents: List[Tensor]
    scalp_bands: List[Tensor]
    observabilities: List[Tensor]
    mode_masks: List[Tensor]
    band_time_masks: List[Tensor]
    wavelet: WaveletOutput
    spatial_projections: List[SpatialProjectionOutput]
    hpd: Optional[MultiBandHPDOutput]
    cross_scale_tokens: Optional[Tensor]
    cross_scale_token_mask: Optional[Tensor]
    state: PRISMEncoderState
    spatial_covariance: Optional[Tensor] = None

    @property
    def analytic_sensor_bands(self) -> List[Tensor]:
        return self.wavelet.analytic_bands


class PRISMEEGEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        spatial = config.spatial
        wavelet = config.wavelet
        ssm = config.ssm
        hpd = config.hpd

        self.reference_quotient = ReferenceQuotient(epsilon=spatial.coordinate_epsilon)
        self.scalp_basis = RealSphericalHarmonicBasis(
            max_degree=spatial.max_spherical_degree,
            num_modes=spatial.num_modes,
            epsilon=spatial.coordinate_epsilon,
        )
        self.spatial_projector = ScalpFieldProjector(
            self.scalp_basis,
            regularization=spatial.regularization,
            smoothness_power=spatial.smoothness_power,
            observability_threshold=spatial.observability_threshold,
            normalize_channel_mass=spatial.normalize_channel_mass,
            epsilon=spatial.coordinate_epsilon,
        )
        self.wavelet = AnalyticLiftingWavelet(
            levels=wavelet.levels,
            kernel_size=wavelet.kernel_size,
            reference_sampling_rate_hz=wavelet.reference_sampling_rate_hz,
            learnable=wavelet.learnable,
            demodulate_to_baseband=wavelet.demodulate_to_baseband,
            correct_detail_aliasing=wavelet.correct_detail_aliasing,
        )
        num_bands = wavelet.levels + 1
        self.fast_backbone = MultiBandSSM(
            num_bands=num_bands,
            num_modes=spatial.num_modes,
            model_dim=ssm.model_dim,
            state_dim=ssm.state_dim,
            num_layers=ssm.num_layers,
            spatial_rank=ssm.spatial_rank,
            dropout=ssm.dropout,
            min_decay=ssm.min_decay,
            max_pole_hz=ssm.max_pole_hz,
            residual_scale=ssm.residual_scale,
            rms_scaled_residual=ssm.rms_scaled_residual,
            learnable_residual_gain=ssm.learnable_residual_gain,
            gradient_checkpointing=ssm.gradient_checkpointing,
            local_amplitude_modulation=ssm.local_amplitude_modulation,
            shared_low_frequency_bands=ssm.shared_low_frequency_bands,
            adjacent_band_mixing=ssm.adjacent_band_mixing,
            adjacent_band_mixing_rank=ssm.adjacent_band_mixing_rank,
            adjacent_band_mixing_scale=ssm.adjacent_band_mixing_scale,
            adjacent_band_mixing_depth=ssm.adjacent_band_mixing_depth,
            eigenvalues=self.scalp_basis.eigenvalues,
        )
        if ssm.shared_private:
            from .coupled import SharedPrivateBackbone

            self.fast_backbone = SharedPrivateBackbone(
                self.fast_backbone, rank=ssm.coupling_rank, scale=ssm.coupling_scale,
                energy=ssm.coupling_energy,
            )

        self.hpd_module: Optional[MultiBandHPD]
        if hpd.enabled:
            self.hpd_module = MultiBandHPD(
                num_bands=num_bands,
                rank=hpd.rank,
                update_rate_hz=hpd.update_rate_hz,
                time_constant_seconds=hpd.time_constant_seconds,
                epsilon=hpd.epsilon,
                shrinkage=hpd.shrinkage,
                slow_dim=hpd.slow_dim,
            )
        else:
            self.hpd_module = None

        pooled_input = num_bands * ssm.model_dim
        self.slow_gates = nn.ModuleList()
        # The readout layout is fixed at construction, including for legacy
        # experiments which detach the tracker and gates after initialization.
        self._has_slow_pool = hpd.enabled or hpd.legacy_slow_pool
        if self._has_slow_pool:
            pooled_input += num_bands * hpd.slow_dim
            for _ in range(num_bands):
                gate = nn.Linear(hpd.slow_dim, ssm.model_dim)
                nn.init.zeros_(gate.weight)
                nn.init.zeros_(gate.bias)
                self.slow_gates.append(gate)
        if config.log_amplitude_side_channel:
            pooled_input += 1
        grid = None
        if config.spatial_covariance:
            grid = self.scalp_basis(standard19_positions())
            pooled_input += num_bands * (len(grid) * (len(grid) + 1) // 2)
        self.register_buffer("covariance_basis", grid, persistent=False)
        self.pooling_head = nn.Sequential(
            nn.Linear(pooled_input, config.pooled_dim),
            nn.GELU(),
            nn.LayerNorm(config.pooled_dim),
        )
        self.cross_scale_mixer: Optional[DualPathCrossScaleMixer]
        if config.cross_scale.enabled:
            self.cross_scale_mixer = DualPathCrossScaleMixer(
                config.cross_scale,
                num_bands=num_bands,
                num_modes=spatial.num_modes,
                model_dim=ssm.model_dim,
                pooled_dim=config.pooled_dim,
            )
            self.cross_scale_pool_logit = nn.Parameter(torch.zeros(()))
            self.cross_scale_pool_norm = nn.LayerNorm(config.pooled_dim)
        else:
            self.cross_scale_mixer = None
            self.register_parameter("cross_scale_pool_logit", None)
            self.cross_scale_pool_norm = None

    @staticmethod
    def _sampling_rates(batch: Any, signal: Tensor) -> Tensor:
        rates = _field(batch, "sampling_rates_hz")
        if rates is None:
            rates = _field(batch, "sampling_rate_hz")
        if rates is not None:
            rates = torch.as_tensor(rates, device=signal.device, dtype=torch.float32)
            if rates.ndim == 0:
                rates = rates.expand(signal.shape[0])

        timestamps = _field(batch, "timestamps")
        missing = rates is None or not bool(torch.isfinite(rates).all())
        if missing:
            if timestamps is None or timestamps.shape[-1] < 2:
                raise ValueError(
                    "finite sampling_rates_hz or physical timestamps are required"
                )
            time_mask = _field(batch, "time_mask")
            inferred_values = []
            for index in range(timestamps.shape[0]):
                values = timestamps[index]
                if time_mask is not None:
                    values = values[time_mask[index]]
                if values.numel() < 2:
                    raise ValueError("at least two valid timestamps are required")
                inferred_values.append((values[1:] - values[:-1]).median().reciprocal())
            inferred = torch.stack(inferred_values)
            rates = (
                inferred
                if rates is None
                else torch.where(torch.isfinite(rates), rates, inferred)
            )
        if rates.shape != (signal.shape[0],):
            raise ValueError("sampling_rates_hz must contain one value per sample")
        return rates

    @staticmethod
    def _downsample_time_mask(time_mask: Tensor, length: int) -> Tensor:
        return (
            F.interpolate(
                time_mask.float().unsqueeze(1),
                size=length,
                mode="nearest",
            )
            .squeeze(1)
            .bool()
        )

    @staticmethod
    def _causal_hold_slow(
        slow: Tensor,
        sample_indices: Tensor,
        length: int,
    ) -> tuple[Tensor, Tensor]:
        """Align completed HPD blocks without exposing the next slow state."""

        if slow.ndim != 3:
            raise ValueError("slow HPD embeddings must have shape [batch, time, dim]")
        if sample_indices.ndim != 1 or sample_indices.shape[0] != slow.shape[1]:
            raise ValueError("HPD sample_indices must match the slow time dimension")
        if length < 1:
            raise ValueError("fast latent time dimension must be non-empty")
        sample_indices = sample_indices.to(device=slow.device, dtype=torch.long)
        if bool((sample_indices < 0).any()) or bool(
            (sample_indices[1:] <= sample_indices[:-1]).any()
        ):
            raise ValueError("HPD sample_indices must be non-negative and increasing")
        if int(sample_indices[-1]) >= length:
            raise ValueError("HPD sample_indices must lie inside the fast time axis")

        positions = torch.arange(length, device=slow.device)
        source = torch.searchsorted(sample_indices, positions, right=True) - 1
        available = source >= 0
        source = source.clamp_min(0)
        aligned = slow.index_select(1, source)
        aligned = aligned * available[None, :, None].to(aligned.dtype)
        return aligned, available

    def _apply_slow_gates(
        self,
        fast_latents: List[Tensor],
        pre_norm_fast_latents: List[Tensor],
        hpd_output: MultiBandHPDOutput,
        band_time_masks: List[Tensor],
        fusion_weight: Tensor,
    ) -> tuple[List[Tensor], List[Tensor], List[Tensor]]:
        """Apply the optional slow branch used by earlier profiles."""
        slow_pooled: List[Tensor] = []
        gated_latents: List[Tensor] = []
        pre_norm_gated_latents: List[Tensor] = []
        for band_index, (latent, pre_norm_latent, slow, gate_layer) in enumerate(
            zip(
                fast_latents,
                pre_norm_fast_latents,
                hpd_output.slow_embeddings,
                self.slow_gates,
            )
        ):
            band_hpd = hpd_output.bands[band_index]
            slow_aligned, slow_available = self._causal_hold_slow(
                slow,
                band_hpd.sample_indices,
                latent.shape[-1],
            )
            gate = 0.5 + torch.sigmoid(gate_layer(slow_aligned))
            gate = 1.0 + fusion_weight * (gate - 1.0)
            gate = gate.permute(0, 2, 1).unsqueeze(1)
            gate = torch.where(
                slow_available[None, None, None, :],
                gate,
                torch.ones_like(gate),
            )
            gated_latents.append(latent * gate)
            pre_norm_gated_latents.append(pre_norm_latent * gate)
            sample_indices = band_hpd.sample_indices
            slow_weight = band_time_masks[band_index][:, sample_indices].to(
                slow.dtype
            ) * band_hpd.valid_fraction.to(slow.dtype)
            slow_pooled.append(
                (slow * slow_weight.unsqueeze(-1)).sum(dim=1)
                / slow_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
            )
        return gated_latents, pre_norm_gated_latents, slow_pooled

    @staticmethod
    def _fill_true_missing_values(
        signal: Tensor,
        observation_mask: Optional[Tensor],
        time_mask: Tensor,
        protected_pretraining_mask: Optional[Tensor],
    ) -> Tensor:
        """Linear interpolation for acquisition gaps, never for SSL masks."""

        if observation_mask is None:
            return signal
        output = signal.clone()
        steps = signal.shape[-1]
        all_indices = torch.arange(steps, device=signal.device)
        protected = (
            torch.zeros(
                signal.shape[0],
                steps,
                dtype=torch.bool,
                device=signal.device,
            )
            if protected_pretraining_mask is None
            else protected_pretraining_mask
        )
        for batch_index in range(signal.shape[0]):
            for channel_index in range(signal.shape[1]):
                valid = (
                    observation_mask[batch_index, channel_index]
                    & time_mask[batch_index]
                )
                fill = time_mask[batch_index] & ~valid & ~protected[batch_index]
                if not bool(fill.any()):
                    continue
                valid_indices = all_indices[valid]
                if valid_indices.numel() == 0:
                    continue
                valid_values = signal[batch_index, channel_index, valid]
                if valid_indices.numel() == 1:
                    output[batch_index, channel_index, fill] = valid_values[0]
                    continue
                right_position = torch.searchsorted(valid_indices, all_indices)
                right_position = right_position.clamp(max=valid_indices.numel() - 1)
                left_position = (right_position - 1).clamp(min=0)
                left_index = valid_indices[left_position]
                right_index = valid_indices[right_position]
                left_value = valid_values[left_position]
                right_value = valid_values[right_position]
                fraction = (all_indices - left_index).float() / (
                    right_index - left_index
                ).clamp_min(1).float()
                interpolated = left_value + fraction * (right_value - left_value)
                output[batch_index, channel_index, fill] = interpolated[fill]
        return output

    def _pool_fast_band(
        self,
        latent: Tensor,
        observability: Tensor,
        time_mask: Tensor,
    ) -> Tensor:
        """Pool one complex band without discarding phase and dispersion.

        A plain mean of ``abs(latent)`` is nearly constant after the backbone's
        normalization layers.  Mix signed complex means with magnitude moments
        so different EEG segments remain distinguishable while preserving the
        historical ``model_dim`` output shape used by existing checkpoints.
        """

        weight = observability[:, :, None, None] * time_mask[:, None, None, :].to(
            observability.dtype
        )
        denominator = weight.sum(dim=(1, 3)).clamp_min(1e-6)
        complex_mean = (latent * weight).sum(dim=(1, 3)) / denominator
        magnitude = latent.abs()
        magnitude_mean = (magnitude * weight).sum(dim=(1, 3)) / denominator
        magnitude_variance = (
            (magnitude - magnitude_mean[:, None, :, None]).square() * weight
        ).sum(dim=(1, 3)) / denominator

        statistics = torch.stack(
            (
                torch.asinh(complex_mean.real),
                torch.asinh(complex_mean.imag),
                torch.log1p(magnitude_mean),
                torch.log1p(torch.sqrt(magnitude_variance.clamp_min(1e-12))),
            ),
            dim=1,
        )
        # Equalize the four statistic families before a fixed full-rank mix.
        # No new parameters are introduced, so legacy checkpoint shapes remain
        # loadable during the mechanism -> core_ssl transition.
        statistics = F.layer_norm(statistics, (statistics.shape[-1],))
        coefficients = statistics.new_tensor((1.0, 0.75, 0.5, 0.25))
        coefficients = coefficients / coefficients.square().sum().sqrt()
        return torch.einsum("k,bkd->bd", coefficients, statistics)

    @staticmethod
    def _fallback_slow_pool(fast_summary: Tensor, slow_dim: int) -> Tensor:
        """Fill a disabled HPD slot with content-dependent fast features."""

        if fast_summary.ndim != 2:
            raise ValueError("fast_summary must have shape [batch, feature]")
        return F.adaptive_avg_pool1d(fast_summary.unsqueeze(1), slow_dim).squeeze(1)

    @staticmethod
    def _canonical_observation_operator(
        observation_matrix: Optional[Tensor],
        channel_weights: Tensor,
        already_differential: Tensor,
        physical_electrodes: int,
    ) -> Tensor:
        with torch.autocast(
            device_type=channel_weights.device.type,
            enabled=False,
        ):
            channel_weights = channel_weights.float()
            batch, channels = channel_weights.shape
            if observation_matrix is None:
                if physical_electrodes != channels:
                    raise ValueError(
                        "observation_matrix is required for non-square montages"
                    )
                observation_matrix = torch.eye(
                    channels,
                    dtype=channel_weights.dtype,
                    device=channel_weights.device,
                ).expand(batch, -1, -1)
            else:
                observation_matrix = observation_matrix.float()
            normalized = channel_weights / channel_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(1e-6)
            identity = torch.eye(
                channels,
                dtype=channel_weights.dtype,
                device=channel_weights.device,
            ).expand(batch, -1, -1)
            quotient = (
                identity
                - torch.ones(
                    batch,
                    channels,
                    1,
                    dtype=channel_weights.dtype,
                    device=channel_weights.device,
                )
                * normalized[:, None, :]
            )
            quotient_operator = quotient @ observation_matrix
            return torch.where(
                already_differential[:, None, None],
                observation_matrix,
                quotient_operator,
            )

    def forward(
        self,
        batch: Any,
        state: Optional[PRISMEncoderState] = None,
        compute_hpd: bool = True,
    ) -> PRISMEncoderOutput:
        signal = _field(batch, "signal")
        if signal is None:
            signal = _field(batch, "eeg")
        if signal is None or signal.ndim != 3:
            raise ValueError("batch must contain signal [batch, channel, time]")
        if not signal.is_floating_point():
            raise TypeError("EEG signal must use a real floating-point dtype")
        # Spectral operators and model weights use FP32. Normalize input
        # precision here so the amplitude side channel cannot promote pooling
        # back to FP64 when a provider supplies NumPy-style double data.
        signal = signal.float()
        positions = _field(batch, "electrode_positions")
        if positions is None:
            positions = _field(batch, "channel_positions")
        if positions is None:
            positions = _field(batch, "coordinates")
        if positions is None:
            raise ValueError("electrode coordinates are required for scalp modelling")

        batch_size, channels, steps = signal.shape
        channel_mask = _field(
            batch,
            "channel_mask",
            torch.ones(batch_size, channels, dtype=torch.bool, device=signal.device),
        )
        position_mask = _field(batch, "electrode_position_mask")
        if position_mask is None:
            position_mask = _field(
                batch,
                "position_mask",
                torch.isfinite(positions).all(dim=-1),
            )
        if bool((position_mask.sum(dim=-1) < 2).any()):
            raise ValueError(
                "each sample needs at least two valid positioned electrodes"
            )
        time_mask = _field(
            batch,
            "time_mask",
            torch.ones(batch_size, steps, dtype=torch.bool, device=signal.device),
        )
        core_mask = _field(batch, "core_mask", time_mask)
        if bool((core_mask & ~time_mask).any()):
            raise ValueError("core_mask must lie inside time_mask")
        already_differential = _field(
            batch,
            "already_differential",
            torch.zeros(batch_size, dtype=torch.bool, device=signal.device),
        )
        observation_matrix = _field(batch, "observation_matrix")
        observation_mask = _field(batch, "observation_mask")
        acquisition_observation_mask = _field(
            batch,
            "acquisition_observation_mask",
            observation_mask,
        )
        pretraining_masked_time = _field(batch, "pretraining_masked_time")
        pretraining_corruption_time = _field(
            batch,
            "pretraining_corruption_time",
            pretraining_masked_time,
        )

        signal = self._fill_true_missing_values(
            signal,
            observation_mask=observation_mask,
            time_mask=time_mask,
            protected_pretraining_mask=pretraining_corruption_time,
        )
        signal = signal * time_mask[:, None, :].to(signal.dtype)
        channel_reliability = channel_mask.to(signal.dtype)
        if acquisition_observation_mask is not None:
            reliability_mask = acquisition_observation_mask
            observed = (reliability_mask & core_mask[:, None, :]).float().sum(dim=-1)
            possible = core_mask.sum(dim=-1, keepdim=True).clamp_min(1)
            channel_reliability = channel_reliability * observed / possible
        quotient = self.reference_quotient(
            signal,
            channel_weights=channel_reliability,
            already_differential=already_differential,
        )
        canonical_observation_matrix = self._canonical_observation_operator(
            observation_matrix,
            channel_weights=channel_reliability,
            already_differential=already_differential,
            physical_electrodes=positions.shape[-2],
        )
        sampling_rates = self._sampling_rates(batch, quotient)
        timestamps = _field(batch, "timestamps")
        start_times = None if timestamps is None else timestamps[:, 0]
        wavelet_output = self.wavelet(
            quotient,
            sampling_rates_hz=sampling_rates,
            start_times_seconds=start_times,
        )
        if pretraining_corruption_time is not None:
            # Raw targets were removed before analysis. Masking the corresponding
            # complex coefficients again prevents a prediction head from copying
            # the contextual Hilbert/wavelet value at the target location.
            masked_bands = []
            for band in wavelet_output.bands:
                band_mask = self._downsample_time_mask(
                    pretraining_corruption_time,
                    band.analytic.shape[-1],
                )
                masked_bands.append(
                    replace(
                        band,
                        real=band.real.masked_fill(band_mask[:, None, :], 0.0),
                        analytic=band.analytic.masked_fill(band_mask[:, None, :], 0.0),
                    )
                )
            wavelet_output = WaveletOutput(
                bands=masked_bands,
                decomposition=wavelet_output.decomposition,
            )

        target_time_mask = core_mask
        if acquisition_observation_mask is not None:
            valid_observations = (
                acquisition_observation_mask
                & channel_mask[:, :, None]
                & time_mask[:, None, :]
            ).sum(dim=1)
            possible_observations = channel_mask.sum(dim=1, keepdim=True).clamp_min(1)
            observed_fraction = valid_observations / possible_observations
            target_time_mask = target_time_mask & (
                observed_fraction >= self.config.spatial.min_observed_channel_fraction
            )

        visible_time_mask = time_mask.clone()
        if observation_mask is not None:
            current_valid_observations = (
                observation_mask & channel_mask[:, :, None] & time_mask[:, None, :]
            ).sum(dim=1)
            current_possible_observations = channel_mask.sum(
                dim=1, keepdim=True
            ).clamp_min(1)
            current_observed_fraction = (
                current_valid_observations / current_possible_observations
            )
            visible_time_mask = visible_time_mask & (
                current_observed_fraction
                >= self.config.spatial.min_observed_channel_fraction
            )
        if pretraining_corruption_time is not None:
            visible_time_mask = visible_time_mask & ~pretraining_corruption_time

        projections: List[SpatialProjectionOutput] = []
        scalp_bands, observabilities, mode_masks = [], [], []
        band_time_masks, visible_band_masks = [], []
        spatial_channel_mask = channel_reliability
        for band in wavelet_output.bands:
            projection = self.spatial_projector(
                band.analytic,
                positions=positions,
                channel_mask=spatial_channel_mask,
                position_mask=position_mask,
                observation_matrix=canonical_observation_matrix,
            )
            reliability = projection.observability.sqrt().unsqueeze(-1)
            scalp = projection.coefficients * reliability
            scalp_bands.append(scalp)
            observabilities.append(projection.observability)
            mode_masks.append(projection.mode_mask)
            band_time_masks.append(
                self._downsample_time_mask(target_time_mask, scalp.shape[-1])
            )
            visible_band_masks.append(
                self._downsample_time_mask(visible_time_mask, scalp.shape[-1])
            )
            projections.append(projection)

        old_hpd_states = None if state is None else state.hpd
        hpd_output = None
        if self.hpd_module is not None and compute_hpd:
            hpd_output = self.hpd_module(
                scalp_bands,
                time_steps=wavelet_output.time_steps,
                states=old_hpd_states,
                validity_masks=visible_band_masks,
            )

        old_ssm_states = None if state is None else state.ssm
        fast_latents, pre_norm_fast_latents, new_ssm_states = self.fast_backbone(
            scalp_bands,
            time_steps=wavelet_output.time_steps,
            states=old_ssm_states,
        )

        gated_latents = fast_latents
        pre_norm_gated_latents = pre_norm_fast_latents
        if hpd_output is not None:
            fusion_weight = self.hpd_module.fusion_weight.clamp(0.0, 1.0)
            gated_latents, pre_norm_gated_latents, slow_pooled = self._apply_slow_gates(
                fast_latents, pre_norm_fast_latents, hpd_output, band_time_masks, fusion_weight
            )

        cross_scale_output: Optional[CrossScaleOutput] = None
        if self.cross_scale_mixer is not None:
            sensor_positions = _field(batch, "channel_positions")
            if sensor_positions is None:
                if positions.shape[1] != channels:
                    raise ValueError(
                        "PRISM-X needs observed-channel coordinates for a "
                        "non-square measurement operator"
                    )
                sensor_positions = positions
            if sensor_positions.shape != (batch_size, channels, 3):
                raise ValueError(
                    "channel_positions must align with the observed EEG channels"
                )
            cross_scale_output = self.cross_scale_mixer(
                signal=quotient,
                channel_positions=sensor_positions,
                channel_mask=channel_mask,
                time_mask=core_mask,
                observation_mask=observation_mask,
                latents=gated_latents,
                pre_norm_latents=pre_norm_gated_latents,
                observabilities=observabilities,
                band_time_masks=band_time_masks,
            )
            gated_latents = cross_scale_output.latents
            pre_norm_gated_latents = cross_scale_output.pre_norm_latents

        # Both statistics use the same visible core, excluding context, padding
        # and the student's corruption guard on each native wavelet clock.
        readout_masks = [
            core & visible for core, visible in zip(band_time_masks, visible_band_masks)
        ]
        relations = None
        if self.config.ssm.late_fusion:
            from .late_fusion import late_band_statistics

            relations = late_band_statistics(
                pre_norm_gated_latents, observabilities,
                readout_masks,
                self.fast_backbone.strides,
            )

        pooled_parts = []
        for band_index, (latent, observability, mask) in enumerate(
            zip(gated_latents, observabilities, band_time_masks, strict=True)
        ):
            fast_summary = self._pool_fast_band(latent, observability, mask)
            if relations is not None:
                fast_summary = fast_summary + relations[band_index]
            pooled_parts.append(fast_summary)
            if self._has_slow_pool:
                # Older checkpoints interleave a slow slot after each band,
                # even when the tracker is temporarily disabled.
                summary = self._fallback_slow_pool(fast_summary, self.config.hpd.slow_dim)
                if hpd_output is not None:
                    slow = slow_pooled[band_index]
                    summary = torch.lerp(summary.to(slow.dtype), slow, fusion_weight)
                pooled_parts.append(summary)

        if self.config.log_amplitude_side_channel:
            amplitude_scale = _field(batch, "amplitude_scales")
            if amplitude_scale is None:
                inferred_values = []
                for batch_index in range(batch_size):
                    visible = (
                        channel_mask[batch_index, :, None]
                        & core_mask[batch_index, None, :]
                    )
                    if observation_mask is not None:
                        visible = visible & observation_mask[batch_index]
                    values = signal[batch_index].abs()[visible]
                    if values.numel() == 0:
                        raise ValueError(
                            "amplitude side channel needs visible core EEG values"
                        )
                    inferred_values.append(values.median())
                amplitude_scale = torch.stack(inferred_values)
            amplitude_scale = torch.as_tensor(
                amplitude_scale, dtype=signal.dtype, device=signal.device
            )
            inferred_values = []
            for batch_index in range(batch_size):
                visible = (
                    channel_mask[batch_index, :, None] & core_mask[batch_index, None, :]
                )
                if observation_mask is not None:
                    visible = visible & observation_mask[batch_index]
                values = signal[batch_index].abs()[visible]
                if values.numel() == 0:
                    raise ValueError(
                        "amplitude side channel needs visible core EEG values"
                    )
                inferred_values.append(values.median())
            inferred = torch.stack(inferred_values)
            amplitude_scale = torch.where(
                torch.isfinite(amplitude_scale),
                amplitude_scale,
                inferred,
            )
            pooled_parts.append(
                torch.log(amplitude_scale.clamp_min(1e-6)).unsqueeze(-1)
            )
        spatial_covariance = None
        if self.covariance_basis is not None:
            spatial_covariance = spatial_log_covariance(
                pre_norm_gated_latents, readout_masks, self.covariance_basis
            )
            pooled_parts.append(spatial_covariance)
        pooled = self.pooling_head(torch.cat(pooled_parts, dim=-1))
        if cross_scale_output is not None:
            assert self.cross_scale_pool_logit is not None
            assert self.cross_scale_pool_norm is not None
            cross_scale_weight = torch.sigmoid(self.cross_scale_pool_logit)
            pooled = self.cross_scale_pool_norm(
                torch.lerp(pooled, cross_scale_output.pooled, cross_scale_weight)
            )

        new_hpd_states = None if hpd_output is None else hpd_output.states
        output_state = PRISMEncoderState(new_ssm_states, new_hpd_states)
        return PRISMEncoderOutput(
            reference_signal=quotient,
            pooled=pooled,
            fast_latents=gated_latents,
            ungated_fast_latents=fast_latents,
            pre_norm_fast_latents=pre_norm_gated_latents,
            scalp_bands=scalp_bands,
            observabilities=observabilities,
            mode_masks=mode_masks,
            band_time_masks=band_time_masks,
            wavelet=wavelet_output,
            spatial_projections=projections,
            hpd=hpd_output,
            cross_scale_tokens=(
                None if cross_scale_output is None else cross_scale_output.tokens
            ),
            cross_scale_token_mask=(
                None if cross_scale_output is None else cross_scale_output.token_mask
            ),
            state=output_state,
            spatial_covariance=spatial_covariance,
        )

"""Single source of truth for every PRISM-EEG experiment setting.

The project intentionally does not use scattered YAML files.  Edit this file,
or call ``get_config(profile=...)`` and override fields in Python.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping
import json


def _require_bool(name: str, value: Any) -> None:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")


def _require_choice(name: str, value: Any, choices: set[str]) -> None:
    if not isinstance(value, str) or value not in choices:
        options = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of: {options}")


def _require_nonempty_text(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_optional_text(name: str, value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if value and not value.strip():
        raise ValueError(f"{name} cannot contain only whitespace")


def _finite_real(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _positive(name: str, value: Any) -> float:
    result = _finite_real(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative(name: str, value: Any) -> float:
    result = _finite_real(name, value)
    if result < 0:
        raise ValueError(f"{name} cannot be negative")
    return result


def _probability(
    name: str,
    value: Any,
    *,
    allow_zero: bool = True,
    allow_one: bool = True,
) -> float:
    result = _finite_real(name, value)
    lower_ok = result >= 0 if allow_zero else result > 0
    upper_ok = result <= 1 if allow_one else result < 1
    if not lower_ok or not upper_ok:
        left = "[" if allow_zero else "("
        right = "]" if allow_one else ")"
        raise ValueError(f"{name} must lie in {left}0, 1{right}")
    return result


def _integer(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        qualifier = "positive" if minimum == 1 else f"at least {minimum}"
        raise ValueError(f"{name} must be {qualifier}")
    return result


def _finite_sequence(
    name: str,
    values: Any,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a non-empty numeric sequence")
    if not values:
        raise ValueError(f"{name} cannot be empty")
    validator = _positive if positive else _nonnegative if nonnegative else _finite_real
    return tuple(
        validator(f"{name}[{index}]", value) for index, value in enumerate(values)
    )


@dataclass
class RuntimeConfig:
    seed: int = 2026
    device: str = "auto"
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"
    deterministic: bool = False
    num_workers: int = 8
    pin_memory: bool = True
    distributed: bool = False
    local_rank: int = 0
    log_every_steps: int = 50
    save_every_steps: int = 5_000
    output_dir: str = "Checkpoints/pretraining"


@dataclass
class DataConfig:
    # Intentionally empty until a real, leakage-audited manifest is connected.
    dataset_root: str = ""
    manifest_path: str = ""
    downstream_manifest_path: str = ""
    # All real pretraining adapters use a 10 s supervised core plus 1 s halo
    # on each side. Keep this default aligned with their 12 s input window.
    chunk_seconds: float = 10.0
    native_sampling_rate: bool = True
    baseline_sampling_rate_hz: float = 200.0
    min_sampling_rate_hz: float = 100.0
    max_sampling_rate_hz: float = 1_000.0
    min_channels: int = 4
    max_channels: int = 256
    physical_unit: str = "uV"
    robust_scale_quantile: float = 0.5
    dataset_sampling_exponent: float = 0.5
    split_unit: Literal["subject", "recording"] = "subject"
    strict_leakage_checks: bool = True
    allow_within_subject_recording_split: bool = False
    require_global_subject_ids: bool = True
    require_content_checksums: bool = True
    verify_content_checksums: bool = True


@dataclass
class SpatialConfig:
    # l=1,...,4 gives 3+5+7+9 = 24 non-constant spherical modes.
    max_spherical_degree: int = 4
    num_modes: int = 24
    # Mean-normalized residual; calibrated to the legacy 1e-2 summed
    # objective on the standard 19-channel montage.
    regularization: float = 1e-2 / 19.0
    smoothness_power: float = 1.0
    observability_threshold: float = 0.05
    min_observed_channel_fraction: float = 0.5
    normalize_channel_mass: bool = True
    coordinate_epsilon: float = 1e-6


@dataclass
class WaveletConfig:
    levels: int = 4
    kernel_size: int = 5
    reference_sampling_rate_hz: float = 200.0
    learnable: bool = True
    initial_freeze_steps: int = 5_000
    learning_rate_scale: float = 0.2
    demodulate_to_baseband: bool = True
    numerical_pr_tolerance: float = 1e-5
    correct_detail_aliasing: bool = False


@dataclass
class SSMConfig:
    model_dim: int = 32
    state_dim: int = 16
    num_layers: int = 6
    spatial_rank: int = 4
    dropout: float = 0.1
    min_decay: float = 1e-3
    max_pole_hz: float = 100.0
    residual_scale: float = 0.5
    gradient_checkpointing: bool = False
    local_amplitude_modulation: bool = False
    # Adjacent lowest-frequency bands can share one rate-conditioned SSM.
    # Their recurrent states remain separate in the forward pass.
    shared_low_frequency_bands: int = 1
    # Optional tokenizer-free communication between adjacent continuous bands.
    # A zero-initialized low-rank complex residual keeps legacy checkpoints an
    # exact functional starting point when the mixer is introduced.
    adjacent_band_mixing: bool = False
    adjacent_band_mixing_rank: int = 8
    adjacent_band_mixing_scale: float = 0.25
    adjacent_band_mixing_depth: int = 1
    # A zero rank keeps shared/private dynamics without cross-band state.
    shared_private: bool = False
    coupling_rank: int = 0
    coupling_scale: float = 0.10
    coupling_energy: bool = False
    late_fusion: bool = False
    # Independently control input RMS restoration and a trainable block gain.
    rms_scaled_residual: bool = False
    learnable_residual_gain: bool = False


# Original checkpoints and encoder exports predate these settings. Keep their
# exact model configuration when the experiment is disabled.
_LEGACY_SSM_DEFAULTS = {
    "shared_private": False,
    "coupling_rank": 0,
    "coupling_scale": 0.10,
}


@dataclass
class HPDConfig:
    enabled: bool = True
    rank: int = 8
    update_rate_hz: float = 4.0
    time_constant_seconds: float = 2.0
    epsilon: float = 1e-4
    shrinkage: float = 0.05
    slow_dim: int = 64
    # The current FFT-Hilbert front-end is offline/non-causal.  Only h=0
    # masked-state reconstruction is leakage-safe. Positive horizons stay
    # disabled until a separate causal front-end and external future chunks exist.
    prediction_horizons_seconds: List[float] = field(default_factory=lambda: [0.0])
    # Historical core_ssl exports kept gates and a fallback slow vector
    # even when the tracker was absent. New encoders omit both.
    legacy_slow_pool: bool = False


@dataclass
class CrossScaleConfig:
    """Dual-path sensor/spectral token fusion used by PRISM-X."""

    enabled: bool = False
    token_dim: int = 96
    num_heads: int = 4
    num_layers: int = 2
    num_time_tokens: int = 24
    feedforward_multiplier: int = 2
    num_pool_queries: int = 4
    dropout: float = 0.1
    morphology_kernel_size: int = 7
    modulation_scale: float = 0.25


@dataclass
class ModelConfig:
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    wavelet: WaveletConfig = field(default_factory=WaveletConfig)
    ssm: SSMConfig = field(default_factory=SSMConfig)
    hpd: HPDConfig = field(default_factory=HPDConfig)
    cross_scale: CrossScaleConfig = field(default_factory=CrossScaleConfig)
    log_amplitude_side_channel: bool = True
    pooled_dim: int = 256
    downstream_num_classes: int = 2
    spatial_covariance: bool = False


@dataclass
class AugmentationConfig:
    time_mask_ratio_min: float = 0.40
    time_mask_ratio_max: float = 0.60
    time_mask_span_seconds: List[float] = field(
        default_factory=lambda: [0.10, 0.50, 2.0, 5.0]
    )
    channel_drop_ratio_min: float = 0.10
    channel_drop_ratio_max: float = 0.30
    spatial_cluster_dropout: bool = True
    random_rereference_probability: float = 0.5
    gain_jitter_std: float = 0.05
    sensor_noise_std: float = 0.01
    time_shift_seconds: float = 0.25
    post_transform_mask_guard_seconds: float = 0.25


@dataclass
class LossConfig:
    latent_weight: float = 1.0
    analytic_weight: float = 0.5
    view_weight: float = 0.2
    pooled_view_weight: float = 1.0
    hpd_weight: float = 0.2
    # Stable eigendecomposition-free HPD supervision for the fast backbone.
    hpd_fast_weight: float = 0.2
    # Decimated lifting + finite-chunk FFT Hilbert is not exactly shift
    # equivariant. Keep this experimental loss disabled in strict runs.
    equivariance_weight: float = 0.0
    phase_weight: float = 0.5
    variance_floor: float = 1.0
    covariance_weight: float = 0.04
    hpd_warmup_steps: int = 20_000
    # None preserves the original behavior where loss and fusion share a ramp.
    hpd_fusion_warmup_steps: int | None = None
    latent_horizons_seconds: List[float] = field(default_factory=lambda: [0.0])
    # Values above one enable the training-only residual complex MLP head.
    latent_predictor_hidden_multiplier: int = 1
    # Bidirectional, phase-equivariant context is also training-head only.
    latent_predictor_context_layers: int = 0
    # The normalized representation is retained for legacy checkpoints.  The
    # pre-norm target preserves temporal envelopes and relative mode energy.
    latent_target_source: Literal["normalized", "pre_norm", "scalp_envelope"] = (
        "normalized"
    )
    latent_normalization_scope: Literal["token", "band"] = "token"
    # Remove the unobservable common complex phase at each mode/time token.
    latent_phase_invariant: bool = False
    latent_envelope_seconds: float = 1.0
    # Optional scale-space objective. An empty list preserves the historical
    # single-envelope behavior for checkpoint compatibility.
    latent_envelope_scales_seconds: List[float] = field(default_factory=list)
    # Match continuous EMA-teacher moments across distant windows from the same
    # recording. This remains disabled for historical checkpoint compatibility.
    recording_context_weight: float = 0.0
    recording_context_mean_weight: float = 1.0
    recording_context_centered_weight: float = 0.0
    recording_context_variability_weight: float = 1.0
    recording_context_contrastive_weight: float = 0.0
    recording_context_temperature: float = 0.1
    # Waveform-anchored recording supervision. Unlike pooled recording context,
    # this matches continuous envelope statistics predicted at masked samples.
    recording_event_weight: float = 0.0
    recording_event_mean_weight: float = 1.0
    recording_event_variability_weight: float = 1.0
    recording_event_window_weight: float = 0.0
    recording_event_spatial_modewise: bool = False
    recording_event_sustained_weight: float = 1.0
    recording_event_dispersion_weight: float = 1.0
    recording_event_upper_tail_weight: float = 1.0
    recording_event_tail_threshold_std: float = 1.0
    recording_event_tail_temperature: float = 0.25
    # Directly reserve pooled coordinates for continuous, label-free EEG
    # physiology summaries derived from the clean teacher waveform.
    physiology_weight: float = 0.0
    physiology_tail_threshold_std: float = 1.0
    physiology_tail_temperature: float = 0.25
    # Preserve pathology-relevant spectral profiles directly in pre-norm
    # temporal latents at masked samples, without constraining pooled geometry.
    cross_band_weight: float = 0.0
    cross_band_power_weight: float = 1.0
    cross_band_variability_weight: float = 1.0
    cross_band_event_weight: float = 1.0
    cross_band_tail_threshold_std: float = 1.0
    cross_band_tail_temperature: float = 0.25
    epsilon: float = 1e-6


@dataclass
class OptimizerConfig:
    name: Literal["adamw"] = "adamw"
    learning_rate: float = 2e-4
    linear_probe_learning_rate: float = 1e-3
    adapter_learning_rate: float = 1e-4
    full_finetune_learning_rate: float = 2e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_fraction: float = 0.05
    min_learning_rate_ratio: float = 0.05
    gradient_clip_norm: float = 1.0


@dataclass
class TrainingConfig:
    stage: Literal[
        "mechanism",
        "core_ssl",
        "cross_montage_ssl",
        "montage_triplet_ssl",
        "montage_triplet_hard_negative_ssl",
        "montage_triplet_full_ssl",
        "full_ssl",
        "downstream",
    ] = "core_ssl"
    max_steps: int = 300_000
    batch_size_per_device: int = 4
    effective_global_batch_size: int = 32
    ema_momentum_start: float = 0.996
    ema_momentum_end: float = 0.9999
    carry_streaming_state: bool = False
    pretraining_windows_per_record: int = 1
    downstream_protocol: Literal["linear", "adapter", "full"] = "linear"
    downstream_epochs: int = 50


@dataclass
class Config:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def validate(self) -> None:
        runtime = self.runtime
        data = self.data
        model = self.model
        spatial = model.spatial
        wavelet = model.wavelet
        ssm = model.ssm
        hpd = model.hpd
        cross_scale = model.cross_scale
        augmentation = self.augmentation
        loss = self.loss
        optimizer = self.optimizer
        training = self.training

        _integer("runtime.seed", runtime.seed, minimum=0)
        _require_nonempty_text("runtime.device", runtime.device)
        _require_choice(
            "runtime.precision", runtime.precision, {"fp32", "bf16", "fp16"}
        )
        _require_bool("runtime.deterministic", runtime.deterministic)
        _integer("runtime.num_workers", runtime.num_workers, minimum=0)
        _require_bool("runtime.pin_memory", runtime.pin_memory)
        _require_bool("runtime.distributed", runtime.distributed)
        _integer("runtime.local_rank", runtime.local_rank, minimum=0)
        _integer("runtime.log_every_steps", runtime.log_every_steps, minimum=1)
        _integer("runtime.save_every_steps", runtime.save_every_steps, minimum=1)
        _require_nonempty_text("runtime.output_dir", runtime.output_dir)

        _require_optional_text("data.dataset_root", data.dataset_root)
        _require_optional_text("data.manifest_path", data.manifest_path)
        _require_optional_text(
            "data.downstream_manifest_path", data.downstream_manifest_path
        )
        _positive("data.chunk_seconds", data.chunk_seconds)
        _require_bool("data.native_sampling_rate", data.native_sampling_rate)
        baseline_rate = _positive(
            "data.baseline_sampling_rate_hz", data.baseline_sampling_rate_hz
        )
        minimum_rate = _positive("data.min_sampling_rate_hz", data.min_sampling_rate_hz)
        maximum_rate = _positive("data.max_sampling_rate_hz", data.max_sampling_rate_hz)
        if not minimum_rate <= baseline_rate <= maximum_rate:
            raise ValueError(
                "baseline_sampling_rate_hz must lie between the configured "
                "minimum and maximum sampling rates"
            )
        minimum_channels = _integer("data.min_channels", data.min_channels, minimum=1)
        maximum_channels = _integer("data.max_channels", data.max_channels, minimum=1)
        if minimum_channels > maximum_channels:
            raise ValueError("data channel-count bounds are reversed")
        _require_nonempty_text("data.physical_unit", data.physical_unit)
        _probability(
            "data.robust_scale_quantile",
            data.robust_scale_quantile,
            allow_zero=False,
            allow_one=False,
        )
        _nonnegative("data.dataset_sampling_exponent", data.dataset_sampling_exponent)
        _require_choice("data.split_unit", data.split_unit, {"subject", "recording"})
        _require_bool("data.strict_leakage_checks", data.strict_leakage_checks)
        _require_bool(
            "data.allow_within_subject_recording_split",
            data.allow_within_subject_recording_split,
        )
        _require_bool(
            "data.require_global_subject_ids", data.require_global_subject_ids
        )
        _require_bool("data.require_content_checksums", data.require_content_checksums)
        _require_bool("data.verify_content_checksums", data.verify_content_checksums)
        if data.strict_leakage_checks and not data.require_global_subject_ids:
            raise ValueError(
                "strict leakage mode requires require_global_subject_ids=True"
            )
        if data.strict_leakage_checks and not data.require_content_checksums:
            raise ValueError(
                "strict leakage mode requires require_content_checksums=True"
            )
        if data.strict_leakage_checks and not data.verify_content_checksums:
            raise ValueError(
                "strict leakage mode requires verify_content_checksums=True"
            )
        if (
            data.strict_leakage_checks
            and data.split_unit == "recording"
            and not data.allow_within_subject_recording_split
        ):
            raise ValueError(
                "recording-level split is disabled in strict leakage mode; "
                "use subject split or explicitly mark a within-subject protocol"
            )

        maximum_degree = _integer(
            "model.spatial.max_spherical_degree",
            spatial.max_spherical_degree,
            minimum=1,
        )
        number_modes = _integer("model.spatial.num_modes", spatial.num_modes, minimum=1)
        _positive("model.spatial.regularization", spatial.regularization)
        _nonnegative("model.spatial.smoothness_power", spatial.smoothness_power)
        _probability(
            "model.spatial.observability_threshold",
            spatial.observability_threshold,
        )
        _probability(
            "model.spatial.min_observed_channel_fraction",
            spatial.min_observed_channel_fraction,
            allow_zero=False,
        )
        _require_bool(
            "model.spatial.normalize_channel_mass",
            spatial.normalize_channel_mass,
        )
        _positive("model.spatial.coordinate_epsilon", spatial.coordinate_epsilon)
        available_modes = (maximum_degree + 1) ** 2 - 1
        if number_modes > available_modes:
            raise ValueError(
                "num_modes exceeds the number of non-constant spherical harmonics"
            )

        _integer("model.wavelet.levels", wavelet.levels, minimum=1)
        kernel_size = _integer(
            "model.wavelet.kernel_size", wavelet.kernel_size, minimum=1
        )
        if kernel_size % 2 == 0:
            raise ValueError("lifting FIR kernel_size must be odd")
        _positive(
            "model.wavelet.reference_sampling_rate_hz",
            wavelet.reference_sampling_rate_hz,
        )
        _require_bool("model.wavelet.learnable", wavelet.learnable)
        _integer(
            "model.wavelet.initial_freeze_steps",
            wavelet.initial_freeze_steps,
            minimum=0,
        )
        _positive("model.wavelet.learning_rate_scale", wavelet.learning_rate_scale)
        _require_bool(
            "model.wavelet.demodulate_to_baseband",
            wavelet.demodulate_to_baseband,
        )
        _require_bool(
            "model.wavelet.correct_detail_aliasing",
            wavelet.correct_detail_aliasing,
        )
        _positive(
            "model.wavelet.numerical_pr_tolerance",
            wavelet.numerical_pr_tolerance,
        )

        _integer("model.ssm.model_dim", ssm.model_dim, minimum=1)
        _integer("model.ssm.state_dim", ssm.state_dim, minimum=1)
        _integer("model.ssm.num_layers", ssm.num_layers, minimum=1)
        _integer("model.ssm.spatial_rank", ssm.spatial_rank, minimum=1)
        _probability("model.ssm.dropout", ssm.dropout, allow_one=False)
        _positive("model.ssm.min_decay", ssm.min_decay)
        _positive("model.ssm.max_pole_hz", ssm.max_pole_hz)
        _positive("model.ssm.residual_scale", ssm.residual_scale)
        _require_bool("model.ssm.rms_scaled_residual", ssm.rms_scaled_residual)
        _require_bool("model.ssm.learnable_residual_gain", ssm.learnable_residual_gain)
        _require_bool(
            "model.ssm.gradient_checkpointing",
            ssm.gradient_checkpointing,
        )
        _require_bool(
            "model.ssm.local_amplitude_modulation",
            ssm.local_amplitude_modulation,
        )
        shared_low_frequency_bands = _integer(
            "model.ssm.shared_low_frequency_bands",
            ssm.shared_low_frequency_bands,
            minimum=1,
        )
        if shared_low_frequency_bands > wavelet.levels + 1:
            raise ValueError(
                "shared_low_frequency_bands cannot exceed the number of "
                "wavelet bands"
            )
        _require_bool(
            "model.ssm.adjacent_band_mixing",
            ssm.adjacent_band_mixing,
        )
        adjacent_band_mixing_rank = _integer(
            "model.ssm.adjacent_band_mixing_rank",
            ssm.adjacent_band_mixing_rank,
            minimum=1,
        )
        if adjacent_band_mixing_rank > ssm.model_dim:
            raise ValueError(
                "adjacent_band_mixing_rank cannot exceed model.ssm.model_dim"
            )
        _nonnegative(
            "model.ssm.adjacent_band_mixing_scale",
            ssm.adjacent_band_mixing_scale,
        )
        _integer(
            "model.ssm.adjacent_band_mixing_depth",
            ssm.adjacent_band_mixing_depth,
            minimum=1,
        )
        _require_bool("model.ssm.shared_private", ssm.shared_private)
        _require_bool("model.ssm.coupling_energy", ssm.coupling_energy)
        _require_bool("model.ssm.late_fusion", ssm.late_fusion)
        coupling_rank = _integer("model.ssm.coupling_rank", ssm.coupling_rank, minimum=0)
        _nonnegative("model.ssm.coupling_scale", ssm.coupling_scale)
        if coupling_rank > ssm.model_dim:
            raise ValueError("coupling_rank cannot exceed model.ssm.model_dim")
        if coupling_rank and not ssm.shared_private:
            raise ValueError("positive coupling_rank requires model.ssm.shared_private=True")
        if ssm.coupling_energy and not coupling_rank:
            raise ValueError("coupling_energy requires positive coupling_rank")
        if ssm.late_fusion and (not ssm.shared_private or coupling_rank):
            raise ValueError("late_fusion requires shared_private=True and coupling_rank=0")
        if ssm.shared_private:
            for name, active in (
                ("model.ssm.shared_low_frequency_bands > 1", shared_low_frequency_bands > 1),
                ("model.ssm.adjacent_band_mixing", ssm.adjacent_band_mixing),
                ("model.ssm.local_amplitude_modulation", ssm.local_amplitude_modulation),
                ("model.cross_scale.enabled", cross_scale.enabled),
                ("training.carry_streaming_state", training.carry_streaming_state),
            ):
                if active:
                    raise ValueError(f"model.ssm.shared_private is incompatible with {name}")

        _require_bool("model.hpd.enabled", hpd.enabled)
        _require_bool("model.hpd.legacy_slow_pool", hpd.legacy_slow_pool)
        if hpd.enabled and hpd.legacy_slow_pool:
            raise ValueError("legacy_slow_pool is only for exports with HPD disabled")
        hpd_rank = _integer("model.hpd.rank", hpd.rank, minimum=1)
        _positive("model.hpd.update_rate_hz", hpd.update_rate_hz)
        _positive("model.hpd.time_constant_seconds", hpd.time_constant_seconds)
        _positive("model.hpd.epsilon", hpd.epsilon)
        _probability("model.hpd.shrinkage", hpd.shrinkage, allow_one=False)
        _integer("model.hpd.slow_dim", hpd.slow_dim, minimum=1)
        hpd_horizons = _finite_sequence(
            "model.hpd.prediction_horizons_seconds",
            hpd.prediction_horizons_seconds,
            nonnegative=True,
        )
        if len(set(hpd_horizons)) != len(hpd_horizons):
            raise ValueError("HPD prediction horizons must be unique")
        if hpd.enabled and hpd_rank > number_modes:
            raise ValueError("HPD rank cannot exceed the number of scalp modes")

        _require_bool("model.cross_scale.enabled", cross_scale.enabled)
        cross_scale_dim = _integer(
            "model.cross_scale.token_dim", cross_scale.token_dim, minimum=1
        )
        cross_scale_heads = _integer(
            "model.cross_scale.num_heads", cross_scale.num_heads, minimum=1
        )
        if cross_scale_dim % cross_scale_heads != 0:
            raise ValueError(
                "model.cross_scale.token_dim must be divisible by num_heads"
            )
        _integer("model.cross_scale.num_layers", cross_scale.num_layers, minimum=1)
        _integer(
            "model.cross_scale.num_time_tokens",
            cross_scale.num_time_tokens,
            minimum=2,
        )
        _integer(
            "model.cross_scale.feedforward_multiplier",
            cross_scale.feedforward_multiplier,
            minimum=1,
        )
        _integer(
            "model.cross_scale.num_pool_queries",
            cross_scale.num_pool_queries,
            minimum=1,
        )
        _probability("model.cross_scale.dropout", cross_scale.dropout, allow_one=False)
        morphology_kernel_size = _integer(
            "model.cross_scale.morphology_kernel_size",
            cross_scale.morphology_kernel_size,
            minimum=1,
        )
        if morphology_kernel_size % 2 == 0:
            raise ValueError("model.cross_scale.morphology_kernel_size must be odd")
        _nonnegative(
            "model.cross_scale.modulation_scale",
            cross_scale.modulation_scale,
        )

        _require_bool(
            "model.log_amplitude_side_channel", model.log_amplitude_side_channel
        )
        _require_bool("model.spatial_covariance", model.spatial_covariance)
        _integer("model.pooled_dim", model.pooled_dim, minimum=1)
        _integer(
            "model.downstream_num_classes",
            model.downstream_num_classes,
            minimum=2,
        )

        time_mask_min = _probability(
            "augmentation.time_mask_ratio_min",
            augmentation.time_mask_ratio_min,
            allow_one=False,
        )
        time_mask_max = _probability(
            "augmentation.time_mask_ratio_max",
            augmentation.time_mask_ratio_max,
            allow_one=False,
        )
        if time_mask_min > time_mask_max:
            raise ValueError("time mask ratio bounds are reversed")
        _finite_sequence(
            "augmentation.time_mask_span_seconds",
            augmentation.time_mask_span_seconds,
            positive=True,
        )
        channel_drop_min = _probability(
            "augmentation.channel_drop_ratio_min",
            augmentation.channel_drop_ratio_min,
            allow_one=False,
        )
        channel_drop_max = _probability(
            "augmentation.channel_drop_ratio_max",
            augmentation.channel_drop_ratio_max,
            allow_one=False,
        )
        if channel_drop_min > channel_drop_max:
            raise ValueError("channel dropout ratio bounds are reversed")
        _require_bool(
            "augmentation.spatial_cluster_dropout",
            augmentation.spatial_cluster_dropout,
        )
        _probability(
            "augmentation.random_rereference_probability",
            augmentation.random_rereference_probability,
        )
        _nonnegative("augmentation.gain_jitter_std", augmentation.gain_jitter_std)
        _nonnegative("augmentation.sensor_noise_std", augmentation.sensor_noise_std)
        _positive("augmentation.time_shift_seconds", augmentation.time_shift_seconds)
        _nonnegative(
            "augmentation.post_transform_mask_guard_seconds",
            augmentation.post_transform_mask_guard_seconds,
        )

        loss_weights = {
            "latent": _nonnegative("loss.latent_weight", loss.latent_weight),
            "analytic": _nonnegative("loss.analytic_weight", loss.analytic_weight),
            "view": _nonnegative("loss.view_weight", loss.view_weight),
            "hpd": _nonnegative("loss.hpd_weight", loss.hpd_weight),
            "hpd_fast": _nonnegative("loss.hpd_fast_weight", loss.hpd_fast_weight),
            "equivariance": _nonnegative(
                "loss.equivariance_weight", loss.equivariance_weight
            ),
        }
        _nonnegative("loss.pooled_view_weight", loss.pooled_view_weight)
        _nonnegative("loss.phase_weight", loss.phase_weight)
        _positive("loss.variance_floor", loss.variance_floor)
        _nonnegative("loss.covariance_weight", loss.covariance_weight)
        _integer("loss.hpd_warmup_steps", loss.hpd_warmup_steps, minimum=0)
        if loss.hpd_fusion_warmup_steps is not None:
            _integer(
                "loss.hpd_fusion_warmup_steps",
                loss.hpd_fusion_warmup_steps,
                minimum=0,
            )
        latent_horizons = _finite_sequence(
            "loss.latent_horizons_seconds",
            loss.latent_horizons_seconds,
            nonnegative=True,
        )
        if len(set(latent_horizons)) != len(latent_horizons):
            raise ValueError("latent prediction horizons must be unique")
        _integer(
            "loss.latent_predictor_hidden_multiplier",
            loss.latent_predictor_hidden_multiplier,
            minimum=1,
        )
        context_layers = _integer(
            "loss.latent_predictor_context_layers",
            loss.latent_predictor_context_layers,
            minimum=0,
        )
        if context_layers > 0 and loss.latent_predictor_hidden_multiplier == 1:
            raise ValueError(
                "temporal latent context requires a residual latent predictor"
            )
        _require_choice(
            "loss.latent_target_source",
            loss.latent_target_source,
            {"normalized", "pre_norm", "scalp_envelope"},
        )
        _require_choice(
            "loss.latent_normalization_scope",
            loss.latent_normalization_scope,
            {"token", "band"},
        )
        _require_bool("loss.latent_phase_invariant", loss.latent_phase_invariant)
        _positive("loss.latent_envelope_seconds", loss.latent_envelope_seconds)
        if loss.latent_envelope_scales_seconds:
            envelope_scales = _finite_sequence(
                "loss.latent_envelope_scales_seconds",
                loss.latent_envelope_scales_seconds,
                positive=True,
            )
            if len(set(envelope_scales)) != len(envelope_scales):
                raise ValueError("latent envelope scales must be unique")
        _nonnegative("loss.recording_context_weight", loss.recording_context_weight)
        _nonnegative(
            "loss.recording_context_mean_weight",
            loss.recording_context_mean_weight,
        )
        _nonnegative(
            "loss.recording_context_centered_weight",
            loss.recording_context_centered_weight,
        )
        _nonnegative(
            "loss.recording_context_variability_weight",
            loss.recording_context_variability_weight,
        )
        _nonnegative(
            "loss.recording_context_contrastive_weight",
            loss.recording_context_contrastive_weight,
        )
        _positive(
            "loss.recording_context_temperature",
            loss.recording_context_temperature,
        )
        _nonnegative("loss.recording_event_weight", loss.recording_event_weight)
        _nonnegative(
            "loss.recording_event_mean_weight",
            loss.recording_event_mean_weight,
        )
        _nonnegative(
            "loss.recording_event_variability_weight",
            loss.recording_event_variability_weight,
        )
        _nonnegative(
            "loss.recording_event_window_weight",
            loss.recording_event_window_weight,
        )
        _require_bool(
            "loss.recording_event_spatial_modewise",
            loss.recording_event_spatial_modewise,
        )
        _nonnegative(
            "loss.recording_event_sustained_weight",
            loss.recording_event_sustained_weight,
        )
        _nonnegative(
            "loss.recording_event_dispersion_weight",
            loss.recording_event_dispersion_weight,
        )
        _nonnegative(
            "loss.recording_event_upper_tail_weight",
            loss.recording_event_upper_tail_weight,
        )
        _nonnegative(
            "loss.recording_event_tail_threshold_std",
            loss.recording_event_tail_threshold_std,
        )
        _positive(
            "loss.recording_event_tail_temperature",
            loss.recording_event_tail_temperature,
        )
        _nonnegative("loss.physiology_weight", loss.physiology_weight)
        _nonnegative(
            "loss.physiology_tail_threshold_std",
            loss.physiology_tail_threshold_std,
        )
        _positive(
            "loss.physiology_tail_temperature",
            loss.physiology_tail_temperature,
        )
        _nonnegative("loss.cross_band_weight", loss.cross_band_weight)
        _nonnegative("loss.cross_band_power_weight", loss.cross_band_power_weight)
        _nonnegative(
            "loss.cross_band_variability_weight",
            loss.cross_band_variability_weight,
        )
        _nonnegative("loss.cross_band_event_weight", loss.cross_band_event_weight)
        _nonnegative(
            "loss.cross_band_tail_threshold_std",
            loss.cross_band_tail_threshold_std,
        )
        _positive(
            "loss.cross_band_tail_temperature",
            loss.cross_band_tail_temperature,
        )
        if loss.cross_band_weight > 0 and (
            loss.cross_band_power_weight
            + loss.cross_band_variability_weight
            + loss.cross_band_event_weight
            <= 0
        ):
            raise ValueError("cross-band prediction requires a positive component")
        _positive("loss.epsilon", loss.epsilon)

        _require_choice("optimizer.name", optimizer.name, {"adamw"})
        _positive("optimizer.learning_rate", optimizer.learning_rate)
        _positive(
            "optimizer.linear_probe_learning_rate",
            optimizer.linear_probe_learning_rate,
        )
        _positive(
            "optimizer.adapter_learning_rate",
            optimizer.adapter_learning_rate,
        )
        _positive(
            "optimizer.full_finetune_learning_rate",
            optimizer.full_finetune_learning_rate,
        )
        _nonnegative("optimizer.weight_decay", optimizer.weight_decay)
        betas = _finite_sequence("optimizer.betas", optimizer.betas)
        if len(betas) != 2:
            raise ValueError("optimizer.betas must contain exactly two values")
        for index, beta in enumerate(betas):
            _probability(f"optimizer.betas[{index}]", beta, allow_one=False)
        _probability(
            "optimizer.warmup_fraction",
            optimizer.warmup_fraction,
            allow_one=False,
        )
        _probability(
            "optimizer.min_learning_rate_ratio",
            optimizer.min_learning_rate_ratio,
        )
        _positive("optimizer.gradient_clip_norm", optimizer.gradient_clip_norm)

        _require_choice(
            "training.stage",
            training.stage,
            {
                "mechanism",
                "core_ssl",
                "cross_montage_ssl",
                "montage_triplet_ssl",
                "montage_triplet_hard_negative_ssl",
                "montage_triplet_full_ssl",
                "full_ssl",
                "downstream",
            },
        )
        _integer("training.max_steps", training.max_steps, minimum=1)
        per_device_batch = _integer(
            "training.batch_size_per_device",
            training.batch_size_per_device,
            minimum=1,
        )
        global_batch = _integer(
            "training.effective_global_batch_size",
            training.effective_global_batch_size,
            minimum=1,
        )
        if global_batch < per_device_batch:
            raise ValueError(
                "effective_global_batch_size cannot be smaller than per-device batch"
            )
        if global_batch % per_device_batch != 0:
            raise ValueError(
                "effective_global_batch_size must be divisible by "
                "batch_size_per_device"
            )
        recording_windows = _integer(
            "training.pretraining_windows_per_record",
            training.pretraining_windows_per_record,
            minimum=1,
        )
        if recording_windows > 1 and per_device_batch % recording_windows:
            raise ValueError(
                "batch_size_per_device must be divisible by "
                "pretraining_windows_per_record"
            )
        recording_objective_enabled = (
            loss.recording_context_weight > 0 or loss.recording_event_weight > 0
        )
        if (recording_windows > 1) != recording_objective_enabled:
            raise ValueError(
                "recording objectives require a positive loss weight and at "
                "least two pretraining windows per recording"
            )
        context_component_weight = (
            loss.recording_context_mean_weight
            + loss.recording_context_centered_weight
            + loss.recording_context_variability_weight
            + loss.recording_context_contrastive_weight
        )
        if loss.recording_context_weight > 0 and context_component_weight <= 0:
            raise ValueError("recording context requires a positive component weight")
        event_component_weight = (
            loss.recording_event_mean_weight
            + loss.recording_event_variability_weight
            + loss.recording_event_window_weight
        )
        if loss.recording_event_weight > 0 and event_component_weight <= 0:
            raise ValueError(
                "recording event statistics require a positive component weight"
            )
        event_descriptor_weight = (
            loss.recording_event_sustained_weight
            + loss.recording_event_dispersion_weight
            + loss.recording_event_upper_tail_weight
        )
        if loss.recording_event_weight > 0 and event_descriptor_weight <= 0:
            raise ValueError(
                "recording event statistics require a positive descriptor weight"
            )
        ema_start = _probability(
            "training.ema_momentum_start",
            training.ema_momentum_start,
            allow_zero=False,
            allow_one=False,
        )
        ema_end = _probability(
            "training.ema_momentum_end",
            training.ema_momentum_end,
            allow_zero=False,
            allow_one=False,
        )
        if ema_start > ema_end:
            raise ValueError("EMA momentum bounds are reversed")
        _require_bool("training.carry_streaming_state", training.carry_streaming_state)
        _require_choice(
            "training.downstream_protocol",
            training.downstream_protocol,
            {"linear", "adapter", "full"},
        )
        _integer("training.downstream_epochs", training.downstream_epochs, minimum=1)

        if training.stage != "downstream":
            active_weights = [
                loss_weights["analytic"],
                loss_weights["view"],
                loss_weights["equivariance"],
            ]
            if training.stage != "mechanism":
                active_weights.append(loss_weights["latent"])
            if training.stage == "montage_triplet_full_ssl" and not hpd.enabled:
                raise ValueError("montage_triplet_full_ssl requires model.hpd.enabled=True")
            if training.stage in {"full_ssl", "montage_triplet_full_ssl"}:
                if hpd.enabled:
                    active_weights.extend((loss_weights["hpd"], loss_weights["hpd_fast"]))
                elif loss_weights["hpd"] or loss_weights["hpd_fast"]:
                    raise ValueError("Set both HPD loss weights to zero when model.hpd.enabled=False")
            if not any(weight > 0 for weight in active_weights):
                raise ValueError(
                    "the selected pretraining stage requires at least one "
                    "positive active loss weight"
                )

        all_horizons = (*latent_horizons, *hpd_horizons) if hpd.enabled else latent_horizons
        if data.strict_leakage_checks and any(value > 0 for value in all_horizons):
            raise ValueError(
                "positive same-chunk horizons are forbidden with the current "
                "non-causal FFT-Hilbert front-end; use h=0 masked objectives"
            )
        if data.strict_leakage_checks and training.carry_streaming_state:
            raise ValueError(
                "streaming-state carry is disabled while the analysis front-end "
                "is non-causal and core/halo state truncation is unavailable"
            )
        if (
            data.strict_leakage_checks
            and training.stage != "downstream"
            and time_mask_min <= 0
        ):
            raise ValueError("strict masked pretraining requires a positive mask ratio")
        if (
            data.strict_leakage_checks
            and training.stage != "downstream"
            and augmentation.post_transform_mask_guard_seconds <= 0
        ):
            raise ValueError(
                "strict masked pretraining requires a positive post-transform "
                "mask guard"
            )
        if data.strict_leakage_checks and loss_weights["equivariance"] != 0:
            raise ValueError(
                "time-shift equivariance is experimental for decimated lifting "
                "and FFT Hilbert; keep its weight at zero in strict mode"
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        hpd = payload["model"]["hpd"]
        if hpd["enabled"] or hpd["legacy_slow_pool"]:
            # Preserve legacy checkpoint signatures. New fast-only exports
            # explicitly store legacy_slow_pool=False.
            del hpd["legacy_slow_pool"]
        if not payload["model"]["spatial_covariance"]:
            del payload["model"]["spatial_covariance"]
        if not payload["model"]["wavelet"]["correct_detail_aliasing"]:
            del payload["model"]["wavelet"]["correct_detail_aliasing"]
        ssm = payload["model"]["ssm"]
        # Preserve the first shared/private profile's checkpoint schema too.
        if not ssm["coupling_energy"]:
            del ssm["coupling_energy"]
        if not ssm["late_fusion"]:
            del ssm["late_fusion"]
        if not ssm["rms_scaled_residual"]:
            del ssm["rms_scaled_residual"]
        if not ssm["learnable_residual_gain"]:
            del ssm["learnable_residual_gain"]
        if all(ssm[key] == value for key, value in _LEGACY_SSM_DEFAULTS.items()):
            for key in _LEGACY_SSM_DEFAULTS:
                del ssm[key]
        return payload

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _strict_section_kwargs(
    section_type: type[Any],
    payload: Any,
    *,
    section_name: str,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"checkpoint config section {section_name!r} must be a mapping"
        )
    expected = {item.name for item in fields(section_type)}
    provided = set(payload)
    missing = expected - provided
    unknown = provided - expected
    if missing:
        raise ValueError(
            f"checkpoint config section {section_name!r} is missing fields: "
            + ", ".join(sorted(missing))
        )
    if unknown:
        raise ValueError(
            f"checkpoint config section {section_name!r} has unknown fields: "
            + ", ".join(sorted(str(value) for value in unknown))
        )
    return {name: payload[name] for name in expected}


def config_from_dict(payload: Mapping[str, Any]) -> Config:
    """Rebuild and validate a complete saved config without permissive defaults.

    Checkpoint attestations must carry the whole schema.  Missing fields cannot
    silently inherit today's defaults, because that would make older or tampered
    checkpoints appear to have leakage guards they never saved.
    """

    top_level = _strict_section_kwargs(
        Config,
        payload,
        section_name="config",
    )
    saved_model = dict(top_level["model"])
    # Older checkpoints have the original, narrower pooling layer.
    saved_model.setdefault("spatial_covariance", False)
    # Predictor settings briefly lived in ModelConfig. Migrate those saved
    # payloads while restoring the encoder's original architecture boundary.
    legacy_predictor_hidden = saved_model.pop(
        "latent_predictor_hidden_multiplier", None
    )
    legacy_predictor_context = saved_model.pop("latent_predictor_context_layers", None)
    # PRISM-X adds a dual-path cross-scale mixer. Historical checkpoints have
    # no corresponding parameters, so they explicitly restore the legacy path.
    saved_model.setdefault(
        "cross_scale",
        asdict(CrossScaleConfig(enabled=False)),
    )
    saved_ssm = dict(saved_model["ssm"])
    saved_ssm.setdefault("shared_low_frequency_bands", 1)
    saved_ssm.setdefault("adjacent_band_mixing", False)
    saved_ssm.setdefault("adjacent_band_mixing_rank", 8)
    saved_ssm.setdefault("adjacent_band_mixing_scale", 0.25)
    saved_ssm.setdefault("adjacent_band_mixing_depth", 1)
    # Only a wholly absent block is a legacy entry. Incomplete experimental
    # checkpoints must still fail the strict field check below.
    if _LEGACY_SSM_DEFAULTS.keys().isdisjoint(saved_ssm):
        saved_ssm.update(_LEGACY_SSM_DEFAULTS)
    saved_ssm.setdefault("coupling_energy", False)
    saved_ssm.setdefault("late_fusion", False)
    saved_ssm.setdefault("rms_scaled_residual", False)
    saved_ssm.setdefault("learnable_residual_gain", False)
    saved_model["ssm"] = saved_ssm
    saved_loss = dict(top_level["loss"])
    saved_loss.setdefault("pooled_view_weight", 1.0)
    # Old checkpoints predate the differentiable fast-to-HPD auxiliary head.
    saved_loss.setdefault("hpd_fast_weight", 0.0)
    saved_loss.setdefault("hpd_fusion_warmup_steps", None)
    saved_loss.setdefault(
        "latent_predictor_hidden_multiplier",
        1 if legacy_predictor_hidden is None else legacy_predictor_hidden,
    )
    saved_loss.setdefault(
        "latent_predictor_context_layers",
        0 if legacy_predictor_context is None else legacy_predictor_context,
    )
    saved_loss.setdefault("latent_target_source", "normalized")
    saved_loss.setdefault("latent_normalization_scope", "token")
    saved_loss.setdefault("latent_phase_invariant", False)
    saved_loss.setdefault("latent_envelope_seconds", 1.0)
    saved_loss.setdefault("latent_envelope_scales_seconds", [])
    saved_loss.setdefault("recording_context_weight", 0.0)
    saved_loss.setdefault("recording_context_mean_weight", 1.0)
    saved_loss.setdefault("recording_context_centered_weight", 0.0)
    saved_loss.setdefault("recording_context_variability_weight", 1.0)
    saved_loss.setdefault("recording_context_contrastive_weight", 0.0)
    saved_loss.setdefault("recording_context_temperature", 0.1)
    saved_loss.setdefault("recording_event_weight", 0.0)
    saved_loss.setdefault("recording_event_mean_weight", 1.0)
    saved_loss.setdefault("recording_event_variability_weight", 1.0)
    saved_loss.setdefault("recording_event_window_weight", 0.0)
    saved_loss.setdefault("recording_event_spatial_modewise", False)
    saved_loss.setdefault("recording_event_sustained_weight", 1.0)
    saved_loss.setdefault("recording_event_dispersion_weight", 1.0)
    saved_loss.setdefault("recording_event_upper_tail_weight", 1.0)
    saved_loss.setdefault("recording_event_tail_threshold_std", 1.0)
    saved_loss.setdefault("recording_event_tail_temperature", 0.25)
    saved_loss.setdefault("physiology_weight", 0.0)
    saved_loss.setdefault("physiology_tail_threshold_std", 1.0)
    saved_loss.setdefault("physiology_tail_temperature", 0.25)
    saved_loss.setdefault("cross_band_weight", 0.0)
    saved_loss.setdefault("cross_band_power_weight", 1.0)
    saved_loss.setdefault("cross_band_variability_weight", 1.0)
    saved_loss.setdefault("cross_band_event_weight", 1.0)
    saved_loss.setdefault("cross_band_tail_threshold_std", 1.0)
    saved_loss.setdefault("cross_band_tail_temperature", 0.25)
    saved_training = dict(top_level["training"])
    saved_training.setdefault("pretraining_windows_per_record", 1)
    model_kwargs = _strict_section_kwargs(
        ModelConfig,
        saved_model,
        section_name="model",
    )
    saved_spatial = dict(model_kwargs["spatial"])
    # Older checkpoints optimized a summed spatial residual. Preserve that
    # exact input mapping when they are loaded for evaluation or resume.
    saved_spatial.setdefault("normalize_channel_mass", False)
    model_kwargs["spatial"] = SpatialConfig(
        **_strict_section_kwargs(
            SpatialConfig,
            saved_spatial,
            section_name="model.spatial",
        )
    )
    saved_wavelet = dict(model_kwargs["wavelet"])
    saved_wavelet.setdefault("correct_detail_aliasing", False)
    model_kwargs["wavelet"] = WaveletConfig(
        **_strict_section_kwargs(
            WaveletConfig,
            saved_wavelet,
            section_name="model.wavelet",
        )
    )
    model_kwargs["ssm"] = SSMConfig(
        **_strict_section_kwargs(
            SSMConfig,
            {
                **model_kwargs["ssm"],
                "gradient_checkpointing": model_kwargs["ssm"].get(
                    "gradient_checkpointing", False
                ),
                "local_amplitude_modulation": model_kwargs["ssm"].get(
                    "local_amplitude_modulation", False
                ),
            },
            section_name="model.ssm",
        )
    )
    saved_hpd = dict(model_kwargs["hpd"])
    saved_hpd.setdefault("legacy_slow_pool", saved_hpd.get("enabled") is False)
    model_kwargs["hpd"] = HPDConfig(
        **_strict_section_kwargs(
            HPDConfig,
            saved_hpd,
            section_name="model.hpd",
        )
    )
    model_kwargs["cross_scale"] = CrossScaleConfig(
        **_strict_section_kwargs(
            CrossScaleConfig,
            model_kwargs["cross_scale"],
            section_name="model.cross_scale",
        )
    )
    optimizer_kwargs = _strict_section_kwargs(
        OptimizerConfig,
        top_level["optimizer"],
        section_name="optimizer",
    )
    if isinstance(optimizer_kwargs["betas"], list):
        optimizer_kwargs["betas"] = tuple(optimizer_kwargs["betas"])
    config = Config(
        runtime=RuntimeConfig(
            **_strict_section_kwargs(
                RuntimeConfig,
                top_level["runtime"],
                section_name="runtime",
            )
        ),
        data=DataConfig(
            **_strict_section_kwargs(
                DataConfig,
                top_level["data"],
                section_name="data",
            )
        ),
        model=ModelConfig(**model_kwargs),
        augmentation=AugmentationConfig(
            **_strict_section_kwargs(
                AugmentationConfig,
                top_level["augmentation"],
                section_name="augmentation",
            )
        ),
        loss=LossConfig(
            **_strict_section_kwargs(
                LossConfig,
                saved_loss,
                section_name="loss",
            )
        ),
        optimizer=OptimizerConfig(**optimizer_kwargs),
        training=TrainingConfig(
            **_strict_section_kwargs(
                TrainingConfig,
                saved_training,
                section_name="training",
            )
        ),
    )
    config.validate()
    return config


DEFAULT_PROFILE = "shared_private_lite"
SHARED_PROFILES = (
    "shared_private_coupled", "shared_private_coupled_energy",
    "shared_private_late", "shared_private_cov", DEFAULT_PROFILE,
)


def get_config(profile: str = DEFAULT_PROFILE) -> Config:
    """Select the fast-only spatial covariance encoder or a legacy profile."""
    cfg = Config()
    cfg.runtime.output_dir = "Checkpoints/pretraining"
    cfg.runtime.num_workers = 0
    cfg.training.stage = "full_ssl"
    if profile == "original_10m" or profile in SHARED_PROFILES:
        # Keep the same SSM size across all main comparison profiles.
        cfg.model.ssm.model_dim = 192
        cfg.model.ssm.state_dim = 64
        cfg.model.ssm.num_layers = 12
        cfg.model.hpd.slow_dim = 192
        cfg.model.ssm.gradient_checkpointing = True
        cfg.training.batch_size_per_device = 1
        cfg.training.effective_global_batch_size = 32
    elif profile == "prism_xl":
        # Legacy XL encoder without its original task wrapper.
        cfg.model.ssm.model_dim = 64
        cfg.model.ssm.state_dim = 64
        cfg.model.ssm.num_layers = 7
        cfg.model.ssm.gradient_checkpointing = False
        cfg.model.wavelet.initial_freeze_steps = 125
        cfg.model.cross_scale.token_dim = 104
        cfg.model.cross_scale.enabled = False
        cfg.model.ssm.adjacent_band_mixing = True
        cfg.model.ssm.adjacent_band_mixing_rank = 56
        cfg.model.ssm.adjacent_band_mixing_depth = 4
        cfg.loss.hpd_warmup_steps = 1000
    elif profile == "debug" or (profile.startswith("debug_") and profile[6:] in SHARED_PROFILES):
        cfg.model.spatial.max_spherical_degree = 2
        cfg.model.spatial.num_modes = 8
        cfg.model.wavelet.levels = 2
        cfg.model.wavelet.initial_freeze_steps = 0
        cfg.model.ssm.model_dim = 8
        cfg.model.ssm.state_dim = 4
        cfg.model.ssm.num_layers = 1
        cfg.model.ssm.spatial_rank = 2
        cfg.model.hpd.rank = 4
        cfg.model.hpd.slow_dim = 16
        cfg.loss.hpd_warmup_steps = 0
        cfg.data.chunk_seconds = 1.0
        cfg.augmentation.post_transform_mask_guard_seconds = 0.05
        cfg.runtime.precision = "fp32"
        cfg.runtime.log_every_steps = 1
        cfg.runtime.save_every_steps = 1
        cfg.training.batch_size_per_device = 2
        cfg.training.effective_global_batch_size = 2
        cfg.training.max_steps = 2
        if profile != "debug":
            cfg.model.wavelet.levels = 4
            cfg.model.ssm.num_layers = 2
    elif profile != "original":
        raise ValueError(f"Unknown profile: {profile}")
    variant = profile.removeprefix("debug_")
    if variant in SHARED_PROFILES:
        ssm = cfg.model.ssm
        ssm.shared_private = True
        cfg.model.spatial_covariance = variant in {"shared_private_lite", "shared_private_cov"}
        ssm.late_fusion = variant in {"shared_private_late", "shared_private_cov"}
        if variant == "shared_private_lite":
            cfg.model.hpd.enabled = False
            cfg.loss.hpd_weight = 0.0
            cfg.loss.hpd_fast_weight = 0.0
            cfg.loss.hpd_warmup_steps = 0
        elif variant in {"shared_private_coupled", "shared_private_coupled_energy"}:
            ssm.coupling_rank = 2 if profile.startswith("debug_") else 8
            ssm.coupling_energy = variant == "shared_private_coupled_energy"
    cfg.validate()
    return cfg

CONFIG = get_config()

"""Physically constrained self-supervised objectives for PRISM-EEG."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from Models.hpd import HPDBandOutput, tangent_features_to_hpd


def _masked_mean(values: Tensor, mask: Optional[Tensor], epsilon: float) -> Tensor:
    if mask is None:
        return values.mean()
    mask = mask.to(device=values.device, dtype=values.dtype)
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    mask = torch.broadcast_to(mask, values.shape)
    mass = mask.sum()
    if not bool(mass > 0):
        raise ValueError("masked objective has zero effective supervision mass")
    return (values * mask).sum() / mass.clamp_min(epsilon)


def _mode_time_mask(
    reference: Tensor,
    observability: Optional[Tensor],
    time_mask: Optional[Tensor],
) -> Optional[Tensor]:
    # reference is [B,S,...,T]; result [B,S,T].
    mask = None
    if observability is not None:
        mask = observability.to(reference.real.dtype).unsqueeze(-1)
    if time_mask is not None:
        temporal = time_mask.to(reference.real.dtype).unsqueeze(1)
        mask = temporal if mask is None else mask * temporal
    if mask is not None:
        # Either mask may be supplied alone. Expand before reductions and
        # flattened indexing so omitted axes still count all valid entries.
        mask = torch.broadcast_to(mask, (reference.shape[0], reference.shape[1], reference.shape[-1]))
    return mask


def _masked_batch_median(
    values: Tensor,
    mask: Optional[Tensor],
    epsilon: float,
) -> Tensor:
    scales = []
    for batch_index in range(values.shape[0]):
        selected = values[batch_index].reshape(-1)
        if mask is not None:
            selected = selected[mask[batch_index].reshape(-1) > 0]
        if selected.numel() == 0:
            scales.append(values.new_tensor(1.0))
        else:
            scales.append(selected.median().clamp_min(epsilon))
    return torch.stack(scales)


def complex_latent_prediction_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    observability: Optional[Tensor] = None,
    time_mask: Optional[Tensor] = None,
    normalization_scope: str = "token",
    phase_invariant: bool = False,
    epsilon: float = 1e-6,
) -> Tensor:
    """Normalized complex JEPA loss on jointly observable scalp modes."""

    if prediction.shape != target.shape:
        raise ValueError("latent prediction and target shapes must match")
    target = target.detach()
    feature_axis = -2
    mask = _mode_time_mask(target, observability, time_mask)
    if normalization_scope == "token":
        prediction = prediction / torch.sqrt(
            prediction.abs().square().mean(feature_axis, keepdim=True) + epsilon
        )
        target = target / torch.sqrt(
            target.abs().square().mean(feature_axis, keepdim=True) + epsilon
        )
    elif normalization_scope == "band":
        weights = (
            torch.ones_like(target.real[:, :, 0, :])
            if mask is None
            else mask.to(target.real.dtype)
        )
        mass = weights.sum(dim=(1, 2)).clamp_min(epsilon)

        def normalize_band(values: Tensor) -> Tensor:
            power = values.abs().square().mean(feature_axis)
            scale = torch.sqrt(
                (power * weights).sum(dim=(1, 2)) / mass + epsilon
            )
            return values / scale[:, None, None, None]

        prediction = normalize_band(prediction)
        target = normalize_band(target)
    else:
        raise ValueError("latent normalization scope must be token or band")
    if phase_invariant:
        inner_product = (prediction.conj() * target).sum(
            dim=feature_axis,
            keepdim=True,
        )
        magnitude = inner_product.abs()
        alignment = torch.where(
            magnitude > epsilon,
            inner_product / magnitude.clamp_min(epsilon),
            torch.ones_like(inner_product),
        ).detach()
        prediction = prediction * alignment
    error = (prediction - target).abs().square().mean(dim=feature_axis)
    return _masked_mean(error, mask, epsilon)


def local_band_energy_prediction_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    window_steps: int,
    observability: Optional[Tensor] = None,
    time_mask: Optional[Tensor] = None,
    smoothing_time_mask: Optional[Tensor] = None,
    epsilon: float = 1e-6,
) -> Tensor:
    """Predict a phase-invariant local energy topography from complex latents."""

    if prediction.ndim != 4 or target.ndim != 3:
        raise ValueError("energy prediction expects [B,S,D,T] and [B,S,T]")
    if prediction.shape[:2] != target.shape[:2] or prediction.shape[-1] != target.shape[-1]:
        raise ValueError("energy prediction and target axes must match")
    if window_steps < 1:
        raise ValueError("energy prediction window must be positive")
    target = target.detach()
    steps = target.shape[-1]
    window_steps = min(int(window_steps), steps if steps % 2 else max(1, steps - 1))
    if window_steps % 2 == 0:
        window_steps += 1

    valid = (
        torch.ones(target.shape[0], steps, device=target.device, dtype=target.real.dtype)
        if smoothing_time_mask is None
        else smoothing_time_mask.to(device=target.device, dtype=target.real.dtype)
    )
    if valid.shape != (target.shape[0], steps):
        raise ValueError("smoothing time mask must have shape [B,T]")

    def local_envelope(power: Tensor) -> Tensor:
        batch, modes, _ = power.shape
        flat_power = power.reshape(batch * modes, 1, steps)
        flat_valid = valid[:, None, :].expand(batch, modes, steps).reshape(
            batch * modes, 1, steps
        )
        if window_steps > 1:
            kernel = power.new_ones(1, 1, window_steps)
            numerator = F.conv1d(
                flat_power * flat_valid,
                kernel,
                padding=window_steps // 2,
            )
            denominator = F.conv1d(
                flat_valid,
                kernel,
                padding=window_steps // 2,
            )
            averaged = numerator / denominator.clamp_min(epsilon)
        else:
            averaged = flat_power
        return averaged.clamp_min(epsilon).sqrt().reshape(batch, modes, steps)

    prediction_envelope = local_envelope(
        prediction.abs().square().mean(dim=-2)
    )
    target_envelope = local_envelope(target.abs().square())
    mask = _mode_time_mask(target.unsqueeze(-2), observability, time_mask)
    weights = (
        torch.ones_like(target_envelope)
        if mask is None
        else mask.to(target_envelope.dtype)
    )
    mass = weights.sum(dim=(1, 2)).clamp_min(epsilon)

    def normalize(values: Tensor) -> Tensor:
        scale = torch.sqrt(
            (values.square() * weights).sum(dim=(1, 2)) / mass + epsilon
        )
        return values / scale[:, None, None]

    error = (normalize(prediction_envelope) - normalize(target_envelope)).square()
    return _masked_mean(error, mask, epsilon)


def analytic_coefficient_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    observability: Optional[Tensor] = None,
    time_mask: Optional[Tensor] = None,
    phase_weight: float = 0.5,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Band-balanced log-amplitude and amplitude-weighted circular phase."""

    if prediction.shape != target.shape:
        raise ValueError("analytic prediction and target shapes must match")
    target = target.detach()
    target_amplitude = target.abs()
    prediction_amplitude = prediction.abs()
    mask = _mode_time_mask(target.unsqueeze(-2), observability, time_mask)

    # Scale is computed only from positions that actually contribute to the
    # objective. Padding, acquisition gaps and unobservable modes cannot leak
    # target statistics into the student normalization.
    scale = _masked_batch_median(target_amplitude, mask, epsilon)
    log_amplitude_error = (
        torch.log1p(prediction_amplitude / scale[:, None, None])
        - torch.log1p(target_amplitude / scale[:, None, None])
    ).abs()

    phase_difference = torch.angle(prediction * target.conj())
    if mask is None:
        mean_amplitude = target_amplitude.mean(
            dim=(-2, -1), keepdim=True
        )
    else:
        weights = mask.to(target_amplitude.dtype)
        mean_amplitude = (
            (target_amplitude * weights).sum(dim=(-2, -1), keepdim=True)
            / weights.sum(dim=(-2, -1), keepdim=True).clamp_min(epsilon)
        )
    phase_reliability = target_amplitude / (mean_amplitude + epsilon)
    phase_reliability = phase_reliability.clamp(max=5.0)
    phase_error = (1.0 - torch.cos(phase_difference)) * phase_reliability

    amplitude_loss = _masked_mean(log_amplitude_error, mask, epsilon)
    phase_loss = _masked_mean(phase_error, mask, epsilon)
    total = amplitude_loss + phase_weight * phase_loss
    return total, {
        "analytic_amplitude": amplitude_loss,
        "analytic_phase": phase_loss,
    }


def _anti_collapse_terms(
    representation: Tensor,
    valid_mask: Optional[Tensor],
    variance_floor: float,
    epsilon: float,
) -> tuple[Tensor, Tensor]:
    # [B,S,D,T] complex -> [valid samples, 2D] real.
    values = torch.view_as_real(representation)
    values = values.permute(0, 1, 3, 2, 4).reshape(
        -1, representation.shape[-2] * 2
    )
    if valid_mask is not None:
        values = values[valid_mask.reshape(-1).bool()]
    if values.shape[0] < 2:
        zero = representation.real.sum() * 0.0
        return zero, zero

    values = values - values.mean(0, keepdim=True)
    standard_deviation = torch.sqrt(values.var(0, unbiased=False) + epsilon)
    variance_loss = F.relu(variance_floor - standard_deviation).mean()

    covariance = values.transpose(0, 1) @ values
    covariance = covariance / max(1, values.shape[0] - 1)
    covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = covariance.square().sum() / covariance.shape[0]
    return variance_loss, covariance_loss


def view_consistency_loss(
    first: Tensor,
    second: Tensor,
    *,
    shared_observability: Optional[Tensor] = None,
    time_mask: Optional[Tensor] = None,
    variance_floor: float = 1.0,
    covariance_weight: float = 0.04,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    if first.shape != second.shape:
        raise ValueError("view representations must have matching shapes")
    main = complex_latent_prediction_loss(
        first,
        second,
        observability=shared_observability,
        time_mask=time_mask,
        epsilon=epsilon,
    )
    valid = _mode_time_mask(first, shared_observability, time_mask)
    # The second representation is produced by the frozen EMA teacher, so its
    # anti-collapse terms are gradient-free constants.  Optimizing only the
    # student terms keeps the reported weight equal to the actual gradient.
    variance, covariance = _anti_collapse_terms(
        first, valid, variance_floor, epsilon
    )
    total = main + variance + covariance_weight * covariance
    return total, {
        "view_alignment": main,
        "view_variance": variance,
        "view_covariance": covariance,
    }


def pooled_view_consistency_loss(
    first: Tensor,
    second: Tensor,
    *,
    anti_collapse_batch: Optional[Tensor] = None,
    anti_collapse_gradient_scale: float = 1.0,
    variance_floor: float = 1.0,
    covariance_weight: float = 0.04,
    centering_weight: float = 1.0,
    epsilon: float = 1e-6,
    return_details: bool = False,
) -> Tensor | tuple[Tensor, Dict[str, Tensor]]:
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("pooled representations must have shape [batch, feature]")
    if not math.isfinite(anti_collapse_gradient_scale) or (
        anti_collapse_gradient_scale <= 0
    ):
        raise ValueError("anti-collapse gradient scale must be positive and finite")
    anti_collapse_batch = (
        first if anti_collapse_batch is None else anti_collapse_batch
    )
    if (
        anti_collapse_batch.ndim != 2
        or anti_collapse_batch.shape[-1] != first.shape[-1]
    ):
        raise ValueError(
            "anti-collapse batch must have shape [samples, pooled feature]"
        )
    first_normalized = F.layer_norm(first, (first.shape[-1],))
    second_normalized = F.layer_norm(
        second.detach(), (second.shape[-1],)
    )
    alignment = F.smooth_l1_loss(first_normalized, second_normalized)
    if anti_collapse_batch.shape[0] < 2:
        zero = first.sum() * 0.0
        details = {
            "view_pooled_alignment": alignment,
            "view_pooled_variance": zero,
            "view_pooled_covariance": zero,
            "view_pooled_centering": zero,
        }
        return (alignment, details) if return_details else alignment

    batch_mean = anti_collapse_batch.mean(dim=0)
    centering = batch_mean.square().mean()
    centered = anti_collapse_batch - batch_mean
    standard_deviation = torch.sqrt(
        centered.var(dim=0, unbiased=False) + epsilon
    )
    variance = F.relu(variance_floor - standard_deviation).mean()
    covariance = centered.transpose(0, 1) @ centered
    covariance = covariance / max(1, anti_collapse_batch.shape[0] - 1)
    covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance_loss = covariance.square().sum() / covariance.shape[0]
    anti_collapse = (
        alignment
        + _gradient_scaled(variance, anti_collapse_gradient_scale)
        + covariance_weight
        * _gradient_scaled(covariance_loss, anti_collapse_gradient_scale)
        + centering_weight
        * _gradient_scaled(centering, anti_collapse_gradient_scale)
    )
    details = {
        "view_pooled_alignment": alignment,
        "view_pooled_variance": variance,
        "view_pooled_covariance": covariance_loss,
        "view_pooled_centering": centering,
    }
    return (anti_collapse, details) if return_details else anti_collapse


def recording_context_distribution_loss(
    student: Tensor,
    teacher: Tensor,
    *,
    windows_per_record: int,
    mean_weight: float = 1.0,
    centered_weight: float = 0.0,
    variability_weight: float = 1.0,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Match clean-teacher moments across a stratified recording window bag."""
    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError("recording context features must have shape [batch, feature]")
    if windows_per_record < 2:
        raise ValueError("recording context requires at least two windows")
    if student.shape[0] % windows_per_record:
        raise ValueError("recording context batch must contain complete window bags")
    if min(mean_weight, centered_weight, variability_weight) < 0:
        raise ValueError("recording context component weights must be non-negative")
    if mean_weight + centered_weight + variability_weight <= 0:
        raise ValueError("recording context needs a positive component weight")
    if epsilon <= 0:
        raise ValueError("recording context epsilon must be positive")

    feature_dim = student.shape[-1]
    student_normalized = F.layer_norm(student, (feature_dim,)).reshape(
        -1, windows_per_record, feature_dim
    )
    teacher_normalized = F.layer_norm(
        teacher.detach(), (feature_dim,)
    ).reshape(-1, windows_per_record, feature_dim)
    student_mean = student_normalized.mean(dim=1)
    teacher_mean = teacher_normalized.mean(dim=1)
    mean_loss = F.smooth_l1_loss(student_mean, teacher_mean)
    student_centered = student_normalized - student_mean[:, None]
    teacher_centered = teacher_normalized - teacher_mean[:, None]
    centered_loss = F.smooth_l1_loss(student_centered, teacher_centered)
    student_variability = torch.sqrt(
        student_centered.square().mean(dim=1) + epsilon
    )
    teacher_variability = torch.sqrt(
        teacher_centered.square().mean(dim=1) + epsilon
    )
    variability_loss = F.smooth_l1_loss(
        student_variability,
        teacher_variability,
    )
    total = (
        mean_weight * mean_loss
        + centered_weight * centered_loss
        + variability_weight * variability_loss
    )
    return total, {
        "recording_context_mean": mean_loss,
        "recording_context_centered": centered_loss,
        "recording_context_variability": variability_loss,
        "recording_context_teacher_variability": teacher_variability.mean(),
    }


def recording_context_contrastive_loss(
    student: Tensor,
    teacher: Tensor,
    *,
    windows_per_record: int,
    negative_queue: Optional[Tensor] = None,
    temperature: float = 0.1,
) -> tuple[Tensor, Dict[str, Tensor], Tensor]:
    """Retrieve each clean teacher recording bag from continuous embeddings."""
    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError("recording context features must have shape [batch, feature]")
    if windows_per_record < 2 or student.shape[0] % windows_per_record:
        raise ValueError("recording contrastive batches need complete window bags")
    if temperature <= 0:
        raise ValueError("recording contrastive temperature must be positive")

    feature_dim = student.shape[-1]
    student_windows = F.layer_norm(student, (feature_dim,)).reshape(
        -1, windows_per_record, feature_dim
    )
    teacher_windows = F.layer_norm(
        teacher.detach(), (feature_dim,)
    ).reshape(-1, windows_per_record, feature_dim)
    queries = F.normalize(student_windows.mean(dim=1), dim=-1)
    positive_keys = F.normalize(teacher_windows.mean(dim=1), dim=-1)
    keys = positive_keys
    if negative_queue is not None and negative_queue.numel() > 0:
        if negative_queue.ndim != 2 or negative_queue.shape[-1] != feature_dim:
            raise ValueError("recording negative queue has an incompatible shape")
        keys = torch.cat((positive_keys, F.normalize(negative_queue, dim=-1)), dim=0)
    logits = queries @ keys.transpose(0, 1) / temperature
    labels = torch.arange(queries.shape[0], device=queries.device)
    loss = F.cross_entropy(logits, labels)
    top1 = (logits.argmax(dim=-1) == labels).float().mean()
    return loss, {
        "recording_context_contrastive": loss.detach(),
        "recording_context_contrastive_top1": top1,
        "recording_context_negative_keys": logits.new_tensor(
            keys.shape[0] - positive_keys.shape[0]
        ),
    }, positive_keys.detach()


def recording_event_statistics_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    observability: Tensor,
    time_mask: Tensor,
    windows_per_record: int,
    mean_weight: float = 1.0,
    variability_weight: float = 1.0,
    tail_threshold_std: float = 1.0,
    tail_temperature: float = 0.25,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Match waveform-derived event statistics across distant windows.

    A teacher-derived scale and teacher-selected soft tail anchor the target to
    continuous scalp coefficients. The student cannot minimize this objective
    by assigning an arbitrary recording identity to a pooled representation.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "recording event prediction and target must have shape [batch, mode, time]"
        )
    batch, modes, steps = prediction.shape
    if observability.shape != (batch, modes):
        raise ValueError("recording event observability has an incompatible shape")
    if time_mask.shape != (batch, steps):
        raise ValueError("recording event time mask has an incompatible shape")
    if windows_per_record < 2 or batch % windows_per_record:
        raise ValueError("recording event batches need complete window bags")
    if min(mean_weight, variability_weight, tail_threshold_std) < 0:
        raise ValueError("recording event weights and threshold must be non-negative")
    if mean_weight + variability_weight <= 0:
        raise ValueError("recording event statistics need a positive component weight")
    if not math.isfinite(tail_temperature) or tail_temperature <= 0:
        raise ValueError("recording event tail temperature must be positive and finite")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("recording event epsilon must be positive and finite")

    target = target.detach()
    mode_weight = observability.detach().float().clamp_min(0.0).unsqueeze(-1)
    mode_mass = mode_weight.sum(dim=1).clamp_min(epsilon)

    def scalp_envelope(values: Tensor) -> Tensor:
        return torch.sqrt(
            (values.abs().float().square() * mode_weight).sum(dim=1)
            / mode_mass
            + epsilon
        )

    student_envelope = scalp_envelope(prediction)
    teacher_envelope = scalp_envelope(target)
    valid = time_mask.detach().bool()
    if not bool(valid.any(dim=1).all()):
        raise ValueError("every recording event window needs valid masked samples")

    # One robust scale per recording preserves meaningful amplitude differences
    # between its distant windows while controlling heavy-tailed EEG amplitudes.
    scales = []
    for start in range(0, batch, windows_per_record):
        stop = start + windows_per_record
        selected = teacher_envelope[start:stop][valid[start:stop]]
        if selected.numel() == 0:
            raise ValueError("recording event bag has zero effective supervision")
        scales.append(selected.median().clamp_min(epsilon))
    scale = torch.stack(scales).repeat_interleave(windows_per_record).unsqueeze(-1)
    student_envelope = torch.log1p(student_envelope / scale)
    teacher_envelope = torch.log1p(teacher_envelope / scale)

    valid_weight = valid.to(student_envelope.dtype)
    valid_count = valid_weight.sum(dim=-1).clamp_min(1.0)

    def moments(values: Tensor) -> tuple[Tensor, Tensor]:
        mean = (values * valid_weight).sum(dim=-1) / valid_count
        centered = (values - mean.unsqueeze(-1)) * valid_weight
        deviation = torch.sqrt(
            centered.square().sum(dim=-1) / valid_count + epsilon
        )
        return mean, deviation

    student_mean, student_deviation = moments(student_envelope)
    teacher_mean, teacher_deviation = moments(teacher_envelope)
    teacher_standardized = (
        (teacher_envelope - teacher_mean.unsqueeze(-1))
        / teacher_deviation.unsqueeze(-1).clamp_min(epsilon)
    )
    tail_weight = torch.sigmoid(
        (teacher_standardized - tail_threshold_std) / tail_temperature
    ) * valid_weight
    tail_mass = tail_weight.sum(dim=-1).clamp_min(epsilon)

    def tail_contrast(values: Tensor, mean: Tensor) -> Tensor:
        tail_mean = (values * tail_weight).sum(dim=-1) / tail_mass
        return tail_mean - mean

    student_descriptors = torch.stack(
        (
            student_mean,
            student_deviation,
            tail_contrast(student_envelope, student_mean),
        ),
        dim=-1,
    )
    teacher_descriptors = torch.stack(
        (
            teacher_mean,
            teacher_deviation,
            tail_contrast(teacher_envelope, teacher_mean),
        ),
        dim=-1,
    ).detach()

    student_windows = student_descriptors.reshape(-1, windows_per_record, 3)
    teacher_windows = teacher_descriptors.reshape(-1, windows_per_record, 3)
    student_bag_mean = student_windows.mean(dim=1)
    teacher_bag_mean = teacher_windows.mean(dim=1)
    bag_mean_loss = F.smooth_l1_loss(student_bag_mean, teacher_bag_mean)
    student_variability = torch.sqrt(
        (student_windows - student_bag_mean[:, None]).square().mean(dim=1)
        + epsilon
    )
    teacher_variability = torch.sqrt(
        (teacher_windows - teacher_bag_mean[:, None]).square().mean(dim=1)
        + epsilon
    )
    variability_loss = F.smooth_l1_loss(
        student_variability,
        teacher_variability,
    )
    descriptor_errors = F.smooth_l1_loss(
        student_bag_mean,
        teacher_bag_mean,
        reduction="none",
    ).mean(dim=0)
    total = mean_weight * bag_mean_loss + variability_weight * variability_loss
    return total, {
        "recording_event_bag_mean": bag_mean_loss.detach(),
        "recording_event_cross_window_variability": variability_loss.detach(),
        "recording_event_teacher_variability": teacher_variability.mean().detach(),
        "recording_event_sustained": descriptor_errors[0].detach(),
        "recording_event_dispersion": descriptor_errors[1].detach(),
        "recording_event_upper_tail": descriptor_errors[2].detach(),
    }


def recording_mode_event_statistics_loss(
    prediction: Tensor,
    target: Tensor,
    *,
    observability: Tensor,
    time_mask: Tensor,
    windows_per_record: int,
    window_weight: float = 1.0,
    mean_weight: float = 0.0,
    variability_weight: float = 0.5,
    descriptor_weights: tuple[float, float, float] = (0.5, 1.0, 2.0),
    tail_threshold_std: float = 1.0,
    tail_temperature: float = 0.25,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Match event statistics per observable scalp mode and recording window."""
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "mode event prediction and target must have shape [batch, mode, time]"
        )
    batch, modes, steps = prediction.shape
    if observability.shape != (batch, modes):
        raise ValueError("mode event observability has an incompatible shape")
    if time_mask.shape != (batch, steps):
        raise ValueError("mode event time mask has an incompatible shape")
    if windows_per_record < 2 or batch % windows_per_record:
        raise ValueError("mode event batches need complete window bags")
    if min(window_weight, mean_weight, variability_weight) < 0:
        raise ValueError("mode event component weights must be non-negative")
    if window_weight + mean_weight + variability_weight <= 0:
        raise ValueError("mode event statistics need a positive component weight")
    if len(descriptor_weights) != 3 or min(descriptor_weights) < 0:
        raise ValueError("mode event descriptor weights must contain 3 non-negative values")
    if sum(descriptor_weights) <= 0:
        raise ValueError("mode event statistics need a positive descriptor weight")
    if tail_threshold_std < 0:
        raise ValueError("mode event tail threshold must be non-negative")
    if not math.isfinite(tail_temperature) or tail_temperature <= 0:
        raise ValueError("mode event tail temperature must be positive and finite")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("mode event epsilon must be positive and finite")

    target = target.detach()
    student_amplitude = prediction.abs().float()
    teacher_amplitude = target.abs().float()
    observable = observability.detach().float().clamp_min(0.0)
    valid = time_mask.detach().bool()
    support = (observable > 0).unsqueeze(-1) & valid.unsqueeze(1)
    if not bool(support.reshape(batch, -1).any(dim=1).all()):
        raise ValueError("every mode event window needs observable masked samples")

    # A shared band scale per recording retains relative spatial amplitudes;
    # per-mode scaling would erase the focal topography this objective targets.
    scales = []
    for start in range(0, batch, windows_per_record):
        stop = start + windows_per_record
        selected = teacher_amplitude[start:stop][support[start:stop]]
        if selected.numel() == 0:
            raise ValueError("mode event bag has zero effective supervision")
        scales.append(selected.median().clamp_min(epsilon))
    scale = torch.stack(scales).repeat_interleave(windows_per_record)
    scale = scale[:, None, None]
    student_amplitude = torch.log1p(student_amplitude / scale)
    teacher_amplitude = torch.log1p(teacher_amplitude / scale)

    valid_weight = valid[:, None, :].to(student_amplitude.dtype)
    valid_count = valid_weight.sum(dim=-1).clamp_min(1.0)

    def moments(values: Tensor) -> tuple[Tensor, Tensor]:
        mean = (values * valid_weight).sum(dim=-1) / valid_count
        centered = (values - mean.unsqueeze(-1)) * valid_weight
        deviation = torch.sqrt(
            centered.square().sum(dim=-1) / valid_count + epsilon
        )
        return mean, deviation

    student_mean, student_deviation = moments(student_amplitude)
    teacher_mean, teacher_deviation = moments(teacher_amplitude)
    teacher_standardized = (
        (teacher_amplitude - teacher_mean.unsqueeze(-1))
        / teacher_deviation.unsqueeze(-1).clamp_min(epsilon)
    )
    tail_weight = torch.sigmoid(
        (teacher_standardized - tail_threshold_std) / tail_temperature
    ) * valid_weight
    tail_mass = tail_weight.sum(dim=-1).clamp_min(epsilon)

    def tail_contrast(values: Tensor, mean: Tensor) -> Tensor:
        return (values * tail_weight).sum(dim=-1) / tail_mass - mean

    student_descriptors = torch.stack(
        (
            student_mean,
            student_deviation,
            tail_contrast(student_amplitude, student_mean),
        ),
        dim=-1,
    )
    teacher_descriptors = torch.stack(
        (
            teacher_mean,
            teacher_deviation,
            tail_contrast(teacher_amplitude, teacher_mean),
        ),
        dim=-1,
    ).detach()

    statistic_weight = prediction.real.new_tensor(descriptor_weights)

    def weighted_descriptor_loss(first: Tensor, second: Tensor, weight: Tensor) -> Tensor:
        error = F.smooth_l1_loss(first, second, reduction="none")
        combined = weight.unsqueeze(-1) * statistic_weight
        combined = torch.broadcast_to(combined, error.shape)
        return (error * combined).sum() / combined.sum().clamp_min(epsilon)

    window_loss = weighted_descriptor_loss(
        student_descriptors,
        teacher_descriptors,
        observable,
    )
    student_windows = student_descriptors.reshape(
        -1, windows_per_record, modes, 3
    )
    teacher_windows = teacher_descriptors.reshape(
        -1, windows_per_record, modes, 3
    )
    bag_observability = observable.reshape(
        -1, windows_per_record, modes
    ).mean(dim=1)
    student_bag_mean = student_windows.mean(dim=1)
    teacher_bag_mean = teacher_windows.mean(dim=1)
    bag_mean_loss = weighted_descriptor_loss(
        student_bag_mean,
        teacher_bag_mean,
        bag_observability,
    )
    student_variability = torch.sqrt(
        (student_windows - student_bag_mean[:, None]).square().mean(dim=1)
        + epsilon
    )
    teacher_variability = torch.sqrt(
        (teacher_windows - teacher_bag_mean[:, None]).square().mean(dim=1)
        + epsilon
    )
    variability_loss = weighted_descriptor_loss(
        student_variability,
        teacher_variability,
        bag_observability,
    )
    window_errors = F.smooth_l1_loss(
        student_descriptors,
        teacher_descriptors,
        reduction="none",
    )
    per_statistic_mass = observable.sum().clamp_min(epsilon)
    descriptor_errors = (
        window_errors * observable.unsqueeze(-1)
    ).sum(dim=(0, 1)) / per_statistic_mass
    total = (
        window_weight * window_loss
        + mean_weight * bag_mean_loss
        + variability_weight * variability_loss
    )
    return total, {
        "recording_event_window": window_loss.detach(),
        "recording_event_bag_mean": bag_mean_loss.detach(),
        "recording_event_cross_window_variability": variability_loss.detach(),
        "recording_event_teacher_variability": teacher_variability.mean().detach(),
        "recording_event_sustained": descriptor_errors[0].detach(),
        "recording_event_dispersion": descriptor_errors[1].detach(),
        "recording_event_upper_tail": descriptor_errors[2].detach(),
    }


def continuous_physiology_targets(
    target_bands: Sequence[Tensor],
    *,
    observabilities: Sequence[Tensor],
    time_masks: Sequence[Tensor],
    tail_threshold_std: float = 1.0,
    tail_temperature: float = 0.25,
    epsilon: float = 1e-6,
) -> Tensor:
    """Extract gain-robust band power, variability, and event burden."""
    if not target_bands or not (
        len(target_bands) == len(observabilities) == len(time_masks)
    ):
        raise ValueError("physiology target bands, observabilities, and masks must align")
    if tail_threshold_std < 0:
        raise ValueError("physiology tail threshold must be non-negative")
    if not math.isfinite(tail_temperature) or tail_temperature <= 0:
        raise ValueError("physiology tail temperature must be positive and finite")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("physiology epsilon must be positive and finite")

    log_energies, variabilities, event_burdens = [], [], []
    expected_batch = target_bands[0].shape[0]
    for target, observability, time_mask in zip(
        target_bands, observabilities, time_masks
    ):
        if target.ndim != 3 or target.shape[0] != expected_batch:
            raise ValueError("physiology bands must have shape [batch, mode, time]")
        batch, modes, steps = target.shape
        if observability.shape != (batch, modes):
            raise ValueError("physiology observability has an incompatible shape")
        if time_mask.shape != (batch, steps):
            raise ValueError("physiology time mask has an incompatible shape")
        if not bool((observability > 0).any(dim=1).all()):
            raise ValueError("every physiology target needs an observable scalp mode")
        mode_weight = observability.detach().float().clamp_min(0.0).unsqueeze(-1)
        mode_mass = mode_weight.sum(dim=1).clamp_min(epsilon)
        envelope = torch.sqrt(
            (target.detach().abs().float().square() * mode_weight).sum(dim=1)
            / mode_mass
            + epsilon
        )
        valid = time_mask.detach().to(envelope.dtype)
        count = valid.sum(dim=-1)
        if not bool((count > 0).all()):
            raise ValueError("every physiology target needs valid time samples")
        count = count.clamp_min(1.0)
        mean = (envelope * valid).sum(dim=-1) / count
        centered = (envelope - mean.unsqueeze(-1)) * valid
        deviation = torch.sqrt(centered.square().sum(dim=-1) / count + epsilon)
        standardized = centered / deviation.unsqueeze(-1).clamp_min(epsilon)
        tail_weight = torch.sigmoid(
            (standardized - tail_threshold_std) / tail_temperature
        ) * valid
        tail_mean = (envelope * tail_weight).sum(dim=-1) / tail_weight.sum(
            dim=-1
        ).clamp_min(epsilon)
        energy = (
            envelope.square() * valid
        ).sum(dim=-1) / count
        log_energies.append(torch.log(energy.clamp_min(epsilon)))
        variabilities.append(torch.log1p(deviation / mean.clamp_min(epsilon)))
        event_burdens.append(
            (tail_mean - mean).clamp_min(0.0)
            / deviation.clamp_min(epsilon)
        )

    def normalize_across_bands(values: Sequence[Tensor]) -> Tensor:
        stacked = torch.stack(tuple(values), dim=-1)
        return F.layer_norm(stacked, (stacked.shape[-1],), eps=epsilon)

    return torch.cat(
        (
            normalize_across_bands(log_energies),
            normalize_across_bands(variabilities),
            normalize_across_bands(event_burdens),
        ),
        dim=-1,
    ).detach()


def continuous_physiology_prediction_loss(
    student_pooled: Tensor,
    target_bands: Sequence[Tensor],
    *,
    observabilities: Sequence[Tensor],
    time_masks: Sequence[Tensor],
    tail_threshold_std: float = 1.0,
    tail_temperature: float = 0.25,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Encode continuous EEG physiology in fixed pooled coordinates."""
    if student_pooled.ndim != 2:
        raise ValueError("physiology prediction requires [batch, feature] pooled states")
    target = continuous_physiology_targets(
        target_bands,
        observabilities=observabilities,
        time_masks=time_masks,
        tail_threshold_std=tail_threshold_std,
        tail_temperature=tail_temperature,
        epsilon=epsilon,
    )
    if student_pooled.shape[0] != target.shape[0]:
        raise ValueError("physiology target batch does not match pooled states")
    if student_pooled.shape[-1] < target.shape[-1]:
        raise ValueError("pooled representation is too small for physiology targets")
    prediction = F.layer_norm(
        student_pooled[:, : target.shape[-1]],
        (target.shape[-1],),
        eps=epsilon,
    )
    target = F.layer_norm(target, (target.shape[-1],), eps=epsilon)
    errors = F.smooth_l1_loss(prediction, target, reduction="none")
    bands = len(target_bands)
    return errors.mean(), {
        "physiology_relative_power": errors[:, :bands].mean().detach(),
        "physiology_variability": errors[:, bands : 2 * bands].mean().detach(),
        "physiology_event_burden": errors[:, 2 * bands :].mean().detach(),
    }


def masked_cross_band_profile_loss(
    student_bands: Sequence[Tensor],
    target_bands: Sequence[Tensor],
    *,
    observabilities: Sequence[Tensor],
    time_masks: Sequence[Tensor],
    power_weight: float = 1.0,
    variability_weight: float = 1.0,
    event_weight: float = 1.0,
    tail_threshold_std: float = 1.0,
    tail_temperature: float = 0.25,
    epsilon: float = 1e-6,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Match masked cross-band morphology in temporal latents per scalp mode."""
    if len(student_bands) < 2 or not (
        len(student_bands)
        == len(target_bands)
        == len(observabilities)
        == len(time_masks)
    ):
        raise ValueError("cross-band inputs must contain aligned band sequences")
    if min(power_weight, variability_weight, event_weight) < 0:
        raise ValueError("cross-band component weights must be non-negative")
    component_mass = power_weight + variability_weight + event_weight
    if component_mass <= 0:
        raise ValueError("cross-band prediction needs a positive component weight")
    if tail_threshold_std < 0:
        raise ValueError("cross-band tail threshold must be non-negative")
    if not math.isfinite(tail_temperature) or tail_temperature <= 0:
        raise ValueError("cross-band tail temperature must be positive and finite")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("cross-band epsilon must be positive and finite")

    student_power, target_power = [], []
    student_variability, target_variability = [], []
    student_events, target_events = [], []
    mode_weights = []
    expected_batch, expected_modes = target_bands[0].shape[:2]
    for student, target, observability, time_mask in zip(
        student_bands, target_bands, observabilities, time_masks
    ):
        if student.ndim != 4 or target.ndim != 3:
            raise ValueError(
                "cross-band student/target shapes must be [B,S,D,T] and [B,S,T]"
            )
        batch, modes, _, steps = student.shape
        if (batch, modes) != (expected_batch, expected_modes):
            raise ValueError("cross-band student spatial axes must align")
        if target.shape != (batch, modes, steps):
            raise ValueError("cross-band target axes must match student bands")
        if observability.shape != (batch, modes):
            raise ValueError("cross-band observability has an incompatible shape")
        if time_mask.shape != (batch, steps):
            raise ValueError("cross-band time mask has an incompatible shape")
        observable = observability.detach().float().clamp_min(0.0)
        valid = time_mask.detach().to(student.real.dtype)[:, None, :]
        if not bool(((observable > 0) & (valid.sum(-1) > 0)).any(dim=1).all()):
            raise ValueError("every cross-band sample needs effective masked support")
        count = valid.sum(dim=-1).clamp_min(1.0)
        student_envelope = torch.sqrt(
            student.abs().float().square().mean(dim=2) + epsilon
        )
        target_envelope = target.detach().abs().float()

        def summaries(values: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            mean = (values * valid).sum(dim=-1) / count
            centered = (values - mean.unsqueeze(-1)) * valid
            deviation = torch.sqrt(
                centered.square().sum(dim=-1) / count + epsilon
            )
            power = (values.square() * valid).sum(dim=-1) / count
            return mean, deviation, torch.log(power.clamp_min(epsilon))

        student_mean, student_deviation, student_log_power = summaries(
            student_envelope
        )
        target_mean, target_deviation, target_log_power = summaries(
            target_envelope
        )
        target_standardized = (
            (target_envelope - target_mean.unsqueeze(-1))
            / target_deviation.unsqueeze(-1).clamp_min(epsilon)
        )
        tail_weight = torch.sigmoid(
            (target_standardized - tail_threshold_std) / tail_temperature
        ) * valid
        tail_mass = tail_weight.sum(dim=-1).clamp_min(epsilon)

        def event_burden(
            values: Tensor,
            mean: Tensor,
            deviation: Tensor,
        ) -> Tensor:
            tail_mean = (values * tail_weight).sum(dim=-1) / tail_mass
            return (tail_mean - mean) / deviation.clamp_min(epsilon)

        student_power.append(student_log_power)
        target_power.append(target_log_power)
        student_variability.append(
            torch.log1p(student_deviation / student_mean.clamp_min(epsilon))
        )
        target_variability.append(
            torch.log1p(target_deviation / target_mean.clamp_min(epsilon))
        )
        student_events.append(
            event_burden(student_envelope, student_mean, student_deviation)
        )
        target_events.append(
            event_burden(target_envelope, target_mean, target_deviation)
        )
        mode_weights.append(observable)

    def band_normalize(values: Sequence[Tensor]) -> Tensor:
        stacked = torch.stack(tuple(values), dim=-1)
        return F.layer_norm(stacked, (stacked.shape[-1],), eps=epsilon)

    weights = torch.stack(tuple(mode_weights), dim=-1).amin(dim=-1)

    def profile_loss(student_values: Sequence[Tensor], target_values: Sequence[Tensor]) -> Tensor:
        prediction = band_normalize(student_values)
        target = band_normalize(target_values).detach()
        error = F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=-1)
        return (error * weights).sum() / weights.sum().clamp_min(epsilon)

    power = profile_loss(student_power, target_power)
    variability = profile_loss(student_variability, target_variability)
    event = profile_loss(student_events, target_events)
    total = (
        power_weight * power
        + variability_weight * variability
        + event_weight * event
    ) / component_mass
    return total, {
        "cross_band_power": power.detach(),
        "cross_band_variability": variability.detach(),
        "cross_band_event": event.detach(),
    }


def _gradient_scaled(value: Tensor, scale: float) -> Tensor:
    """Scale a term's gradient without changing its reported forward value."""

    return value * scale + value.detach() * (1.0 - scale)


def pooled_cross_montage_contrastive_loss(
    student: Tensor,
    teacher: Tensor,
    *,
    temperature: float = 0.1,
) -> tuple[Tensor, Dict[str, Tensor]]:
    """Retrieve each full-montage teacher from its channel-reduced student."""

    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError("pooled representations must have shape [batch, feature]")
    if student.shape[0] < 2:
        raise ValueError("contrastive montage loss requires at least two examples")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("contrastive temperature must be finite and positive")
    student = F.normalize(student, dim=-1)
    teacher = F.normalize(teacher.detach(), dim=-1)
    logits = student @ teacher.T / temperature
    targets = torch.arange(student.shape[0], device=student.device)
    loss = 0.5 * (
        F.cross_entropy(logits, targets)
        + F.cross_entropy(logits.T, targets)
    )
    top1 = (logits.argmax(dim=1) == targets).float().mean()
    return loss, {
        "view_pooled_contrastive": loss.detach(),
        "view_pooled_contrastive_top1": top1.detach(),
    }


def airm_distance_squared(
    prediction: Tensor,
    target: Tensor,
    epsilon: float = 1e-6,
) -> Tensor:
    """Squared affine-invariant Riemannian distance between HPD matrices."""

    prediction = 0.5 * (prediction + prediction.mH)
    target = 0.5 * (target + target.mH)
    target_values, target_vectors = torch.linalg.eigh(target.to(torch.complex64))
    inverse_sqrt = target_vectors * target_values.float().clamp_min(
        epsilon
    ).rsqrt().to(target_vectors.dtype).unsqueeze(-2)
    inverse_sqrt = inverse_sqrt @ target_vectors.mH
    whitened = inverse_sqrt @ prediction.to(torch.complex64) @ inverse_sqrt
    eigenvalues = torch.linalg.eigvalsh(
        0.5 * (whitened + whitened.mH)
    ).float()
    return torch.log(eigenvalues.clamp_min(epsilon)).square().sum(-1)


def hpd_airm_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Optional[Tensor] = None,
    epsilon: float = 1e-6,
) -> Tensor:
    if prediction.shape != target.shape:
        raise ValueError("HPD prediction and target shapes must match")
    distance = airm_distance_squared(prediction, target.detach(), epsilon)
    return _masked_mean(distance, mask, epsilon)


def hpd_geometry_prediction_loss(
    predictions: Mapping[str, Tensor],
    target_bands: Sequence[HPDBandOutput],
    *,
    horizons_seconds: Sequence[float],
    update_rate_hz: float,
    target_masks: Optional[Sequence[Tensor]] = None,
    epsilon: float = 1e-6,
) -> Tensor:
    losses = []
    zero_terms = []
    for band_index, target_band in enumerate(target_bands):
        rank = target_band.covariance.shape[-1]
        for horizon in horizons_seconds:
            key = f"b{band_index}_h{str(float(horizon)).replace('.', 'p')}"
            if key not in predictions:
                continue
            shift = int(round(float(horizon) * update_rate_hz))
            predicted_features = predictions[key]
            if shift < 0:
                raise ValueError("HPD prediction horizon cannot be negative")
            if predicted_features.shape[1] <= shift:
                zero_terms.append(predicted_features.sum() * 0.0)
                continue
            if shift == 0:
                source_features = predicted_features
                target_covariance = target_band.covariance.detach()
                target_mask = (
                    None
                    if target_masks is None
                    else target_masks[band_index]
                )
            else:
                source_features = predicted_features[:, :-shift]
                target_covariance = target_band.covariance[:, shift:].detach()
                target_mask = (
                    None
                    if target_masks is None
                    else target_masks[band_index][:, shift:]
                )
            predicted_covariance = tangent_features_to_hpd(
                source_features,
                rank=rank,
            )
            common = min(
                predicted_covariance.shape[1], target_covariance.shape[1]
            )
            if target_mask is not None:
                target_mask = target_mask[:, :common]
                if not bool(target_mask.any()):
                    zero_terms.append(predicted_features.sum() * 0.0)
                    continue
            losses.append(
                hpd_airm_loss(
                    predicted_covariance[:, :common],
                    target_covariance[:, :common],
                    mask=target_mask,
                    epsilon=epsilon,
                )
            )
    zero = (
        torch.stack(zero_terms).sum()
        if zero_terms
        else None
    )
    if not losses:
        if predictions:
            return (
                next(iter(predictions.values())).sum() * 0.0
                if zero is None
                else zero
            )
        return target_bands[0].tangent.sum() * 0.0
    result = torch.stack(losses).mean()
    return result if zero is None else result + zero


def hpd_tangent_prediction_loss(
    predictions: Mapping[str, Tensor],
    target_bands: Sequence[HPDBandOutput],
    *,
    horizons_seconds: Sequence[float],
    update_rate_hz: float,
    target_masks: Optional[Sequence[Tensor]] = None,
    epsilon: float = 1e-6,
) -> Tensor:
    """Robust tangent loss for the eigendecomposition-free fast HPD head."""

    losses = []
    zero_terms = []
    for band_index, target_band in enumerate(target_bands):
        for horizon in horizons_seconds:
            key = f"b{band_index}_h{str(float(horizon)).replace('.', 'p')}"
            if key not in predictions:
                continue
            shift = int(round(float(horizon) * update_rate_hz))
            prediction = predictions[key]
            if shift < 0:
                raise ValueError("HPD prediction horizon cannot be negative")
            if prediction.shape[1] <= shift:
                zero_terms.append(prediction.sum() * 0.0)
                continue
            if shift == 0:
                source = prediction
                target = target_band.tangent.detach()
                target_mask = (
                    None if target_masks is None else target_masks[band_index]
                )
            else:
                source = prediction[:, :-shift]
                target = target_band.tangent[:, shift:].detach()
                target_mask = (
                    None
                    if target_masks is None
                    else target_masks[band_index][:, shift:]
                )
            common = min(source.shape[1], target.shape[1])
            if source.shape[-1] != target.shape[-1]:
                raise ValueError("fast HPD prediction has wrong tangent dimension")
            if target_mask is not None:
                target_mask = target_mask[:, :common]
                if not bool(target_mask.any()):
                    zero_terms.append(prediction.sum() * 0.0)
                    continue
            coordinate_loss = F.smooth_l1_loss(
                source[:, :common].float(),
                target[:, :common].float(),
                reduction="none",
                beta=1.0,
            ).mean(dim=-1)
            losses.append(_masked_mean(coordinate_loss, target_mask, epsilon))

    zero = torch.stack(zero_terms).sum() if zero_terms else None
    if not losses:
        if predictions:
            return next(iter(predictions.values())).sum() * 0.0
        return target_bands[0].tangent.sum() * 0.0
    result = torch.stack(losses).mean()
    return result if zero is None else result + zero


def time_shift_phase_equivariance_loss(
    original_bands: Sequence[Tensor],
    shifted_bands: Sequence[Tensor],
    *,
    shift_seconds: float | Tensor,
    time_steps: Sequence[Tensor],
    center_frequencies_hz: Sequence[Tensor],
    observabilities: Optional[Sequence[Tensor]] = None,
    original_time_masks: Optional[Sequence[Tensor]] = None,
    shifted_time_masks: Optional[Sequence[Tensor]] = None,
    epsilon: float = 1e-6,
) -> Tensor:
    """Equivariance of demodulated analytic states under a physical time shift."""

    losses = []
    for index, (original, shifted, dt, center) in enumerate(
        zip(
            original_bands,
            shifted_bands,
            time_steps,
            center_frequencies_hz,
        )
    ):
        batch = original.shape[0]
        delta = torch.as_tensor(
            shift_seconds, device=original.device, dtype=torch.float32
        )
        if delta.ndim == 0:
            delta = delta.expand(batch)
        dt = dt.to(original.device)
        sample_shift = max(
            1, int(round(float((delta / dt).median().detach().cpu())))
        )
        if original.shape[-1] <= sample_shift:
            continue

        # Shifted input is delayed. Align it in time and undo the baseband
        # carrier phase exp(-i 2 pi f delta).
        aligned_original = original[..., :-sample_shift]
        aligned_shifted = shifted[..., sample_shift:]
        phase = 2.0 * math.pi * center.to(original.device) * delta
        correction = torch.polar(torch.ones_like(phase), phase)
        while correction.ndim < aligned_shifted.ndim:
            correction = correction.unsqueeze(-1)
        aligned_shifted = aligned_shifted * correction
        observability = None
        if observabilities is not None:
            observability = observabilities[index]
        aligned_time_mask = None
        if original_time_masks is not None and shifted_time_masks is not None:
            aligned_time_mask = (
                original_time_masks[index][:, :-sample_shift]
                & shifted_time_masks[index][:, sample_shift:]
            )
        losses.append(
            complex_latent_prediction_loss(
                aligned_shifted,
                aligned_original.detach(),
                observability=observability,
                time_mask=aligned_time_mask,
                epsilon=epsilon,
            )
        )
    if not losses:
        return original_bands[0].real.sum() * 0.0
    return torch.stack(losses).mean()


class WeightedLossComposer(nn.Module):
    """Apply global weights and a safe warm-up for the HPD objective."""

    def __init__(
        self,
        *,
        latent_weight: float,
        analytic_weight: float,
        view_weight: float,
        hpd_weight: float,
        hpd_fast_weight: float,
        equivariance_weight: float,
        hpd_warmup_steps: int,
        cross_montage_weight: float = 0.0,
        recording_context_weight: float = 0.0,
        recording_event_weight: float = 0.0,
        physiology_weight: float = 0.0,
        cross_band_weight: float = 0.0,
    ):
        super().__init__()
        self.weights = {
            "latent": latent_weight,
            "analytic": analytic_weight,
            "view": view_weight,
            "hpd": hpd_weight,
            "hpd_fast": hpd_fast_weight,
            "equivariance": equivariance_weight,
            "cross_montage": cross_montage_weight,
            "recording_context": recording_context_weight,
            "recording_event": recording_event_weight,
            "physiology": physiology_weight,
            "cross_band": cross_band_weight,
        }
        self.hpd_warmup_steps = hpd_warmup_steps

    def forward(
        self,
        losses: Mapping[str, Tensor],
        *,
        step: int,
    ) -> Dict[str, Tensor]:
        weighted: Dict[str, Tensor] = {}
        total = None
        for name, loss in losses.items():
            if name not in self.weights:
                continue
            weight = self.weights[name]
            if name in {"hpd", "hpd_fast"} and self.hpd_warmup_steps > 0:
                weight *= min(max(step / self.hpd_warmup_steps, 0.0), 1.0)
            weighted[f"weighted/{name}"] = loss * weight
            weighted[f"raw/{name}"] = loss.detach()
            total = (
                weighted[f"weighted/{name}"]
                if total is None
                else total + weighted[f"weighted/{name}"]
            )
        if total is None:
            raise ValueError("no recognized losses were supplied")
        weighted["total"] = total
        return weighted

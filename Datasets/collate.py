"""Batch collation for variable-montage, variable-duration EEG samples."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import (
    EEGBatch,
    EEGMontageTriplet,
    EEGMontageTripletBatch,
    EEGSample,
    LabeledEEGSample,
)


def _promoted_float_dtype(samples: Sequence[EEGSample], attribute: str) -> torch.dtype:
    dtype = getattr(samples[0], attribute).dtype
    for sample in samples[1:]:
        dtype = torch.promote_types(dtype, getattr(sample, attribute).dtype)
    return dtype


def collate_eeg_samples(
    samples: Sequence[EEGSample],
    *,
    pad_value: float = 0.0,
) -> EEGBatch:
    """Pad continuous EEG samples without conflating padding and missingness.

    Channels and time are padded independently. ``channel_padding_mask`` marks
    physically present channels, ``channel_mask`` additionally applies channel
    quality, ``time_mask`` marks real timesteps, and ``observation_mask`` is the
    final per-value validity mask. Coordinate availability is represented by
    ``position_mask``.
    """

    if not samples:
        raise ValueError("cannot collate an empty EEG sample sequence")
    if any(not isinstance(sample, EEGSample) for sample in samples):
        raise TypeError("collate_eeg_samples accepts only EEGSample instances")

    devices = {sample.signal.device for sample in samples}
    if len(devices) != 1:
        raise ValueError("all EEG samples in a batch must be on the same device")
    device = samples[0].signal.device
    tensor_attributes = (
        "timestamps",
        "core_mask",
        "channel_positions",
        "electrode_positions",
        "channel_mask",
        "observation_mask",
    )
    for sample in samples:
        for attribute in tensor_attributes:
            if getattr(sample, attribute).device != device:
                raise ValueError(
                    f"{attribute} and signal must be on the same device"
                )
        if (
            sample.reference_matrix is not None
            and sample.reference_matrix.device != device
        ):
            raise ValueError("reference_matrix and signal must be on the same device")

    batch_size = len(samples)
    # Sparse named electrodes retain their standard slot. Differential rows
    # keep their order and are right-padded without changing physical sensors.
    layouts = [tuple(s.metadata.get("batch_channel_names", ())) for s in samples]
    max_channels = max(max(s.num_channels, len(layout)) for s, layout in zip(samples, layouts))
    max_electrodes = max(sample.electrode_positions.shape[0] for sample in samples)
    max_samples = max(sample.num_samples for sample in samples)
    signal_dtype = _promoted_float_dtype(samples, "signal")
    time_dtype = _promoted_float_dtype(samples, "timestamps")
    position_dtype = _promoted_float_dtype(samples, "channel_positions")
    position_dtype = torch.promote_types(
        position_dtype,
        _promoted_float_dtype(samples, "electrode_positions"),
    )

    signal = torch.full(
        (batch_size, max_channels, max_samples),
        pad_value,
        dtype=signal_dtype,
        device=device,
    )
    timestamps = torch.zeros(
        (batch_size, max_samples), dtype=time_dtype, device=device
    )
    channel_positions = torch.zeros(
        (batch_size, max_channels, 3), dtype=position_dtype, device=device
    )
    electrode_positions = torch.zeros(
        (batch_size, max_electrodes, 3),
        dtype=position_dtype,
        device=device,
    )

    channel_padding_mask = torch.zeros(
        (batch_size, max_channels), dtype=torch.bool, device=device
    )
    channel_mask = torch.zeros_like(channel_padding_mask)
    time_mask = torch.zeros(
        (batch_size, max_samples), dtype=torch.bool, device=device
    )
    core_mask = torch.zeros_like(time_mask)
    observation_mask = torch.zeros(
        (batch_size, max_channels, max_samples),
        dtype=torch.bool,
        device=device,
    )
    position_mask = torch.zeros_like(channel_padding_mask)
    electrode_padding_mask = torch.zeros(
        (batch_size, max_electrodes), dtype=torch.bool, device=device
    )
    electrode_position_mask = torch.zeros_like(electrode_padding_mask)
    observation_matrix = torch.zeros(
        (batch_size, max_channels, max_electrodes),
        dtype=signal_dtype,
        device=device,
    )
    already_differential = torch.zeros(
        batch_size, dtype=torch.bool, device=device
    )

    sampling_rates_hz = torch.full(
        (batch_size,), float("nan"), dtype=torch.float32, device=device
    )
    amplitude_scales = torch.full(
        (batch_size,), float("nan"), dtype=torch.float32, device=device
    )

    for batch_index, sample in enumerate(samples):
        channels, length = sample.signal.shape
        layout = layouts[batch_index]
        rows = [layout.index(name) for name in sample.channel_names] if layout else slice(channels)
        sample_signal = sample.signal.to(dtype=signal_dtype)
        sample_observation_mask = sample.observation_mask.to(
            device=device, dtype=torch.bool
        )
        safe_signal = torch.where(
            sample_observation_mask,
            sample_signal,
            torch.as_tensor(pad_value, dtype=signal_dtype, device=device),
        )

        signal[batch_index, rows, :length] = safe_signal
        timestamps[batch_index, :length] = sample.timestamps.to(dtype=time_dtype)
        channel_padding_mask[batch_index, rows] = True
        channel_mask[batch_index, rows] = sample.channel_mask.to(
            device=device, dtype=torch.bool
        )
        time_mask[batch_index, :length] = True
        core_mask[batch_index, :length] = sample.core_mask.to(
            device=device, dtype=torch.bool
        )
        observation_mask[batch_index, rows, :length] = sample_observation_mask

        sample_positions = sample.channel_positions.to(dtype=position_dtype)
        finite_positions = torch.isfinite(sample_positions).all(dim=-1)
        position_mask[batch_index, rows] = finite_positions
        channel_positions[batch_index, rows] = torch.where(
            finite_positions[:, None],
            sample_positions,
            torch.zeros((), dtype=position_dtype, device=device),
        )

        physical_positions = sample.electrode_positions.to(dtype=position_dtype)
        electrodes = physical_positions.shape[0]
        finite_electrodes = torch.isfinite(physical_positions).all(dim=-1)
        electrode_padding_mask[batch_index, :electrodes] = True
        electrode_position_mask[batch_index, :electrodes] = finite_electrodes
        electrode_positions[batch_index, :electrodes] = torch.where(
            finite_electrodes[:, None],
            physical_positions,
            torch.zeros((), dtype=position_dtype, device=device),
        )

        if sample.reference_matrix is None:
            observation_matrix[
                batch_index, rows, :electrodes
            ] = torch.eye(channels, dtype=signal_dtype, device=device)
        else:
            observation_matrix[
                batch_index, rows, :electrodes
            ] = sample.reference_matrix.to(dtype=signal_dtype)
        already_differential[batch_index] = sample.already_differential

        if sample.sampling_rate_hz is not None:
            sampling_rates_hz[batch_index] = float(sample.sampling_rate_hz)
        if sample.amplitude_scale is not None:
            amplitude_scales[batch_index] = float(sample.amplitude_scale)
        else:
            scale_mask = (
                sample_observation_mask
                & sample.channel_mask[:, None]
                & sample.core_mask[None, :]
            )
            scale_values = sample_signal.abs()[scale_mask]
            if scale_values.numel() == 0:
                raise ValueError(
                    "amplitude_scale inference requires visible core EEG values"
                )
            amplitude_scales[batch_index] = scale_values.median().clamp_min(
                torch.finfo(signal_dtype).eps
            )

    return EEGBatch(
        signal=signal,
        timestamps=timestamps,
        channel_positions=channel_positions,
        electrode_positions=electrode_positions,
        channel_padding_mask=channel_padding_mask,
        channel_mask=channel_mask,
        time_mask=time_mask,
        core_mask=core_mask,
        observation_mask=observation_mask,
        position_mask=position_mask,
        electrode_padding_mask=electrode_padding_mask,
        electrode_position_mask=electrode_position_mask,
        observation_matrix=observation_matrix,
        already_differential=already_differential,
        dataset_ids=tuple(sample.dataset_id for sample in samples),
        subject_ids=tuple(sample.subject_id for sample in samples),
        recording_ids=tuple(sample.recording_id for sample in samples),
        canonical_subject_ids=tuple(
            sample.canonical_subject_id for sample in samples
        ),
        canonical_recording_ids=tuple(
            sample.canonical_recording_id for sample in samples
        ),
        content_checksums=tuple(sample.content_checksum for sample in samples),
        channel_names=tuple(layout or tuple(s.channel_names) for s, layout in zip(samples, layouts)),
        electrode_names=tuple(tuple(sample.electrode_names) for sample in samples),
        sampling_rates_hz=sampling_rates_hz,
        references=tuple(sample.reference for sample in samples),
        amplitude_scales=amplitude_scales,
        metadata=tuple(dict(sample.metadata) for sample in samples),
    )


pad_and_collate_eeg = collate_eeg_samples


def collate_montage_triplets(
    samples: Sequence[EEGMontageTriplet],
) -> EEGMontageTripletBatch:
    if not samples:
        raise ValueError("cannot collate an empty montage triplet sequence")
    if any(not isinstance(sample, EEGMontageTriplet) for sample in samples):
        raise TypeError(
            "collate_montage_triplets accepts only EEGMontageTriplet instances"
        )
    return EEGMontageTripletBatch(
        full64=collate_eeg_samples([sample.full64 for sample in samples]),
        subset32=collate_eeg_samples([sample.subset32 for sample in samples]),
        standard19=collate_eeg_samples(
            [sample.standard19 for sample in samples]
        ),
    )


def collate_labeled_eeg_samples(
    samples: Sequence[LabeledEEGSample],
) -> tuple[EEGBatch, torch.Tensor, str]:
    if not samples:
        raise ValueError("cannot collate an empty labelled sample sequence")
    task_ids = {sample.task_id for sample in samples}
    if len(task_ids) != 1:
        raise ValueError("one downstream batch cannot mix different task_ids")
    splits = {sample.split for sample in samples}
    if len(splits) != 1:
        raise ValueError("one downstream batch cannot mix train/validation/test")
    batch = collate_eeg_samples([sample.eeg for sample in samples])
    targets = [
        sample.target
        if torch.is_tensor(sample.target)
        else torch.as_tensor(sample.target)
        for sample in samples
    ]
    return (
        batch,
        torch.stack(targets).to(batch.signal.device),
        next(iter(splits)),
    )

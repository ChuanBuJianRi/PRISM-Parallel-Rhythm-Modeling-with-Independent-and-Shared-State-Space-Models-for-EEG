"""Core data contracts for continuous, tokenizer-free EEG modelling.

This module deliberately contains no file-format or dataset-specific logic.
Dataset adapters should construct :class:`EEGSample` instances and leave
padding to the collate function.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Mapping, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset


def _require_non_empty_identifier(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(slots=True)
class EEGSample:
    """One unpadded continuous EEG segment.

    Args:
        signal: EEG values with shape ``[channels, time]``.
        dataset_id: Stable source-dataset identifier.
        subject_id: Dataset-scoped subject identifier.
        recording_id: Dataset-scoped recording identifier.
        canonical_subject_id: Cross-dataset/source-lineage subject identity used
            for leakage audits. Dataset adapters must not synthesize a new value
            for derived corpora that share the same underlying patient.
        canonical_recording_id: Cross-version/source-lineage recording identity.
        content_checksum: Checksum of the immutable source recording.
        timestamps: Strictly increasing physical or recording-relative times,
            shape ``[time]``. If omitted, they are derived from
            ``sampling_rate_hz``.
        core_mask: Region that may contribute to losses and pooling. Samples in
            left/right transform halo are False even though they remain valid
            model input.
        channel_positions: Electrode coordinates with shape ``[channels, 3]``.
            Unknown coordinates may be NaN and are exposed through a position
            mask after collation.
        channel_names: Channel labels in the same order as ``signal``.
        channel_mask: Per-channel quality mask. False denotes a present but
            unusable channel, not padding.
        observation_mask: Per-value validity mask with shape
            ``[channels, time]``. Non-finite signal values are always invalid.
        sampling_rate_hz: Nominal sampling rate, when defined.
        reference: Human-readable reference or derivation description.
        reference_matrix: Optional measurement/reference operator whose first
            dimension is the observed channel dimension and second dimension
            indexes ``electrode_positions``.
        amplitude_scale: Optional physical scale retained before normalization.
        metadata: Additional immutable-by-convention provenance. Suggested
            fields include session, site, device, montage, unit and checksum.
    """

    signal: Tensor
    dataset_id: str
    subject_id: str
    recording_id: str
    canonical_subject_id: str
    canonical_recording_id: str
    content_checksum: str
    timestamps: Tensor | None = None
    core_mask: Tensor | None = None
    channel_positions: Tensor | None = None
    electrode_positions: Tensor | None = None
    channel_names: Sequence[str] = ()
    electrode_names: Sequence[str] = ()
    channel_mask: Tensor | None = None
    observation_mask: Tensor | None = None
    sampling_rate_hz: float | None = None
    reference: str | None = None
    reference_matrix: Tensor | None = None
    already_differential: bool = False
    amplitude_scale: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.signal, Tensor):
            raise TypeError("signal must be a torch.Tensor")
        if self.signal.ndim != 2:
            raise ValueError(
                f"signal must have shape [channels, time], got {tuple(self.signal.shape)}"
            )
        if not self.signal.is_floating_point():
            raise TypeError("signal must use a floating-point dtype")

        num_channels, num_samples = self.signal.shape
        if num_channels < 1 or num_samples < 1:
            raise ValueError("signal must contain at least one channel and time sample")

        _require_non_empty_identifier("dataset_id", self.dataset_id)
        _require_non_empty_identifier("subject_id", self.subject_id)
        _require_non_empty_identifier("recording_id", self.recording_id)
        # Never synthesize these identities from dataset-scoped IDs.  Doing so
        # would make one source patient look different in derived corpora such
        # as TUEG/TUAB/TUEV and silently defeat subject-level leakage checks.
        if self.canonical_subject_id is None:
            raise ValueError(
                "canonical_subject_id is required; dataset adapters must use "
                "a cross-dataset/source-lineage identity"
            )
        if self.canonical_recording_id is None:
            raise ValueError(
                "canonical_recording_id is required; dataset adapters must use "
                "a cross-version/source-lineage identity"
            )
        if self.content_checksum is None:
            raise ValueError(
                "content_checksum is required for every source recording"
            )
        _require_non_empty_identifier(
            "canonical_subject_id", self.canonical_subject_id
        )
        _require_non_empty_identifier(
            "canonical_recording_id", self.canonical_recording_id
        )
        _require_non_empty_identifier("content_checksum", self.content_checksum)
        checksum = self.content_checksum.strip().lower()
        if checksum.startswith("sha256:"):
            checksum = checksum.removeprefix("sha256:")
        if len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ):
            raise ValueError(
                "content_checksum must be a 64-character SHA-256 hex digest"
            )
        self.content_checksum = checksum

        if self.sampling_rate_hz is not None and self.sampling_rate_hz <= 0:
            raise ValueError("sampling_rate_hz must be positive")

        if self.timestamps is None:
            if self.sampling_rate_hz is None:
                raise ValueError(
                    "provide timestamps or sampling_rate_hz so physical time is defined"
                )
            self.timestamps = torch.arange(
                num_samples, dtype=self.signal.dtype, device=self.signal.device
            ) / float(self.sampling_rate_hz)
        elif not isinstance(self.timestamps, Tensor):
            raise TypeError("timestamps must be a torch.Tensor")

        if self.timestamps.ndim != 1 or self.timestamps.shape[0] != num_samples:
            raise ValueError(
                "timestamps must have shape [time] matching signal; "
                f"got {tuple(self.timestamps.shape)} for {num_samples} samples"
            )
        if not self.timestamps.is_floating_point():
            raise TypeError("timestamps must use a floating-point dtype")
        if not bool(torch.isfinite(self.timestamps).all()):
            raise ValueError("timestamps must be finite")
        if num_samples > 1 and not bool(
            (self.timestamps[1:] > self.timestamps[:-1]).all()
        ):
            raise ValueError("timestamps must be strictly increasing")

        if self.core_mask is None:
            self.core_mask = torch.ones(
                num_samples, dtype=torch.bool, device=self.signal.device
            )
        elif not isinstance(self.core_mask, Tensor):
            raise TypeError("core_mask must be a torch.Tensor")
        if self.core_mask.shape != (num_samples,):
            raise ValueError("core_mask must have shape [time] matching signal")
        self.core_mask = self.core_mask.to(dtype=torch.bool)
        if not bool(self.core_mask.any()):
            raise ValueError("core_mask must contain at least one supervised sample")

        if self.channel_positions is None:
            self.channel_positions = torch.full(
                (num_channels, 3),
                float("nan"),
                dtype=self.signal.dtype,
                device=self.signal.device,
            )
        elif not isinstance(self.channel_positions, Tensor):
            raise TypeError("channel_positions must be a torch.Tensor")
        if self.channel_positions.shape != (num_channels, 3):
            raise ValueError(
                "channel_positions must have shape [channels, 3]; "
                f"got {tuple(self.channel_positions.shape)}"
            )
        if not self.channel_positions.is_floating_point():
            raise TypeError("channel_positions must use a floating-point dtype")

        names = tuple(self.channel_names)
        if names and len(names) != num_channels:
            raise ValueError(
                "channel_names must be empty or contain one name per signal channel"
            )
        if any(not isinstance(name, str) for name in names):
            raise TypeError("every channel name must be a string")
        self.channel_names = names

        if self.electrode_positions is None:
            self.electrode_positions = self.channel_positions.clone()
        elif not isinstance(self.electrode_positions, Tensor):
            raise TypeError("electrode_positions must be a torch.Tensor")
        if (
            self.electrode_positions.ndim != 2
            or self.electrode_positions.shape[-1] != 3
        ):
            raise ValueError("electrode_positions must have shape [physical, 3]")
        if not self.electrode_positions.is_floating_point():
            raise TypeError("electrode_positions must use a floating-point dtype")
        num_electrodes = self.electrode_positions.shape[0]

        electrode_names = tuple(self.electrode_names)
        if electrode_names and len(electrode_names) != num_electrodes:
            raise ValueError(
                "electrode_names must be empty or contain one name per physical electrode"
            )
        if any(not isinstance(name, str) for name in electrode_names):
            raise TypeError("every electrode name must be a string")
        self.electrode_names = electrode_names

        if self.channel_mask is None:
            self.channel_mask = torch.ones(
                num_channels, dtype=torch.bool, device=self.signal.device
            )
        elif not isinstance(self.channel_mask, Tensor):
            raise TypeError("channel_mask must be a torch.Tensor")
        if self.channel_mask.shape != (num_channels,):
            raise ValueError(
                "channel_mask must have shape [channels]; "
                f"got {tuple(self.channel_mask.shape)}"
            )
        self.channel_mask = self.channel_mask.to(dtype=torch.bool)

        finite_signal = torch.isfinite(self.signal)
        if self.observation_mask is None:
            self.observation_mask = finite_signal
        elif not isinstance(self.observation_mask, Tensor):
            raise TypeError("observation_mask must be a torch.Tensor")
        if self.observation_mask.shape != (num_channels, num_samples):
            raise ValueError(
                "observation_mask must match signal shape; "
                f"got {tuple(self.observation_mask.shape)}"
            )
        self.observation_mask = (
            self.observation_mask.to(dtype=torch.bool)
            & finite_signal
            & self.channel_mask[:, None]
        )

        if self.reference_matrix is not None:
            if not isinstance(self.reference_matrix, Tensor):
                raise TypeError("reference_matrix must be a torch.Tensor")
            if self.reference_matrix.ndim != 2:
                raise ValueError("reference_matrix must be two-dimensional")
            if self.reference_matrix.shape[0] != num_channels:
                raise ValueError(
                    "reference_matrix first dimension must match signal channels"
                )
            if self.reference_matrix.shape[1] != num_electrodes:
                raise ValueError(
                    "reference_matrix second dimension must match physical electrodes"
                )
        elif num_electrodes != num_channels:
            raise ValueError(
                "reference_matrix is required when observed channels and physical "
                "electrodes have different counts"
            )
        if not isinstance(self.already_differential, bool):
            raise TypeError("already_differential must be bool")

        if self.amplitude_scale is not None and self.amplitude_scale <= 0:
            raise ValueError("amplitude_scale must be positive")

        self.metadata = dict(self.metadata)

    @property
    def num_channels(self) -> int:
        return int(self.signal.shape[0])

    @property
    def num_samples(self) -> int:
        return int(self.signal.shape[1])


@dataclass(slots=True)
class EEGBatch:
    """A padded EEG minibatch with explicit validity and provenance masks."""

    signal: Tensor
    timestamps: Tensor
    channel_positions: Tensor
    electrode_positions: Tensor
    channel_padding_mask: Tensor
    channel_mask: Tensor
    time_mask: Tensor
    core_mask: Tensor
    observation_mask: Tensor
    position_mask: Tensor
    electrode_padding_mask: Tensor
    electrode_position_mask: Tensor
    observation_matrix: Tensor
    already_differential: Tensor
    dataset_ids: tuple[str, ...]
    subject_ids: tuple[str, ...]
    recording_ids: tuple[str, ...]
    canonical_subject_ids: tuple[str, ...]
    canonical_recording_ids: tuple[str, ...]
    content_checksums: tuple[str, ...]
    channel_names: tuple[tuple[str, ...], ...]
    electrode_names: tuple[tuple[str, ...], ...]
    sampling_rates_hz: Tensor
    references: tuple[str | None, ...]
    amplitude_scales: Tensor
    metadata: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if self.signal.ndim != 3:
            raise ValueError("batched signal must have shape [batch, channels, time]")
        batch_size, num_channels, num_samples = self.signal.shape
        num_electrodes = self.electrode_positions.shape[1]
        expected_shapes = {
            "timestamps": (batch_size, num_samples),
            "channel_positions": (batch_size, num_channels, 3),
            "channel_padding_mask": (batch_size, num_channels),
            "channel_mask": (batch_size, num_channels),
            "time_mask": (batch_size, num_samples),
            "core_mask": (batch_size, num_samples),
            "observation_mask": (batch_size, num_channels, num_samples),
            "position_mask": (batch_size, num_channels),
            "electrode_positions": (batch_size, num_electrodes, 3),
            "electrode_padding_mask": (batch_size, num_electrodes),
            "electrode_position_mask": (batch_size, num_electrodes),
            "observation_matrix": (
                batch_size,
                num_channels,
                num_electrodes,
            ),
            "already_differential": (batch_size,),
            "sampling_rates_hz": (batch_size,),
            "amplitude_scales": (batch_size,),
        }
        for name, expected in expected_shapes.items():
            value = getattr(self, name)
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"{name} must have shape {expected}, got {tuple(value.shape)}"
                )

        bool_fields = (
            "channel_padding_mask",
            "channel_mask",
            "time_mask",
            "core_mask",
            "observation_mask",
            "position_mask",
            "electrode_padding_mask",
            "electrode_position_mask",
            "already_differential",
        )
        if any(getattr(self, name).dtype != torch.bool for name in bool_fields):
            raise TypeError("all batch masks must have dtype torch.bool")

        if bool((self.channel_mask & ~self.channel_padding_mask).any()):
            raise ValueError("channel_mask cannot mark padded channels as valid")
        if bool((self.core_mask & ~self.time_mask).any()):
            raise ValueError("core_mask must lie inside real time support")
        if bool((~self.core_mask.any(dim=1)).any()):
            raise ValueError("every sample must contain a non-empty core region")
        support = self.channel_mask[:, :, None] & self.time_mask[:, None, :]
        if bool((self.observation_mask & ~support).any()):
            raise ValueError("observation_mask must lie inside valid channel/time support")
        if bool((self.position_mask & ~self.channel_padding_mask).any()):
            raise ValueError("position_mask cannot mark padded channels as valid")
        if bool(
            (self.electrode_position_mask & ~self.electrode_padding_mask).any()
        ):
            raise ValueError(
                "electrode_position_mask cannot mark padded electrodes as valid"
            )

        sequence_fields = (
            self.dataset_ids,
            self.subject_ids,
            self.recording_ids,
            self.canonical_subject_ids,
            self.canonical_recording_ids,
            self.content_checksums,
            self.channel_names,
            self.electrode_names,
            self.references,
            self.metadata,
        )
        if any(len(values) != batch_size for values in sequence_fields):
            raise ValueError("all provenance fields must contain one item per sample")

    @property
    def batch_size(self) -> int:
        return int(self.signal.shape[0])

    @property
    def channel_counts(self) -> Tensor:
        """Number of present channels before quality masking."""

        return self.channel_padding_mask.sum(dim=1)

    @property
    def sample_lengths(self) -> Tensor:
        return self.time_mask.sum(dim=1)

    @property
    def coordinates(self) -> Tensor:
        """Alias used by geometry-aware model components."""

        return self.electrode_positions

    @property
    def valid_mask(self) -> Tensor:
        """Alias for the finest-grained observation mask."""

        return self.observation_mask

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> "EEGBatch":
        """Move tensor fields while retaining Python provenance metadata."""

        tensor_names = (
            "signal",
            "timestamps",
            "channel_positions",
            "electrode_positions",
            "channel_padding_mask",
            "channel_mask",
            "time_mask",
            "core_mask",
            "observation_mask",
            "position_mask",
            "electrode_padding_mask",
            "electrode_position_mask",
            "observation_matrix",
            "already_differential",
            "sampling_rates_hz",
            "amplitude_scales",
        )
        updates = {
            name: getattr(self, name).to(device=device, non_blocking=non_blocking)
            for name in tensor_names
        }
        return replace(self, **updates)


@dataclass(slots=True)
class EEGMontageTriplet:
    """The same EEG chunk observed with the 64, 32 and 19 channel montages."""

    full64: EEGSample
    subset32: EEGSample
    standard19: EEGSample

    def __post_init__(self) -> None:
        samples = (self.full64, self.subset32, self.standard19)
        if any(not isinstance(sample, EEGSample) for sample in samples):
            raise TypeError("montage triplets must contain EEGSample instances")
        identities = {
            (
                sample.canonical_subject_id,
                sample.canonical_recording_id,
                sample.content_checksum,
            )
            for sample in samples
        }
        if len(identities) != 1:
            raise ValueError(
                "montage triplet subject/recording/checksum identities must match"
            )
        expected_montages = ("full64", "subset32", "standard19")
        for sample, expected in zip(samples, expected_montages):
            if sample.metadata.get("montage") != expected:
                raise ValueError(
                    f"montage triplet branch {expected!r} has incorrect metadata"
                )
        lengths = {sample.num_samples for sample in samples}
        rates = {sample.sampling_rate_hz for sample in samples}
        if len(lengths) != 1 or len(rates) != 1:
            raise ValueError("montage triplet branches must share time support")
        if not all(
            torch.equal(sample.timestamps, self.full64.timestamps)
            and torch.equal(sample.core_mask, self.full64.core_mask)
            for sample in samples[1:]
        ):
            raise ValueError("montage triplet timestamps/core masks must match")


@dataclass(slots=True)
class EEGMontageTripletBatch:
    """Collated, provenance-aligned montage triplets."""

    full64: EEGBatch
    subset32: EEGBatch
    standard19: EEGBatch

    def __post_init__(self) -> None:
        batches = (self.full64, self.subset32, self.standard19)
        if any(not isinstance(batch, EEGBatch) for batch in batches):
            raise TypeError("montage triplet batches must contain EEGBatch instances")
        if len({batch.batch_size for batch in batches}) != 1:
            raise ValueError("montage triplet branches must share a batch size")
        for field_name in (
            "canonical_subject_ids",
            "canonical_recording_ids",
            "content_checksums",
        ):
            values = [getattr(batch, field_name) for batch in batches]
            if values[1:] != values[:-1]:
                raise ValueError(
                    "montage triplet subject/recording/checksum identities must match"
                )
        if not all(
            torch.equal(batch.timestamps, self.full64.timestamps)
            and torch.equal(batch.time_mask, self.full64.time_mask)
            and torch.equal(batch.core_mask, self.full64.core_mask)
            for batch in batches[1:]
        ):
            raise ValueError("montage triplet batch time support must match")

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> "EEGMontageTripletBatch":
        return replace(
            self,
            full64=self.full64.to(device, non_blocking=non_blocking),
            subset32=self.subset32.to(device, non_blocking=non_blocking),
            standard19=self.standard19.to(device, non_blocking=non_blocking),
        )


class BaseEEGDataset(Dataset[EEGSample], ABC):
    """Abstract contract implemented by future manifest-backed EEG datasets."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of addressable continuous segments."""

    @abstractmethod
    def __getitem__(self, index: int) -> EEGSample:
        """Return one unpadded sample with complete provenance."""


@dataclass(slots=True)
class LabeledEEGSample:
    """A downstream target attached to one provenance-complete EEG sample."""

    eeg: EEGSample
    target: Tensor | int | float
    task_id: str
    split: Literal[
        "downstream_train",
        "downstream_validation",
        "downstream_test",
    ]

    def __post_init__(self) -> None:
        if not isinstance(self.eeg, EEGSample):
            raise TypeError("eeg must be an EEGSample")
        _require_non_empty_identifier("task_id", self.task_id)
        if self.split not in {
            "downstream_train",
            "downstream_validation",
            "downstream_test",
        }:
            raise ValueError("split must use an audited downstream partition name")
        if torch.is_tensor(self.target) and self.target.ndim > 1:
            raise ValueError("target must be scalar or one-dimensional")


class BaseLabeledEEGDataset(Dataset[LabeledEEGSample], ABC):
    @abstractmethod
    def __len__(self) -> int:
        """Return the number of labelled continuous segments."""

    @abstractmethod
    def __getitem__(self, index: int) -> LabeledEEGSample:
        """Return an EEG sample and its downstream target."""

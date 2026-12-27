"""Manifest-backed EEGMMIDB datasets."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
from torch import Tensor

from Utils.config import DataConfig

from ..base import (
    BaseEEGDataset,
    BaseLabeledEEGDataset,
    EEGMontageTriplet,
    EEGSample,
    LabeledEEGSample,
)
from ..leakage import (
    LeakageAuditCertificate,
    LeakageAuditError,
    audit_manifest_partitions,
)
from .manifest import load_jsonl, rows_by_partition
from .montages import MONTAGE_SAMPLE_WEIGHTS, MontageName, montage_channel_names
from .reader import load_recording_segment

WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
CORE_SECONDS = 10.0
STRIDE_SECONDS = 10.0


@dataclass(frozen=True)
class ChunkIndex:
    row_index: int
    start_sample: int


@dataclass(frozen=True)
class MotorImageryTrialIndex:
    row_index: int
    start_sample: int
    num_samples: int
    target: int
    event_label: str
    onset_seconds: float
    duration_seconds: float


def _assert_cross_manifest_subject_isolation(
    primary_rows: Sequence[Mapping[str, Any]],
    exclusion_paths: Sequence[Path],
) -> None:
    held_out_subjects: set[str] = set()
    for path in exclusion_paths:
        for row in load_jsonl(path):
            if row["split"] in {"downstream_validation", "downstream_test"}:
                held_out_subjects.add(row["canonical_subject_id"])
    if not held_out_subjects:
        return
    leaked = sorted(
        {
            row["canonical_subject_id"]
            for row in primary_rows
            if row["canonical_subject_id"] in held_out_subjects
        }
    )
    if leaked:
        raise LeakageAuditError(
            "pretraining manifest includes subjects reserved for downstream holdouts: "
            + ", ".join(leaked)
        )


def _choose_montage(rng: random.Random) -> MontageName:
    draw = rng.random()
    cumulative = 0.0
    for montage, weight in MONTAGE_SAMPLE_WEIGHTS.items():
        cumulative += weight
        if draw <= cumulative:
            return montage
    return "standard19"


def _seconds_to_samples(seconds: float, sampling_rate_hz: float) -> int:
    return max(1, int(round(seconds * sampling_rate_hz)))


class EEGMMIDBChunkDataset(BaseEEGDataset):
    """Continuous EEG chunks for pretraining or mechanism validation."""

    def __init__(
        self,
        *,
        manifest_rows: list[dict[str, Any]],
        dataset_root: Path,
        split: str,
        certificate: LeakageAuditCertificate,
        chunk_seconds: float = CORE_SECONDS,
        window_seconds: float = WINDOW_SECONDS,
        halo_seconds: float = HALO_SECONDS,
        stride_seconds: float = STRIDE_SECONDS,
        montage: MontageName | Literal["random"] = "standard19",
        seed: int = 2026,
    ) -> None:
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self.chunk_seconds = chunk_seconds
        self.window_seconds = window_seconds
        self.halo_seconds = halo_seconds
        self.stride_seconds = stride_seconds
        self.montage = montage
        self.rng = random.Random(seed)
        self._chunk_indices = self._build_chunk_indices()

    def _build_chunk_indices(self) -> list[ChunkIndex]:
        indices: list[ChunkIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            sampling_rate_hz = float(row["sampling_rate_hz"])
            window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
            stride_samples = _seconds_to_samples(self.stride_seconds, sampling_rate_hz)
            duration_samples = self._recording_length(row)
            if duration_samples < window_samples:
                continue
            start = 0
            while start + window_samples <= duration_samples:
                indices.append(ChunkIndex(row_index=row_index, start_sample=start))
                start += stride_samples
        if not indices:
            raise ValueError("manifest produced zero valid pretraining chunks")
        return indices

    def _recording_length(self, row: Mapping[str, Any]) -> int:
        path = self.dataset_root / row["signal_path"]
        import pyedflib

        reader = pyedflib.EdfReader(str(path))
        try:
            return int(reader.getNSamples()[0])
        finally:
            reader.close()

    def __len__(self) -> int:
        return len(self._chunk_indices)

    @property
    def chunk_subject_ids(self) -> tuple[str, ...]:
        """Canonical subject identity aligned with addressable chunk indices."""

        return tuple(
            str(self.manifest_rows[chunk.row_index]["canonical_subject_id"])
            for chunk in self._chunk_indices
        )

    @property
    def chunk_sampling_rates_hz(self) -> tuple[float, ...]:
        """Sampling rate aligned with addressable chunk indices."""

        return tuple(
            float(self.manifest_rows[chunk.row_index]["sampling_rate_hz"])
            for chunk in self._chunk_indices
        )

    def __getitem__(self, index: int) -> EEGSample:
        chunk = self._chunk_indices[index]
        row = self.manifest_rows[chunk.row_index]
        sampling_rate_hz = float(row["sampling_rate_hz"])
        window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
        halo_samples = _seconds_to_samples(self.halo_seconds, sampling_rate_hz)
        source_channels = list(row["channel_names"])
        montage = (
            self.montage if self.montage != "random" else _choose_montage(self.rng)
        )
        selected_channels = montage_channel_names(
            montage,
            source_channel_names=source_channels,
        )
        signal_path = self.dataset_root / row["signal_path"]
        signal, positions, channel_names = load_recording_segment(
            signal_path,
            channel_names=selected_channels,
            start_sample=chunk.start_sample,
            num_samples=window_samples,
        )
        core_mask = torch.zeros(window_samples, dtype=torch.bool)
        core_mask[halo_samples : window_samples - halo_samples] = True
        return EEGSample(
            signal=signal,
            dataset_id=row["dataset_id"],
            subject_id=row["subject_id"],
            recording_id=row["recording_id"],
            canonical_subject_id=row["canonical_subject_id"],
            canonical_recording_id=row["canonical_recording_id"],
            content_checksum=row["content_checksum"],
            channel_positions=positions,
            electrode_positions=positions.clone(),
            channel_names=channel_names,
            channel_mask=torch.ones(len(channel_names), dtype=torch.bool),
            sampling_rate_hz=sampling_rate_hz,
            reference=row["reference"],
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=core_mask,
            metadata={
                "montage": montage,
                "physical_unit": row["physical_unit"],
                "split": row["split"],
            },
        )


class EEGMMIDBMontageTripletDataset(EEGMMIDBChunkDataset):
    """Read a chunk once and expose its exact full64/subset32/standard19 views."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(montage="full64", **kwargs)

    @staticmethod
    def _select_montage(
        full: EEGSample,
        montage: Literal["subset32", "standard19"],
    ) -> EEGSample:
        selected_names = montage_channel_names(
            montage,
            source_channel_names=list(full.channel_names),
        )
        lookup = {name.upper(): index for index, name in enumerate(full.channel_names)}
        indices = torch.tensor(
            [lookup[name.upper()] for name in selected_names],
            dtype=torch.long,
            device=full.signal.device,
        )
        return EEGSample(
            signal=full.signal.index_select(0, indices).clone(),
            dataset_id=full.dataset_id,
            subject_id=full.subject_id,
            recording_id=full.recording_id,
            canonical_subject_id=full.canonical_subject_id,
            canonical_recording_id=full.canonical_recording_id,
            content_checksum=full.content_checksum,
            timestamps=full.timestamps.clone(),
            core_mask=full.core_mask.clone(),
            channel_positions=full.channel_positions.index_select(0, indices).clone(),
            electrode_positions=full.electrode_positions.index_select(
                0, indices
            ).clone(),
            channel_names=selected_names,
            channel_mask=full.channel_mask.index_select(0, indices).clone(),
            observation_mask=full.observation_mask.index_select(0, indices).clone(),
            sampling_rate_hz=full.sampling_rate_hz,
            reference=full.reference,
            already_differential=full.already_differential,
            amplitude_scale=None,
            metadata={**full.metadata, "montage": montage},
        )

    def __getitem__(self, index: int) -> EEGMontageTriplet:
        full = super().__getitem__(index)
        return EEGMontageTriplet(
            full64=full,
            subset32=self._select_montage(full, "subset32"),
            standard19=self._select_montage(full, "standard19"),
        )


class EEGMMIDBMotorImageryDataset(BaseLabeledEEGDataset):
    """T1/T2 motor-imagery trials from EEGMMIDB EDF annotations."""

    def __init__(
        self,
        *,
        manifest_rows: list[dict[str, Any]],
        dataset_root: Path,
        split: str,
        task_id: str,
        certificate: LeakageAuditCertificate,
        montage: MontageName = "standard19",
    ) -> None:
        self.manifest_rows = [row for row in manifest_rows if row["split"] == split]
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.montage = montage
        self.leakage_audit_certificate = certificate
        if not self.manifest_rows:
            raise ValueError(f"no downstream rows for split {split!r}")
        if task_id != "motor_imagery":
            raise ValueError(f"unsupported EEGMMIDB task_id: {task_id!r}")
        unexpected_tasks = {
            str(row.get("task_id", "")) for row in self.manifest_rows
        } - {task_id}
        if unexpected_tasks:
            raise ValueError(
                "downstream manifest rows do not match task_id "
                f"{task_id!r}: {sorted(unexpected_tasks)}"
            )
        self.excluded_out_of_bounds_trials = 0
        self._trial_indices = self._build_trial_indices()

    def _build_trial_indices(self) -> list[MotorImageryTrialIndex]:
        import pyedflib

        indices: list[MotorImageryTrialIndex] = []
        label_to_target = {"T1": 0, "T2": 1}
        for row_index, row in enumerate(self.manifest_rows):
            signal_path = self.dataset_root / row["signal_path"]
            reader = pyedflib.EdfReader(str(signal_path))
            try:
                sampling_rate_hz = float(reader.getSampleFrequency(0))
                recording_length = int(reader.getNSamples()[0])
                onsets, durations, labels = reader.readAnnotations()
            finally:
                reader.close()
            expected_rate = float(row["sampling_rate_hz"])
            if abs(sampling_rate_hz - expected_rate) > 1e-6:
                raise ValueError(
                    f"sampling rate changed for {signal_path}: "
                    f"manifest={expected_rate}, EDF={sampling_rate_hz}"
                )
            for onset, duration, raw_label in zip(onsets, durations, labels):
                event_label = str(raw_label).strip()
                if event_label not in label_to_target:
                    continue
                onset_seconds = float(onset)
                duration_seconds = float(duration)
                if duration_seconds <= 0:
                    raise ValueError(
                        f"{signal_path} has a non-positive {event_label} duration"
                    )
                start_sample = int(round(onset_seconds * sampling_rate_hz))
                num_samples = int(round(duration_seconds * sampling_rate_hz))
                if start_sample < 0 or start_sample + num_samples > recording_length:
                    self.excluded_out_of_bounds_trials += 1
                    continue
                indices.append(
                    MotorImageryTrialIndex(
                        row_index=row_index,
                        start_sample=start_sample,
                        num_samples=num_samples,
                        target=label_to_target[event_label],
                        event_label=event_label,
                        onset_seconds=onset_seconds,
                        duration_seconds=duration_seconds,
                    )
                )
        if not indices:
            raise ValueError("manifest produced zero motor-imagery trials")
        return indices

    def __len__(self) -> int:
        return len(self._trial_indices)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(item.target for item in self._trial_indices)

    @property
    def trial_sampling_rates_hz(self) -> tuple[float, ...]:
        """Sampling rate aligned with addressable motor-imagery trials."""

        return tuple(
            float(self.manifest_rows[trial.row_index]["sampling_rate_hz"])
            for trial in self._trial_indices
        )

    def __getitem__(self, index: int) -> LabeledEEGSample:
        trial = self._trial_indices[index]
        row = self.manifest_rows[trial.row_index]
        source_channels = list(row["channel_names"])
        selected_channels = montage_channel_names(
            self.montage,
            source_channel_names=source_channels,
        )
        signal, positions, channel_names = load_recording_segment(
            self.dataset_root / row["signal_path"],
            channel_names=selected_channels,
            start_sample=trial.start_sample,
            num_samples=trial.num_samples,
        )
        eeg = EEGSample(
            signal=signal,
            dataset_id=row["dataset_id"],
            subject_id=row["subject_id"],
            recording_id=row["recording_id"],
            canonical_subject_id=row["canonical_subject_id"],
            canonical_recording_id=row["canonical_recording_id"],
            content_checksum=row["content_checksum"],
            channel_positions=positions,
            electrode_positions=positions.clone(),
            channel_names=channel_names,
            channel_mask=torch.ones(len(channel_names), dtype=torch.bool),
            sampling_rate_hz=float(row["sampling_rate_hz"]),
            reference=row["reference"],
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=torch.ones(trial.num_samples, dtype=torch.bool),
            metadata={
                "montage": self.montage,
                "physical_unit": row["physical_unit"],
                "split": row["split"],
                "event_label": trial.event_label,
                "event_onset_seconds": trial.onset_seconds,
                "event_duration_seconds": trial.duration_seconds,
            },
        )
        return LabeledEEGSample(
            eeg=eeg,
            target=trial.target,
            task_id=self.task_id,
            split=self.split,
        )


def build_certificate(
    rows: list[dict[str, Any]],
    *,
    dataset_root: Path,
    split_unit: str = "subject",
    verify_content_files: bool = True,
) -> LeakageAuditCertificate:
    return audit_manifest_partitions(
        rows_by_partition(rows),
        split_unit=split_unit,
        require_content_checksums=True,
        dataset_root=dataset_root,
        verify_content_files=verify_content_files,
    )


def build_pretrain_dataset_from_manifest(
    manifest_path: Path,
    *,
    split: str,
    data_config: DataConfig,
    exclusion_manifest_paths: Sequence[Path] = (),
    montage: MontageName | Literal["random", "triplet"] = "standard19",
    verify_content_files: bool | None = None,
) -> EEGMMIDBChunkDataset | EEGMMIDBMontageTripletDataset:
    rows = load_jsonl(manifest_path)
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"manifest {manifest_path} has no rows for split {split!r}")
    _assert_cross_manifest_subject_isolation(selected, exclusion_manifest_paths)
    dataset_root = Path(data_config.dataset_root).expanduser().resolve()
    verify = (
        data_config.verify_content_checksums
        if verify_content_files is None
        else verify_content_files
    )
    certificate = build_certificate(
        rows,
        dataset_root=dataset_root,
        split_unit=data_config.split_unit,
        verify_content_files=verify,
    )
    dataset_type = (
        EEGMMIDBMontageTripletDataset if montage == "triplet" else EEGMMIDBChunkDataset
    )
    dataset_kwargs = dict(
        manifest_rows=selected,
        dataset_root=dataset_root,
        split=split,
        certificate=certificate,
        chunk_seconds=data_config.chunk_seconds,
    )
    if montage != "triplet":
        dataset_kwargs["montage"] = montage
    return dataset_type(**dataset_kwargs)


def build_downstream_dataset_from_manifest(
    manifest_path: Path,
    *,
    split: str,
    task_id: str,
    data_config: DataConfig,
    montage: MontageName = "standard19",
    verify_content_files: bool | None = None,
) -> EEGMMIDBMotorImageryDataset:
    rows = load_jsonl(manifest_path)
    dataset_root = Path(data_config.dataset_root).expanduser().resolve()
    verify = (
        data_config.verify_content_checksums
        if verify_content_files is None
        else verify_content_files
    )
    certificate = build_certificate(
        rows,
        dataset_root=dataset_root,
        split_unit=data_config.split_unit,
        verify_content_files=verify,
    )
    return EEGMMIDBMotorImageryDataset(
        manifest_rows=rows,
        dataset_root=dataset_root,
        split=split,
        task_id=task_id,
        certificate=certificate,
        montage=montage,
    )

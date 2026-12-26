"""Manifest-backed continuous NMT EEG chunks for PRISM pretraining."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from Utils.config import DataConfig

from ..base import BaseEEGDataset, BaseLabeledEEGDataset, EEGSample, LabeledEEGSample
from ..leakage import (
    LeakageAuditCertificate,
    LeakageAuditError,
    audit_manifest_partitions,
)
from .electrodes import normalize_channel_name
from .manifest import load_jsonl, rows_by_partition


WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
STRIDE_SECONDS = 10.0
DOWNSTREAM_WINDOWS_PER_RECORD = 8


@dataclass(frozen=True)
class ChunkIndex:
    row_index: int
    start_sample: int


def _seconds_to_samples(seconds: float, sampling_rate_hz: float) -> int:
    return max(1, int(round(seconds * sampling_rate_hz)))


def _assert_cross_manifest_subject_isolation(
    primary_rows: Sequence[Mapping[str, Any]],
    exclusion_paths: Sequence[Path],
) -> None:
    held_out_subjects: set[str] = set()
    for path in exclusion_paths:
        for row in load_jsonl(path):
            if row["split"] in {"downstream_validation", "downstream_test"}:
                held_out_subjects.add(str(row["canonical_subject_id"]))
    leaked = sorted(
        str(row["canonical_subject_id"])
        for row in primary_rows
        if row["canonical_subject_id"] in held_out_subjects
    )
    if leaked:
        raise LeakageAuditError(
            "NMT pretraining manifest includes held-out subjects: "
            + ", ".join(leaked)
        )


def _unit_factor_to_uv(unit: str) -> float:
    normalized = unit.strip().replace("µ", "u").replace("μ", "u").lower()
    factors = {"uv": 1.0, "mv": 1_000.0, "v": 1_000_000.0, "nv": 0.001}
    if normalized not in factors:
        raise ValueError(f"unsupported EDF physical unit: {unit!r}")
    return factors[normalized]


def _read_segment(
    path: Path,
    *,
    expected_names: Sequence[str],
    start_sample: int,
    num_samples: int,
) -> torch.Tensor:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        reader_names = [
            normalize_channel_name(label) for label in reader.getSignalLabels()
        ]
        lookup = {name: index for index, name in enumerate(reader_names)}
        indices = [lookup[name] for name in expected_names]
        channels = []
        for index in indices:
            raw = reader.readSignal(index, start=start_sample, n=num_samples)
            factor = _unit_factor_to_uv(reader.getPhysicalDimension(index) or "uV")
            channels.append(np.asarray(raw, dtype=np.float32) * factor)
    finally:
        reader.close()
    return torch.from_numpy(np.stack(channels, axis=0))


class NMTChunkDataset(BaseEEGDataset):
    """Native 21-channel NMT windows with one-second context halos."""

    def __init__(
        self,
        *,
        manifest_rows: list[dict[str, Any]],
        dataset_root: Path,
        split: str,
        certificate: LeakageAuditCertificate,
        chunk_seconds: float = 10.0,
        window_seconds: float = WINDOW_SECONDS,
        halo_seconds: float = HALO_SECONDS,
        stride_seconds: float = STRIDE_SECONDS,
    ) -> None:
        if abs(chunk_seconds + 2.0 * halo_seconds - window_seconds) > 1e-6:
            raise ValueError("NMT window must equal core chunk plus two context halos")
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self.window_seconds = window_seconds
        self.halo_seconds = halo_seconds
        self.stride_seconds = stride_seconds
        self._chunk_indices = self._build_chunk_indices()

    def _build_chunk_indices(self) -> list[ChunkIndex]:
        indices: list[ChunkIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            sampling_rate_hz = float(row["sampling_rate_hz"])
            window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
            stride_samples = _seconds_to_samples(self.stride_seconds, sampling_rate_hz)
            duration_samples = int(row["num_samples"])
            for start in range(0, duration_samples - window_samples + 1, stride_samples):
                indices.append(ChunkIndex(row_index=row_index, start_sample=start))
        if not indices:
            raise ValueError("NMT manifest produced zero valid pretraining chunks")
        return indices

    def __len__(self) -> int:
        return len(self._chunk_indices)

    @property
    def chunk_subject_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_subject_id"])
            for item in self._chunk_indices
        )

    @property
    def chunk_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._chunk_indices
        )

    def __getitem__(self, index: int) -> EEGSample:
        chunk = self._chunk_indices[index]
        row = self.manifest_rows[chunk.row_index]
        sampling_rate_hz = float(row["sampling_rate_hz"])
        window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
        halo_samples = _seconds_to_samples(self.halo_seconds, sampling_rate_hz)
        channel_names = tuple(str(name) for name in row["channel_names"])
        signal = _read_segment(
            self.dataset_root / row["signal_path"],
            expected_names=channel_names,
            start_sample=chunk.start_sample,
            num_samples=window_samples,
        )
        positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
        core_mask = torch.zeros(window_samples, dtype=torch.bool)
        core_mask[halo_samples : window_samples - halo_samples] = True
        return EEGSample(
            signal=signal,
            dataset_id=str(row["dataset_id"]),
            subject_id=str(row["subject_id"]),
            recording_id=str(row["recording_id"]),
            canonical_subject_id=str(row["canonical_subject_id"]),
            canonical_recording_id=str(row["canonical_recording_id"]),
            content_checksum=str(row["content_checksum"]),
            channel_positions=positions,
            electrode_positions=positions.clone(),
            channel_names=channel_names,
            electrode_names=channel_names,
            channel_mask=torch.ones(len(channel_names), dtype=torch.bool),
            sampling_rate_hz=sampling_rate_hz,
            reference=str(row["reference"]),
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=core_mask,
            metadata={
                "montage": "native",
                "physical_unit": "uV",
                "split": row["split"],
            },
        )


@dataclass(frozen=True)
class RecordWindowIndex:
    row_index: int
    start_sample: int
    num_samples: int
    window_index: int


class NMTNormalAbnormalDataset(BaseLabeledEEGDataset):
    """Fixed, evenly spaced windows for subject-level normal/abnormal evaluation."""

    def __init__(
        self,
        *,
        manifest_rows: list[dict[str, Any]],
        dataset_root: Path,
        split: str,
        task_id: str,
        certificate: LeakageAuditCertificate,
        windows_per_record: int = DOWNSTREAM_WINDOWS_PER_RECORD,
        window_seconds: float = WINDOW_SECONDS,
        halo_seconds: float = HALO_SECONDS,
    ) -> None:
        if task_id != "normal_abnormal":
            raise ValueError(f"unsupported NMT task_id: {task_id!r}")
        if windows_per_record < 1:
            raise ValueError("windows_per_record must be positive")
        self.manifest_rows = [row for row in manifest_rows if row["split"] == split]
        if not self.manifest_rows:
            raise ValueError(f"no downstream rows for split {split!r}")
        unexpected_tasks = {
            str(row.get("task_id", "")) for row in self.manifest_rows
        } - {task_id}
        if unexpected_tasks:
            raise ValueError(
                "downstream manifest rows do not match task_id "
                f"{task_id!r}: {sorted(unexpected_tasks)}"
            )
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self.windows_per_record = windows_per_record
        self.window_seconds = window_seconds
        self.halo_seconds = halo_seconds
        self._window_indices = self._build_window_indices()

    def _build_window_indices(self) -> list[RecordWindowIndex]:
        indices: list[RecordWindowIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            sampling_rate_hz = float(row["sampling_rate_hz"])
            window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
            recording_samples = int(row["num_samples"])
            max_start = recording_samples - window_samples
            if max_start < 0:
                indices.append(
                    RecordWindowIndex(
                        row_index=row_index,
                        start_sample=0,
                        num_samples=recording_samples,
                        window_index=0,
                    )
                )
                continue
            denominator = max(1, self.windows_per_record - 1)
            for window_index in range(self.windows_per_record):
                start_sample = int(
                    round(max_start * window_index / denominator)
                )
                indices.append(
                    RecordWindowIndex(
                        row_index=row_index,
                        start_sample=start_sample,
                        num_samples=window_samples,
                        window_index=window_index,
                    )
                )
        return indices

    def __len__(self) -> int:
        return len(self._window_indices)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(
            int(self.manifest_rows[item.row_index]["target"])
            for item in self._window_indices
        )

    @property
    def trial_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._window_indices
        )

    @property
    def class_counts(self) -> tuple[int, ...]:
        targets = [int(row["target"]) for row in self.manifest_rows]
        if any(target not in {0, 1} for target in targets):
            raise ValueError("NMT normal/abnormal targets must be binary")
        return tuple(targets.count(target) for target in (0, 1))

    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self._window_indices[index]
        row = self.manifest_rows[item.row_index]
        sampling_rate_hz = float(row["sampling_rate_hz"])
        halo_samples = min(
            _seconds_to_samples(self.halo_seconds, sampling_rate_hz),
            max(0, (item.num_samples - 1) // 2),
        )
        channel_names = tuple(str(name) for name in row["channel_names"])
        signal = _read_segment(
            self.dataset_root / row["signal_path"],
            expected_names=channel_names,
            start_sample=item.start_sample,
            num_samples=item.num_samples,
        )
        positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
        core_mask = torch.zeros(item.num_samples, dtype=torch.bool)
        core_mask[halo_samples : item.num_samples - halo_samples] = True
        eeg = EEGSample(
            signal=signal,
            dataset_id=str(row["dataset_id"]),
            subject_id=str(row["subject_id"]),
            recording_id=str(row["recording_id"]),
            canonical_subject_id=str(row["canonical_subject_id"]),
            canonical_recording_id=str(row["canonical_recording_id"]),
            content_checksum=str(row["content_checksum"]),
            channel_positions=positions,
            electrode_positions=positions.clone(),
            channel_names=channel_names,
            electrode_names=channel_names,
            channel_mask=torch.ones(len(channel_names), dtype=torch.bool),
            sampling_rate_hz=sampling_rate_hz,
            reference=str(row["reference"]),
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=core_mask,
            metadata={
                "montage": "native",
                "physical_unit": str(row.get("physical_unit", "uV")),
                "split": row["split"],
                "aggregate_by_subject": True,
                "window_index": item.window_index,
                "window_start_seconds": item.start_sample / sampling_rate_hz,
            },
        )
        return LabeledEEGSample(
            eeg=eeg,
            target=int(row["target"]),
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
    montage: str = "native",
    verify_content_files: bool | None = None,
) -> NMTChunkDataset:
    if montage != "native":
        raise ValueError("NMT pretraining requires montage='native'")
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
    return NMTChunkDataset(
        manifest_rows=selected,
        dataset_root=dataset_root,
        split=split,
        certificate=certificate,
        chunk_seconds=data_config.chunk_seconds,
    )


def build_downstream_dataset_from_manifest(
    manifest_path: Path,
    *,
    split: str,
    task_id: str,
    data_config: DataConfig,
    montage: str = "native",
    verify_content_files: bool | None = None,
) -> NMTNormalAbnormalDataset:
    if montage != "native":
        raise ValueError("NMT downstream evaluation requires montage='native'")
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
    return NMTNormalAbnormalDataset(
        manifest_rows=rows,
        dataset_root=dataset_root,
        split=split,
        task_id=task_id,
        certificate=certificate,
    )

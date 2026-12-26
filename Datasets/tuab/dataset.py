"""Streaming standard-19 TUAB windows for PRISM pretraining."""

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
from ..nmt.electrodes import normalize_channel_name
from .manifest import load_jsonl, rows_by_partition


WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
STRIDE_SECONDS = 30.0
DOWNSTREAM_WINDOWS_PER_RECORD = 8


@dataclass(frozen=True)
class ChunkIndex:
    row_index: int
    start_sample: int


@dataclass(frozen=True)
class RecordWindowIndex:
    row_index: int
    start_sample: int
    num_samples: int
    window_index: int


def _full_coverage_window_starts(
    *,
    num_samples: int,
    trim_start_samples: int,
    trim_end_samples: int,
    window_samples: int,
    halo_samples: int,
) -> list[int]:
    """Tile the retained recording with contiguous cores and context halos."""

    core_samples = window_samples - 2 * halo_samples
    if core_samples < 1:
        raise ValueError("full coverage requires a positive window core")
    retained_start = trim_start_samples
    retained_end = num_samples - trim_end_samples
    if retained_end <= retained_start:
        raise ValueError("recording has no samples after edge trimming")

    first_start = retained_start - halo_samples
    if first_start < 0:
        raise ValueError("left edge trim is shorter than the requested halo")
    if first_start + window_samples > num_samples:
        raise ValueError("recording is too short for one haloed full-coverage window")

    last_start = retained_end - (window_samples - halo_samples)
    if last_start < first_start:
        return [first_start]
    if last_start + window_samples > num_samples:
        raise ValueError("right edge trim is shorter than the requested halo")

    starts = list(range(first_start, last_start + 1, core_samples))
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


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
    overlap = {
        str(row["canonical_subject_id"])
        for row in primary_rows
        if str(row["canonical_subject_id"]) in held_out_subjects
    }
    if overlap:
        raise LeakageAuditError(
            f"TUAB pretraining includes {len(overlap)} downstream holdout subjects"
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
        lookup: dict[str, int] = {}
        for index, raw_name in enumerate(reader.getSignalLabels()):
            try:
                canonical = normalize_channel_name(raw_name)
            except KeyError:
                continue
            lookup[canonical] = index
        channels = []
        for name in expected_names:
            index = lookup[name]
            values = reader.readSignal(index, start=start_sample, n=num_samples)
            factor = _unit_factor_to_uv(reader.getPhysicalDimension(index) or "uV")
            channels.append(np.asarray(values, dtype=np.float32) * factor)
    finally:
        reader.close()
    return torch.from_numpy(np.stack(channels, axis=0))


def _resample_signal(
    signal: torch.Tensor,
    *,
    source_sampling_rate_hz: float,
    output_sampling_rate_hz: float,
) -> torch.Tensor:
    if output_sampling_rate_hz >= source_sampling_rate_hz:
        return signal
    from scipy.signal import resample_poly

    source_rate = int(round(source_sampling_rate_hz))
    output_rate = int(round(output_sampling_rate_hz))
    if not (
        abs(source_sampling_rate_hz - source_rate) < 1e-6
        and abs(output_sampling_rate_hz - output_rate) < 1e-6
    ):
        raise ValueError(
            "TUAB anti-aliased resampling currently requires integer rates"
        )
    return torch.from_numpy(
        resample_poly(signal.numpy(), output_rate, source_rate, axis=-1).astype(
            np.float32, copy=False
        )
    )


class TUABChunkDataset(BaseEEGDataset):
    """Haloed TUAB views with sparse or complete recording coverage."""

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
        sampling_rate_cap_hz: float | None = None,
        full_recording_coverage: bool = False,
    ) -> None:
        if abs(chunk_seconds + 2.0 * halo_seconds - window_seconds) > 1e-6:
            raise ValueError("TUAB window must equal core plus two context halos")
        if sampling_rate_cap_hz is not None and sampling_rate_cap_hz <= 0:
            raise ValueError("TUAB sampling-rate cap must be positive")
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self.window_seconds = window_seconds
        self.halo_seconds = halo_seconds
        self.stride_seconds = stride_seconds
        self.sampling_rate_cap_hz = sampling_rate_cap_hz
        self.full_recording_coverage = bool(full_recording_coverage)
        self._chunk_indices = self._build_chunk_indices()

    def _output_sampling_rate_hz(self, source_rate_hz: float) -> float:
        if self.sampling_rate_cap_hz is None:
            return source_rate_hz
        return min(source_rate_hz, self.sampling_rate_cap_hz)

    def _build_chunk_indices(self) -> list[ChunkIndex]:
        indices: list[ChunkIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            sampling_rate_hz = float(row["sampling_rate_hz"])
            window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
            stride_samples = _seconds_to_samples(self.stride_seconds, sampling_rate_hz)
            first = _seconds_to_samples(
                float(row.get("trim_start_seconds", 0.0)), sampling_rate_hz
            )
            end_trim = _seconds_to_samples(
                float(row.get("trim_end_seconds", 0.0)), sampling_rate_hz
            )
            if self.full_recording_coverage:
                starts = _full_coverage_window_starts(
                    num_samples=int(row["num_samples"]),
                    trim_start_samples=first,
                    trim_end_samples=end_trim,
                    window_samples=window_samples,
                    halo_samples=_seconds_to_samples(
                        self.halo_seconds, sampling_rate_hz
                    ),
                )
            else:
                stop = int(row["num_samples"]) - end_trim - window_samples
                starts = range(first, stop + 1, stride_samples)
            for start in starts:
                indices.append(ChunkIndex(row_index=row_index, start_sample=start))
        if not indices:
            raise ValueError("TUAB manifest produced zero valid pretraining chunks")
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
    def chunk_recording_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_recording_id"])
            for item in self._chunk_indices
        )

    @property
    def chunk_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            self._output_sampling_rate_hz(
                float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            )
            for item in self._chunk_indices
        )

    def __getitem__(self, index: int) -> EEGSample:
        item = self._chunk_indices[index]
        row = self.manifest_rows[item.row_index]
        source_sampling_rate_hz = float(row["sampling_rate_hz"])
        output_sampling_rate_hz = self._output_sampling_rate_hz(source_sampling_rate_hz)
        source_window_samples = _seconds_to_samples(
            self.window_seconds, source_sampling_rate_hz
        )
        channel_names = tuple(str(name) for name in row["channel_names"])
        signal = _read_segment(
            self.dataset_root / row["signal_path"],
            expected_names=channel_names,
            start_sample=item.start_sample,
            num_samples=source_window_samples,
        )
        signal = _resample_signal(
            signal,
            source_sampling_rate_hz=source_sampling_rate_hz,
            output_sampling_rate_hz=output_sampling_rate_hz,
        )
        window_samples = _seconds_to_samples(
            self.window_seconds, output_sampling_rate_hz
        )
        if signal.shape[-1] != window_samples:
            raise RuntimeError(
                "TUAB resampling produced an unexpected window length: "
                f"expected {window_samples}, found {signal.shape[-1]}"
            )
        halo_samples = _seconds_to_samples(self.halo_seconds, output_sampling_rate_hz)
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
            sampling_rate_hz=output_sampling_rate_hz,
            reference=str(row["reference"]),
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=core_mask,
            metadata={
                "montage": "native",
                "physical_unit": "uV",
                "split": row["split"],
                "full_recording_coverage": self.full_recording_coverage,
                "window_start_seconds": item.start_sample / source_sampling_rate_hz,
                "core_start_seconds": (
                    item.start_sample / source_sampling_rate_hz + self.halo_seconds
                ),
                "core_end_seconds": (
                    item.start_sample / source_sampling_rate_hz
                    + self.window_seconds
                    - self.halo_seconds
                ),
                "source_sampling_rate_hz": source_sampling_rate_hz,
                "sampling_rate_cap_hz": self.sampling_rate_cap_hz,
            },
        )


class TUABNormalAbnormalDataset(BaseLabeledEEGDataset):
    """Sparse or full-coverage windows aggregated to one prediction per record."""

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
        sampling_rate_cap_hz: float | None = None,
        full_recording_coverage: bool = False,
    ) -> None:
        if task_id != "normal_abnormal":
            raise ValueError(f"unsupported TUAB task_id: {task_id!r}")
        if windows_per_record < 1:
            raise ValueError("windows_per_record must be positive")
        if sampling_rate_cap_hz is not None and sampling_rate_cap_hz <= 0:
            raise ValueError("TUAB sampling-rate cap must be positive")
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
        self.sampling_rate_cap_hz = sampling_rate_cap_hz
        self.full_recording_coverage = bool(full_recording_coverage)
        self._window_indices = self._build_window_indices()

    def _output_sampling_rate_hz(self, source_rate_hz: float) -> float:
        if self.sampling_rate_cap_hz is None:
            return source_rate_hz
        return min(source_rate_hz, self.sampling_rate_cap_hz)

    def _build_window_indices(self) -> list[RecordWindowIndex]:
        indices: list[RecordWindowIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            sampling_rate_hz = float(row["sampling_rate_hz"])
            window_samples = _seconds_to_samples(self.window_seconds, sampling_rate_hz)
            first = _seconds_to_samples(
                float(row.get("trim_start_seconds", 0.0)), sampling_rate_hz
            )
            end_trim = _seconds_to_samples(
                float(row.get("trim_end_seconds", 0.0)), sampling_rate_hz
            )
            usable_end = int(row["num_samples"]) - end_trim
            max_start = usable_end - window_samples
            if not self.full_recording_coverage and max_start < first:
                raise ValueError(
                    "TUAB downstream recording is shorter than the trimmed window: "
                    f"{row['canonical_recording_id']}"
                )
            if self.full_recording_coverage:
                starts = _full_coverage_window_starts(
                    num_samples=int(row["num_samples"]),
                    trim_start_samples=first,
                    trim_end_samples=end_trim,
                    window_samples=window_samples,
                    halo_samples=_seconds_to_samples(
                        self.halo_seconds, sampling_rate_hz
                    ),
                )
            else:
                denominator = max(1, self.windows_per_record - 1)
                starts = [
                    first + int(round((max_start - first) * index / denominator))
                    for index in range(self.windows_per_record)
                ]
            for window_index, start_sample in enumerate(starts):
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
            self._output_sampling_rate_hz(
                float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            )
            for item in self._window_indices
        )

    @property
    def window_recording_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_recording_id"])
            for item in self._window_indices
        )

    @property
    def class_counts(self) -> tuple[int, ...]:
        targets = [int(row["target"]) for row in self.manifest_rows]
        if any(target not in {0, 1} for target in targets):
            raise ValueError("TUAB normal/abnormal targets must be binary")
        return tuple(targets.count(target) for target in (0, 1))

    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self._window_indices[index]
        row = self.manifest_rows[item.row_index]
        source_sampling_rate_hz = float(row["sampling_rate_hz"])
        output_sampling_rate_hz = self._output_sampling_rate_hz(source_sampling_rate_hz)
        channel_names = tuple(str(name) for name in row["channel_names"])
        signal = _read_segment(
            self.dataset_root / row["signal_path"],
            expected_names=channel_names,
            start_sample=item.start_sample,
            num_samples=item.num_samples,
        )
        signal = _resample_signal(
            signal,
            source_sampling_rate_hz=source_sampling_rate_hz,
            output_sampling_rate_hz=output_sampling_rate_hz,
        )
        window_samples = _seconds_to_samples(
            self.window_seconds, output_sampling_rate_hz
        )
        if signal.shape[-1] != window_samples:
            raise RuntimeError(
                "TUAB resampling produced an unexpected window length: "
                f"expected {window_samples}, found {signal.shape[-1]}"
            )
        halo_samples = _seconds_to_samples(self.halo_seconds, output_sampling_rate_hz)
        positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
        core_mask = torch.zeros(window_samples, dtype=torch.bool)
        core_mask[halo_samples : window_samples - halo_samples] = True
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
            sampling_rate_hz=output_sampling_rate_hz,
            reference=str(row["reference"]),
            already_differential=bool(row.get("already_differential", False)),
            amplitude_scale=None,
            core_mask=core_mask,
            metadata={
                "montage": "standard19",
                "physical_unit": str(row.get("physical_unit", "uV")),
                "split": row["split"],
                "aggregate_by_recording": True,
                "full_recording_coverage": self.full_recording_coverage,
                "window_index": item.window_index,
                "window_start_seconds": item.start_sample / source_sampling_rate_hz,
                "core_start_seconds": (
                    item.start_sample / source_sampling_rate_hz + self.halo_seconds
                ),
                "core_end_seconds": (
                    item.start_sample / source_sampling_rate_hz
                    + self.window_seconds
                    - self.halo_seconds
                ),
                "source_sampling_rate_hz": source_sampling_rate_hz,
                "sampling_rate_cap_hz": self.sampling_rate_cap_hz,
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
    full_recording_coverage: bool = False,
) -> TUABChunkDataset:
    if montage != "native":
        raise ValueError("TUAB pretraining requires montage='native'")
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
    return TUABChunkDataset(
        manifest_rows=selected,
        dataset_root=dataset_root,
        split=split,
        certificate=certificate,
        chunk_seconds=data_config.chunk_seconds,
        sampling_rate_cap_hz=data_config.max_sampling_rate_hz,
        full_recording_coverage=full_recording_coverage,
    )


def build_downstream_dataset_from_manifest(
    manifest_path: Path,
    *,
    split: str,
    task_id: str,
    data_config: DataConfig,
    montage: str = "standard19",
    verify_content_files: bool | None = None,
    full_recording_coverage: bool = False,
) -> TUABNormalAbnormalDataset:
    if montage != "standard19":
        raise ValueError("TUAB downstream evaluation requires montage='standard19'")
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
    return TUABNormalAbnormalDataset(
        manifest_rows=rows,
        dataset_root=dataset_root,
        split=split,
        task_id=task_id,
        certificate=certificate,
        sampling_rate_cap_hz=data_config.max_sampling_rate_hz,
        full_recording_coverage=full_recording_coverage,
    )

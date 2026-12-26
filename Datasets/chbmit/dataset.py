"""Continuous CHB-MIT adapters for PRISM pretraining and seizure detection."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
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
from .manifest import (
    DATASET_ID,
    DERIVATION_NAMES,
    ELECTRODE_NAMES,
    TASK_ID,
    load_jsonl,
    resolve_channel_sources,
    rows_by_partition,
)


WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
STRIDE_SECONDS = 10.0
DOWNSTREAM_WINDOW_SECONDS = 10.0


def _seconds_to_samples(seconds: float, rate: float) -> int:
    return max(1, int(round(seconds * rate)))


def _unit_factor_to_uv(unit: str) -> float:
    normalized = unit.strip().replace("µ", "u").replace("μ", "u").lower()
    factors = {"uv": 1.0, "mv": 1_000.0, "v": 1_000_000.0, "nv": 0.001}
    if normalized not in factors:
        raise ValueError(f"unsupported CHB-MIT physical unit: {unit!r}")
    return factors[normalized]


def _read_segment(path: Path, *, start_sample: int, num_samples: int) -> torch.Tensor:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        sources = resolve_channel_sources(reader.getSignalLabels())
        channels: list[np.ndarray] = []
        for source in sources:
            if source is None:
                channels.append(np.zeros(num_samples, dtype=np.float32))
                continue
            signal_index, reference_index = source
            values = np.asarray(
                reader.readSignal(signal_index, start=start_sample, n=num_samples),
                dtype=np.float32,
            ) * _unit_factor_to_uv(reader.getPhysicalDimension(signal_index) or "uV")
            if reference_index is not None:
                reference = np.asarray(
                    reader.readSignal(
                        reference_index, start=start_sample, n=num_samples
                    ),
                    dtype=np.float32,
                ) * _unit_factor_to_uv(
                    reader.getPhysicalDimension(reference_index) or "uV"
                )
                values = values - reference
            channels.append(values)
    finally:
        reader.close()
    return torch.from_numpy(np.stack(channels, axis=0))


def _reference_matrix() -> torch.Tensor:
    lookup = {name.upper(): index for index, name in enumerate(ELECTRODE_NAMES)}
    matrix = torch.zeros(len(DERIVATION_NAMES), len(ELECTRODE_NAMES))
    for row, name in enumerate(DERIVATION_NAMES):
        source, reference = name.split("-")
        matrix[row, lookup[source]] = 1.0
        matrix[row, lookup[reference]] = -1.0
    return matrix


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_holdout_isolation(rows, exclusion_paths) -> None:
    held_out: set[str] = set()
    for path in exclusion_paths:
        for row in load_jsonl(path):
            if row["split"] in {"downstream_validation", "downstream_test"}:
                held_out.add(str(row["canonical_subject_id"]))
    overlap = {str(row["canonical_subject_id"]) for row in rows} & held_out
    if overlap:
        raise LeakageAuditError(
            f"CHB-MIT pretraining includes {len(overlap)} held-out subjects"
        )


def _sample_from_row(
    row: Mapping[str, Any],
    root: Path,
    *,
    start_sample: int,
    num_samples: int,
    core_mask: torch.Tensor,
    left_padding_samples: int = 0,
    output_num_samples: int | None = None,
) -> EEGSample:
    signal = _read_segment(
        root / str(row["signal_path"]),
        start_sample=start_sample,
        num_samples=num_samples,
    )
    output_samples = (
        signal.shape[-1] if output_num_samples is None else output_num_samples
    )
    right_padding_samples = output_samples - left_padding_samples - signal.shape[-1]
    if left_padding_samples < 0 or right_padding_samples < 0:
        raise ValueError("CHB-MIT padding exceeds the requested output window")
    observation_mask = torch.zeros(signal.shape[0], output_samples, dtype=torch.bool)
    observation_mask[
        :, left_padding_samples : left_padding_samples + signal.shape[-1]
    ] = True
    if left_padding_samples or right_padding_samples:
        signal = torch.nn.functional.pad(
            signal, (left_padding_samples, right_padding_samples)
        )
    electrode_positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
    source_indices = {name.upper(): index for index, name in enumerate(ELECTRODE_NAMES)}
    channel_positions = electrode_positions.index_select(
        0,
        torch.tensor([source_indices[name.split("-")[0]] for name in DERIVATION_NAMES]),
    )
    return EEGSample(
        signal=signal,
        dataset_id=str(row["dataset_id"]),
        subject_id=str(row["subject_id"]),
        recording_id=str(row["recording_id"]),
        canonical_subject_id=str(row["canonical_subject_id"]),
        canonical_recording_id=str(row["canonical_recording_id"]),
        content_checksum=str(row["content_checksum"]),
        channel_positions=channel_positions,
        electrode_positions=electrode_positions,
        channel_names=tuple(str(name) for name in row["channel_names"]),
        electrode_names=tuple(str(name) for name in row["electrode_names"]),
        channel_mask=torch.tensor(row["channel_mask"], dtype=torch.bool),
        observation_mask=observation_mask,
        sampling_rate_hz=float(row["sampling_rate_hz"]),
        reference=str(row["reference"]),
        reference_matrix=_reference_matrix(),
        already_differential=True,
        amplitude_scale=None,
        core_mask=core_mask,
        metadata={
            "montage": "native",
            "physical_unit": "uV",
            "split": row["split"],
            "window_start_seconds": (start_sample - left_padding_samples)
            / float(row["sampling_rate_hz"]),
            "left_padding_samples": left_padding_samples,
            "right_padding_samples": right_padding_samples,
        },
    )


@dataclass(frozen=True)
class WindowIndex:
    row_index: int
    start_sample: int
    core_num_samples: int | None = None
    target: int | None = None


class CHBMITChunkDataset(BaseEEGDataset):
    """Twelve-second windows with a central ten-second SSL core."""

    requires_complete_sweep = True

    def __init__(
        self, *, manifest_rows, dataset_root, split, certificate, chunk_seconds=10.0
    ):
        if abs(chunk_seconds + 2 * HALO_SECONDS - WINDOW_SECONDS) > 1e-6:
            raise ValueError("CHB-MIT core chunk must be 10 seconds")
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self._windows: list[WindowIndex] = []
        for row_index, row in enumerate(manifest_rows):
            rate = float(row["sampling_rate_hz"])
            core = _seconds_to_samples(STRIDE_SECONDS, rate)
            num_samples = int(row["num_samples"])
            for core_start in range(0, num_samples, core):
                self._windows.append(
                    WindowIndex(
                        row_index=row_index,
                        start_sample=core_start,
                        core_num_samples=min(core, num_samples - core_start),
                    )
                )
        if not self._windows:
            raise ValueError("CHB-MIT manifest produced zero valid pretraining chunks")

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def chunk_subject_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_subject_id"])
            for item in self._windows
        )

    @property
    def chunk_recording_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_recording_id"])
            for item in self._windows
        )

    @property
    def chunk_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._windows
        )

    def __getitem__(self, index: int) -> EEGSample:
        item = self._windows[index]
        row = self.manifest_rows[item.row_index]
        rate = float(row["sampling_rate_hz"])
        window = _seconds_to_samples(WINDOW_SECONDS, rate)
        halo = _seconds_to_samples(HALO_SECONDS, rate)
        desired_start = item.start_sample - halo
        desired_end = item.start_sample + (window - 2 * halo) + halo
        read_start = max(0, desired_start)
        read_end = min(int(row["num_samples"]), desired_end)
        left_padding = read_start - desired_start
        core_mask = torch.zeros(window, dtype=torch.bool)
        if item.core_num_samples is None:
            raise RuntimeError("CHB-MIT pretraining window is missing its core length")
        core_mask[halo : halo + item.core_num_samples] = True
        return _sample_from_row(
            row,
            self.dataset_root,
            start_sample=read_start,
            num_samples=read_end - read_start,
            core_mask=core_mask,
            left_padding_samples=left_padding,
            output_num_samples=window,
        )


class CHBMITSeizureDataset(BaseLabeledEEGDataset):
    """Non-overlapping ten-second seizure-detection windows."""

    def __init__(self, *, manifest_rows, dataset_root, split, task_id, certificate):
        if task_id != TASK_ID:
            raise ValueError(f"unsupported CHB-MIT task_id: {task_id!r}")
        self.manifest_rows = [row for row in manifest_rows if row["split"] == split]
        if not self.manifest_rows:
            raise ValueError(f"no CHB-MIT rows for split {split!r}")
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self._windows: list[WindowIndex] = []
        checked_annotations: set[Path] = set()
        for row_index, row in enumerate(self.manifest_rows):
            annotation_path = dataset_root / str(row["annotation_path"])
            if annotation_path not in checked_annotations:
                if _sha256_file(annotation_path) != str(row["annotation_checksum"]):
                    raise ValueError(
                        f"CHB-MIT annotation checksum mismatch: {annotation_path}"
                    )
                checked_annotations.add(annotation_path)
            rate = float(row["sampling_rate_hz"])
            window = _seconds_to_samples(DOWNSTREAM_WINDOW_SECONDS, rate)
            seizures = tuple(
                (float(item["start_seconds"]), float(item["end_seconds"]))
                for item in row["seizures"]
            )
            for start in range(0, int(row["num_samples"]) - window + 1, window):
                start_seconds = start / rate
                end_seconds = start_seconds + DOWNSTREAM_WINDOW_SECONDS
                target = int(
                    any(
                        start_seconds < end and end_seconds > begin
                        for begin, end in seizures
                    )
                )
                self._windows.append(
                    WindowIndex(
                        row_index=row_index,
                        start_sample=start,
                        target=target,
                    )
                )

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def labels(self) -> tuple[int, ...]:
        return self.window_targets

    @property
    def trial_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._windows
        )

    @property
    def window_targets(self) -> tuple[int, ...]:
        return tuple(int(item.target) for item in self._windows)

    @property
    def window_recording_ids(self) -> tuple[str, ...]:
        return tuple(
            str(self.manifest_rows[item.row_index]["canonical_recording_id"])
            for item in self._windows
        )

    @property
    def class_counts(self) -> tuple[int, ...]:
        targets = self.window_targets
        return tuple(targets.count(target) for target in (0, 1))

    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self._windows[index]
        row = self.manifest_rows[item.row_index]
        rate = float(row["sampling_rate_hz"])
        samples = _seconds_to_samples(DOWNSTREAM_WINDOW_SECONDS, rate)
        eeg = _sample_from_row(
            row,
            self.dataset_root,
            start_sample=item.start_sample,
            num_samples=samples,
            core_mask=torch.ones(samples, dtype=torch.bool),
        )
        return LabeledEEGSample(
            eeg=eeg, target=int(item.target), task_id=self.task_id, split=self.split
        )


def build_certificate(
    rows, *, dataset_root, split_unit="subject", verify_content_files=True
):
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
    **_: Any,
) -> CHBMITChunkDataset:
    if montage != "native":
        raise ValueError("CHB-MIT pretraining requires montage='native'")
    rows = load_jsonl(manifest_path)
    selected = [row for row in rows if row["split"] == split]
    if not selected:
        raise ValueError(f"manifest {manifest_path} has no rows for split {split!r}")
    _assert_holdout_isolation(selected, exclusion_manifest_paths)
    root = Path(data_config.dataset_root).expanduser().resolve()
    certificate = build_certificate(
        rows,
        dataset_root=root,
        split_unit=data_config.split_unit,
        verify_content_files=data_config.verify_content_checksums,
    )
    return CHBMITChunkDataset(
        manifest_rows=selected,
        dataset_root=root,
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
    **_: Any,
) -> CHBMITSeizureDataset:
    if montage != "native":
        raise ValueError("CHB-MIT downstream evaluation requires montage='native'")
    rows = load_jsonl(manifest_path)
    root = Path(data_config.dataset_root).expanduser().resolve()
    certificate = build_certificate(
        rows,
        dataset_root=root,
        split_unit=data_config.split_unit,
        verify_content_files=data_config.verify_content_checksums,
    )
    return CHBMITSeizureDataset(
        manifest_rows=rows,
        dataset_root=root,
        split=split,
        task_id=task_id,
        certificate=certificate,
    )

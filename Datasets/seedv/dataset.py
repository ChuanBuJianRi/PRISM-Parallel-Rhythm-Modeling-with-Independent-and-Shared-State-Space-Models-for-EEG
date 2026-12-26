"""Raw-CNT SEED-V adapters for PRISM pretraining and emotion recognition."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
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
    CHANNEL_NAMES,
    CNT_DATA_FORMAT,
    DATASET_ID,
    TASK_ID,
    load_jsonl,
    rows_by_partition,
)


WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
STRIDE_SECONDS = 10.0
DOWNSTREAM_WINDOW_SECONDS = 1.0


@lru_cache(maxsize=8)
def _open_cnt(path: Path):
    import mne

    return mne.io.read_raw_cnt(
        path, preload=False, data_format=CNT_DATA_FORMAT, verbose="ERROR"
    )


def _read_segment(
    path: Path,
    *,
    source_channel_names: Sequence[str],
    start_seconds: float,
    duration_seconds: float,
    source_sampling_rate_hz: float,
    output_sampling_rate_hz: float,
) -> torch.Tensor:
    raw = _open_cnt(path)
    lookup = {name: index for index, name in enumerate(raw.ch_names)}
    indices = [lookup[name] for name in source_channel_names]
    start = int(round(start_seconds * source_sampling_rate_hz))
    count = int(round(duration_seconds * source_sampling_rate_hz))
    values = raw.get_data(picks=indices, start=start, stop=start + count, units="uV")
    if abs(source_sampling_rate_hz - output_sampling_rate_hz) > 1e-6:
        from scipy.signal import resample_poly

        ratio = Fraction(
            output_sampling_rate_hz / source_sampling_rate_hz
        ).limit_denominator(10_000)
        values = resample_poly(values, ratio.numerator, ratio.denominator, axis=-1)
    expected = int(round(duration_seconds * output_sampling_rate_hz))
    if values.shape[-1] != expected:
        raise RuntimeError(
            f"SEED-V resampling expected {expected} samples, found {values.shape[-1]}"
        )
    return torch.from_numpy(np.asarray(values, dtype=np.float32))


def _assert_holdout_isolation(rows, exclusion_paths) -> None:
    held_out: set[str] = set()
    for path in exclusion_paths:
        for row in load_jsonl(path):
            if row["split"] in {"downstream_validation", "downstream_test"}:
                held_out.add(str(row["canonical_subject_id"]))
    overlap = {str(row["canonical_subject_id"]) for row in rows} & held_out
    if overlap:
        raise LeakageAuditError(
            f"SEED-V pretraining includes {len(overlap)} held-out subjects"
        )


def _sample_from_row(
    row: Mapping[str, Any],
    root: Path,
    *,
    start_seconds: float,
    duration_seconds: float,
    core_mask: torch.Tensor,
    left_padding_samples: int = 0,
    output_num_samples: int | None = None,
) -> EEGSample:
    if row.get("source_data_format") != CNT_DATA_FORMAT:
        raise ValueError(
            "SEED-V manifest source_data_format does not match the audited reader"
        )
    signal = _read_segment(
        root / str(row["signal_path"]),
        source_channel_names=tuple(str(name) for name in row["source_channel_names"]),
        start_seconds=start_seconds,
        duration_seconds=duration_seconds,
        source_sampling_rate_hz=float(row["source_sampling_rate_hz"]),
        output_sampling_rate_hz=float(row["sampling_rate_hz"]),
    )
    output_samples = (
        signal.shape[-1] if output_num_samples is None else output_num_samples
    )
    right_padding_samples = output_samples - left_padding_samples - signal.shape[-1]
    if left_padding_samples < 0 or right_padding_samples < 0:
        raise ValueError("SEED-V padding exceeds the requested output window")
    observation_mask = torch.zeros(signal.shape[0], output_samples, dtype=torch.bool)
    observation_mask[
        :, left_padding_samples : left_padding_samples + signal.shape[-1]
    ] = True
    if left_padding_samples or right_padding_samples:
        signal = torch.nn.functional.pad(
            signal, (left_padding_samples, right_padding_samples)
        )
    positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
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
        channel_names=tuple(str(name) for name in row["channel_names"]),
        electrode_names=tuple(str(name) for name in row["channel_names"]),
        channel_mask=torch.ones(len(CHANNEL_NAMES), dtype=torch.bool),
        observation_mask=observation_mask,
        sampling_rate_hz=float(row["sampling_rate_hz"]),
        reference=str(row["reference"]),
        already_differential=False,
        amplitude_scale=None,
        core_mask=core_mask,
        metadata={
            "montage": "native",
            "physical_unit": "uV",
            "source_data_format": CNT_DATA_FORMAT,
            "split": row["split"],
            "session_id": row["session_id"],
            "window_start_seconds": (
                start_seconds - left_padding_samples / float(row["sampling_rate_hz"])
            ),
            "left_padding_samples": left_padding_samples,
            "right_padding_samples": right_padding_samples,
        },
    )


@dataclass(frozen=True)
class WindowIndex:
    row_index: int
    core_start_seconds: float
    core_duration_seconds: float
    segment_start_seconds: float
    segment_end_seconds: float
    target: int | None = None


class SEEDVChunkDataset(BaseEEGDataset):
    """Trial-bounded 12-second windows with a central 10-second SSL core."""

    requires_complete_sweep = True

    def __init__(
        self, *, manifest_rows, dataset_root, split, certificate, chunk_seconds=10.0
    ):
        if abs(chunk_seconds + 2 * HALO_SECONDS - WINDOW_SECONDS) > 1e-6:
            raise ValueError("SEED-V core chunk must be 10 seconds")
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self._windows: list[WindowIndex] = []
        for row_index, row in enumerate(manifest_rows):
            for segment in row["segments"]:
                onset = float(segment["onset_seconds"])
                duration = float(segment["duration_seconds"])
                offset = 0.0
                while offset < duration - 1e-9:
                    self._windows.append(
                        WindowIndex(
                            row_index=row_index,
                            core_start_seconds=onset + offset,
                            core_duration_seconds=min(
                                STRIDE_SECONDS, duration - offset
                            ),
                            segment_start_seconds=onset,
                            segment_end_seconds=onset + duration,
                        )
                    )
                    offset += STRIDE_SECONDS
        if not self._windows:
            raise ValueError("SEED-V manifest produced zero valid pretraining chunks")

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
        samples = int(round(WINDOW_SECONDS * rate))
        halo = int(round(HALO_SECONDS * rate))
        desired_start = item.core_start_seconds - HALO_SECONDS
        desired_end = item.core_start_seconds + STRIDE_SECONDS + HALO_SECONDS
        read_start = max(item.segment_start_seconds, desired_start)
        read_end = min(item.segment_end_seconds, desired_end)
        left_padding = int(round((read_start - desired_start) * rate))
        core_mask = torch.zeros(samples, dtype=torch.bool)
        valid_core_samples = int(round(item.core_duration_seconds * rate))
        core_mask[halo : halo + valid_core_samples] = True
        return _sample_from_row(
            row,
            self.dataset_root,
            start_seconds=read_start,
            duration_seconds=read_end - read_start,
            core_mask=core_mask,
            left_padding_samples=left_padding,
            output_num_samples=samples,
        )


class SEEDVEmotionDataset(BaseLabeledEEGDataset):
    """One-second non-overlapping views matching the established SEED-V protocol."""

    def __init__(self, *, manifest_rows, dataset_root, split, task_id, certificate):
        if task_id != TASK_ID:
            raise ValueError(f"unsupported SEED-V task_id: {task_id!r}")
        self.manifest_rows = [row for row in manifest_rows if row["split"] == split]
        if not self.manifest_rows:
            raise ValueError(f"no SEED-V rows for split {split!r}")
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self._windows: list[WindowIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            for trial in row["trials"]:
                onset = float(trial["onset_seconds"])
                duration = float(trial["duration_seconds"])
                for second in range(int(duration // DOWNSTREAM_WINDOW_SECONDS)):
                    self._windows.append(
                        WindowIndex(
                            row_index=row_index,
                            core_start_seconds=(
                                onset + second * DOWNSTREAM_WINDOW_SECONDS
                            ),
                            core_duration_seconds=DOWNSTREAM_WINDOW_SECONDS,
                            segment_start_seconds=onset,
                            segment_end_seconds=onset + duration,
                            target=int(trial["target"]),
                        )
                    )

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(int(item.target) for item in self._windows)

    @property
    def trial_sampling_rates_hz(self) -> tuple[float, ...]:
        return (200.0,) * len(self._windows)

    @property
    def class_counts(self) -> tuple[int, ...]:
        targets = [int(item.target) for item in self._windows]
        return tuple(targets.count(target) for target in range(5))

    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self._windows[index]
        row = self.manifest_rows[item.row_index]
        samples = int(round(DOWNSTREAM_WINDOW_SECONDS * float(row["sampling_rate_hz"])))
        eeg = _sample_from_row(
            row,
            self.dataset_root,
            start_seconds=item.core_start_seconds,
            duration_seconds=DOWNSTREAM_WINDOW_SECONDS,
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
) -> SEEDVChunkDataset:
    if montage != "native":
        raise ValueError("SEED-V pretraining requires montage='native'")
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
    return SEEDVChunkDataset(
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
) -> SEEDVEmotionDataset:
    if montage != "native":
        raise ValueError("SEED-V downstream evaluation requires montage='native'")
    rows = load_jsonl(manifest_path)
    root = Path(data_config.dataset_root).expanduser().resolve()
    certificate = build_certificate(
        rows,
        dataset_root=root,
        split_unit=data_config.split_unit,
        verify_content_files=data_config.verify_content_checksums,
    )
    return SEEDVEmotionDataset(
        manifest_rows=rows,
        dataset_root=root,
        split=split,
        task_id=task_id,
        certificate=certificate,
    )

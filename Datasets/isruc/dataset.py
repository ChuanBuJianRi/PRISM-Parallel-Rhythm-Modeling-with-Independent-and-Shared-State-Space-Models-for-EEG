"""Continuous ISRUC-Sleep adapters for PRISM pretraining and evaluation."""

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
    EPOCH_SECONDS,
    LABEL_MAP,
    TASK_ID,
    load_jsonl,
    resolve_channel_sources,
    rows_by_partition,
)


WINDOW_SECONDS = 12.0
HALO_SECONDS = 1.0
STRIDE_SECONDS = 10.0


def _seconds_to_samples(seconds: float, rate: float) -> int:
    return max(1, int(round(seconds * rate)))


def _unit_factor_to_uv(unit: str) -> float:
    normalized = unit.strip().replace("µ", "u").replace("μ", "u").lower()
    factors = {"uv": 1.0, "mv": 1_000.0, "v": 1_000_000.0, "nv": 0.001}
    if normalized not in factors:
        raise ValueError(f"unsupported ISRUC physical unit: {unit!r}")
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
    lookup = {name: index for index, name in enumerate(ELECTRODE_NAMES)}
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


def _assert_holdout_isolation(
    rows: Sequence[Mapping[str, Any]], exclusion_paths: Sequence[Path]
) -> None:
    held_out: set[str] = set()
    for path in exclusion_paths:
        for row in load_jsonl(path):
            if row["split"] in {"downstream_validation", "downstream_test"}:
                held_out.add(str(row["canonical_subject_id"]))
    overlap = {str(row["canonical_subject_id"]) for row in rows} & held_out
    if overlap:
        raise LeakageAuditError(
            f"ISRUC pretraining includes {len(overlap)} held-out subjects"
        )


def _sample_from_row(
    row: Mapping[str, Any],
    dataset_root: Path,
    *,
    start_sample: int,
    num_samples: int,
    core_mask: torch.Tensor,
    left_padding_samples: int = 0,
    output_num_samples: int | None = None,
) -> EEGSample:
    signal = _read_segment(
        dataset_root / str(row["signal_path"]),
        start_sample=start_sample,
        num_samples=num_samples,
    )
    output_samples = (
        signal.shape[-1] if output_num_samples is None else output_num_samples
    )
    right_padding_samples = output_samples - left_padding_samples - signal.shape[-1]
    if left_padding_samples < 0 or right_padding_samples < 0:
        raise ValueError("ISRUC padding exceeds the requested output window")
    observation_mask = torch.zeros(signal.shape[0], output_samples, dtype=torch.bool)
    observation_mask[
        :, left_padding_samples : left_padding_samples + signal.shape[-1]
    ] = True
    if left_padding_samples or right_padding_samples:
        signal = torch.nn.functional.pad(
            signal, (left_padding_samples, right_padding_samples)
        )
    electrode_positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
    scalp_lookup = {name: index for index, name in enumerate(ELECTRODE_NAMES)}
    channel_positions = electrode_positions.index_select(
        0, torch.tensor([scalp_lookup[name] for name in ELECTRODE_NAMES[:6]])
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
        channel_mask=torch.tensor(
            row.get("channel_mask", [True] * 6), dtype=torch.bool
        ),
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
class ChunkIndex:
    row_index: int
    core_start_sample: int
    core_num_samples: int


class ISRUCChunkDataset(BaseEEGDataset):
    """Twelve-second windows: 1 s halo + 10 s core + 1 s halo."""

    requires_complete_sweep = True

    def __init__(
        self,
        *,
        manifest_rows: list[dict[str, Any]],
        dataset_root: Path,
        split: str,
        certificate: LeakageAuditCertificate,
        chunk_seconds: float = 10.0,
    ) -> None:
        if abs(chunk_seconds + 2 * HALO_SECONDS - WINDOW_SECONDS) > 1e-6:
            raise ValueError("ISRUC core chunk must be 10 seconds")
        self.manifest_rows = manifest_rows
        self.dataset_root = dataset_root
        self.split = split
        self.leakage_audit_certificate = certificate
        self._chunk_indices: list[ChunkIndex] = []
        for row_index, row in enumerate(manifest_rows):
            rate = float(row["sampling_rate_hz"])
            core = _seconds_to_samples(STRIDE_SECONDS, rate)
            num_samples = int(row["num_samples"])
            for core_start in range(0, num_samples, core):
                self._chunk_indices.append(
                    ChunkIndex(
                        row_index=row_index,
                        core_start_sample=core_start,
                        core_num_samples=min(core, num_samples - core_start),
                    )
                )
        if not self._chunk_indices:
            raise ValueError("ISRUC manifest produced zero valid pretraining chunks")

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
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._chunk_indices
        )

    def __getitem__(self, index: int) -> EEGSample:
        item = self._chunk_indices[index]
        row = self.manifest_rows[item.row_index]
        rate = float(row["sampling_rate_hz"])
        window = _seconds_to_samples(WINDOW_SECONDS, rate)
        halo = _seconds_to_samples(HALO_SECONDS, rate)
        desired_start = item.core_start_sample - halo
        desired_end = item.core_start_sample + (window - 2 * halo) + halo
        read_start = max(0, desired_start)
        read_end = min(int(row["num_samples"]), desired_end)
        left_padding = read_start - desired_start
        core_mask = torch.zeros(window, dtype=torch.bool)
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


@dataclass(frozen=True)
class SleepEpochIndex:
    row_index: int
    epoch_index: int
    target: int


class ISRUCSleepStageDataset(BaseLabeledEEGDataset):
    """Thirty-second labeled sleep epochs with the official five-stage mapping."""

    def __init__(self, *, manifest_rows, dataset_root, split, task_id, certificate):
        if task_id != TASK_ID:
            raise ValueError(f"unsupported ISRUC task_id: {task_id!r}")
        self.manifest_rows = [row for row in manifest_rows if row["split"] == split]
        if not self.manifest_rows:
            raise ValueError(f"no ISRUC rows for split {split!r}")
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self._epochs: list[SleepEpochIndex] = []
        for row_index, row in enumerate(self.manifest_rows):
            labels_path = dataset_root / str(row["labels_path"])
            if _sha256_file(labels_path) != str(row["labels_checksum"]):
                raise ValueError(f"ISRUC label checksum mismatch: {labels_path}")
            raw_labels = [
                line.strip()
                for line in labels_path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            for epoch_index, value in enumerate(raw_labels):
                if value not in LABEL_MAP:
                    raise ValueError(f"unknown ISRUC sleep stage {value!r}")
                self._epochs.append(
                    SleepEpochIndex(row_index, epoch_index, LABEL_MAP[value])
                )

    def __len__(self) -> int:
        return len(self._epochs)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(item.target for item in self._epochs)

    @property
    def trial_sampling_rates_hz(self) -> tuple[float, ...]:
        return tuple(
            float(self.manifest_rows[item.row_index]["sampling_rate_hz"])
            for item in self._epochs
        )

    @property
    def class_counts(self) -> tuple[int, ...]:
        targets = [item.target for item in self._epochs]
        return tuple(targets.count(target) for target in range(5))

    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self._epochs[index]
        row = self.manifest_rows[item.row_index]
        rate = float(row["sampling_rate_hz"])
        samples = _seconds_to_samples(EPOCH_SECONDS, rate)
        eeg = _sample_from_row(
            row,
            self.dataset_root,
            start_sample=item.epoch_index * samples,
            num_samples=samples,
            core_mask=torch.ones(samples, dtype=torch.bool),
        )
        eeg.metadata.update({"epoch_index": item.epoch_index})
        return LabeledEEGSample(
            eeg=eeg, target=item.target, task_id=self.task_id, split=self.split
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
) -> ISRUCChunkDataset:
    if montage != "native":
        raise ValueError("ISRUC pretraining requires montage='native'")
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
    return ISRUCChunkDataset(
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
) -> ISRUCSleepStageDataset:
    if montage != "native":
        raise ValueError("ISRUC downstream evaluation requires montage='native'")
    rows = load_jsonl(manifest_path)
    root = Path(data_config.dataset_root).expanduser().resolve()
    certificate = build_certificate(
        rows,
        dataset_root=root,
        split_unit=data_config.split_unit,
        verify_content_files=data_config.verify_content_checksums,
    )
    return ISRUCSleepStageDataset(
        manifest_rows=rows,
        dataset_root=root,
        split=split,
        task_id=task_id,
        certificate=certificate,
    )

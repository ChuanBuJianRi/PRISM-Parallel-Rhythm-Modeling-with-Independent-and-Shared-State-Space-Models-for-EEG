"""Leakage-safe ISRUC-Sleep group-1 manifest construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..nmt.electrodes import positions_for_channels


DATASET_ID = "isruc_sleep_group1"
TASK_ID = "sleep_stage"
SAMPLING_RATE_HZ = 200.0
EPOCH_SECONDS = 30.0
DERIVATION_NAMES = (
    "F3-A2",
    "C3-A2",
    "O1-A2",
    "F4-A1",
    "C4-A1",
    "O2-A1",
)
SCALP_NAMES = ("F3", "C3", "O1", "F4", "C4", "O2")
ELECTRODE_NAMES = (*SCALP_NAMES, "A1", "A2")
LABEL_MAP = {"0": 0, "1": 1, "2": 2, "3": 3, "5": 4}


@dataclass(frozen=True)
class ISRUCSubjectSplit:
    downstream_train: tuple[str, ...]
    downstream_validation: tuple[str, ...]
    downstream_test: tuple[str, ...]

    def partition_for_subject(self, subject_id: str) -> str:
        if subject_id in self.downstream_train:
            return "downstream_train"
        if subject_id in self.downstream_validation:
            return "downstream_validation"
        if subject_id in self.downstream_test:
            return "downstream_test"
        raise KeyError(f"unknown ISRUC subject: {subject_id!r}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_subject_split(subject_ids: Sequence[str]) -> ISRUCSubjectSplit:
    """Use the established cross-subject 1-80/81-90/91-100 protocol."""

    ordered = tuple(str(index) for index in range(1, 101))
    if set(subject_ids) != set(ordered):
        raise ValueError("ISRUC group 1 must contain subjects 1 through 100")
    return ISRUCSubjectSplit(ordered[:80], ordered[80:90], ordered[90:])


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_label(name: str) -> str:
    return name.strip().upper().replace("M1", "A1").replace("M2", "A2")


def resolve_channel_sources(
    raw_names: Sequence[str],
) -> tuple[tuple[int, int | None] | None, ...]:
    """Resolve stored bipolar channels or derive them from monopolar leads."""

    normalized = [_normalize_label(name) for name in raw_names]
    sources: list[tuple[int, int | None] | None] = []
    for derivation in DERIVATION_NAMES:
        target, reference = derivation.split("-")
        direct = [index for index, name in enumerate(normalized) if name == derivation]
        if len(direct) == 1:
            sources.append((direct[0], None))
            continue
        target_indices = [
            index for index, name in enumerate(normalized) if name == target
        ]
        reference_indices = [
            index for index, name in enumerate(normalized) if name == reference
        ]
        if len(target_indices) == 1 and len(reference_indices) == 1:
            sources.append((target_indices[0], reference_indices[0]))
        elif not direct and not target_indices:
            sources.append(None)
        else:
            raise ValueError(
                f"ambiguous ISRUC source for {derivation}: "
                f"direct={direct}, target={target_indices}, "
                f"reference={reference_indices}"
            )
    if sum(source is not None for source in sources) < 4:
        raise ValueError("ISRUC recording exposes fewer than four scalp derivations")
    return tuple(sources)


def _read_labels(path: Path) -> list[int]:
    raw = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    unknown = sorted(set(raw) - set(LABEL_MAP))
    if unknown:
        raise ValueError(f"unknown ISRUC labels in {path}: {unknown}")
    return [LABEL_MAP[value] for value in raw]


def _recording_metadata(path: Path) -> tuple[float, int, list[bool]]:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        sources = resolve_channel_sources(reader.getSignalLabels())
        indices = sorted(
            {
                index
                for source in sources
                if source is not None
                for index in source
                if index is not None
            }
        )
        rates = [float(reader.getSampleFrequency(index)) for index in indices]
        counts = [int(reader.getNSamples()[index]) for index in indices]
    finally:
        reader.close()
    if not rates or any(abs(rate - rates[0]) > 1e-6 for rate in rates):
        raise ValueError(f"mixed ISRUC sampling rates in {path}")
    if len(set(counts)) != 1:
        raise ValueError(f"mixed ISRUC EEG channel lengths in {path}")
    return rates[0], counts[0], [source is not None for source in sources]


def _base_row(dataset_root: Path, subject_id: str) -> dict[str, Any]:
    subject_dir = dataset_root / subject_id
    signal_path = subject_dir / f"{subject_id}.rec"
    labels_path = subject_dir / f"{subject_id}_1.txt"
    if not signal_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(f"missing ISRUC files for subject {subject_id}")
    rate, num_samples, channel_mask = _recording_metadata(signal_path)
    if abs(rate - SAMPLING_RATE_HZ) > 1e-6:
        raise ValueError(f"ISRUC subject {subject_id} must use 200 Hz EEG")
    labels = _read_labels(labels_path)
    epoch_samples = int(round(EPOCH_SECONDS * rate))
    if num_samples != len(labels) * epoch_samples:
        raise ValueError(
            f"ISRUC subject {subject_id} has {num_samples} signal samples "
            f"but {len(labels)} sleep-stage epochs"
        )
    return {
        "dataset_id": DATASET_ID,
        "subject_id": subject_id,
        "recording_id": f"subject-{int(subject_id):03d}-night1",
        "canonical_subject_id": f"isruc:group1:{int(subject_id):03d}",
        "canonical_recording_id": f"isruc:group1:{int(subject_id):03d}:night1",
        "content_checksum": _sha256_file(signal_path),
        "signal_path": signal_path.relative_to(dataset_root).as_posix(),
        "sampling_rate_hz": rate,
        "num_samples": num_samples,
        "duration": num_samples / rate,
        "channel_names": list(DERIVATION_NAMES),
        "channel_mask": channel_mask,
        "electrode_names": list(ELECTRODE_NAMES),
        "electrode_positions": positions_for_channels(list(ELECTRODE_NAMES)),
        "reference": "linked_mastoids",
        "physical_unit": "uV",
        "already_differential": True,
        "montage": "native",
        "file_version": "ISRUC-Sleep group 1",
    }


def build_manifest_rows(
    dataset_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], ISRUCSubjectSplit]:
    root = dataset_root.expanduser().resolve()
    subject_ids = tuple(
        sorted(
            (
                path.name
                for path in root.iterdir()
                if path.is_dir() and path.name.isdigit()
            ),
            key=int,
        )
    )
    split = build_subject_split(subject_ids)
    pretrain_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    for subject_id in subject_ids:
        base = _base_row(root, subject_id)
        downstream_split = split.partition_for_subject(subject_id)
        labels_path = root / subject_id / f"{subject_id}_1.txt"
        downstream_rows.append(
            {
                **base,
                "split": downstream_split,
                "task_id": TASK_ID,
                "labels_path": labels_path.relative_to(root).as_posix(),
                "labels_checksum": _sha256_file(labels_path),
            }
        )
        if downstream_split == "downstream_train":
            pretrain_rows.append({**base, "split": "pretrain_train"})
    return pretrain_rows, downstream_rows, split


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rows_by_partition(
    rows: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partitions.setdefault(str(row["split"]), []).append(row)
    return partitions

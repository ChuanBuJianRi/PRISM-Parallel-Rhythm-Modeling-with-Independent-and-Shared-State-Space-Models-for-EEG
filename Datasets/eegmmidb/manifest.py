"""Manifest construction for EEGMMIDB."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Literal

from .electrodes import positions_for_channels
from .montages import MontageName
from .split import (
    DATASET_ID,
    SubjectSplit,
    canonical_recording_id,
    canonical_subject_id,
    list_subject_ids,
)

MOTOR_IMAGERY_RUNS = {"04", "08", "12"}
PHYSICAL_UNIT = "uV"
REFERENCE = "common_average"


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_signal_path(dataset_root: Path, edf_path: Path) -> str:
    return edf_path.relative_to(dataset_root).as_posix()


def _base_manifest_row(
    *,
    dataset_root: Path,
    edf_path: Path,
    subject_id: str,
    recording_id: str,
    split: str,
    montage: MontageName | None = None,
) -> dict[str, Any]:
    relative = _relative_signal_path(dataset_root, edf_path)
    reader_channel_names, sampling_rate_hz = _read_recording_metadata(edf_path)
    positions = positions_for_channels(reader_channel_names)
    row: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "subject_id": subject_id,
        "recording_id": recording_id,
        "canonical_subject_id": canonical_subject_id(subject_id),
        "canonical_recording_id": canonical_recording_id(subject_id, recording_id),
        "content_checksum": _sha256_file(edf_path),
        "split": split,
        "signal_path": relative,
        "sampling_rate_hz": sampling_rate_hz,
        "channel_names": reader_channel_names,
        "electrode_positions": positions,
        "reference": REFERENCE,
        "physical_unit": PHYSICAL_UNIT,
        "already_differential": False,
        "montage": montage or "full64",
        "device_id": "bci2000",
    }
    return row


def _read_recording_metadata(edf_path: Path) -> tuple[list[str], float]:
    import pyedflib

    from .electrodes import normalize_channel_name

    reader = pyedflib.EdfReader(str(edf_path))
    try:
        channel_names = [
            normalize_channel_name(label) for label in reader.getSignalLabels()
        ]
        sampling_rate_hz = float(reader.getSampleFrequency(0))
        if any(
            abs(float(reader.getSampleFrequency(index)) - sampling_rate_hz) > 1e-6
            for index in range(reader.signals_in_file)
        ):
            raise ValueError(f"mixed sampling rates are unsupported in {edf_path}")
        return channel_names, sampling_rate_hz
    finally:
        reader.close()


def discover_recordings(dataset_root: Path) -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    for subject_id in list_subject_ids(dataset_root):
        subject_dir = dataset_root / subject_id
        for edf_path in sorted(subject_dir.glob(f"{subject_id}R*.edf")):
            run_token = edf_path.stem.replace(subject_id, "", 1)
            if not run_token.startswith("R"):
                continue
            recording_id = run_token
            rows.append((subject_id, recording_id, edf_path))
    return rows


def _partition_name(
    subject_partition: Literal["train", "validation", "test"],
    *,
    task: Literal["pretrain", "downstream"],
) -> str:
    if task == "pretrain":
        if subject_partition != "train":
            raise ValueError("pretrain manifest only includes train subjects")
        return "pretrain_train"
    mapping = {
        "train": "downstream_train",
        "validation": "downstream_validation",
        "test": "downstream_test",
    }
    return mapping[subject_partition]


def build_pretrain_manifest_rows(
    dataset_root: Path,
    subject_split: SubjectSplit,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for subject_id, recording_id, edf_path in discover_recordings(dataset_root):
        if subject_id not in subject_split.train:
            continue
        rows.append(
            _base_manifest_row(
                dataset_root=dataset_root,
                edf_path=edf_path,
                subject_id=subject_id,
                recording_id=recording_id,
                split="pretrain_train",
            )
        )
    rows.sort(key=lambda row: (row["subject_id"], row["recording_id"]))
    return rows


def build_downstream_manifest_rows(
    dataset_root: Path,
    subject_split: SubjectSplit,
    *,
    task_id: str = "motor_imagery",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for subject_id, recording_id, edf_path in discover_recordings(dataset_root):
        run_number = recording_id.removeprefix("R")
        if run_number not in MOTOR_IMAGERY_RUNS:
            continue
        partition = subject_split.partition_for_subject(subject_id)
        row = _base_manifest_row(
            dataset_root=dataset_root,
            edf_path=edf_path,
            subject_id=subject_id,
            recording_id=recording_id,
            split=_partition_name(partition, task="downstream"),
        )
        row["task_id"] = task_id
        row["run_number"] = run_number
        rows.append(row)
    rows.sort(key=lambda row: (row["subject_id"], row["recording_id"]))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def rows_by_partition(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partition = row["split"]
        partitions.setdefault(partition, []).append(row)
    return partitions

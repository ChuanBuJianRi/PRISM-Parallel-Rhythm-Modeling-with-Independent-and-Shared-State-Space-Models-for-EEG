"""Leakage-safe manifest construction for the NMT Scalp EEG dataset."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Literal, Sequence

from .electrodes import normalize_channel_name, positions_for_channels


DATASET_ID = "nmt_scalp_eeg"
SPLIT_SEED = 2026
VALIDATION_FRACTION = 0.10
REFERENCE = "common_average"
PHYSICAL_UNIT = "uV"
SOURCE_DOI = "10.5281/zenodo.21629135"


@dataclass(frozen=True)
class NMTRecord:
    record_name: str
    label: Literal["normal", "abnormal"]
    source_partition: Literal["train", "eval"]
    signal_path: Path

    @property
    def subject_id(self) -> str:
        return Path(self.record_name).stem


@dataclass(frozen=True)
class NMTSubjectSplit:
    seed: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def partition_for_subject(self, subject_id: str) -> str:
        if subject_id in self.train:
            return "downstream_train"
        if subject_id in self.validation:
            return "downstream_validation"
        if subject_id in self.test:
            return "downstream_test"
        raise KeyError(f"unknown NMT subject: {subject_id!r}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _find_labels_file(dataset_root: Path) -> Path:
    direct = dataset_root / "Labels.csv"
    if direct.is_file():
        return direct
    matches = sorted(dataset_root.rglob("Labels.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one Labels.csv below {dataset_root}, found {len(matches)}"
        )
    return matches[0]


def discover_records(dataset_root: Path) -> list[NMTRecord]:
    labels_path = _find_labels_file(dataset_root)
    data_root = labels_path.parent
    subset_marker = data_root / "SUBSET_PROVENANCE.json"
    allow_partial = subset_marker.is_file()
    records: list[NMTRecord] = []
    with labels_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            record_name = str(raw.get("recordname", "")).strip()
            label = str(raw.get("label", "")).strip().lower()
            source_partition = str(raw.get("loc", "")).strip().lower()
            if not record_name:
                raise ValueError("NMT Labels.csv contains an empty recordname")
            if label not in {"normal", "abnormal"}:
                raise ValueError(f"unsupported NMT label for {record_name}: {label!r}")
            if source_partition not in {"train", "eval"}:
                raise ValueError(
                    f"unsupported NMT source partition for {record_name}: "
                    f"{source_partition!r}"
                )
            signal_path = data_root / label / source_partition / record_name
            if not signal_path.is_file():
                if allow_partial:
                    continue
                raise FileNotFoundError(f"missing NMT recording: {signal_path}")
            records.append(
                NMTRecord(
                    record_name=record_name,
                    label=label,  # type: ignore[arg-type]
                    source_partition=source_partition,  # type: ignore[arg-type]
                    signal_path=signal_path,
                )
            )
    subject_ids = [record.subject_id for record in records]
    if len(subject_ids) != len(set(subject_ids)):
        raise ValueError("NMT record names must identify unique participants")
    if not records:
        raise ValueError("NMT Labels.csv contains no recordings")
    return sorted(records, key=lambda record: record.record_name)


def build_subject_split(
    records: Sequence[NMTRecord],
    *,
    seed: int = SPLIT_SEED,
    validation_fraction: float = VALIDATION_FRACTION,
) -> NMTSubjectSplit:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    train_records = [record for record in records if record.source_partition == "train"]
    test = tuple(
        sorted(record.subject_id for record in records if record.source_partition == "eval")
    )
    validation: list[str] = []
    retained_train: list[str] = []
    rng = random.Random(seed)
    for label in ("normal", "abnormal"):
        group = sorted(
            record.subject_id for record in train_records if record.label == label
        )
        rng.shuffle(group)
        validation_count = max(1, int(round(len(group) * validation_fraction)))
        validation.extend(group[:validation_count])
        retained_train.extend(group[validation_count:])
    split = NMTSubjectSplit(
        seed=seed,
        train=tuple(sorted(retained_train)),
        validation=tuple(sorted(validation)),
        test=test,
    )
    assigned = set(split.train) | set(split.validation) | set(split.test)
    if len(assigned) != len(records):
        raise ValueError("NMT split did not assign every participant exactly once")
    return split


def _read_recording_metadata(edf_path: Path) -> tuple[list[str], float, int]:
    import pyedflib

    reader = pyedflib.EdfReader(str(edf_path))
    try:
        channel_names = [
            normalize_channel_name(label) for label in reader.getSignalLabels()
        ]
        if len(channel_names) != len(set(channel_names)):
            raise ValueError(f"duplicate normalized channel names in {edf_path}")
        sampling_rate_hz = float(reader.getSampleFrequency(0))
        if any(
            abs(float(reader.getSampleFrequency(index)) - sampling_rate_hz) > 1e-6
            for index in range(reader.signals_in_file)
        ):
            raise ValueError(f"mixed sampling rates are unsupported in {edf_path}")
        sample_counts = [int(value) for value in reader.getNSamples()]
        if len(set(sample_counts)) != 1:
            raise ValueError(f"mixed sample counts are unsupported in {edf_path}")
        return channel_names, sampling_rate_hz, sample_counts[0]
    finally:
        reader.close()


def _base_manifest_row(
    dataset_root: Path,
    record: NMTRecord,
    split: str,
) -> dict[str, Any]:
    channel_names, sampling_rate_hz, num_samples = _read_recording_metadata(
        record.signal_path
    )
    subject_id = record.subject_id
    relative_path = record.signal_path.relative_to(dataset_root).as_posix()
    return {
        "dataset_id": DATASET_ID,
        "subject_id": subject_id,
        "recording_id": subject_id,
        "canonical_subject_id": f"{DATASET_ID}:{subject_id}",
        "canonical_recording_id": f"{DATASET_ID}:{subject_id}:{subject_id}",
        "content_checksum": _sha256_file(record.signal_path),
        "split": split,
        "signal_path": relative_path,
        "sampling_rate_hz": sampling_rate_hz,
        "num_samples": num_samples,
        "duration": num_samples / sampling_rate_hz,
        "channel_names": channel_names,
        "electrode_positions": positions_for_channels(channel_names),
        "reference": REFERENCE,
        "physical_unit": PHYSICAL_UNIT,
        "already_differential": False,
        "montage": "native21",
        "device_id": "contec_kt88_2400",
        "file_version": SOURCE_DOI,
    }


def build_manifest_rows(
    dataset_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], NMTSubjectSplit]:
    records = discover_records(dataset_root)
    split = build_subject_split(records)
    pretrain_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    for record in records:
        downstream_split = split.partition_for_subject(record.subject_id)
        base = _base_manifest_row(dataset_root, record, downstream_split)
        downstream_rows.append(
            {
                **base,
                "task_id": "normal_abnormal",
                "target": 1 if record.label == "abnormal" else 0,
            }
        )
        if downstream_split == "downstream_train":
            pretrain_rows.append(
                {
                    **base,
                    "split": "pretrain_train",
                }
            )
    return pretrain_rows, downstream_rows, split


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rows_by_partition(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partitions.setdefault(str(row["split"]), []).append(row)
    return partitions

"""Leakage-safe TUAB manifests using stable TUH patient identities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Literal, Mapping, Sequence

from ..nmt.electrodes import normalize_channel_name, positions_for_channels


DATASET_ID = "tuab_v3_0_1"
CANONICAL_DATASET_NAMESPACE = "tuh_eeg"
FILE_VERSION = "TUAB v3.0.1"
REFERENCE = "tcp_ar_reference"
PHYSICAL_UNIT = "uV"
SPLIT_SEED = 2026
DOWNSTREAM_VALIDATION_FRACTION = 0.20
PRETRAIN_VALIDATION_FRACTION = 0.10
TRIM_SECONDS = 60.0
STANDARD_CHANNELS = (
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T7",
    "T8",
    "P7",
    "P8",
    "Fz",
    "Cz",
    "Pz",
)


@dataclass(frozen=True)
class TUABRecord:
    signal_path: Path
    source_partition: Literal["train", "eval"]
    abnormality: Literal["normal", "abnormal"]

    @property
    def recording_id(self) -> str:
        return self.signal_path.stem

    @property
    def subject_id(self) -> str:
        return self.recording_id.split("_", 1)[0]


@dataclass(frozen=True)
class TUABSubjectSplit:
    seed: int
    pretrain_train: tuple[str, ...]
    pretrain_validation: tuple[str, ...]
    downstream_train: tuple[str, ...]
    downstream_validation: tuple[str, ...]
    downstream_test: tuple[str, ...]

    def downstream_partition_for_subject(self, subject_id: str) -> str:
        if subject_id in self.downstream_train:
            return "downstream_train"
        if subject_id in self.downstream_validation:
            return "downstream_validation"
        if subject_id in self.downstream_test:
            return "downstream_test"
        raise KeyError(f"unknown TUAB subject: {subject_id!r}")

    def pretrain_partition_for_subject(self, subject_id: str) -> str | None:
        if subject_id in self.pretrain_train:
            return "pretrain_train"
        if subject_id in self.pretrain_validation:
            return "pretrain_validation"
        return None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def discover_records(dataset_root: Path) -> list[TUABRecord]:
    edf_root = dataset_root / "edf"
    records: list[TUABRecord] = []
    for source_partition in ("train", "eval"):
        for abnormality in ("normal", "abnormal"):
            folder = edf_root / source_partition / abnormality / "01_tcp_ar"
            if not folder.is_dir():
                raise FileNotFoundError(f"missing TUAB folder: {folder}")
            for signal_path in sorted(folder.glob("*.edf")):
                records.append(
                    TUABRecord(
                        signal_path=signal_path,
                        source_partition=source_partition,  # type: ignore[arg-type]
                        abnormality=abnormality,  # type: ignore[arg-type]
                    )
                )
    if not records:
        raise ValueError("TUAB discovery found no EDF recordings")
    recording_ids = [record.recording_id for record in records]
    if len(recording_ids) != len(set(recording_ids)):
        raise ValueError("TUAB recording IDs must be globally unique")
    train_subjects = {
        record.subject_id for record in records if record.source_partition == "train"
    }
    eval_subjects = {
        record.subject_id for record in records if record.source_partition == "eval"
    }
    overlap = train_subjects & eval_subjects
    if overlap:
        raise ValueError(
            f"TUAB official train/eval subject overlap: {len(overlap)} subjects"
        )
    return sorted(records, key=lambda record: record.recording_id)


def _subject_strata(records: Sequence[TUABRecord]) -> dict[str, tuple[str, ...]]:
    labels_by_subject: dict[str, set[str]] = {}
    for record in records:
        labels_by_subject.setdefault(record.subject_id, set()).add(record.abnormality)
    strata: dict[str, list[str]] = {}
    for subject_id, labels in labels_by_subject.items():
        signature = "+".join(sorted(labels))
        strata.setdefault(signature, []).append(subject_id)
    return {name: tuple(sorted(values)) for name, values in strata.items()}


def _stratified_holdout(
    subjects_by_stratum: Mapping[str, Sequence[str]],
    *,
    fraction: float,
    seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not 0.0 < fraction < 1.0:
        raise ValueError("holdout fraction must be between zero and one")
    retained: list[str] = []
    held_out: list[str] = []
    rng = random.Random(seed)
    for name in sorted(subjects_by_stratum):
        group = sorted(subjects_by_stratum[name])
        rng.shuffle(group)
        count = max(1, int(round(len(group) * fraction)))
        if count >= len(group):
            count = max(0, len(group) - 1)
        held_out.extend(group[:count])
        retained.extend(group[count:])
    return tuple(sorted(retained)), tuple(sorted(held_out))


def build_subject_split(
    records: Sequence[TUABRecord],
    *,
    seed: int = SPLIT_SEED,
) -> TUABSubjectSplit:
    train_records = [
        record for record in records if record.source_partition == "train"
    ]
    eval_subjects = tuple(
        sorted(
            {
                record.subject_id
                for record in records
                if record.source_partition == "eval"
            }
        )
    )
    downstream_train, downstream_validation = _stratified_holdout(
        _subject_strata(train_records),
        fraction=DOWNSTREAM_VALIDATION_FRACTION,
        seed=seed,
    )
    downstream_train_set = set(downstream_train)
    ssl_pool = [
        record for record in train_records if record.subject_id in downstream_train_set
    ]
    pretrain_train, pretrain_validation = _stratified_holdout(
        _subject_strata(ssl_pool),
        fraction=PRETRAIN_VALIDATION_FRACTION,
        seed=seed + 1,
    )
    if set(pretrain_train) | set(pretrain_validation) != downstream_train_set:
        raise ValueError("TUAB SSL split did not partition downstream-train subjects")
    return TUABSubjectSplit(
        seed=seed,
        pretrain_train=pretrain_train,
        pretrain_validation=pretrain_validation,
        downstream_train=downstream_train,
        downstream_validation=downstream_validation,
        downstream_test=eval_subjects,
    )


def _read_recording_metadata(
    edf_path: Path,
) -> tuple[list[str], float, int, list[str]]:
    import pyedflib

    reader = pyedflib.EdfReader(str(edf_path))
    try:
        lookup: dict[str, int] = {}
        for index, raw_name in enumerate(reader.getSignalLabels()):
            try:
                canonical = normalize_channel_name(raw_name)
            except KeyError:
                continue
            if canonical in lookup:
                raise ValueError(
                    f"duplicate normalized channel {canonical!r} in {edf_path}"
                )
            lookup[canonical] = index
        missing = [name for name in STANDARD_CHANNELS if name not in lookup]
        if missing:
            raise ValueError(f"TUAB recording lacks standard channels {missing}: {edf_path}")
        indices = [lookup[name] for name in STANDARD_CHANNELS]
        sampling_rates = [float(reader.getSampleFrequency(index)) for index in indices]
        if max(sampling_rates) - min(sampling_rates) > 1e-6:
            raise ValueError(f"mixed selected-channel sampling rates in {edf_path}")
        sample_counts = [int(reader.getNSamples()[index]) for index in indices]
        if len(set(sample_counts)) != 1:
            raise ValueError(f"mixed selected-channel sample counts in {edf_path}")
        raw_names = [str(reader.getSignalLabels()[index]) for index in indices]
        return list(STANDARD_CHANNELS), sampling_rates[0], sample_counts[0], raw_names
    finally:
        reader.close()


def _base_manifest_row(
    dataset_root: Path,
    record: TUABRecord,
) -> dict[str, Any]:
    channel_names, sampling_rate_hz, num_samples, source_channel_names = (
        _read_recording_metadata(record.signal_path)
    )
    if num_samples / sampling_rate_hz <= 2.0 * TRIM_SECONDS + 12.0:
        raise ValueError(f"TUAB recording is too short after edge trimming: {record.signal_path}")
    relative_path = record.signal_path.relative_to(dataset_root).as_posix()
    return {
        "dataset_id": DATASET_ID,
        "subject_id": record.subject_id,
        "recording_id": record.recording_id,
        "canonical_subject_id": (
            f"{CANONICAL_DATASET_NAMESPACE}:{record.subject_id}"
        ),
        "canonical_recording_id": (
            f"{CANONICAL_DATASET_NAMESPACE}:{record.recording_id}"
        ),
        "content_checksum": _sha256_file(record.signal_path),
        "signal_path": relative_path,
        "sampling_rate_hz": sampling_rate_hz,
        "num_samples": num_samples,
        "duration": num_samples / sampling_rate_hz,
        "channel_names": channel_names,
        "source_channel_names": source_channel_names,
        "electrode_positions": positions_for_channels(channel_names),
        "reference": REFERENCE,
        "physical_unit": PHYSICAL_UNIT,
        "already_differential": False,
        "montage": "standard19",
        "trim_start_seconds": TRIM_SECONDS,
        "trim_end_seconds": TRIM_SECONDS,
        "file_version": FILE_VERSION,
        "dataset_lineage": "tuh_eeg_abnormal/v3.0.1",
    }


def build_manifest_rows(
    dataset_root: Path,
    *,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], TUABSubjectSplit]:
    records = discover_records(dataset_root)
    split = build_subject_split(records)
    if workers < 1:
        raise ValueError("workers must be positive")

    def build(record: TUABRecord) -> tuple[TUABRecord, dict[str, Any]]:
        return record, _base_manifest_row(dataset_root, record)

    if workers == 1:
        resolved = [build(record) for record in records]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            resolved = list(pool.map(build, records))

    pretrain_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    for record, base in resolved:
        downstream_rows.append(
            {
                **base,
                "split": split.downstream_partition_for_subject(record.subject_id),
                "task_id": "normal_abnormal",
                "target": 1 if record.abnormality == "abnormal" else 0,
            }
        )
        pretrain_partition = split.pretrain_partition_for_subject(record.subject_id)
        if record.source_partition == "train" and pretrain_partition is not None:
            pretrain_rows.append({**base, "split": pretrain_partition})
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

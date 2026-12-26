"""Leakage-safe CHB-MIT manifest construction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Sequence

from ..eegmmidb.electrodes import positions_for_channels


DATASET_ID = "chbmit_1_0_0"
TASK_ID = "seizure_detection"
DERIVATION_NAMES = (
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
)
ELECTRODE_NAMES = (
    "Fp1",
    "F7",
    "T7",
    "P7",
    "O1",
    "Fp2",
    "F8",
    "T8",
    "P8",
    "O2",
    "F3",
    "C3",
    "P3",
    "F4",
    "C4",
    "P4",
)


@dataclass(frozen=True)
class CHBMITSubjectSplit:
    downstream_train: tuple[str, ...]
    downstream_validation: tuple[str, ...]
    downstream_test: tuple[str, ...]

    def partition_for_subject(self, subject_id: str) -> str:
        canonical = canonical_subject(subject_id)
        if canonical in self.downstream_train:
            return "downstream_train"
        if canonical in self.downstream_validation:
            return "downstream_validation"
        if canonical in self.downstream_test:
            return "downstream_test"
        raise KeyError(f"unknown CHB-MIT subject: {subject_id!r}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def canonical_subject(subject_id: str) -> str:
    # PhysioNet documents chb21 as a later recording from the chb01 patient.
    return "chb01" if subject_id.lower() == "chb21" else subject_id.lower()


def build_subject_split(subject_ids: Sequence[str]) -> CHBMITSubjectSplit:
    canonical = {canonical_subject(value) for value in subject_ids}
    expected = {f"chb{index:02d}" for index in range(1, 25)} - {"chb21"}
    if canonical != expected:
        raise ValueError("CHB-MIT must contain chb01-chb24 (chb21 aliases chb01)")
    validation = ("chb20", "chb22")
    test = ("chb23", "chb24")
    train = tuple(sorted(canonical - set(validation) - set(test)))
    return CHBMITSubjectSplit(train, validation, test)


def normalize_derivation(name: str) -> str:
    return name.strip().upper().replace("EEG ", "").replace(" ", "")


def resolve_channel_sources(
    raw_names: Sequence[str],
) -> tuple[tuple[int, int | None] | None, ...]:
    """Resolve direct bipolar channels or derive them from a shared reference."""

    normalized = [normalize_derivation(name) for name in raw_names]
    sources: list[tuple[int, int | None] | None] = []
    for derivation in DERIVATION_NAMES:
        source_name, reference_name = derivation.split("-")
        direct = [index for index, name in enumerate(normalized) if name == derivation]
        if direct:
            sources.append((direct[0], None))
            continue
        resolved: tuple[int, int] | None = None
        for suffix in ("", "-CS2", "-REF"):
            source = [
                index
                for index, name in enumerate(normalized)
                if name == source_name + suffix
            ]
            reference = [
                index
                for index, name in enumerate(normalized)
                if name == reference_name + suffix
            ]
            if len(source) == 1 and len(reference) == 1:
                resolved = (source[0], reference[0])
                break
        sources.append(resolved)
    if sum(source is not None for source in sources) < 12:
        raise ValueError("CHB-MIT recording exposes fewer than 12 standard derivations")
    return tuple(sources)


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_summary(path: Path) -> dict[str, list[tuple[float, float]]]:
    output: dict[str, list[tuple[float, float]]] = {}
    current: str | None = None
    pending_start: float | None = None
    for raw_line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if line.startswith("File Name:"):
            current = line.split(":", 1)[1].strip()
            output.setdefault(current, [])
            pending_start = None
            continue
        if current is None:
            continue
        start_match = re.match(r"Seizure(?: \d+)? Start Time:\s*(\d+) seconds", line)
        if start_match:
            pending_start = float(start_match.group(1))
            continue
        end_match = re.match(r"Seizure(?: \d+)? End Time:\s*(\d+) seconds", line)
        if end_match:
            if pending_start is None:
                raise ValueError(f"seizure end without start in {path}")
            end = float(end_match.group(1))
            if end <= pending_start:
                raise ValueError(f"invalid seizure interval in {path}")
            output[current].append((pending_start, end))
            pending_start = None
    return output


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
        raise ValueError(f"mixed CHB-MIT sampling rates in {path}")
    if len(set(counts)) != 1:
        raise ValueError(f"mixed CHB-MIT channel lengths in {path}")
    return rates[0], counts[0], [source is not None for source in sources]


def build_manifest_rows(
    dataset_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], CHBMITSubjectSplit]:
    root = dataset_root.expanduser().resolve()
    subject_dirs = sorted(path for path in root.glob("chb[0-9][0-9]") if path.is_dir())
    split = build_subject_split([path.name for path in subject_dirs])
    positions = positions_for_channels(list(ELECTRODE_NAMES))
    pretrain_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    for subject_dir in subject_dirs:
        subject_id = subject_dir.name
        summary_path = subject_dir / f"{subject_id}-summary.txt"
        seizure_intervals = parse_summary(summary_path)
        for signal_path in sorted(subject_dir.glob("*.edf")):
            rate, num_samples, channel_mask = _recording_metadata(signal_path)
            recording_id = signal_path.stem
            canonical = canonical_subject(subject_id)
            base = {
                "dataset_id": DATASET_ID,
                "subject_id": subject_id,
                "recording_id": recording_id,
                "canonical_subject_id": f"chbmit:{canonical}",
                "canonical_recording_id": f"chbmit:{recording_id}",
                "content_checksum": _sha256_file(signal_path),
                "signal_path": signal_path.relative_to(root).as_posix(),
                "sampling_rate_hz": rate,
                "num_samples": num_samples,
                "duration": num_samples / rate,
                "channel_names": list(DERIVATION_NAMES),
                "channel_mask": channel_mask,
                "electrode_names": list(ELECTRODE_NAMES),
                "electrode_positions": positions,
                "reference": "bipolar_longitudinal",
                "physical_unit": "uV",
                "already_differential": True,
                "montage": "native",
                "file_version": "CHB-MIT 1.0.0",
            }
            downstream_split = split.partition_for_subject(subject_id)
            downstream_rows.append(
                {
                    **base,
                    "split": downstream_split,
                    "task_id": TASK_ID,
                    "seizures": [
                        {"start_seconds": start, "end_seconds": end}
                        for start, end in seizure_intervals.get(signal_path.name, [])
                    ],
                    "annotation_path": summary_path.relative_to(root).as_posix(),
                    "annotation_checksum": _sha256_file(summary_path),
                }
            )
            if downstream_split == "downstream_train":
                pretrain_rows.append({**base, "split": "pretrain_train"})
    if not downstream_rows:
        raise ValueError(f"no CHB-MIT EDF files found below {root}")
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
    rows: Sequence[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partitions.setdefault(str(row["split"]), []).append(row)
    return partitions

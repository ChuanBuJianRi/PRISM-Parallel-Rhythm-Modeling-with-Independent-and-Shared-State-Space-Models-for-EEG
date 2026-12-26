"""Leakage-safe manifests for raw SEED-V CNT recordings."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np


DATASET_ID = "seed_v_raw"
TASK_ID = "emotion_recognition"
OUTPUT_SAMPLING_RATE_HZ = 200.0
CNT_DATA_FORMAT = "int32"
AUXILIARY_CHANNELS = frozenset({"M1", "M2", "VEO", "HEO"})
CHANNEL_NAMES = (
    "Fp1",
    "Fpz",
    "Fp2",
    "AF3",
    "AF4",
    "F7",
    "F5",
    "F3",
    "F1",
    "Fz",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCz",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "Cz",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPz",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "Pz",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO5",
    "PO3",
    "POz",
    "PO4",
    "PO6",
    "PO8",
    "CB1",
    "O1",
    "Oz",
    "O2",
    "CB2",
)
TRIAL_INTERVALS_SECONDS = {
    "1": tuple(
        zip(
            (
                30,
                132,
                287,
                555,
                773,
                982,
                1271,
                1628,
                1730,
                2025,
                2227,
                2435,
                2667,
                2932,
                3204,
            ),
            (
                102,
                228,
                524,
                742,
                920,
                1240,
                1568,
                1697,
                1994,
                2166,
                2401,
                2607,
                2901,
                3172,
                3359,
            ),
        )
    ),
    "2": tuple(
        zip(
            (
                30,
                299,
                548,
                646,
                836,
                1000,
                1091,
                1392,
                1657,
                1809,
                1966,
                2186,
                2333,
                2490,
                2741,
            ),
            (
                267,
                488,
                614,
                773,
                967,
                1059,
                1331,
                1622,
                1777,
                1908,
                2153,
                2302,
                2428,
                2709,
                2817,
            ),
        )
    ),
    "3": tuple(
        zip(
            (
                30,
                353,
                478,
                674,
                825,
                908,
                1200,
                1346,
                1451,
                1711,
                2055,
                2307,
                2457,
                2726,
                2888,
            ),
            (
                321,
                418,
                643,
                764,
                877,
                1147,
                1284,
                1418,
                1679,
                1996,
                2275,
                2425,
                2664,
                2857,
                3066,
            ),
        )
    ),
}
TRIAL_TARGETS = {
    "1": (4, 1, 3, 2, 0, 4, 1, 3, 2, 0, 4, 1, 3, 2, 0),
    "2": (2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0),
    "3": (2, 1, 3, 0, 4, 4, 0, 3, 2, 1, 3, 4, 1, 2, 0),
}


@dataclass(frozen=True)
class SEEDVSubjectSplit:
    seed: int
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
        raise KeyError(f"unknown SEED-V subject: {subject_id!r}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_subject_split(
    subject_ids: Sequence[str], seed: int = 2026
) -> SEEDVSubjectSplit:
    subjects = sorted(set(subject_ids), key=lambda value: int(value))
    if subjects != [str(index) for index in range(1, 17)]:
        raise ValueError("SEED-V must contain subjects 1 through 16")
    random.Random(seed).shuffle(subjects)
    return SEEDVSubjectSplit(
        seed=seed,
        downstream_train=tuple(sorted(subjects[:12], key=int)),
        downstream_validation=tuple(sorted(subjects[12:14], key=int)),
        downstream_test=tuple(sorted(subjects[14:], key=int)),
    )


def _canonical_channel_name(name: str) -> str:
    cleaned = name.strip().rstrip(".")
    by_upper = {value.upper(): value for value in CHANNEL_NAMES}
    return by_upper.get(cleaned.upper(), cleaned)


def _positions_for_channels(names: Sequence[str]) -> list[list[float]]:
    import mne

    positions = mne.channels.make_standard_montage("standard_1005").get_positions()[
        "ch_pos"
    ]
    by_upper = {name.upper(): np.asarray(value) for name, value in positions.items()}
    aliases = {"CB1": "PO9", "CB2": "PO10"}
    output: list[list[float]] = []
    for name in names:
        lookup = aliases.get(name.upper(), name.upper())
        if lookup not in by_upper:
            raise KeyError(f"no standard_1005 position for SEED-V channel {name!r}")
        value = by_upper[lookup]
        value = value / np.linalg.norm(value)
        output.append([float(item) for item in value])
    return output


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _cnt_metadata(path: Path) -> tuple[list[str], float, int]:
    import mne

    raw = mne.io.read_raw_cnt(
        path, preload=False, data_format=CNT_DATA_FORMAT, verbose="ERROR"
    )
    try:
        source_by_canonical = {
            _canonical_channel_name(name): name
            for name in raw.ch_names
            if name.strip().upper() not in AUXILIARY_CHANNELS
        }
        if len(source_by_canonical) != 62 or set(source_by_canonical) != set(
            CHANNEL_NAMES
        ):
            raise ValueError(f"{path} must expose the standard 62 SEED-V EEG channels")
        source_names = [source_by_canonical[name] for name in CHANNEL_NAMES]
        return source_names, float(raw.info["sfreq"]), int(raw.n_times)
    finally:
        raw.close()


def _recording_identity(path: Path) -> tuple[str, str]:
    parts = path.stem.split("_")
    if len(parts) < 2 or not parts[0].isdigit() or parts[1] not in {"1", "2", "3"}:
        raise ValueError(f"cannot parse SEED-V subject/session from {path.name!r}")
    return str(int(parts[0])), parts[1]


def build_manifest_rows(
    dataset_root: Path,
    *,
    seed: int = 2026,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], SEEDVSubjectSplit]:
    root = dataset_root.expanduser().resolve()
    paths = sorted(path for path in root.rglob("*.cnt") if "_repaired" not in path.stem)
    identities = [_recording_identity(path) for path in paths]
    split = build_subject_split([subject for subject, _ in identities], seed=seed)
    if len(paths) != 48 or len(set(identities)) != 48:
        raise ValueError(f"expected 48 unique SEED-V CNT sessions, found {len(paths)}")
    positions = _positions_for_channels(CHANNEL_NAMES)
    pretrain_rows: list[dict[str, Any]] = []
    downstream_rows: list[dict[str, Any]] = []
    for path, (subject_id, session_id) in zip(paths, identities):
        source_names, source_rate, source_samples = _cnt_metadata(path)
        intervals = TRIAL_INTERVALS_SECONDS[session_id]
        if intervals[-1][1] * source_rate > source_samples:
            raise ValueError(f"SEED-V trial table exceeds recording {path}")
        segments = [
            {"onset_seconds": float(start), "duration_seconds": float(end - start)}
            for start, end in intervals
        ]
        base = {
            "dataset_id": DATASET_ID,
            "subject_id": subject_id,
            "recording_id": path.stem,
            "canonical_subject_id": f"seed_v:{int(subject_id):02d}",
            "canonical_recording_id": f"seed_v:{int(subject_id):02d}:session-{session_id}",
            "content_checksum": _sha256_file(path),
            "signal_path": path.relative_to(root).as_posix(),
            "sampling_rate_hz": OUTPUT_SAMPLING_RATE_HZ,
            "source_sampling_rate_hz": source_rate,
            "source_data_format": CNT_DATA_FORMAT,
            "source_num_samples": source_samples,
            "num_samples": int(
                round(source_samples * OUTPUT_SAMPLING_RATE_HZ / source_rate)
            ),
            "channel_names": list(CHANNEL_NAMES),
            "source_channel_names": source_names,
            "electrode_positions": positions,
            "reference": "original_recording_reference",
            "physical_unit": "uV",
            "already_differential": False,
            "montage": "native",
            "session_id": session_id,
            "segments": segments,
            "file_version": "SEED-V raw CNT",
        }
        downstream_split = split.partition_for_subject(subject_id)
        downstream_rows.append(
            {
                **base,
                "split": downstream_split,
                "task_id": TASK_ID,
                "trials": [
                    {**segment, "target": int(target)}
                    for segment, target in zip(segments, TRIAL_TARGETS[session_id])
                ],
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
    rows: Sequence[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partitions.setdefault(str(row["split"]), []).append(row)
    return partitions

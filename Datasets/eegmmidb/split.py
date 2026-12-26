"""Deterministic subject-level splits for EEGMMIDB."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


SplitName = Literal["train", "validation", "test"]

DATASET_ID = "eegmmidb"
SPLIT_SEED = 2026
TRAIN_COUNT = 76
VALIDATION_COUNT = 16
TEST_COUNT = 17


@dataclass(frozen=True)
class SubjectSplit:
    seed: int
    train: tuple[str, ...]
    validation: tuple[str, ...]
    test: tuple[str, ...]

    def partition_for_subject(self, subject_id: str) -> SplitName:
        if subject_id in self.train:
            return "train"
        if subject_id in self.validation:
            return "validation"
        if subject_id in self.test:
            return "test"
        raise KeyError(f"unknown subject_id: {subject_id!r}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def canonical_subject_id(subject_id: str) -> str:
    return f"{DATASET_ID}:{subject_id}"


def canonical_recording_id(subject_id: str, recording_id: str) -> str:
    return f"{DATASET_ID}:{subject_id}:{recording_id}"


def list_subject_ids(dataset_root: Path) -> list[str]:
    subjects = sorted(
        path.name
        for path in dataset_root.iterdir()
        if path.is_dir() and path.name.startswith("S") and path.name[1:].isdigit()
    )
    if not subjects:
        raise FileNotFoundError(f"no EEGMMIDB subject directories under {dataset_root}")
    return subjects


def build_subject_split(
    subject_ids: list[str],
    *,
    seed: int = SPLIT_SEED,
    train_count: int = TRAIN_COUNT,
    validation_count: int = VALIDATION_COUNT,
    test_count: int = TEST_COUNT,
) -> SubjectSplit:
    expected = train_count + validation_count + test_count
    if len(subject_ids) != expected:
        raise ValueError(
            f"expected {expected} subjects, got {len(subject_ids)}"
        )
    shuffled = list(subject_ids)
    random.Random(seed).shuffle(shuffled)
    train_end = train_count
    validation_end = train_end + validation_count
    return SubjectSplit(
        seed=seed,
        train=tuple(sorted(shuffled[:train_end])),
        validation=tuple(sorted(shuffled[train_end:validation_end])),
        test=tuple(sorted(shuffled[validation_end:])),
    )


def load_or_create_subject_split(
    dataset_root: Path,
    *,
    output_path: Path | None = None,
) -> SubjectSplit:
    output_path = output_path or (dataset_root.parent / "subject_split.json")
    if output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        return SubjectSplit(
            seed=int(payload["seed"]),
            train=tuple(payload["train"]),
            validation=tuple(payload["validation"]),
            test=tuple(payload["test"]),
        )
    split = build_subject_split(list_subject_ids(dataset_root))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(split.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return split

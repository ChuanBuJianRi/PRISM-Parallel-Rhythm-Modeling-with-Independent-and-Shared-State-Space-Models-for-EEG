"""Construct a native EEG dataset using a single audited JSONL manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from Utils.config import DataConfig

from . import benchmark_tasks, chbmit, eegmmidb, isruc, nmt, seedv, tuab
from .base import BaseEEGDataset, BaseLabeledEEGDataset
from .eegmmidb.split import DATASET_ID as EEGMMIDB_ID
from .leakage import LeakageAuditError
from .standard19 import Standard19Trials, Standard19Windows

# The last two columns describe each reader's source layouts before selection.
_REGISTRY = {
    EEGMMIDB_ID: (eegmmidb, "motor_imagery", "full64", "full64"),
    chbmit.DATASET_ID: (chbmit, chbmit.TASK_ID, "native", "native"),
    isruc.DATASET_ID: (isruc, isruc.TASK_ID, "native", "native"),
    nmt.DATASET_ID: (nmt, "normal_abnormal", "native", "native"),
    seedv.DATASET_ID: (seedv, seedv.TASK_ID, "native", "native"),
    tuab.DATASET_ID: (tuab, "normal_abnormal", "native", "standard19"),
    benchmark_tasks.NM000113_DATASET_ID: (
        benchmark_tasks, benchmark_tasks.NM000113_TASK_ID, None, "native"
    ),
    benchmark_tasks.MAT_DATASET_ID: (benchmark_tasks, benchmark_tasks.MAT_TASK_ID, None, "native"),
}


def _resolve(manifest: Path, data_config: DataConfig, split: str):
    if not str(data_config.dataset_root).strip():
        raise ValueError("Set dataset_root to the extracted recording directory")
    root = Path(data_config.dataset_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing dataset root {root}")
    ids = set()
    splits = set()
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            ids.add(row["dataset_id"])
            splits.add(row["split"])
            for key in ("signal_path", "annotation_path", "labels_path"):
                if key in row:
                    path = Path(row[key])
                    if path.is_absolute() or not (root / path).resolve().is_relative_to(root):
                        raise LeakageAuditError(f"{key} must stay inside dataset_root")
    if len(ids) != 1:
        raise ValueError("A native manifest must contain one dataset_id")
    dataset_id = ids.pop()
    if dataset_id not in _REGISTRY:
        raise ValueError(f"Unsupported dataset_id {dataset_id!r}")
    if split not in splits:
        raise ValueError(f"No records for {split!r} in {manifest}")
    return _REGISTRY[dataset_id]


def _finish(dataset):
    if not len(dataset):
        raise ValueError("The selected split contains no usable EEG examples")
    dataset.audit_certificate = dataset.leakage_audit_certificate
    dataset.is_demo = False
    return dataset


def _reader_layout(module, requested, source):
    if requested in (None, "standard19"):
        return "standard19" if module is eegmmidb else source
    return source if requested == "native" else requested


def build_pretraining_dataset(
    manifest_path: str | Path,
    *,
    data_config: DataConfig,
    split: str = "pretrain_train",
    exclusion_manifest_paths: Sequence[str | Path] = (),
    montage: str | None = None,
    full_recording_coverage: bool = False,
) -> BaseEEGDataset:
    """Return unlabeled chunks and check downstream holdouts when available."""
    if split not in {"pretrain_train", "pretrain_validation"}:
        raise ValueError("Pretraining requires a pretrain split")
    path = Path(manifest_path).expanduser()
    module, _, default, _ = _resolve(path, data_config, split)
    if default is None:
        raise ValueError("This dataset only supports downstream evaluation")
    exclusions = [Path(p).expanduser() for p in exclusion_manifest_paths]
    sibling = path.with_name("heldout.jsonl")
    if sibling.is_file() and sibling not in exclusions:
        exclusions.append(sibling)
    if module is eegmmidb and montage not in {
        None, "native", "full64", "standard19", "subset32", "triplet", "random"
    }:
        raise ValueError(f"Unsupported EEGMMIDB montage {montage!r}")
    options = {"full_recording_coverage": full_recording_coverage} if module is tuab else {}
    dataset = module.build_pretrain_dataset_from_manifest(
        path, data_config=data_config, split=split, montage=_reader_layout(module, montage, default),
        exclusion_manifest_paths=tuple(exclusions), **options,
    )
    dataset = _finish(dataset)
    return Standard19Windows(dataset) if montage in (None, "standard19") else dataset


def build_downstream_dataset(
    manifest_path: str | Path,
    *,
    data_config: DataConfig,
    split: str,
    task_id: str | None = None,
    montage: str | None = None,
    full_recording_coverage: bool = False,
) -> BaseLabeledEEGDataset:
    """Return labeled examples with per-example labels in the same order."""
    if split not in {"downstream_train", "downstream_validation", "downstream_test"}:
        raise ValueError("Downstream training requires a downstream split")
    path = Path(manifest_path).expanduser()
    module, task, _, default = _resolve(path, data_config, split)
    if module is eegmmidb and montage not in {None, "native", "full64", "standard19", "subset32"}:
        raise ValueError(f"Unsupported EEGMMIDB montage {montage!r}")
    options = {"full_recording_coverage": full_recording_coverage} if module is tuab else {}
    dataset = module.build_downstream_dataset_from_manifest(
        path, data_config=data_config, split=split, task_id=task_id or task,
        montage=_reader_layout(module, montage, default), **options,
    )
    dataset = _finish(dataset)
    return Standard19Trials(dataset) if montage in (None, "standard19") else dataset

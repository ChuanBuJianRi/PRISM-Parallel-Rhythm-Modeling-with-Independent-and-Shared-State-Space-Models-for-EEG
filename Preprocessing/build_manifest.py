"""Index extracted EEG corpora without copying or changing their recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from Datasets import benchmark_tasks, chbmit, eegmmidb, isruc, nmt, seedv, tuab
from Datasets.eegmmidb.split import list_subject_ids
from Datasets.leakage import audit_manifest_partitions


_BUILDERS = {
    "chbmit": chbmit.build_manifest_rows,
    "isruc": isruc.build_manifest_rows,
    "nmt": nmt.build_manifest_rows,
    "seedv": seedv.build_manifest_rows,
    "tuab": tuab.build_manifest_rows,
}
DATASETS = tuple(sorted((*_BUILDERS, "eegmmidb", "nm000113", "mat")))
DOWNSTREAM = ("downstream_train", "downstream_validation", "downstream_test")


def _index(dataset: str, root: Path, workers: int):
    if dataset == "eegmmidb":
        split = eegmmidb.build_subject_split(list_subject_ids(root))
        return (
            eegmmidb.build_pretrain_manifest_rows(root, split),
            eegmmidb.build_downstream_manifest_rows(root, split),
        )
    if dataset == "mat":
        return [], benchmark_tasks.build_mat_manifest_rows(root)
    if dataset == "nm000113":
        rows = benchmark_tasks.build_nm000113_manifest_rows(root)
        # The original run-level protocol repeats the same participants across
        # splits. Keep all runs together for PRISM's cross-subject evaluation.
        subjects = sorted({row["subject_id"] for row in rows})
        if len(subjects) != 15:
            raise ValueError("NM000113 requires 15 subjects with three runs each")
        random.Random(2026).shuffle(subjects)
        assignments = ["downstream_train"] * 10 + ["downstream_validation"] * 2 + ["downstream_test"] * 3
        partitions = dict(zip(subjects, assignments, strict=True))
        for row in rows:
            row["split"] = partitions[row["subject_id"]]
        return [], rows
    options = {"workers": workers} if dataset == "tuab" else {}
    pretrain, downstream, _ = _BUILDERS[dataset](root, **options)
    return pretrain, downstream


def build(dataset: str, root: Path, output: Path, *, workers: int = 1) -> dict[str, Any]:
    """Write manifests and subject assignments after checking both training stages."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if workers < 1 or (workers != 1 and dataset != "tuab"):
        raise ValueError("Only TUAB supports multiple workers. Use a positive worker count.")
    root = Path(root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing recording directory {root}")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a new or empty output directory {output}")

    pretrain, downstream = _index(dataset, root, workers)
    groups = eegmmidb.rows_by_partition(downstream)
    if set(groups) != set(DOWNSTREAM):
        raise ValueError("Expected training, validation and test recordings")
    heldout = groups["downstream_validation"] + groups["downstream_test"]
    fingerprints = {"downstream": audit_manifest_partitions(groups).fingerprint}
    if dataset not in {"nm000113", "mat"}:
        training = eegmmidb.rows_by_partition(pretrain)
        if "pretrain_train" not in training:
            raise ValueError("No pretraining examples")
        # Downstream training may reuse unlabeled pretraining recordings.
        # Compare pretraining to validation and test only.
        combined = {**training, **eegmmidb.rows_by_partition(heldout)}
        fingerprints["pretrain_with_holdouts"] = audit_manifest_partitions(combined).fingerprint
        groups.update(training)
    subjects = {
        split: sorted({row["canonical_subject_id"] for row in rows})
        for split, rows in groups.items()
    }
    summary = {
        "dataset_id": downstream[0]["dataset_id"],
        "split_unit": "subject",
        "recordings": {split: len(rows) for split, rows in groups.items()},
        "subjects": {split: len(ids) for split, ids in subjects.items()},
        "fingerprints": fingerprints,
    }
    output.mkdir(parents=True, exist_ok=True)
    benchmark_tasks.write_jsonl(output / "downstream.jsonl", downstream)
    benchmark_tasks.write_jsonl(output / "heldout.jsonl", heldout)
    if pretrain:
        benchmark_tasks.write_jsonl(output / "pretrain.jsonl", pretrain)
    for name, contents in (("subject_split", subjects), ("summary", summary)):
        (output / f"{name}.json").write_text(
            json.dumps(contents, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--root", type=Path, required=True, help="Extracted recording directory")
    parser.add_argument("--output", type=Path, required=True, help="New or empty manifest directory")
    parser.add_argument("--workers", type=int, default=1, help="Parallel metadata readers for TUAB")
    args = parser.parse_args()
    try:
        summary = build(args.dataset, args.root, args.output, workers=args.workers)
    except ModuleNotFoundError as error:
        if error.name not in {"pyedflib", "mne", "scipy"}:
            raise
        parser.error(f"Missing {error.name}. See Preprocessing/ADAPTERS.md for dependencies.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Exercise the public CSV/NPZ import path without downloading any recordings."""
import csv
import json

import numpy as np
import pytest
import torch

from Datasets.collate import collate_eeg_samples, collate_labeled_eeg_samples
from Datasets.leakage import LeakageAuditError, require_dataset_audit
from Datasets.npz_dataset import build_npz_dataset
from Preprocessing.prepare import prepare


def raw_csv(root, *, label="", split="pretrain_train", **extra):
    data = np.arange(4 * 104, dtype="f4").reshape(4, 104)
    data[0, 5] = np.inf
    np.savez(root / "data.npz", signal=data, positions=np.eye(4, 3) + 0.1,
             sampling_rate_hz=32., channel_names=np.array(["C3", "C4", "P3", "P4"]), **extra)
    csv_path = root / "inputs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "split", "dataset_id", "subject_id", "recording_id",
                         "canonical_subject_id", "canonical_recording_id", "label"])
        writer.writerow(["data.npz", split, "cohort", "s01", "r01", "sub-A", "rec-A", label])
    return csv_path


def test_demo_partitions_and_integrity(tmp_path):
    manifest = prepare(tmp_path / "demo", demo=True)
    data = build_npz_dataset(manifest, "pretrain_train")
    cert = require_dataset_audit(data, expected_partition="pretrain_train")
    assert len(cert.partitions) == 5 and cert.content_files_verified and data.is_demo
    assert len(data) == 8 and data.labels is None
    batch = collate_eeg_samples([data[0], data[1]])
    assert batch.signal.shape == (2, 10, 320)
    assert batch.core_mask.sum(-1).tolist() == [256, 256]
    for split in ("downstream_train", "downstream_validation", "downstream_test"):
        ds = build_npz_dataset(manifest, split, labeled=True)
        assert ds.audit_certificate == cert and set(ds.labels) == {0, 1}
        _, target, partition = collate_labeled_eeg_samples([ds[0], ds[-1]])
        assert target.tolist() == [0, 1] and partition == split
    with pytest.raises(FileExistsError):
        prepare(manifest.parent, demo=True)
    (manifest.parent / data.records[0]["signal_path"]).write_bytes(b"edited")
    with pytest.raises(LeakageAuditError, match="SHA-256"):
        build_npz_dataset(manifest, "downstream_test", labeled=True)


def test_continuous_window_masks_and_labels(tmp_path):
    mask = np.ones((4, 104), dtype=bool)
    mask[1, 10] = False
    path = raw_csv(tmp_path, split="downstream_train", observation_mask=mask,
                   channel_mask=np.array([True, True, True, False]), labels=np.array([1, 0, 2]))
    manifest = prepare(tmp_path / "out", csv_path=path, window_seconds=1., halo_seconds=0.25)
    ds = build_npz_dataset(manifest, "downstream_train", labeled=True)
    assert ds.labels == [1, 0, 2] and not ds.is_demo and len(ds) == 3
    first = ds[0].eeg
    assert torch.isfinite(first.signal).all()
    assert not first.observation_mask[0, 5] and not first.observation_mask[1, 10]
    assert not first.channel_mask[-1] and first.signal.shape == (4, 40)
    mid = ds[1].eeg
    assert mid.timestamps[0] == 0.75 and mid.signal.shape == (4, 48)
    assert mid.core_mask.nonzero().flatten().tolist() == list(range(8, 40))
    assert mid.canonical_subject_id == "sub-A" and ds[-1].eeg.timestamps[-1] == 103 / 32


@pytest.mark.parametrize("params", [{"label": "0"}, {"labels": np.array([1, 2, 0])}])
def test_pretraining_rejects_answers_before_publication(tmp_path, params):
    with pytest.raises(ValueError, match="labels"):
        prepare(tmp_path / "out", csv_path=raw_csv(tmp_path, **params), window_seconds=1.)
    assert not (tmp_path / "out").exists()


def test_subject_overlap_is_rejected_across_splits(tmp_path):
    path = prepare(tmp_path / "dataset", demo=True)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    train = next(r for r in rows if r["split"] == "pretrain_train")
    test = next(r for r in rows if r["split"] == "downstream_test")
    test["canonical_subject_id"] = train["canonical_subject_id"]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(LeakageAuditError, match="subject leakage"):
        build_npz_dataset(path, "pretrain_train")

"""Read recording-level manifests produced by Preprocessing.prepare."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .base import EEGSample, LabeledEEGSample
from .leakage import KNOWN_PARTITIONS, REQUIRED_ID_FIELDS, audit_manifest_partitions


FORMAT = "prism_npz_v1"


def audit_records(rows, root):
    """Validate all partitions together even when opening a single split."""
    partitions = {}
    for row in rows:
        if row.get("format") != FORMAT or type(row.get("is_demo")) is not bool:
            raise ValueError("Expected a PRISM NPZ manifest with an explicit demo flag")
        split = row["split"]
        if split not in KNOWN_PARTITIONS:
            raise ValueError(f"Unknown partition {split!r}")
        n, width, halo = row["samples"], row["window_samples"], row["halo_samples"]
        if not (n >= width >= 16 and halo >= 0 and 0 < row["sampling_rate_hz"] < float("inf")):
            raise ValueError("Invalid window or sampling rate")
        if split.startswith("downstream_"):
            labels = row.get("labels", [])
            if len(labels) != n // width or any(type(y) is not int or y < 0 for y in labels):
                raise ValueError("Expected one nonnegative class ID per complete core")
        partitions.setdefault(split, []).append(row)
    if len({r["is_demo"] for r in rows}) != 1:
        raise ValueError("A manifest must contain either real or demo recordings")
    return audit_manifest_partitions(partitions, dataset_root=root, verify_content_files=True)


class NPZDataset(Dataset):
    """Read only the selected window and its available left and right context."""

    def __init__(self, manifest, split, *, labeled=False):
        path = Path(manifest).expanduser().resolve()
        self.root = path.parent
        if split not in KNOWN_PARTITIONS or labeled != split.startswith("downstream_"):
            raise ValueError("Use labeled=True only for a downstream partition")
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        self.audit_certificate = self.leakage_audit_certificate = audit_records(rows, self.root)
        self.split = split
        self.is_demo = rows[0]["is_demo"]
        self.records = sorted(
            (row for row in rows if row["split"] == split),
            key=lambda row: (row["canonical_subject_id"], row["canonical_recording_id"]),
        )
        if not self.records:
            raise ValueError(f"Missing recordings in partition {split!r}")
        self.windows = [
            (i, start)
            for i, row in enumerate(self.records)
            for start in range(0, row["samples"] - row["window_samples"] + 1, row["window_samples"])
        ]
        self.labels = [y for row in self.records for y in row["labels"]] if labeled else None

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        i, start = self.windows[index]
        row = self.records[i]
        end = start + row["window_samples"]
        left, right = max(0, start - row["halo_samples"]), min(row["samples"], end + row["halo_samples"])
        data = np.load(self.root / row["signal_path"], mmap_mode="r", allow_pickle=False)
        if data.shape != (len(row["positions"]), row["samples"]) or data.dtype != np.float32:
            raise ValueError("Recording shape or dtype does not match prepared data")
        signal = torch.from_numpy(data[:, left:right].copy())
        core = torch.zeros(right - left, dtype=torch.bool)
        core[start - left:end - left] = True
        valid = torch.isfinite(signal)
        eeg = EEGSample(
            **{key: row[key] for key in (*REQUIRED_ID_FIELDS, "content_checksum")},
            signal=signal.masked_fill(~valid, 0.0),
            timestamps=torch.arange(left, right, dtype=torch.float64) / row["sampling_rate_hz"],
            sampling_rate_hz=row["sampling_rate_hz"],
            channel_positions=torch.tensor(row["positions"], dtype=torch.float32),
            channel_names=row["channel_names"],
            channel_mask=valid.any(-1),
            observation_mask=valid,
            core_mask=core,
            metadata={"core_start_sample": start, "unit": "uV", "is_demo": self.is_demo},
        )
        if self.labels is None:
            return eeg
        return LabeledEEGSample(eeg, self.labels[index], "classification", self.split)


def build_npz_dataset(manifest, split, *, labeled=False):
    return NPZDataset(manifest, split, labeled=labeled)

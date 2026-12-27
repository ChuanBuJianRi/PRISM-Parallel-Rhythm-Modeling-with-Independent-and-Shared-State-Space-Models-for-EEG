"""Manifest dispatch and deterministic, resumable pretraining batches."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import torch

from .collate import collate_eeg_samples
from .leakage import require_dataset_audit
from .npz_dataset import FORMAT, build_npz_dataset


def _is_npz(manifest):
    with Path(manifest).expanduser().open(encoding="utf-8") as handle:
        row = next((json.loads(line) for line in handle if line.strip()), None)
    if not isinstance(row, dict):
        raise ValueError("Expected a nonempty JSONL manifest")
    return row.get("format") == FORMAT


def build_labeled_dataset(manifest, split, *, config, input_layout="standard19"):
    partition = {"train": "downstream_train", "val": "downstream_validation",
                 "test": "downstream_test"}[split]
    if _is_npz(manifest):
        return build_npz_dataset(manifest, partition, labeled=True)
    from .adapters import build_downstream_dataset

    return build_downstream_dataset(Path(manifest), data_config=config.data, split=partition,
                                    montage=input_layout)


class ManifestSource:
    """Shuffle one full pass at a time, saving the cursor only at optimizer boundaries."""

    def __init__(self, config, manifest, *, demo=False, exclusions=()):
        manifest = Path(manifest).expanduser().resolve()
        if _is_npz(manifest):
            if exclusions:
                raise ValueError("Use one joint NPZ manifest including the holdout partitions")
            data = build_npz_dataset(manifest, "pretrain_train")
        else:
            from .adapters import build_pretraining_dataset

            data = build_pretraining_dataset(
                manifest, data_config=config.data, split="pretrain_train",
                exclusion_manifest_paths=tuple(Path(p).expanduser().resolve() for p in exclusions),
            )
        self.is_demo = bool(getattr(data, "is_demo", False))
        if self.is_demo != demo:
            raise ValueError("Use --demo only for manifests created by Preprocessing.prepare --demo")
        audit = require_dataset_audit(data, expected_partition="pretrain_train")
        self.provenance = dict(audit.to_dict(), consumed_partitions=["pretrain_train"])
        if not audit.content_files_verified or not audit.content_checksums_required:
            raise ValueError("Pretraining requires file verification and checksums")
        self.dataset = data
        self.seed = config.runtime.seed
        self.batch_size = config.training.batch_size_per_device
        if len(data) < self.batch_size:
            raise ValueError("Not enough pretraining windows for a batch. Reduce --batch-size.")
        # Bind resume to row order and window metadata as well as content identities.
        digest = sha256(manifest.read_bytes()).hexdigest()
        self.identity = f"manifest-v1:{digest}:{audit.fingerprint}:{len(data)}"
        if hasattr(data, "input_layout"):
            self.identity += f":{data.input_layout}"
        self.epoch = self.cursor = 0
        self._order = None

    def next_batch(self):
        if self.cursor + self.batch_size > len(self.dataset):
            self.epoch += 1
            self.cursor = 0
            self._order = None
        if self._order is None:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            self._order = torch.randperm(len(self.dataset), generator=generator)
        ids = self._order[self.cursor:self.cursor + self.batch_size]
        batch = collate_eeg_samples([self.dataset[i] for i in ids.tolist()])
        self.cursor += self.batch_size
        return batch

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor}

    def load_state_dict(self, state):
        epoch, cursor = state["epoch"], state["cursor"]
        if (type(epoch) is not int or epoch < 0 or type(cursor) is not int or
                not 0 <= cursor <= len(self.dataset) or cursor % self.batch_size):
            raise ValueError("Invalid pretraining cursor")
        self.epoch, self.cursor, self._order = epoch, cursor, None

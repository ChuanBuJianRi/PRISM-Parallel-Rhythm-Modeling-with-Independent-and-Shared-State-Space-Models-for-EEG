"""Audited classification data, checkpoint loading and optimization."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from Datasets.collate import collate_labeled_eeg_samples
from Datasets.leakage import (
    assert_checkpoint_disjoint_from_downstream_holdouts,
    hash_manifest_row_identity,
    require_dataset_audit,
)
from Models.modeling_finetune import PRISMForClassification
from Utils.config import config_from_dict, get_config


ENCODER_FORMAT = "prism-original-encoder-v1"
CLASSIFIER_FORMAT = "prism-classifier-v1"
SPLITS = {"train": "downstream_train", "val": "downstream_validation",
          "test": "downstream_test"}


def load_checkpoint(path, *, classifier, demo, dataset_root=None):
    """Rebuild the exact encoder configuration, including the late fusion option."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    expected = CLASSIFIER_FORMAT if classifier else ENCODER_FORMAT
    if ckpt.get("format") != expected:
        raise ValueError(f"Expected a {expected} checkpoint at {path}")
    synthetic = ckpt.get("demo", False) or ckpt.get("smoke_test", False)
    if synthetic != demo:
        raise ValueError("A demo checkpoint and --demo must be used together")
    if not classifier and not demo and not ckpt.get("data_provenance"):
        raise ValueError("Missing pretraining audit in encoder.pt. Export it with the current pretrainer.")
    payload = get_config("shared_private_late").to_dict()
    payload["training"]["stage"] = "downstream"
    payload["model"] = ckpt["config"]
    config = config_from_dict(payload)
    if dataset_root:
        config.data.dataset_root = str(dataset_root)
    return ckpt, config


def open_split(manifest, split, config, demo, *, fingerprint=None, input_layout="standard19"):
    """Check all partitions using the manifest before consuming any windows."""
    from Datasets import build_labeled_dataset

    dataset = build_labeled_dataset(manifest, split, config=config, input_layout=input_layout)
    if bool(getattr(dataset, "is_demo", False)) != demo:
        raise ValueError("A demo manifest and --demo must be used together")
    cert = require_dataset_audit(
        dataset, expected_partition=SPLITS[split], required_partitions=tuple(SPLITS.values())
    )
    if cert.split_unit != "subject" or not cert.content_files_verified:
        raise ValueError("Fine-tuning requires subject-disjoint splits and verified source checksums")
    if fingerprint is not None and cert.fingerprint != fingerprint:
        raise ValueError("The evaluation manifest differs from the training manifest")
    if not len(dataset):
        raise ValueError(f"No usable windows in {split}")
    return dataset, cert


def class_id(value):
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise ValueError("Expected one integer class ID per window")
        value = value.item()
    if int(value) != value:
        raise ValueError("Expected an integer class ID")
    return int(value)


def training_classes(dataset):
    # Never consult the validation or test labels when sizing the classifier.
    labels = getattr(dataset, "labels", None)
    if labels is None:
        labels = (dataset[i].target for i in range(len(dataset)))
    return sorted({class_id(label) for label in labels})


@dataclass
class Collator:
    partition: str
    task_id: str
    class_indices: dict[int, int]
    rows: frozenset[str]

    def __call__(self, samples):
        targets = []
        for sample in samples:
            if sample.task_id != self.task_id or sample.split != self.partition:
                raise ValueError("Unexpected downstream task or partition")
            x = sample.eeg
            identity = hash_manifest_row_identity(
                x.canonical_subject_id, x.canonical_recording_id, x.content_checksum
            )
            if identity not in self.rows:
                raise ValueError("Runtime window is outside the audited partition")
            label = class_id(sample.target)
            if label not in self.class_indices:
                raise ValueError(f"Class {label} is absent from the training split")
            targets.append(self.class_indices[label])
        batch, _, _ = collate_labeled_eeg_samples(samples)
        return batch, torch.tensor(targets, dtype=torch.long)


def make_loader(dataset, split, task_id, classes, args):
    partition = SPLITS[split]
    rows = dataset.leakage_audit_certificate.row_hashes[partition]
    collator = Collator(partition, task_id, {v: i for i, v in enumerate(classes)}, frozenset(rows))
    return DataLoader(
        dataset, batch_size=args.batch_size, shuffle=(split == "train"),
        num_workers=args.num_workers, collate_fn=collator,
    )


class Trainer:
    """Optimize on training windows and retain the best validation checkpoint."""

    def __init__(self, args, device):
        ckpt, config = load_checkpoint(
            args.encoder, classifier=False, demo=args.demo, dataset_root=args.dataset_root
        )
        train, cert = open_split(args.manifest, "train", config, args.demo)
        if ckpt.get("data_provenance") is not None:
            assert_checkpoint_disjoint_from_downstream_holdouts(ckpt["data_provenance"], cert)
        val, _ = open_split(args.manifest, "val", config, args.demo, fingerprint=cert.fingerprint)
        self.classes = training_classes(train)
        task = getattr(train, "task_id", None) or train[0].task_id
        self.train_loader = make_loader(train, "train", task, self.classes, args)
        self.val_loader = make_loader(val, "val", task, self.classes, args)
        self.device = device
        self.model = PRISMForClassification(config.model, len(self.classes), args.protocol)
        self.model.encoder.load_state_dict(ckpt["encoder"], strict=True)
        self.model.to(device)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(self.params, lr=args.lr, weight_decay=args.weight_decay)
        self.metadata = {
            "format": CLASSIFIER_FORMAT, "config": ckpt["config"], "demo": args.demo,
            "input_layout": getattr(train, "input_layout", None),
            "classes": self.classes, "task_id": task, "protocol": args.protocol,
            "fingerprint": cert.fingerprint, "seed": args.seed, "encoder_step": ckpt["step"],
        }
        self.best_score = -1.0

    def train_epoch(self):
        self.model.train()
        total = 0.0
        for batch, target in self.train_loader:
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(batch.to(self.device))
            loss = nn.functional.cross_entropy(logits, target.to(self.device))
            loss.backward()
            nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            total += loss.item() * len(target)
        return total / len(self.train_loader.dataset)

    def select(self, destination: Path, epoch: int, validation: dict):
        score = validation["balanced_accuracy"]
        if score > self.best_score:
            temporary = destination.with_suffix(".tmp")
            torch.save({**self.metadata, "epoch": epoch, "validation": validation,
                        "model": self.model.state_dict()}, temporary)
            temporary.replace(destination)
            self.best_score = score

"""Evaluate an already selected checkpoint on its held-out test partition."""

import argparse
import json
from pathlib import Path

import torch

from Downstream.finetune_trainer import load_checkpoint, make_loader, open_split
from Models.modeling_finetune import PRISMForClassification
from Utils.runtime import resolve_device


def classification_metrics(matrix):
    """Rows are true classes, columns predicted classes, both in training-label order."""
    matrix = matrix.double()
    total = matrix.sum()
    true_counts, predicted_counts = matrix.sum(1), matrix.sum(0)
    correct = matrix.diag()
    present = true_counts > 0
    active = true_counts + predicted_counts > 0
    recall = correct[present] / true_counts[present]
    f1 = 2 * correct[active] / (true_counts + predicted_counts)[active]
    return {
        "windows": int(total),
        "accuracy": float(correct.sum() / total),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.long().tolist(),
    }


class Evaluator:
    @torch.no_grad()
    def evaluate(self, model, loader, device):
        model.eval()
        n = model.head.out_features
        matrix = torch.zeros((n, n), dtype=torch.long)
        for batch, target in loader:
            logits = model(batch.to(device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite validation or test logits")
            predicted = logits.argmax(1).cpu()
            matrix += torch.bincount(n * target + predicted, minlength=n*n).reshape(n, n)
        return classification_metrics(matrix)


def evaluate_checkpoint(checkpoint, args):
    ckpt, config = load_checkpoint(
        checkpoint, classifier=True, demo=args.demo, dataset_root=args.dataset_root
    )
    test, _ = open_split(
        args.manifest, "test", config, args.demo, fingerprint=ckpt["fingerprint"],
        # Older classifiers used each reader's original layout. NPZ retains
        # the electrodes supplied by its manifest for both versions.
        input_layout=ckpt.get("input_layout", "native"),
    )
    classes = ckpt["classes"]
    loader = make_loader(test, "test", ckpt["task_id"], classes, args)
    model = PRISMForClassification(config.model, len(classes), ckpt["protocol"])
    model.load_state_dict(ckpt["model"], strict=True)
    device = resolve_device(args.device)
    metrics = Evaluator().evaluate(model.to(device), loader, device)
    return {"split": "test", "classes": classes, "task_id": ckpt["task_id"],
            "demo": args.demo, "protocol": ckpt["protocol"], "best_epoch": ckpt["epoch"],
            **metrics}


def add_data_arguments(parser):
    parser.add_argument("--manifest", type=Path, required=True, help="Audited downstream manifest")
    parser.add_argument("--dataset-root", type=Path, help="Source directory for native adapters")
    parser.add_argument("--demo", action="store_true", help="Use a synthetic manifest and checkpoint")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=2)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected best.pt")
    args = parser.parse_args(argv)
    metrics = evaluate_checkpoint(args.checkpoint, args)
    print(json.dumps(metrics, allow_nan=False))
    return metrics


if __name__ == "__main__":
    main()

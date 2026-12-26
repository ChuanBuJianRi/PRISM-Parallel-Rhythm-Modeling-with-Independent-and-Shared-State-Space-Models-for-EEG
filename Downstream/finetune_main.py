"""Train a linear probe or fine-tune PRISM on subject-disjoint EEG splits."""

import argparse
import json
from pathlib import Path

from Downstream.finetune_evaluator import Evaluator, add_data_arguments, evaluate_checkpoint
from Downstream.finetune_trainer import Trainer
from Utils.runtime import resolve_device
from Utils.seed import seed_everything


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--encoder", type=Path, required=True, help="Pretraining export encoder.pt")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--protocol", choices=("linear", "full"), default="linear")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, help="Defaults to 1e-3 for linear and 1e-4 for full")
    parser.add_argument("--weight-decay", "--weight_decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.lr is None:
        args.lr = 1e-3 if args.protocol == "linear" else 1e-4
    if args.epochs <= 0 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("Use positive epochs and learning rate, and nonnegative weight decay")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty directory for --output")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    trainer = Trainer(args, device)
    evaluator = Evaluator()
    args.output.mkdir(parents=True, exist_ok=True)
    best = args.output / "best.pt"
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            loss = trainer.train_epoch()
            val = evaluator.evaluate(trainer.model, trainer.val_loader, device)
            trainer.select(best, epoch, val)
            record = json.dumps({"epoch": epoch, "train_loss": loss, "validation": val,
                                 "demo": args.demo, "classes": trainer.classes}, allow_nan=False)
            print(record, flush=True)
            print(record, file=log, flush=True)

    # Only now construct the held-out test loader. Evaluate the selected weights.
    del trainer
    metrics = evaluate_checkpoint(best, args)
    result = json.dumps(metrics, allow_nan=False)
    (args.output / "test_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    return metrics


if __name__ == "__main__":
    main()

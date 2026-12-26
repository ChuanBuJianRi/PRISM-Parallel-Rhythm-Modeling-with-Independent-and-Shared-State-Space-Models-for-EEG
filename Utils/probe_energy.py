"""Paired supervised PAC control using PRISM's normal pooled output, CPU only."""
import argparse
import json
from pathlib import Path
import sys

import torch

from Utils.probe_phase import quartets, train_probe


VARIANTS = ("coupled", "coupled_energy")


def compare(seeds):
    rows = []
    for seed in seeds:
        train, test = quartets(64, 2 * seed), quartets(32, 2 * seed + 1)
        scores = {name: train_probe(seed, name, train, test) for name in VARIANTS}
        row = {"seed": seed, **scores, "difference": scores["coupled_energy"] - scores["coupled"]}
        rows.append(row)
        print(row, file=sys.stderr, flush=True)
    metrics = (*VARIANTS, "difference")
    return {"runs": rows, "mean": {k: sum(r[k] for r in rows) / len(rows) for k in metrics}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {
        "task": "synthetic 44 Hz envelope maximal at 3 Hz peak vs trough, 128 Hz, 12 channels, 2 s",
        "torch": str(torch.__version__),
        "protocol": "paired 5-band debug models, HPD on, pooled linear head, 64 AdamW steps from scratch",
        "train_per_seed": 256, "test_per_seed": 128, "chance": 0.5,
        "previous_seeds": compare(range(2026, 2029)),
        "fresh_seeds": compare(range(2029, 2034)),
    }
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

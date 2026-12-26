"""Paired synthetic PAC classification with and without temporal late fusion."""
import argparse
import json
from pathlib import Path
import sys

import torch

from Utils.probe_phase import quartets, train_probe


GROUPS = {"previous_seeds": (2026, 2027, 2028), "fresh_seeds": (2034, 2035, 2036)}
VARIANTS = ("coupled_energy", "shared_private", "late")


def evaluate_variant(variant):
    scores = {}
    for seeds in GROUPS.values():
        for seed in seeds:
            train, test = quartets(64, 2 * seed), quartets(32, 2 * seed + 1)
            scores[seed] = train_probe(seed, variant, train, test)
            print(f"{seed} {variant} {scores[seed]:.6f}", file=sys.stderr, flush=True)
    return scores


def means(rows):
    return {k: sum(row[k] for row in rows) / len(rows) for k in (*VARIANTS, "difference")}


def report(scores):
    result = {
        "task": "synthetic 44 Hz envelope maximal at 3 Hz peak vs trough, 128 Hz, 12 channels, 2 s",
        "torch": str(torch.__version__),
        "protocol": "paired 5-band debug models, HPD on, pooled linear head, 64 AdamW steps from scratch",
        "coupled_energy": "shared_private_coupled_energy with layer-wise exchange",
        "shared_private": "shared_private_coupled with coupling_scale=0, no late fusion",
        "late": "shared_private_late",
        "difference": "late accuracy minus shared_private accuracy",
        "train_per_seed": 256, "test_per_seed": 128, "chance": 0.5,
    }
    all_rows = []
    for group, seeds in GROUPS.items():
        rows = []
        for seed in seeds:
            row = {"seed": seed, **{v: scores[v][seed] for v in VARIANTS}}
            row["difference"] = row["late"] - row["shared_private"]
            rows.append(row)
        result[group] = {"runs": rows, "mean": means(rows)}
        all_rows.extend(rows)
    result["overall_mean"] = means(all_rows)
    return json.dumps(result, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    text = report({v: evaluate_variant(v) for v in VARIANTS})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

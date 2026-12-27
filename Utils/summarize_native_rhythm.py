"""Paired, participant-level summaries for the native EEGMMIDB pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

from Downstream.four_segment import SEEDS
from Pretrain.rhythm_mask import MONTAGES

POLICIES = ("standard19", "full64", "mixed")


def paired(a, b, index):
    """Average seeds within subject before bootstrapping matched subjects."""
    delta = (a - b).mean(axis=0)
    return {"mean_pp": float(delta.mean()),
            "ci95_pp": np.quantile(delta[index].mean(1), [0.025, 0.975]).tolist(),
            "better": int((delta > 1e-10).sum()), "worse": int((delta < -1e-10).sum())}


def summarize(root: Path):
    def read(name):
        return json.loads((root / name).read_text())

    results = {layout: {p: [] for p in POLICIES} for layout in (*MONTAGES, "full64_fixed_alpha")}
    validation = {p: [] for p in POLICIES}
    for seed in SEEDS:
        align = set()
        for policy in POLICIES:
            tag = f"{policy}_{seed}"
            pre = read(f"pre_{tag}/report.json")
            ft = read(f"ft_{tag}/report.json")
            transfer = read(f"transfer_{tag}.json")
            if any((r["policy"], r["seed"]) != (policy, seed) for r in (pre, ft, transfer)):
                raise ValueError(f"Unexpected policy or seed in {tag}")
            if (ft["montage"] != "full64" or transfer["test_order"] != ft["test_order"]
                    or ft["calibrated"] != transfer["scores"]["full64"]):
                raise ValueError(f"Unexpected evaluation inputs in {tag}")
            align.add((ft["head"], ft["order"], ft["test_order"], ft["trainable"],
                       ft["coupling_scale"], pre["steps"], pre["validation_montage"], pre["radius_deg"]))
            validation[policy].append(pre["validation_r2_pct"])
            for layout in MONTAGES:
                results[layout][policy].append(transfer["scores"][layout])
            results["full64_fixed_alpha"][policy].append(ft["fixed"])
        if len(align) != 1:
            raise ValueError("Runs differ in initialization, order, architecture or training budget")

    index = np.random.default_rng(3719).integers(72, size=(20000, 72))
    report = {"seeds": list(SEEDS), "validation_r2_pct_by_seed": validation,
              "test_participants": 72, "bootstrap_draws": len(index), "by_layout": {}}
    for layout, group in results.items():
        scores = {p: 100 * np.asarray(v) for p, v in group.items()}
        if not all(a.shape == (len(SEEDS), 72) and ((0 <= a) & (a <= 100)).all()
                   for a in scores.values()):
            raise ValueError("Expected one balanced accuracy per seed and participant")
        row = {p: {"mean_ba_pct": float(a.mean()), "seed_ba_pct": a.mean(1).tolist()}
               for p, a in scores.items()}
        for a, b in (("full64", "standard19"), ("mixed", "standard19"), ("mixed", "full64")):
            row[f"{a}_minus_{b}"] = paired(scores[a], scores[b], index)
        report["by_layout"][layout] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing all nine runs and transfer scores")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), indent=2, allow_nan=False))

"""Aggregate the four paired, 19-electrode input scaling controls."""

import argparse
import json
from pathlib import Path

import numpy as np

from Downstream.four_segment import CHECKS, SEEDS
from Models.input_rms import INPUT_NORMS
from Preprocessing.native_rhythm import TEST_IDS
from Utils.summarize_native_rhythm import paired

CONTRASTS = (("rms_log", "raw"), ("rms_log", "raw_log"), ("rms_log", "rms"),
             ("raw_log", "raw"), ("rms", "raw"))


def summarize(root: Path, include_late=False):
    def read(name):
        return json.loads((root / name).read_text())

    metrics = ("calibrated_ba_pct", "fixed_ba_pct", "forecast_r2_x100")
    variants = (*INPUT_NORMS, "late") if include_late else INPUT_NORMS
    results = {key: {m: [] for m in variants} for key in metrics}
    n = len(TEST_IDS)
    test_orders = set()
    for seed in SEEDS:
        aligned = set()
        for mode in variants:
            tag = f"{mode}_{seed}"
            before, after = ("raw", "rms_log") if mode == "late" else (mode, mode)
            source = f"{before}_{seed}"
            pre = read(f"pre_{source}/report.json")
            ft = read(f"ft_{tag}/report.json")
            forecast = read(f"forecast_{source}.json")
            if (any(r["seed"] != seed for r in (pre, ft, forecast))
                    or pre.get("input_norm", "raw") != before or forecast["input_norm"] != before
                    or ft.get("input_norm", "raw") != after
                    or ft.get("pretrain_input_norm", after) != before):
                raise ValueError(f"Input normalization or seed mismatch in {tag}")
            if (any(s != "standard19" for s in (pre["policy"], pre["validation_montage"],
                                                 ft["policy"], ft["montage"]))
                    or pre["dropout"] != 0 or pre["steps"] != 320 or pre["radius_deg"] != 25
                    or [r["step"] for r in pre["history"]] != [80, 160, 320]
                    or tuple(r["step"] for r in ft["steps"]) != CHECKS
                    or forecast["step"] != pre["best_step"]
                    or pre["coupling_scale"] != ft["coupling_scale"]):
                raise ValueError(f"Inconsistent protocol in {tag}")
            aligned.add((ft["head"], ft["order"], ft["trainable"], ft["coupling_scale"]))
            test_orders.add(ft["test_order"])
            for key, values in zip(metrics, (ft["calibrated"], ft["fixed"], forecast["r2_pct"]), strict=True):
                x = np.asarray(values, dtype=float)
                if x.shape != (n,) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid subject scores for {tag}, {key}")
                if key.endswith("ba_pct"):
                    if not ((0 <= x) & (x <= 1)).all():
                        raise ValueError(f"Expected fractional balanced accuracy in {tag}")
                    x *= 100
                elif not np.isclose(x.mean(), forecast["mean_r2_pct"]):
                    raise ValueError(f"Forecast average mismatch in {tag}")
                results[key][mode].append(x)
        if len(aligned) != 1:
            raise ValueError(f"Unmatched initialization, order or model for seed {seed}")
    if len(test_orders) != 1:
        raise ValueError("Inconsistent participant or label order")

    index = np.random.default_rng(3719).integers(n, size=(20000, n))
    summary = dict(seeds=list(SEEDS), test_participants=n, bootstrap_draws=len(index),
                   primary="calibrated_ba_pct/rms_log_minus_raw")
    for key, group in results.items():
        scores = {mode: np.stack(rows) for mode, rows in group.items()}
        summary[key] = {mode: dict(mean=float(x.mean()), by_seed=x.mean(1).tolist())
                        for mode, x in scores.items()}
        extra = (("late", "raw"), ("late", "rms_log")) if include_late and key != metrics[2] else ()
        for a, b in CONTRASTS + extra:
            stats = paired(scores[a], scores[b], index)
            summary[key][f"{a}_minus_{b}"] = dict(
                delta=stats["mean_pp"], ci95=stats["ci95_pp"], better=stats["better"],
                worse=stats["worse"], tied=n - stats["better"] - stats["worse"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Run directory with all four modes and three seeds")
    parser.add_argument("--include-late", action="store_true", help="Also evaluate raw followed by rms_log")
    print(json.dumps(summarize(**vars(parser.parse_args())), indent=2, allow_nan=False))

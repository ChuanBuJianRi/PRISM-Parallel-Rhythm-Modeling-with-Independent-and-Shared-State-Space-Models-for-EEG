"""Run the fixed PRISM R3 EEGMMIDB experiment on CPU."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from Downstream.native_rhythm import run as finetune
from Preprocessing.native_rhythm import prepare
from Pretrain.native_rhythm import fit as pretrain
from Utils.evaluate_rhythm_forecast import evaluate


def reproduce(archive: Path, output: Path) -> dict:
    """Keep all data, per-participant reports and checkpoints under a fresh root."""
    torch.set_num_threads(1)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cache = output / "cache"
    prepare(archive, cache)
    runs = []
    for seed in (7401, 7402, 7403):
        pre = output / f"pre_raw_{seed}"
        ft = output / f"ft_raw_{seed}"
        training = pretrain(cache, pre, seed=seed, steps=320, policy="standard19",
                            validation_montage="standard19", input_norm="raw",
                            dropout=0.0, radius_deg=25.0)
        weights = pre / "best.pt"
        decoding = finetune(cache, weights, montage="standard19", output=ft)
        forecast = evaluate(cache, weights)
        (output / f"forecast_raw_{seed}.json").write_text(
            json.dumps(forecast, indent=2, allow_nan=False) + "\n"
        )
        runs.append(dict(seed=seed, pretrain_step=training["best_step"],
                         finetune_step=decoding["best_step"],
                         validation_alpha=decoding["validation_alpha"],
                         ba_pct=100 * fmean(decoding["calibrated"]),
                         forecast_r2_x100=forecast["mean_r2_pct"]))

    summary = dict(runs=runs, mean_ba_pct=fmean(r["ba_pct"] for r in runs),
                   mean_forecast_r2_x100=fmean(r["forecast_r2_x100"] for r in runs))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="EEGMMIDB v1.0.0 ZIP")
    parser.add_argument("--output", required=True, type=Path, help="New private directory")
    args = parser.parse_args()
    print(json.dumps(reproduce(args.archive, args.output), indent=2))

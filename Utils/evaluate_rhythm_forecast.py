"""Replay a standard19 checkpoint on held-out EEGMMIDB future rhythms."""

import argparse
import json
from pathlib import Path
from statistics import fmean

import torch

from Downstream.four_segment_data import _private_opener
from Preprocessing.native_rhythm import TEST_IDS
from Pretrain.native_rhythm import Predictor, load, make_model, validate
from Pretrain.rhythm_mask import RhythmMask


def evaluate(cache: Path, weights: Path):
    """Return recording-centered R² × 100 in the checked test participant order."""
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    if ck["policy"] != "standard19" or ck["validation_montage"] != "standard19":
        raise ValueError("Expected standard19 training and validation layouts")
    net = make_model()
    if ck["mode"] != "coupled" or ck["coupling_scale"] != net.encoder.fast_backbone.coupling_scale:
        raise ValueError("Unexpected backbone configuration")
    norm = ck.get("input_norm", "raw")
    head = Predictor(input_norm=norm)
    net.encoder.load_state_dict(ck["encoder"])
    head.load_state_dict(ck["predictor"])

    # Use the validation mask, first temporal slot and one rotation per run.
    data = load(cache, "test", montage="standard19")
    scores = validate(net.eval(), head.eval(), data, RhythmMask(data[2]), per_subject=True)
    if len(scores) != len(TEST_IDS):
        raise ValueError("Expected one forecast score per test participant")
    return dict(seed=ck["seed"], step=ck["step"], input_norm=norm,
                mean_r2_pct=fmean(scores), r2_pct=scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = evaluate(args.cache, args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x", encoding="utf-8", opener=_private_opener) as f:
        f.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Mean test R² × 100 = {report['mean_r2_pct']:.6f}")


if __name__ == "__main__":
    main()

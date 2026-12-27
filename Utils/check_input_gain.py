"""Stress test the frozen 19-channel classifier with a uniform gain change on validation EEG."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Downstream.four_segment import SEEDS, subject_scores
from Downstream.native_rhythm import NativeClassifier, load_split
from Models.input_rms import INPUT_NORMS
from Preprocessing.native_rhythm import VAL_IDS


@torch.no_grad()
def check(weights, mode, seed, names, val):
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    if (ck["names"] != names or ck["montage"] != "standard19" or ck["seed"] != seed
            or ck.get("input_norm", "raw") != ("rms_log" if mode == "late" else mode)
            or ck.get("pretrain_input_norm", mode) != ("raw" if mode == "late" else mode)):
        raise ValueError(f"Checkpoint mismatch in {weights}")
    net = NativeClassifier(names, input_norm=ck.get("input_norm", "raw")).eval()
    net.load_state_dict(ck["model"])
    if net.encoder.fast_backbone.coupling_scale != ck["coupling_scale"]:
        raise ValueError("Incompatible coupling scale")
    x, labels, ids = val
    scores = {}
    for gain in (1., 0.5, 2.):
        logits = net.blend(*net.collect(x * gain), ck["validation_alpha"])
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite logits")
        if gain == 1.:
            original = logits
        scores[str(gain)] = dict(ba_pct=float(100 * subject_scores(logits, labels, ids).mean()),
                                 flip_pct=100 * ((logits > 0) != (original > 0)).double().mean().item(),
                                 mean_abs_logit_change=(logits - original).abs().mean().item())
    return scores


def evaluate(cache: Path, root: Path, include_late=False):
    val, names = load_split(cache / "val.npz", VAL_IDS)
    report = dict(split="validation", participants=len(VAL_IDS), trials=len(val[0]), seeds=list(SEEDS))
    variants = (*INPUT_NORMS, "late") if include_late else INPUT_NORMS
    for mode in variants:
        rows = [check(root / f"ft_{mode}_{s}/best.pt", mode, s, names, val) for s in SEEDS]
        report[mode] = {gain: {k: float(np.mean([r[gain][k] for r in rows])) for k in metrics}
                        for gain, metrics in rows[0].items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--include-late", action="store_true", help="Also evaluate raw followed by rms_log")
    torch.set_num_threads(1)
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))

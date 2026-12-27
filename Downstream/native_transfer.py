"""Evaluate a frozen full64 classifier after switching its observed electrodes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Datasets.eegmmidb.electrodes import normalize_channel_name, positions_for_channels
from Downstream.four_segment import digest, subject_scores
from Downstream.native_rhythm import NativeClassifier, load_split
from Preprocessing.native_rhythm import TEST_IDS


def restore(weights: Path, names):
    """Restore every fitted quantity. Only the input geometry is replaced."""
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    names = [normalize_channel_name(n) for n in names]
    if (saved["montage"] != "full64" or len(saved["names"]) != 64 or
            len(set(names)) != len(names) or len(names) < 2 or not set(names) <= set(saved["names"])):
        raise ValueError("Expected distinct electrodes from the full64 training montage")
    model = NativeClassifier(saved["names"], input_norm=saved.get("input_norm", "raw"))
    if saved["coupling_scale"] != model.encoder.fast_backbone.coupling_scale:
        raise ValueError("Coupling scale mismatch")
    torch.testing.assert_close(saved["model"]["xyz"], model.xyz)
    model.load_state_dict(saved["model"], strict=True)
    model.xyz = torch.tensor(positions_for_channels(names), dtype=torch.float32)
    return model.eval(), saved["validation_alpha"]


@torch.no_grad()
def evaluate(cache: Path, run: Path, output: Path):
    """Use the same test participants and the original full64 validation weight."""
    if output.exists():
        raise FileExistsError(output)
    report = json.loads((run / "report.json").read_text())
    scores = {}
    for layout in ("standard19", "subset32"):
        (x, y, ids), names = load_split(cache / "test.npz", TEST_IDS, layout)
        net, alpha = restore(run / "best.pt", names)
        if alpha != report["validation_alpha"] or digest(ids, y) != report["test_order"]:
            raise ValueError("Calibration or split does not match the original run")
        logits = net.blend(*net.collect(x), alpha)
        scores[layout] = subject_scores(logits, y, ids).tolist()
    scores["full64"] = report["calibrated"]
    result = dict(seed=report["seed"], policy=report["policy"], test_order=report["test_order"],
                  scores=scores, ba_pct={k: float(np.mean(v) * 100) for k, v in scores.items()})
    with output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(result["policy"], result["seed"], result["ba_pct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Full64 fine-tuning output directory")
    parser.add_argument("--output", type=Path, required=True, help="New local JSON file")
    torch.set_num_threads(1)
    evaluate(**vars(parser.parse_args()))

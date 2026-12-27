"""Train the four-segment models from scratch on the fixed EEGMMIDB MI split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from Downstream.four_segment_data import load_mi
from Models.encoder import standard19_positions
from Models.four_segment import BACKBONES, FourSegmentPRISM

SEEDS = (7401, 7402, 7403)
STEPS = 128
BATCH = 16
CHECKS = (32, 64, 128)


def subject_scores(logits: Tensor, labels: Tensor, subjects: Tensor) -> np.ndarray:
    """One balanced accuracy per subject, in ascending subject order."""
    if logits.ndim != 1 or logits.shape != labels.shape or labels.shape != subjects.shape:
        raise ValueError("Expected aligned one-dimensional scores, labels and subjects")
    if not torch.isfinite(logits).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError("Expected finite logits and binary labels")
    correct = (logits > 0) == labels.bool()
    scores = []
    for person in subjects.unique(sorted=True):
        hits = [correct[(subjects == person) & (labels == k)] for k in (0, 1)]
        if any(len(part) == 0 for part in hits):
            raise ValueError("Each subject must have both classes")
        scores.append(np.mean([float(part.double().mean()) for part in hits]))
    return np.array(scores)


def training_order(n: int, seed: int) -> Tensor:
    rng = torch.Generator().manual_seed(seed + 91)
    epochs = (BATCH * STEPS + n - 1) // n
    draws = torch.cat([torch.randperm(n, generator=rng) for _ in range(epochs)])
    return draws[:BATCH * STEPS].reshape(STEPS, BATCH)


def digest(*tensors: Tensor) -> str:
    checksum = sha256()
    for value in tensors:
        checksum.update(value.contiguous().numpy().tobytes())
    return checksum.hexdigest()


@torch.inference_mode()
def evaluate(net, split):
    net.eval()
    x, y, subjects = split
    logits = torch.cat([net(b) for b in x.split(8)])
    return float(F.binary_cross_entropy_with_logits(logits, y)), subject_scores(logits, y, subjects)


def fit(kind, seed, splits, output, save_weights=False, *, model_options=None):
    torch.manual_seed(seed)
    net = FourSegmentPRISM(kind, **(model_options or {}))
    # Scaling without a learned gain does not change state_dict keys.
    ssm = net.encoder.config.ssm
    options = dict(rms_scaled_residual=ssm.rms_scaled_residual,
                   learnable_residual_gain=ssm.learnable_residual_gain)
    x, y, _ = splits[0]
    order = training_order(len(x), seed)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)
    initial_head = digest(net.head.weight.detach(), net.head.bias.detach())

    curve = []
    best_loss, best_step, best_state = float("inf"), None, None
    for step, idx in enumerate(order, start=1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in CHECKS:
            bce, scores = evaluate(net, splits[1])
            curve.append(dict(step=step, validation_bce=bce, validation_ba=float(scores.mean())))
            if bce < best_loss:
                best_loss, best_step, best_state = bce, step, deepcopy(net.state_dict())

    if best_state is None:
        raise RuntimeError("No finite validation checkpoint")
    net.load_state_dict(best_state)
    test_bce, per_subject = evaluate(net, splits[2])
    name = f"{kind}_{seed}"
    if save_weights:
        torch.save(dict(backbone=kind, seed=seed, step=best_step, model=best_state,
                        model_options=options),
                   output / (name + ".pt"))
    record = dict(backbone=kind, seed=seed, model_options=options,
                  trainable=sum(p.numel() for p in params),
                  backbone_trainable=sum(p.numel() for p in net.encoder.fast_backbone.parameters()
                                         if p.requires_grad),
                  order_sha256=digest(order), head_sha256=initial_head,
                  test_order_sha256=digest(splits[2][2], splits[2][1]),
                  curve=curve, best_step=best_step, test_bce=test_bce,
                  test_ba=float(per_subject.mean()), test_by_subject=per_subject.tolist())
    (output / (name + ".json")).write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    print(f"{name} | step {best_step} | test BA {100 * per_subject.mean():.2f}%", flush=True)
    return record


def run_seed(seed, data, output, save_weights, ssm_options=None):
    torch.set_num_threads(1)
    splits, xyz = load_mi(data)
    torch.testing.assert_close(xyz, standard19_positions())
    return [fit(kind, seed, splits, output, save_weights,
                model_options=ssm_options if kind == "ssm" else None)
            for kind in BACKBONES]


def summarize(records):
    """Pair by seed, then resample the same held-out subjects across models."""
    expected = {(kind, seed) for kind in BACKBONES for seed in SEEDS}
    grid = {(r["backbone"], r["seed"]): r for r in records}
    if set(grid) != expected or len(grid) != len(records):
        raise ValueError("Expected exactly one run per backbone and seed")
    if len({r["test_order_sha256"] for r in records}) != 1:
        raise ValueError("Mismatched test order")
    for seed in SEEDS:
        for key in ("head_sha256", "order_sha256"):
            if len({grid[kind, seed][key] for kind in BACKBONES}) != 1:
                raise ValueError(f"Unpaired {key} at seed {seed}")
    means, result = {}, {}
    for kind in BACKBONES:
        group = [grid[kind, seed] for seed in SEEDS]
        if any(r.get("model_options") != group[0].get("model_options") for r in group):
            raise ValueError(f"Mismatched model options across seeds for {kind}")
        values = np.array([r["test_by_subject"] for r in group])
        if values.shape != (len(SEEDS), 72) or not np.all((0 <= values) & (values <= 1)):
            raise ValueError("Expected 72 finite per-subject scores in [0,1]")
        means[kind] = values.mean(0)
        val = [next(c["validation_ba"] for c in r["curve"] if c["step"] == r["best_step"])
               for r in group]
        result[kind] = dict(trainable=group[0]["trainable"], validation_ba_pct=100 * float(np.mean(val)),
                            test_ba_pct=100 * float(values.mean()),
                            test_by_seed_pct=(100 * values.mean(1)).tolist())
        if "model_options" in group[0]:
            result[kind]["model_options"] = group[0]["model_options"]
    ids = np.random.default_rng(3719).integers(0, 72, size=(20_000, 72))
    for kind in BACKBONES:
        if kind != "ssm":
            delta = 100 * (means["ssm"] - means[kind])
            result[kind]["ssm_minus_control_pp"] = float(delta.mean())
            result[kind]["paired_ci95_pp"] = np.quantile(delta[ids].mean(1), [0.025, 0.975]).tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Path to mi.npz")
    p.add_argument("--output", type=Path, required=True, help="New run directory")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--save-weights", action="store_true")
    p.add_argument("--rms-scaled-residual", action="store_true",
                   help="Multiply the SSM update by the input RMS at each mode and timestamp")
    p.add_argument("--learnable-residual-gain", action="store_true",
                   help="Learn one scalar multiplier per SSM block, initialized to one")
    args = p.parse_args()
    options = dict(rms_scaled_residual=args.rms_scaled_residual,
                   learnable_residual_gain=args.learnable_residual_gain)
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(run_seed, seed, args.data, args.output, args.save_weights, options)
                for seed in SEEDS]
        records = [record for job in jobs for record in job.result()]
    result = summarize(records)
    report = json.dumps(result, allow_nan=False, indent=2)
    (args.output / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

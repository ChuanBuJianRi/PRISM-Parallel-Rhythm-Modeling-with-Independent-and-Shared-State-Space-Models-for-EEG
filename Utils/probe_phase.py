"""CPU sanity check: predict alignment of a synthetic high-frequency envelope.

Use paired raw signals, keeping every quartet in the same split. Compare a
frozen ridge probe and, optionally, matched supervised runs. No real EEG is used.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

from Models import PRISMEEGEncoder
from Pretrain.pretrain_PRISM import load_config
from Utils.synthetic import fibonacci_scalp_positions


def quartets(count, seed):
    # Random phase and background for each quartet. Independently flip slow
    # oscillation and modulation signs, balancing both across the labels.
    generator = torch.Generator().manual_seed(seed)
    slow_sign = torch.tensor([1, -1, 1, -1])[None, :, None]
    env_sign = torch.tensor([1, -1, -1, 1])[None, :, None]
    time = torch.arange(256) / 128
    phases = 2 * math.pi * torch.rand(count, 2, 1, generator=generator)
    slow = torch.cos(2 * math.pi * 3 * time + phases[:, :1])
    carrier = torch.cos(2 * math.pi * 44 * time + phases[:, 1:])
    high = (1 + 0.7 * env_sign * slow) * carrier
    xyz = fibonacci_scalp_positions(1, 12)[0]
    signal = (slow_sign * slow)[:, :, None] * xyz[:, 0:1] + high[:, :, None] * xyz[:, 1:2]
    signal += 0.20 * torch.randn(count, 1, 12, 256, generator=generator)
    return signal.flatten(0, 1), (slow_sign * env_sign).expand(count, 4, 1).flatten().double()


def alignment_features(bands, *, power_source=None):
    """Exploratory readout with prior knowledge of the *synthetic* band pair.

    Read power at the same timestamps as the slow signal, then form its
    centered product with the slow in-phase features. The 8:1 ratio follows
    from four lifting levels. No class labels or test statistics are used.
    """
    high = bands[0] if power_source is None else power_source[0]
    low = bands[-1]
    power = high[..., ::8].abs().square().flatten(1, -2).mean(1, keepdim=True)
    low = low.real.flatten(1, -2)
    return ((power - power.mean(-1, keepdim=True)) * low).mean(-1)


@torch.no_grad()
def readout(encoder, data, *, diagnose=False):
    signal, labels = data
    chunks = {"pooled": []}
    if diagnose:
        chunks.update(projected=[], before_norm=[], after_norm=[],
                      restore_high_power=[], restore_low_only=[])
    for samples in signal.split(16):
        batch = {"signal": samples, "sampling_rates_hz": 128.0,
                 "electrode_positions": fibonacci_scalp_positions(len(samples), 12)}
        out = encoder(batch)
        chunks["pooled"].append(out.pooled)
        if diagnose:
            chunks["projected"].append(alignment_features(out.scalp_bands))
            chunks["before_norm"].append(alignment_features(out.pre_norm_fast_latents))
            chunks["after_norm"].append(alignment_features(out.fast_latents))
            # Change only one side of the product to isolate the amplitude effect.
            chunks["restore_high_power"].append(alignment_features(
                out.fast_latents, power_source=out.pre_norm_fast_latents))
            chunks["restore_low_only"].append(alignment_features(
                out.pre_norm_fast_latents, power_source=out.fast_latents))
    return {k: torch.cat(v).double() for k, v in chunks.items()}, labels


def ridge_accuracy(x, y, z, target):
    mu, std = x.mean(0), x.std(0).clamp_min(1e-6)
    x, z = (x - mu) / std, (z - mu) / std
    reg = torch.eye(x.size(1), dtype=x.dtype) * (0.01 * len(x))
    weight = torch.linalg.solve(x.T @ x + reg, x.T @ y)
    return float(((z @ weight > 0) == (target > 0)).double().mean())


def evaluate(encoder, train, test):
    x, y = readout(encoder, train, diagnose=True)
    z, target = readout(encoder, test, diagnose=True)
    return {key: ridge_accuracy(x[key], y, z[key], target) for key in x}


def train_probe(seed, variant, train, test):
    """Train on 4 epochs of shuffled quartets, with a fresh common start."""
    torch.manual_seed(seed)
    profile = {"coupled_energy": "shared_private_coupled_energy",
               "late": "shared_private_late"}.get(variant, "shared_private_coupled")
    cfg = load_config(smoke_test=True, profile=profile)
    if variant == "independent":
        cfg.model.ssm.shared_private = False
        cfg.model.ssm.coupling_rank = 0
    elif variant == "shared_private":
        cfg.model.ssm.coupling_scale = 0.0
    elif variant not in ("coupled", "coupled_energy", "late"):
        raise ValueError(f"Unknown training variant {variant!r}")
    cfg.validate()
    model = PRISMEEGEncoder(cfg.model).train()
    head = torch.nn.Linear(cfg.model.pooled_dim, 1)
    params = list(model.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.001)
    signal, labels = train
    rng = torch.Generator().manual_seed(seed + 1000)
    for _ in range(4):
        order = torch.randperm(len(labels) // 4, generator=rng)
        for groups in order.split(4):
            ix = (groups[:, None] * 4 + torch.arange(4)).flatten()
            batch = {"signal": signal[ix], "sampling_rates_hz": 128.0,
                     "electrode_positions": fibonacci_scalp_positions(len(ix), 12)}
            optimizer.zero_grad(set_to_none=True)
            logits = head(model(batch).pooled).flatten()
            loss = torch.nn.functional.softplus(-labels[ix].float() * logits).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
    features, target = readout(model.eval(), test)
    with torch.no_grad():
        score = head(features["pooled"].float()).flatten()
        return float(((score > 0) == (target > 0)).double().mean())


def run(train_models=False):
    torch.set_num_threads(1)
    rows = []
    supervised = []
    alignment = []
    variants = ("independent", "shared_private", "coupled")
    for seed in (2026, 2027, 2028):
        torch.manual_seed(seed)
        cfg = load_config(smoke_test=True, profile="shared_private_coupled")
        encoder = PRISMEEGEncoder(cfg.model).eval()
        train, test = quartets(64, 2 * seed), quartets(32, 2 * seed + 1)
        on = evaluate(encoder, train, test)
        encoder.fast_backbone.coupling_scale = 0.0
        off = evaluate(encoder, train, test)
        rows.append({"seed": seed, "enabled": on["pooled"], "disabled": off["pooled"]})
        alignment.append({"seed": seed, "enabled": on, "disabled": off})
        if train_models:
            scores = {v: train_probe(seed, v, train, test) for v in variants}
            supervised.append({"seed": seed, **scores})
            print(f"seed={seed} {scores}", file=sys.stderr, flush=True)
    result = {
        "task": "44 Hz envelope maximal at 3 Hz peak vs trough, synthetic",
        "encoder": "frozen random, debug_shared_private_coupled, 5 bands, HPD on",
        "classifier": "ridge on pooled features, train-only standardization",
        "train_per_seed": 256, "test_per_seed": 128, "chance": 0.5,
        "exploratory_alignment_probe": {
            "description": "D1 power x lowpass real part at matched times, frozen ridge. Pooled is the standard readout. This diagnostic knows the band pair.",
            "accuracy": alignment,
            "mean_accuracy": {
                mode: {k: sum(r[mode][k] for r in alignment) / len(alignment)
                       for k in alignment[0][mode]}
                for mode in ("enabled", "disabled")
            },
        },
        "accuracy": rows, "mean_accuracy": {
            key: sum(r[key] for r in rows) / len(rows) for key in ("enabled", "disabled")
        }
    }
    if train_models:
        result["supervised"] = {
            "encoder": "matched 5-band debug, all trainable, 64 AdamW steps",
            "accuracy": supervised,
            "mean_accuracy": {
                v: sum(row[v] for row in supervised) / len(supervised) for v in variants
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train", action="store_true", help="also fit all three encoders")
    args = parser.parse_args()
    report = json.dumps(run(args.train), indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")

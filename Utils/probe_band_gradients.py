"""Inspect per-band contributions to the joint pretraining gradient on synthetic EEG.

This measures paths through the same loss, not gradients of five separate tasks.
Each record is captured before gradient clipping and the AdamW update.
"""

import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from Utils.config import DEFAULT_PROFILE, get_config
from Models import PRISMPretrainModel
from Models.coupled import MultirateMemory
from Pretrain.pretrain_PRISM import PretrainingTrainer, SyntheticSource
from Utils import make_synthetic_batch, seed_everything


PROFILES = ("shared_private_coupled_energy", "shared_private_late", "shared_private_cov", DEFAULT_PROFILE)
BANDS = ("D1", "D2", "D3", "D4", "A4")
POLES = ("decay_raw", "frequency_raw")
TOLERANCE = 1e-4


def collect(bucket, key):
    def hook(grad):
        value = grad.detach()
        bucket[key] = value.clone() if key not in bucket else bucket[key] + value
    return hook


def trace_poles(net, stack):
    """For shared + tanh(private), d(effective)/d(shared) is the identity."""
    local, total = {}, {}
    for b, band in enumerate(net.bands):
        for depth, block in enumerate(band.blocks):
            for name in POLES:
                shift = block.temporal.parametrizations[name][0]
                key = depth, name
                if b == 0:
                    stack.callback(shift.shared[name].register_hook(collect(total, key)).remove)

                def on_forward(module, args, effective, index=(b, key)):
                    if effective.requires_grad:
                        effective.register_hook(collect(local, index))

                stack.callback(shift.register_forward_hook(on_forward).remove)
    return local, total


def trace_memory(net, stack):
    """Cache each memory's actual drive and the upstream signal at each reader."""
    inputs, readers, total = {}, {}, {}
    for depth, memory in enumerate(net.memories):
        stack.callback(memory.log_rate.register_hook(collect(total, depth)).remove)

        def observe(drive, dt, original=memory.integrate, module=memory, d=depth):
            if d in inputs:
                raise RuntimeError("Expected one student memory call per layer and step")
            inputs[d] = drive.detach(), dt.detach(), module.log_rate.detach().clone()
            return original(drive, dt)

        stack.enter_context(patch.object(memory, "integrate", observe))
        for b, reader in enumerate(memory.read):
            def on_input(module, args, index=(b, depth)):
                args[0].register_hook(collect(readers, index))

            stack.callback(reader.register_forward_pre_hook(on_input).remove)
    return inputs, readers, total


def replay_memory(inputs, readers, strides):
    """Differentiate each native-time slice through the isolated original filter."""
    local = {}
    for d, (drive, dt, rate) in inputs.items():
        rate.requires_grad_(True)
        state = MultirateMemory.integrate(SimpleNamespace(log_rate=rate), drive, dt)
        for b, stride in enumerate(strides):
            upstream = readers[b, d]
            native = state[..., ::stride][..., :upstream.size(2)].transpose(2, 3)
            local[b, d], = torch.autograd.grad(native, rate, upstream, retain_graph=True)
    return local


def measure(local, total):
    keys = sorted(total)
    target = torch.cat([total[k].flatten() for k in keys]).double()
    contributions = torch.stack([
        torch.cat([local[b, k].flatten() for k in keys]) for b in range(len(BANDS))
    ]).double()
    norms = contributions.norm(dim=1)
    if target.norm() == 0:
        raise RuntimeError("The total gradient has no defined direction")
    error = float((contributions.sum(0) - target).norm() / target.norm())
    # A masked short clip may leave no signal for a coarse branch. A zero
    # gradient has no direction and is neither agreement nor disagreement.
    active = [b for b, norm in enumerate(norms) if norm > 0]
    unit = contributions[active] / norms[active, None]
    i, j = torch.triu_indices(len(active), len(active), offset=1)
    pairs = (unit @ unit.T)[i, j]
    alignment = unit @ (target / target.norm())
    return {
        "relative_gradient_sum_error": error,
        "verified": error < TOLERANCE,
        "mean_abs_pair_cosine": pairs.abs().mean().item() if pairs.numel() else None,
        "min_pair_cosine": pairs.min().item() if pairs.numel() else None,
        "negative_pairs": int((pairs < 0).sum()),
        "pairs": pairs.numel(),
        "cosine_to_total": {BANDS[b]: value for b, value in zip(active, alignment.tolist())},
        "zero_gradient_bands": [name for b, name in enumerate(BANDS) if b not in active],
        "negative_to_total": int((alignment < 0).sum()),
        "band_comparisons": len(active),
    }


def probe(profile, seed, steps, seconds=1):
    cfg = get_config(profile)
    cfg.model.ssm.gradient_checkpointing = False
    cfg.training.batch_size_per_device = cfg.training.effective_global_batch_size = 2
    cfg.runtime.device, cfg.runtime.precision, cfg.runtime.seed = "cpu", "fp32", seed
    cfg.validate()
    seed_everything(seed, True)
    model = PRISMPretrainModel(cfg.model, cfg.loss)
    trainer = PretrainingTrainer(cfg, model, torch.device("cpu"), allow_unprovenanced_synthetic=True)
    source = SyntheticSource(cfg)
    net = model.encoder.fast_backbone
    assert len(net.bands) == len(BANDS)
    assert bool(net.memories) == (profile == PROFILES[0])
    rows = []
    for step in range(steps):
        with ExitStack() as stack:
            local, total = trace_poles(net, stack)
            if net.memories:
                inputs, readers, rates = trace_memory(net, stack)
            if seconds == 1:
                batch = source.next_batch()
            else:
                batch = make_synthetic_batch(batch_size=2, channels=10, sampling_rate_hz=64.,
                                             seconds=seconds)
                rng = torch.Generator().manual_seed(seed + step)
                batch["signal"] += 0.1 * torch.randn(batch["signal"].shape, generator=rng)
            result = trainer.train_step(batch)
        if not result.optimizer_updated:
            raise RuntimeError("Expected one optimizer update per synthetic batch")
        if len(total) != len(POLES) * cfg.model.ssm.num_layers:
            raise RuntimeError("Missing gradients for shared pole tables")
        rows.append({
            "seed": seed, "step": step + 1, "loss": result.total.detach().item(),
            "poles": measure(local, total),
            "memory_rate": measure(replay_memory(inputs, readers, net.strides), rates)
            if net.memories else None,
        })
    return rows


def summarize(rows, key):
    metrics = [row[key] for row in rows if row[key] is not None]
    if not metrics:
        return None
    valid = [m for m in metrics if m["verified"]]
    report = {
        "verified_batches": len(valid), "excluded_batches": len(metrics) - len(valid),
        "max_relative_gradient_sum_error": max(m["relative_gradient_sum_error"] for m in metrics),
    }
    if valid:
        paired = [m for m in valid if m["pairs"]]
        num_pairs = sum(m["pairs"] for m in paired)
        report.update({
            "mean_abs_pair_cosine": (sum(m["pairs"] * m["mean_abs_pair_cosine"] for m in paired)
                                     / num_pairs if num_pairs else None),
            "min_pair_cosine": min((m["min_pair_cosine"] for m in paired), default=None),
            "zero_gradients_excluded": sum(len(m["zero_gradient_bands"]) for m in valid),
            **{k: sum(m[k] for m in valid)
               for k in ("negative_pairs", "pairs", "negative_to_total", "band_comparisons")},
        })
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=1)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    args = parser.parse_args()
    if args.steps < 1 or args.seconds < 1:
        parser.error("steps and seconds must be positive")
    torch.set_num_threads(1)
    report = {
        "torch": str(torch.__version__),
        "protocol": f"Full encoder, synthetic batches [2,10,{64*args.seconds}], CPU FP32, checkpointing off, default loss schedule",
        "interpretation": "Contributions by path to the joint loss. Null means the parameter is absent.",
        "steps_per_seed": args.steps, "verification_relative_tolerance": TOLERANCE,
        "results": {},
    }
    for profile in args.profiles:
        rows = []
        for seed in range(2026, 2030):
            rows.extend(probe(profile, seed, args.steps, args.seconds))
            gc.collect()
            print(f"{profile} seed={seed} complete", file=sys.stderr, flush=True)
        summary = {k: summarize(rows, k) for k in ("poles", "memory_rate")}
        report["results"][profile] = {"summary": summary, "batches": rows}
        print(profile, summary, file=sys.stderr, flush=True)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    if any(not m["verified"] for result in report["results"].values()
           for row in result["batches"] for m in (row["poles"], row["memory_rate"]) if m):
        raise SystemExit("Unverified contributions excluded. Inspect the affected batches.")


if __name__ == "__main__":
    main()

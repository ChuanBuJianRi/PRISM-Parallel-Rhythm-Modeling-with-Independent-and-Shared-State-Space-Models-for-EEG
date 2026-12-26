"""Check one full-size CPU self-supervised update on synthetic EEG."""

import argparse
import json
from pathlib import Path

import torch

from Utils.config import get_config
from Models import PRISMEEGEncoder, PRISMPretrainModel
from Pretrain.pretrain_PRISM import PretrainingTrainer, SyntheticSource
from Utils import seed_everything


BASE = "shared_private_coupled"
PROFILE = "shared_private_coupled_energy"


def check_step():
    torch.set_num_threads(1)
    baseline = PRISMEEGEncoder(get_config(BASE).model)
    baseline_count = sum(p.numel() for p in baseline.parameters())
    del baseline
    cfg = get_config(PROFILE)
    cfg.runtime.device = "cpu"
    cfg.runtime.precision = "fp32"
    cfg.training.effective_global_batch_size = cfg.training.batch_size_per_device = 2
    cfg.loss.hpd_warmup_steps = 0
    cfg.training.max_steps = 2
    seed_everything(cfg.runtime.seed, True)
    model = PRISMPretrainModel(cfg.model, cfg.loss)
    trainer = PretrainingTrainer(cfg, model, torch.device("cpu"), allow_unprovenanced_synthetic=True)
    net = model.encoder.fast_backbone
    params = dict(net.named_parameters())
    groups = {
        "shared_poles": (".shared.decay_raw", ".shared.frequency_raw"),
        "private_offsets": (".decay_raw.original", ".frequency_raw.original"),
        "private_input_output_skip": (".temporal.input_", ".temporal.output_", ".temporal.skip"),
        "memory_rate": (".log_rate",),
        "feature_write": (".write.",),
        "energy_write": (".energy_write.",),
        "memory_read": (".read.",),
    }
    names = {key: [n for n in params if any(tag in n for tag in tags)]
             for key, tags in groups.items()}
    before = {n: params[n].detach().clone() for group in names.values() for n in group}

    # AdamW weight decay can change a tensor without a useful data gradient.
    # Capture gradients before the trainer clips and clears them.
    gradients = {}
    hooks = [params[n].register_hook(
        lambda grad, name=n: gradients.update({name: grad.detach().abs().max().item()})
    ) for n in before]
    batch = SyntheticSource(cfg).next_batch()
    result = trainer.train_step(batch)
    for hook in hooks:
        hook.remove()
    updates = {n: (params[n].detach() - old).abs().max().item() for n, old in before.items()}
    summary = {
        key: {
            "tensors": len(group),
            "updated": sum(updates[n] > 0 for n in group),
            "nonzero_grad": sum(gradients.get(n, 0) > 0 for n in group),
            "max_abs_update": max(updates[n] for n in group),
        }
        for key, group in names.items()
    }
    pairs = [
        [f"memories.{layer}.energy_write.{band}.weight_{part}" for part in ("real", "imag")]
        for layer in range(len(net.memories)) for band in range(len(net.bands))
    ]
    energy = {
        "pairs": len(pairs),
        "both_weights_updated": sum(all(updates[n] > 0 for n in pair) for pair in pairs),
        "both_gradients_nonzero": sum(all(gradients.get(n, 0) > 0 for n in pair) for pair in pairs),
    }
    count = sum(p.numel() for p in model.encoder.parameters())
    return {
        "torch": str(torch.__version__), "profile": PROFILE, "seed": cfg.runtime.seed,
        "device": cfg.runtime.device, "precision": cfg.runtime.precision,
        "synthetic": True, "signal_shape": list(batch["signal"].shape),
        "hpd_warmup_steps": cfg.loss.hpd_warmup_steps,
        "optimizer_updated": bool(result.optimizer_updated), "step": trainer.global_step,
        "loss": result.total.detach().item(), "loss_finite": bool(result.total.isfinite()),
        "all_parameters_finite": all(p.isfinite().all().item() for p in model.parameters()),
        "teacher_parameters_finite": all(p.isfinite().all().item() for p in trainer.teacher.parameters()),
        "encoder_parameters": {BASE: baseline_count, PROFILE: count, "increase": count - baseline_count},
        "layers": len(net.memories), "bands": len(net.bands),
        "energy_write": energy, "parameter_groups": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for the check results")
    args = parser.parse_args()
    report = check_step()
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    energy = report["energy_write"]
    if not (report["step"] == 1 and report["optimizer_updated"] and report["loss_finite"]
            and report["all_parameters_finite"] and report["teacher_parameters_finite"]
            and energy["pairs"] == energy["both_weights_updated"] == energy["both_gradients_nonzero"] > 0
            and all(g["updated"] and g["nonzero_grad"] for g in report["parameter_groups"].values())):
        raise SystemExit("Incomplete energy path update. See the reported groups.")

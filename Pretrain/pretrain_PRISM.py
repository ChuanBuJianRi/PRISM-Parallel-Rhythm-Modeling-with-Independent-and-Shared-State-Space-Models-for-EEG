"""Pretrain PRISM on audited windows and export a standalone encoder."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import random
from typing import Any, Mapping, Protocol

import numpy as np
import torch

from Utils.config import Config, SHARED_PROFILES, config_from_dict, get_config
from Datasets.leakage import validate_audit_provenance
from Datasets.pretraining_dataset import ManifestSource
from Models import PRISMPretrainModel
from Pretrain import PretrainingTrainer
from Utils import make_synthetic_batch, resolve_device, seed_everything


class BatchSource(Protocol):
    """Data providers supply batches, provenance and a restorable cursor.

    No dataset names, file formats, labels or fixed electrode layouts are assumed.
    State must include the provider's sampling/shuffling RNG and input position.
    """
    identity: str
    provenance: Mapping[str, Any] | None

    def next_batch(self) -> Any: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


class SyntheticSource:
    """Explicit mechanics check only; never selected as a real training fallback."""
    provenance = None

    def __init__(self, config: Config):
        self.batch_size = config.training.batch_size_per_device
        self.seed = config.runtime.seed
        self.cursor = 0
        self.identity = f"synthetic-check-v1:seed={self.seed}:batch={self.batch_size}"

    def next_batch(self):
        batch = make_synthetic_batch(batch_size=self.batch_size, channels=10,
                                     sampling_rate_hz=64.0, seconds=1.0)
        generator = torch.Generator().manual_seed(self.seed + self.cursor)
        batch["signal"] += 0.1 * torch.randn(batch["signal"].shape, generator=generator)
        self.cursor += 1
        return batch

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        cursor = state.get("cursor")
        if type(cursor) is not int or cursor < 0:
            raise ValueError("Invalid synthetic source cursor")
        self.cursor = cursor


def _merge(base: dict, overrides: Mapping, path: str = "") -> dict:
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {path}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, Mapping):
                raise ValueError(f"Expected an object at {path}{key}")
            _merge(base[key], value, f"{path}{key}.")
        else:
            base[key] = value
    return base


def load_config(path: str | None = None, *, smoke_test: bool = False, profile: str = "shared_private_late") -> Config:
    if smoke_test:
        profile = "debug_" + profile if profile in SHARED_PROFILES else "debug"
    config = get_config(profile)
    if path:
        overrides = json.loads(Path(path).read_text())
        if not isinstance(overrides, dict):
            raise ValueError("Configuration must be a JSON object")
        # Merge against all fields, including experimental options omitted
        # from the serialized legacy profiles.
        config = config_from_dict(_merge(asdict(config), overrides))
    return config


def _validate_run(config: Config, source: BatchSource, smoke_test: bool):
    config.validate()
    if config.runtime.distributed or int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("This entry point supports a single process/device; DDP is not wired yet")
    if config.training.stage not in {"core_ssl", "full_ssl"}:
        raise ValueError("Use core_ssl or full_ssl for generic pretraining")
    if config.model.cross_scale.enabled:
        raise ValueError("Generic PRISM uses the continuous backbone, not the legacy token mixer")
    if not isinstance(source.identity, str) or not source.identity.strip():
        raise ValueError("Data source needs a stable non-empty identity")
    for method in ("next_batch", "state_dict", "load_state_dict"):
        if not callable(getattr(source, method, None)):
            raise TypeError(f"Data source must implement {method}()")
    demo = isinstance(source, ManifestSource) and source.is_demo
    if isinstance(source, SyntheticSource):
        if not smoke_test:
            raise ValueError("Synthetic data requires explicit --smoke-test")
    else:
        if smoke_test != demo:
            raise ValueError("Smoke tests must use the built-in synthetic source or --demo")
        if not config.data.strict_leakage_checks:
            raise ValueError("Real pretraining requires provenance checks")
        provenance = validate_audit_provenance(source.provenance, require_consumed_partitions=True)
        if set(provenance["consumed_partitions"]) != {"pretrain_train"}:
            raise ValueError("A training source may consume only pretrain_train")
        if not provenance["content_files_verified"] or not provenance["content_checksums_required"]:
            raise ValueError("Data provenance must attest verified source files")


def _run_signature(config: Config) -> dict:
    value = deepcopy(config.to_dict())
    # Locations and logging can change on resume; architecture, precision,
    # optimizer schedule, accumulation and augmentation must remain identical.
    for key in ("output_dir", "device", "log_every_steps", "save_every_steps"):
        value["runtime"].pop(key, None)
    return value


def _rng_state() -> dict:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng(state: dict):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact CUDA resume requires the same visible device count")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _atomic_save(payload: dict, path: Path):
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_run(trainer: PretrainingTrainer, source: BatchSource, output: Path,
             *, smoke_test: bool) -> Path:
    if trainer.micro_step % trainer.gradient_accumulation_steps:
        raise ValueError("Save only at a completed optimizer boundary")
    payload = {
        "format": "prism-original-pretraining-v1",
        "config": trainer.config.to_dict(),
        "smoke_test": smoke_test,
        "step": trainer.global_step,
        "model": trainer.model.state_dict(),
        "teacher": trainer.teacher.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "scaler": trainer.scaler.state_dict(),
        "trainer": trainer.training_state_dict(),
        "source_identity": source.identity,
        "source_state": source.state_dict(),
        "data_provenance": source.provenance,
        "rng": _rng_state(),
    }
    numbered = output / f"step_{trainer.global_step:08d}.pt"
    _atomic_save(payload, numbered)
    _atomic_save(payload, output / "latest.pt")
    encoder_config = trainer.config.to_dict()["model"]
    # core_ssl removes HPD from the trained encoder. Describe the exported
    # architecture itself so strict loading does not expect absent weights.
    encoder_config["hpd"]["enabled"] = trainer.student_encoder.hpd_module is not None
    _atomic_save({"format": "prism-original-encoder-v1", "step": trainer.global_step,
                  "smoke_test": smoke_test, "config": encoder_config,
                  "demo": bool(getattr(source, "is_demo", False)),
                  "data_provenance": source.provenance,
                  "encoder": trainer.student_encoder.state_dict()}, output / "encoder.pt")
    return numbered


def restore_run(path: Path, trainer: PretrainingTrainer, source: BatchSource,
                *, smoke_test: bool):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != "prism-original-pretraining-v1":
        raise ValueError("Unsupported checkpoint format")
    if payload["smoke_test"] != smoke_test:
        raise ValueError("Synthetic checks and real pretraining cannot share checkpoints")
    if _run_signature(config_from_dict(payload["config"])) != _run_signature(trainer.config):
        raise ValueError("Resume configuration differs from saved training configuration")
    if payload["source_identity"] != source.identity or payload["data_provenance"] != source.provenance:
        raise ValueError("Resume source identity/provenance differs from checkpoint")
    trainer.model.load_state_dict(payload["model"], strict=True)
    trainer.teacher.load_state_dict(payload["teacher"], strict=True)
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.scheduler.load_state_dict(payload["scheduler"])
    trainer.scaler.load_state_dict(payload["scaler"])
    trainer.global_step = int(payload["step"])
    trainer.load_training_state_dict(payload["trainer"])
    source.load_state_dict(payload["source_state"])
    _restore_rng(payload["rng"])


def run_pretraining(config: Config, source: BatchSource, *, smoke_test: bool = False,
                    resume: Path | None = None, stop_after_step: int | None = None) -> dict:
    _validate_run(config, source, smoke_test)
    device = resolve_device(config.runtime.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use CPU or CUDA; this complex-valued model is not validated on MPS")
    seed_everything(config.runtime.seed, config.runtime.deterministic)
    model = PRISMPretrainModel(config.model, loss_config=config.loss)
    trainer = PretrainingTrainer(config, model, device, allow_unprovenanced_synthetic=smoke_test)
    trainer.data_provenance = deepcopy(source.provenance)
    output = Path(config.runtime.output_dir)
    run_files = ("latest.pt", "encoder.pt", "metrics.jsonl", "resolved_config.json", "run_summary.json")
    contains_run = any((output / name).exists() for name in run_files) or any(output.glob("step_*.pt"))
    if resume:
        if contains_run and Path(resume).resolve().parent != output.resolve():
            raise FileExistsError("Resume destination contains another run; use a new --output directory")
        restore_run(Path(resume), trainer, source, smoke_test=smoke_test)
    elif contains_run:
        raise FileExistsError("Output contains a run; use --resume or a new --output directory")
    limit = config.training.max_steps if stop_after_step is None else stop_after_step
    if not trainer.global_step < limit <= config.training.max_steps:
        raise ValueError("Stop step must be after the resumed step and at most max_steps")
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "metrics.jsonl"
    if resume and log_path.exists():
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        if any(record["step"] > trainer.global_step for record in records):
            raise ValueError("Output log is ahead of checkpoint; resume into a new output directory")
    config.save(output / "resolved_config.json")
    last_saved_step = None
    consecutive_skips = 0
    with log_path.open("a") as log:
        while trainer.global_step < limit:
            try:
                batch = source.next_batch()
            except StopIteration as error:
                raise RuntimeError("Input source exhausted before the requested optimizer steps") from error
            result = trainer.train_step(batch)
            if not result.optimizer_updated:
                if trainer.micro_step % trainer.gradient_accumulation_steps == 0:
                    consecutive_skips += 1
                    if consecutive_skips >= 20:
                        raise FloatingPointError("20 optimizer updates were skipped due to AMP overflow")
                continue
            consecutive_skips = 0
            record = {"step": trainer.global_step, "smoke_test": smoke_test, "metrics": result.metrics}
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if trainer.global_step % config.runtime.log_every_steps == 0:
                print(f"step={trainer.global_step} loss={result.metrics['total']:.6g}", flush=True)
            if trainer.global_step % config.runtime.save_every_steps == 0:
                save_run(trainer, source, output, smoke_test=smoke_test)
                last_saved_step = trainer.global_step
    if last_saved_step != trainer.global_step:
        save_run(trainer, source, output, smoke_test=smoke_test)
    summary = {"step": trainer.global_step, "max_steps": config.training.max_steps,
               "smoke_test": smoke_test, "completed": trainer.global_step == config.training.max_steps,
               "source_identity": source.identity, "encoder_parameters": sum(p.numel() for p in trainer.student_encoder.parameters()),
               "checkpoint": str(output / "latest.pt"), "device": str(device)}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("original_10m", "original", "prism_xl", *SHARED_PROFILES),
                        default="shared_private_late", help="Encoder profile (default: shared_private_late)")
    parser.add_argument("--config", help="JSON overrides on the selected PRISM configuration")
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--manifest", type=Path, help="Audited JSONL from Preprocessing")
    source_group.add_argument("--data-factory", help="Custom provider module:function; receives Config, returns BatchSource")
    source_group.add_argument("--smoke-test", action="store_true", help="Use synthetic signals and a tiny model, retaining the selected shared/private variant")
    parser.add_argument("--output", required=True)
    parser.add_argument("--demo", action="store_true", help="Use a prepared demo manifest and the small model")
    parser.add_argument("--dataset-root", type=Path, help="Recording root for native dataset adapters")
    parser.add_argument("--exclude", type=Path, action="append", default=[], help="Additional holdout manifest")
    parser.add_argument("--batch-size", type=int, help="Number of windows per microbatch")
    parser.add_argument("--effective-batch-size", type=int, help="Number of windows per optimizer step")
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, help="Total optimizer steps; keep unchanged when resuming")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-step", type=int, help="Stop at a checkpoint boundary without changing the full schedule")
    args = parser.parse_args(argv)
    if (args.demo or args.exclude or args.dataset_root) and args.manifest is None:
        parser.error("--demo, --dataset-root and --exclude require --manifest")
    small = args.smoke_test or args.demo
    config = load_config(args.config, smoke_test=small, profile=args.profile)
    config.runtime.output_dir = args.output
    if args.manifest:
        config.data.manifest_path = str(args.manifest.resolve())
    if args.dataset_root:
        config.data.dataset_root = str(args.dataset_root.resolve())
    if args.batch_size is not None:
        config.training.batch_size_per_device = args.batch_size
    if args.effective_batch_size is not None:
        config.training.effective_global_batch_size = args.effective_batch_size
    if args.device:
        config.runtime.device = args.device
    if args.steps is not None:
        config.training.max_steps = args.steps
    config.validate()
    if args.smoke_test:
        source = SyntheticSource(config)
    elif args.manifest:
        source = ManifestSource(config, args.manifest, demo=args.demo, exclusions=args.exclude)
    else:
        module, separator, name = args.data_factory.partition(":")
        if not separator or not module or not name:
            parser.error("--data-factory must be module:function")
        source = getattr(importlib.import_module(module), name)(config)
    summary = run_pretraining(config, source, smoke_test=small,
                              resume=args.resume, stop_after_step=args.stop_after_step)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

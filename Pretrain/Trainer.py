"""Generic PRISM self-supervised optimization step, retained from the server source."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch import Tensor, nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from Utils.config import Config
from Datasets import (
    EEGViewGenerator,
    hash_manifest_identity,
    hash_manifest_row_identity,
    validate_audit_provenance,
)
from Models.encoder import PRISMEncoderState
from Models.pretraining import PRISMPretrainModel
from Pretrain.objectives import (
    WeightedLossComposer,
    analytic_coefficient_loss,
    complex_latent_prediction_loss,
    continuous_physiology_prediction_loss,
    hpd_geometry_prediction_loss,
    hpd_tangent_prediction_loss,
    local_band_energy_prediction_loss,
    masked_cross_band_profile_loss,
    pooled_cross_montage_contrastive_loss,
    pooled_view_consistency_loss,
    recording_context_distribution_loss,
    recording_context_contrastive_loss,
    recording_event_statistics_loss,
    recording_mode_event_statistics_loss,
    time_shift_phase_equivariance_loss,
    view_consistency_loss,
)
from Utils.diagnostics import collect_encoder_diagnostics
from Utils import (
    autocast_context,
    distributed_mean,
    move_to_device,
)

from .ema import EMATeacher, cosine_ema_momentum
from .optim import build_optimizer, build_warmup_cosine_scheduler


MONTAGE_TRIPLET_STAGES = frozenset(
    {
        "montage_triplet_ssl",
        "montage_triplet_hard_negative_ssl",
        "montage_triplet_full_ssl",
    }
)
FULL_SSL_STAGES = frozenset({"full_ssl", "montage_triplet_full_ssl"})


@dataclass
class TrainStepResult:
    total: Tensor
    metrics: Dict[str, float]
    optimizer_updated: bool




def _dataloader_resume_position(
    micro_step: int,
    batches_per_epoch: int,
) -> tuple[int, int]:
    if micro_step < 0:
        raise ValueError("micro_step must be non-negative")
    if batches_per_epoch <= 0:
        return 0, 0
    return divmod(micro_step, batches_per_epoch)


def _empty_pretraining_validation_state() -> Dict[str, Any]:
    return {
        "best_step": None,
        "best_validation": None,
        "checks_without_improvement": 0,
        "validation_checks": 0,
        "last_step": None,
    }


def _pretraining_validation_state_from_log(
    path: Path,
    *,
    max_step: int,
    min_delta: float,
) -> Dict[str, Any]:
    """Replay completed validation records up to the resumed checkpoint."""

    state = _empty_pretraining_validation_state()
    if not path.exists():
        return state
    records_by_step: Dict[int, Dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                step = int(record["step"])
                raw_metrics = record["metrics"]
                if not isinstance(raw_metrics, Mapping):
                    raise TypeError("metrics must be a mapping")
                metrics = {
                    str(name): float(value) for name, value in raw_metrics.items()
                }
                if "total" not in metrics:
                    raise KeyError("metrics.total")
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"invalid pretraining validation record at {path}:{line_number}"
                ) from error
            if 0 <= step <= max_step:
                records_by_step[step] = metrics
    for step, metrics in sorted(records_by_step.items()):
        state["validation_checks"] += 1
        state["last_step"] = step
        best_validation = state["best_validation"]
        improved = (
            best_validation is None
            or metrics["total"] < best_validation["total"] - min_delta
        )
        if improved:
            state["best_step"] = step
            state["best_validation"] = metrics
            state["checks_without_improvement"] = 0
        else:
            state["checks_without_improvement"] += 1
    return state


def _batch_field(batch: Any, name: str) -> Any:
    return batch.get(name) if isinstance(batch, dict) else getattr(batch, name, None)


def _guard_partition_membership(
    batch: Any,
    provenance: Optional[Mapping[str, Any]],
    *,
    partition: str,
    require_provenance: bool = False,
) -> None:
    """Verify that every runtime item belongs to its certified partition."""

    if provenance is None:
        if require_provenance:
            raise ValueError(
                "strict training refuses a batch without audited data provenance"
            )
        return
    provenance = validate_audit_provenance(
        provenance,
        require_consumed_partitions=require_provenance,
    )
    if require_provenance and (
        provenance.get("content_checksums_required") is not True
        or provenance.get("content_files_verified") is not True
    ):
        raise ValueError(
            "strict training requires audit-time verification of source files"
        )
    subjects = _batch_field(batch, "canonical_subject_ids")
    recordings = _batch_field(batch, "canonical_recording_ids")
    checksums = _batch_field(batch, "content_checksums")
    if subjects is None or recordings is None or checksums is None:
        raise ValueError(
            "audited training requires canonical IDs and content checksums "
            "on every runtime batch"
        )
    signal = _batch_field(batch, "signal")
    expected_batch = (
        None if signal is None or not hasattr(signal, "shape") else int(signal.shape[0])
    )
    if not (len(subjects) == len(recordings) == len(checksums)):
        raise ValueError("runtime provenance fields have inconsistent lengths")
    if expected_batch is None or len(subjects) != expected_batch:
        raise ValueError(
            "runtime provenance must contain exactly one identity tuple per sample"
        )
    allowed_subjects = set(provenance.get("subject_hashes", {}).get(partition, ()))
    allowed_recordings = set(provenance.get("recording_hashes", {}).get(partition, ()))
    allowed_checksums = {
        str(value).lower()
        for value in provenance.get("content_checksums", {}).get(partition, ())
    }
    allowed_rows = set(provenance.get("row_hashes", {}).get(partition, ()))
    consumed = set(provenance.get("consumed_partitions", ()))
    if consumed and partition not in consumed:
        raise ValueError(
            f"runtime partition {partition!r} was not declared as consumed"
        )
    if not allowed_rows:
        raise ValueError(
            f"audit provenance has no certified row identities for {partition!r}"
        )
    for subject, recording, checksum in zip(subjects, recordings, checksums):
        if hash_manifest_identity("subject", subject) not in allowed_subjects:
            raise ValueError(f"runtime subject is not certified for {partition!r}")
        if hash_manifest_identity("recording", recording) not in allowed_recordings:
            raise ValueError(f"runtime recording is not certified for {partition!r}")
        checksum_text = (
            ""
            if checksum is None
            else str(checksum).strip().lower().removeprefix("sha256:")
        )
        if not checksum_text or checksum_text not in allowed_checksums:
            raise ValueError(
                f"runtime file checksum is not certified for {partition!r}"
            )
        if (
            hash_manifest_row_identity(subject, recording, checksum_text)
            not in allowed_rows
        ):
            raise ValueError(
                f"runtime subject/recording/checksum tuple is not certified "
                f"for {partition!r}"
            )


class PretrainingTrainer:
    def __init__(
        self,
        config: Config,
        model: PRISMPretrainModel,
        device: torch.device,
        *,
        allow_unprovenanced_synthetic: bool = False,
    ):
        self.config = config
        config.validate()
        if config.training.stage not in {
            "mechanism",
            "core_ssl",
            "cross_montage_ssl",
            "montage_triplet_ssl",
            "montage_triplet_hard_negative_ssl",
            "montage_triplet_full_ssl",
            "full_ssl",
        }:
            raise ValueError("PretrainingTrainer requires a pretraining stage")
        configured_horizons = (
            *config.loss.latent_horizons_seconds,
            *config.model.hpd.prediction_horizons_seconds,
        )
        if any(float(value) > 0 for value in configured_horizons):
            raise ValueError(
                "the current offline FFT-Hilbert trainer never permits positive "
                "same-chunk horizons, even when strict_leakage_checks is disabled"
            )
        if config.loss.equivariance_weight > 0:
            raise ValueError(
                "time-shift equivariance is disabled for the current decimated "
                "lifting/FFT-Hilbert implementation"
            )
        self.device = device
        self.allow_unprovenanced_synthetic = bool(allow_unprovenanced_synthetic)
        self.run_metadata: Optional[Mapping[str, Any]] = None
        if config.training.carry_streaming_state:
            raise ValueError(
                "state carry is not leakage-safe with the current non-causal "
                "FFT-Hilbert front-end; keep carry_streaming_state=False"
            )
        base_model = model.to(device)
        if config.training.stage in {
            "mechanism",
            "core_ssl",
            "cross_montage_ssl",
            "montage_triplet_ssl",
            "montage_triplet_hard_negative_ssl",
        }:
            # HPD is introduced only after the fast representation is stable.
            base_model.encoder.hpd_module = None
            base_model.encoder.slow_gates.requires_grad_(False)
            base_model.hpd_predictor.requires_grad_(False)
            if base_model.fast_hpd_predictor is not None:
                base_model.fast_hpd_predictor.requires_grad_(False)
        if config.runtime.distributed:
            self.model: nn.Module = DistributedDataParallel(
                base_model,
                device_ids=[device.index],
                output_device=device.index,
                # Triplet training performs several forwards before one backward.
                # DDP's per-forward buffer broadcast would mutate fixed spectral
                # buffers between those forwards and invalidate autograd versions.
                broadcast_buffers=False,
                # Full SSL freezes the lifting kernels until their scheduled
                # unfreeze step, so the set of trainable parameters is dynamic.
                find_unused_parameters=True,
            )
        else:
            self.model = base_model
        self.teacher = EMATeacher(base_model.encoder).to(device)
        self.views = EEGViewGenerator(config.augmentation)
        latent_weight = (
            0.0 if config.training.stage == "mechanism" else config.loss.latent_weight
        )
        hpd_weight = (
            config.loss.hpd_weight if config.training.stage in FULL_SSL_STAGES else 0.0
        )
        hpd_fast_weight = (
            config.loss.hpd_fast_weight
            if config.training.stage in FULL_SSL_STAGES
            else 0.0
        )
        self.composer = WeightedLossComposer(
            latent_weight=latent_weight,
            analytic_weight=config.loss.analytic_weight,
            view_weight=config.loss.view_weight,
            hpd_weight=hpd_weight,
            hpd_fast_weight=hpd_fast_weight,
            equivariance_weight=config.loss.equivariance_weight,
            hpd_warmup_steps=config.loss.hpd_warmup_steps,
            cross_montage_weight=(
                1.0 if config.training.stage in MONTAGE_TRIPLET_STAGES else 0.0
            ),
            recording_context_weight=config.loss.recording_context_weight,
            recording_event_weight=config.loss.recording_event_weight,
            physiology_weight=config.loss.physiology_weight,
            cross_band_weight=config.loss.cross_band_weight,
        )
        if (
            config.loss.recording_context_weight > 0
            or config.loss.recording_event_weight > 0
        ) and config.training.stage in MONTAGE_TRIPLET_STAGES:
            raise ValueError(
                "recording objectives are not implemented for montage-triplet stages"
            )
        self.optimizer = build_optimizer(
            self.model,
            learning_rate=config.optimizer.learning_rate,
            weight_decay=config.optimizer.weight_decay,
            betas=config.optimizer.betas,
            wavelet_learning_rate_scale=config.model.wavelet.learning_rate_scale,
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_steps=config.training.max_steps,
            warmup_fraction=config.optimizer.warmup_fraction,
            min_learning_rate_ratio=config.optimizer.min_learning_rate_ratio,
        )
        use_scaler = config.runtime.precision == "fp16" and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        self.global_step = 0
        self.micro_step = 0
        self.ema_schedule_start_step = 0
        self.ema_schedule_total_steps = config.training.max_steps
        world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        micro_global_batch = config.training.batch_size_per_device * world_size
        if config.training.effective_global_batch_size % micro_global_batch != 0:
            raise ValueError(
                "effective_global_batch_size must be divisible by "
                "batch_size_per_device * world_size"
            )
        self.gradient_accumulation_steps = (
            config.training.effective_global_batch_size // micro_global_batch
        )
        if self.gradient_accumulation_steps < 1:
            raise ValueError("effective global batch is smaller than the micro batch")
        self.student_state: Optional[PRISMEncoderState] = None
        self.teacher_state: Optional[PRISMEncoderState] = None
        self._stream_recording_ids: Optional[tuple[tuple[str, str, str], ...]] = None
        self._stream_last_times: Optional[Tensor] = None
        self.data_provenance: Optional[Dict[str, Any]] = None
        self._pooled_history: Dict[str, Tensor] = {}
        self._latest_pooled_batch: Optional[Tensor] = None
        self._pretraining_validation_state = _empty_pretraining_validation_state()
        self.optimizer.zero_grad(set_to_none=True)

    def training_state_dict(self) -> Dict[str, Any]:
        """State owned by the trainer rather than the deployable model."""

        return {
            "schema_version": 3,
            "micro_step": self.micro_step,
            "ema_schedule_start_step": self.ema_schedule_start_step,
            "ema_schedule_total_steps": self.ema_schedule_total_steps,
            "pooled_history": {
                name: values.detach().cpu()
                for name, values in self._pooled_history.items()
            },
            "pretraining_validation": deepcopy(self._pretraining_validation_state),
        }

    def load_training_state_dict(self, state: Optional[Mapping[str, Any]]) -> None:
        if state is None:
            self._pooled_history.clear()
            self._latest_pooled_batch = None
            self._pretraining_validation_state = _empty_pretraining_validation_state()
            return
        schema_version = int(state.get("schema_version", -1))
        if schema_version not in {1, 2, 3}:
            raise RuntimeError("unsupported trainer checkpoint schema")
        micro_step = int(state.get("micro_step", -1))
        if micro_step < 0 or micro_step % self.gradient_accumulation_steps != 0:
            raise RuntimeError("trainer checkpoint is not at an optimizer boundary")
        raw_history = state.get("pooled_history")
        if not isinstance(raw_history, Mapping):
            raise RuntimeError("trainer checkpoint has no pooled history")
        restored: Dict[str, Tensor] = {}
        for raw_name, raw_values in raw_history.items():
            name = str(raw_name)
            if not isinstance(raw_values, Tensor):
                raise RuntimeError("trainer pooled history must contain tensors")
            if (
                raw_values.ndim != 2
                or raw_values.shape[-1] != self.config.model.pooled_dim
            ):
                raise RuntimeError("trainer pooled history has an incompatible shape")
            if raw_values.shape[0] > self.config.training.effective_global_batch_size:
                raise RuntimeError(
                    "trainer pooled history exceeds its configured capacity"
                )
            if not bool(torch.isfinite(raw_values).all()):
                raise RuntimeError("trainer pooled history contains non-finite values")
            restored[name] = raw_values.detach().to(self.device)
        self.micro_step = micro_step
        if schema_version >= 3:
            ema_schedule_start_step = int(state.get("ema_schedule_start_step", -1))
            ema_schedule_total_steps = int(state.get("ema_schedule_total_steps", 0))
            if ema_schedule_start_step < 0 or ema_schedule_total_steps < 1:
                raise RuntimeError("trainer checkpoint has an invalid EMA schedule")
            self.ema_schedule_start_step = ema_schedule_start_step
            self.ema_schedule_total_steps = ema_schedule_total_steps
        self._pooled_history = restored
        self._latest_pooled_batch = None
        validation_state = (
            state.get("pretraining_validation") if schema_version >= 2 else None
        )
        if validation_state is None:
            self._pretraining_validation_state = _empty_pretraining_validation_state()
        elif not isinstance(validation_state, Mapping):
            raise RuntimeError("trainer validation state must be a mapping")
        else:
            best_step = validation_state.get("best_step")
            best_validation = validation_state.get("best_validation")
            checks = int(validation_state.get("checks_without_improvement", -1))
            validation_checks = int(validation_state.get("validation_checks", -1))
            last_step = validation_state.get("last_step")
            if best_step is not None:
                best_step = int(best_step)
            if last_step is not None:
                last_step = int(last_step)
            if best_validation is not None:
                if (
                    not isinstance(best_validation, Mapping)
                    or "total" not in best_validation
                ):
                    raise RuntimeError("trainer validation state has invalid metrics")
                best_validation = {
                    str(name): float(value) for name, value in best_validation.items()
                }
            if checks < 0 or validation_checks < 0:
                raise RuntimeError("trainer validation counters must be non-negative")
            self._pretraining_validation_state = {
                "best_step": best_step,
                "best_validation": best_validation,
                "checks_without_improvement": checks,
                "validation_checks": validation_checks,
                "last_step": last_step,
            }

    def reset_pretraining_validation_state(self) -> None:
        """Start a new checkpoint-selection series after its metric changes."""

        self._pretraining_validation_state = _empty_pretraining_validation_state()

    def _pooled_anti_collapse_batch(self, current: Tensor, *, name: str) -> Tensor:
        """Combine current cross-rank features with a detached rolling history."""

        detached = current.detach()
        world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )
        rank = dist.get_rank() if world_size > 1 else 0
        if world_size > 1:
            gathered = [torch.empty_like(detached) for _ in range(world_size)]
            dist.all_gather(gathered, detached)
            gathered[rank] = current
            current_global = torch.cat(gathered, dim=0)
            detached_global = torch.cat([value.detach() for value in gathered], dim=0)
        else:
            current_global = current
            detached_global = detached

        capacity = self.config.training.effective_global_batch_size
        history_capacity = max(0, capacity - current_global.shape[0])
        history = self._pooled_history.get(name)
        if history is None or history_capacity == 0:
            selected_history = current.new_empty((0, current.shape[-1]))
        else:
            selected_history = history[-history_capacity:].to(current.device)
        combined = torch.cat((selected_history.detach(), current_global), dim=0)
        updated = torch.cat((selected_history.detach(), detached_global), dim=0)
        self._pooled_history[name] = updated[-capacity:].detach()
        self._latest_pooled_batch = combined.detach()
        return combined

    @property
    def student_encoder(self):
        if isinstance(self.model, DistributedDataParallel):
            return self.model.module.encoder
        return self.model.encoder

    def reset_streaming_state(self) -> None:
        self.student_state = None
        self.teacher_state = None
        self._stream_recording_ids = None
        self._stream_last_times = None

    def _guard_streaming_boundaries(self, batch: Any) -> None:
        if not self.config.training.carry_streaming_state:
            return

        def field(name: str):
            return (
                batch.get(name)
                if isinstance(batch, dict)
                else getattr(batch, name, None)
            )

        dataset_ids = field("dataset_ids")
        subject_ids = field("canonical_subject_ids") or field("subject_ids")
        recording_ids = field("canonical_recording_ids") or field("recording_ids")
        if dataset_ids is None or subject_ids is None or recording_ids is None:
            raise ValueError(
                "state carry requires dataset, canonical subject and recording IDs"
            )
        recording_ids = tuple(
            zip(tuple(dataset_ids), tuple(subject_ids), tuple(recording_ids))
        )
        should_reset = (
            self._stream_recording_ids is not None
            and recording_ids != self._stream_recording_ids
        )
        timestamps = (
            batch.get("timestamps")
            if isinstance(batch, dict)
            else getattr(batch, "timestamps", None)
        )
        time_mask = (
            batch.get("time_mask")
            if isinstance(batch, dict)
            else getattr(batch, "time_mask", None)
        )
        if timestamps is None or time_mask is None:
            raise ValueError(
                "state carry requires recording-relative timestamps and time_mask"
            )
        starts, ends, steps = [], [], []
        for index in range(timestamps.shape[0]):
            values = timestamps[index, time_mask[index]]
            if values.numel() < 2:
                raise ValueError("state-carry chunks need at least two timestamps")
            starts.append(values[0])
            ends.append(values[-1])
            steps.append((values[1:] - values[:-1]).median())
        starts_tensor = torch.stack(starts)
        ends_tensor = torch.stack(ends)
        steps_tensor = torch.stack(steps)
        if (
            not should_reset
            and self._stream_last_times is not None
            and not bool(
                (
                    (starts_tensor - self._stream_last_times - steps_tensor).abs()
                    <= 2.0 * steps_tensor.abs().clamp_min(1e-8)
                ).all()
            )
        ):
            should_reset = True
        if should_reset:
            self.student_state = None
            self.teacher_state = None
        self._stream_recording_ids = recording_ids
        self._stream_last_times = ends_tensor.detach()

    @staticmethod
    def _guard_unlabeled_pretraining_batch(batch: Any) -> None:
        """Fail closed if downstream answers are attached to an SSL batch."""

        prohibited_exact = {
            "target",
            "targets",
            "label",
            "labels",
            "class_id",
            "class_label",
            "task_target",
            "task_id",
            "diagnosis",
            "phenotype",
            "outcome",
            "score",
            "y",
        }
        prohibited_fragments = (
            "label",
            "target",
            "diagnos",
            "phenotype",
            "outcome",
            "annotation",
            "sleep_stage",
            "seizure_class",
        )

        def answer_keys(value: Any) -> set[str]:
            if not isinstance(value, Mapping):
                return set()
            found: set[str] = set()
            for raw_key, child in value.items():
                key = str(raw_key).lower()
                if key in prohibited_exact or any(
                    fragment in key for fragment in prohibited_fragments
                ):
                    found.add(key)
                found.update(answer_keys(child))
            return found

        if isinstance(batch, dict):
            leaked = sorted(answer_keys(batch))
            metadata = batch.get("metadata", ())
        else:
            leaked = [name for name in prohibited_exact if hasattr(batch, name)]
            metadata = getattr(batch, "metadata", ())
        if leaked:
            raise ValueError(
                "pretraining batches must be label-free; prohibited fields: "
                + ", ".join(sorted(leaked))
            )
        for item in metadata or ():
            if not isinstance(item, Mapping):
                continue
            leaked = sorted(answer_keys(item))
            split = str(item.get("split", "")).lower()
            if leaked or (
                split and split not in {"pretrain_train", "pretrain_validation"}
            ):
                raise ValueError(
                    "pretraining metadata contains a target/test-only field"
                )

    @staticmethod
    def _triplet_batches(batch: Any) -> tuple[Any, Any, Any]:
        names = ("full64", "subset32", "standard19")
        if isinstance(batch, Mapping):
            missing = [name for name in names if name not in batch]
            if missing:
                raise ValueError(
                    "montage triplet batch is missing branches: " + ", ".join(missing)
                )
            branches = tuple(batch[name] for name in names)
        else:
            try:
                branches = tuple(getattr(batch, name) for name in names)
            except AttributeError as error:
                raise ValueError(
                    "montage_triplet_ssl requires full64/subset32/standard19"
                ) from error

        identity_fields = (
            "canonical_subject_ids",
            "canonical_recording_ids",
            "content_checksums",
        )
        for field_name in identity_fields:
            values = [_batch_field(branch, field_name) for branch in branches]
            available = [value is not None for value in values]
            if any(available) and not all(available):
                raise ValueError(
                    f"montage triplet has incomplete {field_name} provenance"
                )
            if all(available) and not (values[0] == values[1] == values[2]):
                raise ValueError(
                    "montage triplet subject/recording/checksum identities "
                    "must match"
                )
        return branches  # type: ignore[return-value]

    @staticmethod
    def _joint_observability(student, teacher, band: int) -> Tensor:
        observable = torch.minimum(
            student.encoder.observabilities[band],
            teacher.observabilities[band],
        )
        hard_mask = student.encoder.mode_masks[band] & teacher.mode_masks[band]
        return observable * hard_mask.to(observable.dtype)

    @staticmethod
    def _has_effective_support(
        observability: Tensor,
        time_mask: Tensor,
    ) -> bool:
        support = (observability > 0)[:, :, None] & time_mask[:, None, :]
        return bool(support.any())

    def _module_gradient_norm(self, module: nn.Module) -> Tensor:
        squared_norms = [
            parameter.grad.detach().float().square().sum()
            for parameter in module.parameters()
            if parameter.grad is not None
        ]
        if not squared_norms:
            return torch.zeros((), device=self.device)
        return torch.stack(squared_norms).sum().sqrt()

    def _set_wavelet_trainable(self) -> None:
        frozen = not self.config.model.wavelet.learnable or self.config.training.stage in {
            "mechanism",
            "core_ssl",
            "cross_montage_ssl",
            "montage_triplet_ssl",
            "montage_triplet_hard_negative_ssl",
        } or (
            self.config.training.stage in FULL_SSL_STAGES
            and self.global_step < self.config.model.wavelet.initial_freeze_steps
        )
        self.student_encoder.wavelet.freeze_lifting(frozen)

    @torch.no_grad()
    def _set_hpd_fusion_weight(self) -> None:
        if self.config.training.stage not in FULL_SSL_STAGES:
            return
        student_hpd = self.student_encoder.hpd_module
        teacher_hpd = self.teacher.model.hpd_module
        if student_hpd is None or teacher_hpd is None:
            raise ValueError("full SSL requires student and teacher HPD modules")
        configured_warmup = self.config.loss.hpd_fusion_warmup_steps
        warmup_steps = (
            self.config.loss.hpd_warmup_steps
            if configured_warmup is None
            else configured_warmup
        )
        weight = 1.0 if warmup_steps <= 0 else min(self.global_step / warmup_steps, 1.0)
        student_hpd.fusion_weight.fill_(weight)
        teacher_hpd.fusion_weight.fill_(weight)

    @staticmethod
    def _resize_mask(mask: Tensor, length: int) -> Tensor:
        return (
            F.interpolate(mask.float().unsqueeze(1), size=length, mode="nearest")
            .squeeze(1)
            .bool()
        )

    def _latent_loss(
        self,
        student,
        teacher,
        raw_masked_time: Tensor,
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        losses = []
        band_losses: Dict[int, list[Tensor]] = {}
        envelope_scale_losses: Dict[float, list[Tensor]] = {}
        source = self.config.loss.latent_target_source
        targets = {
            "normalized": teacher.fast_latents,
            "pre_norm": teacher.pre_norm_fast_latents,
            "scalp_envelope": teacher.scalp_bands,
        }[source]
        for band, target in enumerate(targets):
            dt = teacher.wavelet.time_steps[band]
            shared_observability = self._joint_observability(student, teacher, band)
            valid_time = (
                student.encoder.band_time_masks[band] & teacher.band_time_masks[band]
            )
            masked_time = self._resize_mask(raw_masked_time, target.shape[-1])
            for horizon in self.config.loss.latent_horizons_seconds:
                key = f"b{band}_h{str(float(horizon)).replace('.', 'p')}"
                prediction = student.latent_predictions[key]
                shift = int(round(float(horizon) / float(dt.detach().median().cpu())))
                if shift <= 0:
                    comparison_mask = valid_time & masked_time
                    if not self._has_effective_support(
                        shared_observability,
                        comparison_mask,
                    ):
                        continue
                    if source == "scalp_envelope":
                        scale_losses = []
                        envelope_scales = (
                            self.config.loss.latent_envelope_scales_seconds
                            or [self.config.loss.latent_envelope_seconds]
                        )
                        for envelope_seconds in envelope_scales:
                            window_steps = max(
                                1,
                                round(
                                    envelope_seconds / float(dt.detach().median().cpu())
                                ),
                            )
                            scale_loss = local_band_energy_prediction_loss(
                                prediction,
                                target.detach(),
                                window_steps=window_steps,
                                observability=shared_observability,
                                time_mask=comparison_mask,
                                smoothing_time_mask=valid_time,
                                epsilon=self.config.loss.epsilon,
                            )
                            scale_losses.append(scale_loss)
                            envelope_scale_losses.setdefault(
                                float(envelope_seconds), []
                            ).append(scale_loss)
                        loss = torch.stack(scale_losses).mean()
                    else:
                        loss = complex_latent_prediction_loss(
                            prediction,
                            target.detach(),
                            observability=shared_observability,
                            time_mask=comparison_mask,
                            normalization_scope=(
                                self.config.loss.latent_normalization_scope
                            ),
                            phase_invariant=self.config.loss.latent_phase_invariant,
                            epsilon=self.config.loss.epsilon,
                        )
                    losses.append(loss)
                    band_losses.setdefault(band, []).append(loss)
                elif prediction.shape[-1] > shift:
                    comparison_mask = (
                        valid_time[:, :-shift]
                        & valid_time[:, shift:]
                        & masked_time[:, shift:]
                    )
                    if not self._has_effective_support(
                        shared_observability,
                        comparison_mask,
                    ):
                        continue
                    if source == "scalp_envelope":
                        scale_losses = []
                        envelope_scales = (
                            self.config.loss.latent_envelope_scales_seconds
                            or [self.config.loss.latent_envelope_seconds]
                        )
                        for envelope_seconds in envelope_scales:
                            window_steps = max(
                                1,
                                round(
                                    envelope_seconds / float(dt.detach().median().cpu())
                                ),
                            )
                            scale_loss = local_band_energy_prediction_loss(
                                prediction[..., :-shift],
                                target[..., shift:].detach(),
                                window_steps=window_steps,
                                observability=shared_observability,
                                time_mask=comparison_mask,
                                smoothing_time_mask=(
                                    valid_time[:, :-shift] & valid_time[:, shift:]
                                ),
                                epsilon=self.config.loss.epsilon,
                            )
                            scale_losses.append(scale_loss)
                            envelope_scale_losses.setdefault(
                                float(envelope_seconds), []
                            ).append(scale_loss)
                        loss = torch.stack(scale_losses).mean()
                    else:
                        loss = complex_latent_prediction_loss(
                            prediction[..., :-shift],
                            target[..., shift:].detach(),
                            observability=shared_observability,
                            time_mask=comparison_mask,
                            normalization_scope=(
                                self.config.loss.latent_normalization_scope
                            ),
                            phase_invariant=self.config.loss.latent_phase_invariant,
                            epsilon=self.config.loss.epsilon,
                        )
                    losses.append(loss)
                    band_losses.setdefault(band, []).append(loss)
        if not losses:
            raise ValueError(
                "no leakage-safe masked latent targets are available in this batch"
            )
        details = {
            f"latent_b{band}": torch.stack(values).mean().detach()
            for band, values in band_losses.items()
        }
        details.update(
            {
                "latent_envelope_"
                + str(scale).replace(".", "p")
                + "s": torch.stack(values).mean().detach()
                for scale, values in envelope_scale_losses.items()
            }
        )
        return torch.stack(losses).mean(), details

    def _analytic_loss(
        self,
        student,
        teacher,
        raw_masked_time: Tensor,
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        losses, amplitudes, phases = [], [], []
        for band, (prediction, target) in enumerate(
            zip(student.analytic_predictions, teacher.scalp_bands)
        ):
            mask = self._resize_mask(raw_masked_time, target.shape[-1])
            shared_observability = self._joint_observability(student, teacher, band)
            valid = (
                student.encoder.band_time_masks[band]
                & teacher.band_time_masks[band]
                & mask
            )
            if not self._has_effective_support(
                shared_observability,
                valid,
            ):
                continue
            loss, details = analytic_coefficient_loss(
                prediction,
                target,
                observability=shared_observability,
                time_mask=valid,
                phase_weight=(
                    0.0
                    if band == len(teacher.scalp_bands) - 1
                    else self.config.loss.phase_weight
                ),
                epsilon=self.config.loss.epsilon,
            )
            losses.append(loss)
            amplitudes.append(details["analytic_amplitude"])
            phases.append(details["analytic_phase"])
        if not losses:
            raise ValueError(
                "no leakage-safe masked analytic targets are available in this batch"
            )
        return torch.stack(losses).mean(), {
            "analytic_amplitude": torch.stack(amplitudes).mean(),
            "analytic_phase": torch.stack(phases).mean(),
        }

    def _view_loss(
        self,
        student,
        teacher,
        *,
        history_name: str = "default",
    ) -> tuple[Tensor, Dict[str, Tensor]]:
        losses = []
        for band, (first, second) in enumerate(
            zip(student.encoder.fast_latents, teacher.fast_latents)
        ):
            shared_observability = self._joint_observability(student, teacher, band)
            valid_time = (
                student.encoder.band_time_masks[band] & teacher.band_time_masks[band]
            )
            if not self._has_effective_support(
                shared_observability,
                valid_time,
            ):
                continue
            loss, _ = view_consistency_loss(
                first,
                second.detach(),
                shared_observability=shared_observability,
                time_mask=valid_time,
                variance_floor=self.config.loss.variance_floor,
                covariance_weight=self.config.loss.covariance_weight,
                epsilon=self.config.loss.epsilon,
            )
            losses.append(loss)
        if not losses:
            raise ValueError(
                "no jointly observable student/teacher support is available"
            )
        pooled_batch = self._pooled_anti_collapse_batch(
            student.encoder.pooled,
            name=history_name,
        )
        # Only the current local micro-batch carries gradients; the rolling
        # history and other DDP ranks are detached.  Compensate their dilution
        # so the variance/covariance terms retain micro-batch-mean strength
        # before the outer gradient-accumulation scaling is applied.
        anti_collapse_gradient_scale = (
            pooled_batch.shape[0] / student.encoder.pooled.shape[0]
        )
        pooled_loss, pooled_details = pooled_view_consistency_loss(
            student.encoder.pooled,
            teacher.pooled,
            anti_collapse_batch=pooled_batch,
            anti_collapse_gradient_scale=anti_collapse_gradient_scale,
            variance_floor=self.config.loss.variance_floor,
            covariance_weight=self.config.loss.covariance_weight,
            epsilon=self.config.loss.epsilon,
            return_details=True,
        )
        pooled_details["view_pooled_statistics_samples"] = pooled_batch.new_tensor(
            pooled_batch.shape[0]
        )
        pooled_details["view_pooled_gradient_scale"] = pooled_batch.new_tensor(
            anti_collapse_gradient_scale
        )
        if self.config.training.stage == "cross_montage_ssl":
            contrastive_loss, contrastive_details = (
                pooled_cross_montage_contrastive_loss(
                    student.encoder.pooled,
                    teacher.pooled,
                )
            )
            pooled_loss = pooled_loss + contrastive_loss
            pooled_details.update(contrastive_details)
        pooled_weight = self.config.loss.pooled_view_weight
        total = (torch.stack(losses).sum() + pooled_weight * pooled_loss) / (
            len(losses) + pooled_weight
        )
        return total, pooled_details

    def _hpd_target_masks(
        self,
        raw_masked_time: Tensor,
        student,
        teacher,
    ) -> list[Tensor]:
        """Require an entire HPD update block to be hidden from the student."""

        masks = []
        if teacher.hpd is None:
            return masks
        for band_index, target_band in enumerate(teacher.hpd.bands):
            band_mask = self._resize_mask(
                raw_masked_time,
                teacher.scalp_bands[band_index].shape[-1],
            )
            band_valid = (
                student.encoder.band_time_masks[band_index]
                & teacher.band_time_masks[band_index]
            )
            rank = target_band.covariance.shape[-1]
            jointly_observable = (
                student.encoder.mode_masks[band_index][:, :rank]
                & teacher.mode_masks[band_index][:, :rank]
            ).all(dim=1)
            block_masks = []
            start = 0
            for end_index in target_band.sample_indices.tolist():
                end = int(end_index) + 1
                hidden = band_mask[:, start:end].all(dim=-1)
                valid = band_valid[:, start:end].all(dim=-1)
                block_masks.append(hidden & valid & jointly_observable)
                start = end
            masks.append(torch.stack(block_masks, dim=1))
        return masks

    def _all_losses(self, batch: Any) -> tuple[Dict[str, Tensor], Any, Any]:
        if self.config.training.stage in MONTAGE_TRIPLET_STAGES:
            return self._all_triplet_losses(batch)
        views = self.views(batch)
        use_state = self.config.training.carry_streaming_state
        student_state = self.student_state if use_state else None
        teacher_state = self.teacher_state if use_state else None
        student = self.model(views.student, state=student_state)
        teacher = self.teacher(views.teacher, state=teacher_state)

        raw_losses: Dict[str, Tensor] = {}
        raw_losses["latent"], latent_details = self._latent_loss(
            student,
            teacher,
            views.masked_time,
        )
        raw_losses["analytic"], analytic_details = self._analytic_loss(
            student, teacher, views.masked_time
        )
        raw_losses["view"], view_details = self._view_loss(student, teacher)
        analytic_details.update(view_details)
        analytic_details.update(latent_details)

        recording_windows = self.config.training.pretraining_windows_per_record
        recording_objective_enabled = (
            self.config.loss.recording_context_weight > 0
            or self.config.loss.recording_event_weight > 0
        )
        if recording_objective_enabled:
            recording_ids = getattr(batch, "canonical_recording_ids", None)
            if recording_ids is not None:
                if len(recording_ids) != student.encoder.pooled.shape[0]:
                    raise ValueError(
                        "recording IDs must align with pretraining features"
                    )
                for start in range(0, len(recording_ids), recording_windows):
                    group = recording_ids[start : start + recording_windows]
                    if len(group) != recording_windows or len(set(group)) != 1:
                        raise ValueError(
                            "recording-context batches must contain contiguous "
                            "complete recording bags"
                        )
        if self.config.loss.recording_context_weight > 0:
            component_weight = (
                self.config.loss.recording_context_mean_weight
                + self.config.loss.recording_context_centered_weight
                + self.config.loss.recording_context_variability_weight
            )
            recording_context = student.encoder.pooled.sum() * 0.0
            recording_details: Dict[str, Tensor] = {}
            if component_weight > 0:
                distribution_loss, distribution_details = (
                    recording_context_distribution_loss(
                        student.encoder.pooled,
                        teacher.pooled,
                        windows_per_record=recording_windows,
                        mean_weight=self.config.loss.recording_context_mean_weight,
                        centered_weight=(
                            self.config.loss.recording_context_centered_weight
                        ),
                        variability_weight=(
                            self.config.loss.recording_context_variability_weight
                        ),
                        epsilon=self.config.loss.epsilon,
                    )
                )
                recording_context = recording_context + distribution_loss
                recording_details.update(distribution_details)
            contrastive_weight = self.config.loss.recording_context_contrastive_weight
            if contrastive_weight > 0:
                queue_name = "recording_context_teacher_keys"
                negative_queue = self._pooled_history.get(queue_name)
                contrastive_loss, contrastive_details, teacher_keys = (
                    recording_context_contrastive_loss(
                        student.encoder.pooled,
                        teacher.pooled,
                        windows_per_record=recording_windows,
                        negative_queue=negative_queue,
                        temperature=self.config.loss.recording_context_temperature,
                    )
                )
                recording_context = (
                    recording_context + contrastive_weight * contrastive_loss
                )
                recording_details.update(contrastive_details)
                queued = (
                    teacher_keys
                    if negative_queue is None
                    else torch.cat((negative_queue, teacher_keys), dim=0)
                )
                self._pooled_history[queue_name] = queued[
                    -self.config.training.effective_global_batch_size :
                ].detach()
            raw_losses["recording_context"] = recording_context
            analytic_details.update(recording_details)
        else:
            raw_losses["recording_context"] = raw_losses["latent"] * 0.0

        if self.config.loss.recording_event_weight > 0:
            event_losses = []
            event_details: Dict[str, list[Tensor]] = {}
            for band, (prediction, target) in enumerate(
                zip(student.analytic_predictions, teacher.scalp_bands)
            ):
                shared_observability = self._joint_observability(student, teacher, band)
                valid = (
                    student.encoder.band_time_masks[band]
                    & teacher.band_time_masks[band]
                    & self._resize_mask(views.masked_time, target.shape[-1])
                )
                if not self._has_effective_support(shared_observability, valid):
                    continue
                event_loss_function = (
                    recording_mode_event_statistics_loss
                    if self.config.loss.recording_event_spatial_modewise
                    else recording_event_statistics_loss
                )
                event_kwargs: Dict[str, Any] = {}
                if self.config.loss.recording_event_spatial_modewise:
                    event_kwargs = {
                        "window_weight": (
                            self.config.loss.recording_event_window_weight
                        ),
                        "descriptor_weights": (
                            self.config.loss.recording_event_sustained_weight,
                            self.config.loss.recording_event_dispersion_weight,
                            self.config.loss.recording_event_upper_tail_weight,
                        ),
                    }
                event_loss, details = event_loss_function(
                    prediction,
                    target,
                    observability=shared_observability,
                    time_mask=valid,
                    windows_per_record=recording_windows,
                    mean_weight=self.config.loss.recording_event_mean_weight,
                    variability_weight=(
                        self.config.loss.recording_event_variability_weight
                    ),
                    tail_threshold_std=(
                        self.config.loss.recording_event_tail_threshold_std
                    ),
                    tail_temperature=(
                        self.config.loss.recording_event_tail_temperature
                    ),
                    epsilon=self.config.loss.epsilon,
                    **event_kwargs,
                )
                event_losses.append(event_loss)
                for name, value in details.items():
                    event_details.setdefault(name, []).append(value)
                analytic_details[f"recording_event_b{band}"] = event_loss.detach()
            if not event_losses:
                raise ValueError(
                    "no leakage-safe masked recording event targets are available"
                )
            raw_losses["recording_event"] = torch.stack(event_losses).mean()
            analytic_details.update(
                {
                    name: torch.stack(values).mean()
                    for name, values in event_details.items()
                }
            )
        else:
            raw_losses["recording_event"] = raw_losses["latent"] * 0.0

        if self.config.loss.physiology_weight > 0:
            physiology, physiology_details = continuous_physiology_prediction_loss(
                student.encoder.pooled,
                teacher.scalp_bands,
                observabilities=teacher.observabilities,
                time_masks=teacher.band_time_masks,
                tail_threshold_std=(self.config.loss.physiology_tail_threshold_std),
                tail_temperature=self.config.loss.physiology_tail_temperature,
                epsilon=self.config.loss.epsilon,
            )
            raw_losses["physiology"] = physiology
            analytic_details.update(physiology_details)
        else:
            raw_losses["physiology"] = raw_losses["latent"] * 0.0

        if self.config.loss.cross_band_weight > 0:
            cross_band_observabilities = [
                self._joint_observability(student, teacher, band)
                for band in range(len(teacher.scalp_bands))
            ]
            cross_band_masks = [
                student.encoder.band_time_masks[band]
                & teacher.band_time_masks[band]
                & self._resize_mask(views.masked_time, target.shape[-1])
                for band, target in enumerate(teacher.scalp_bands)
            ]
            cross_band, cross_band_details = masked_cross_band_profile_loss(
                student.encoder.pre_norm_fast_latents,
                teacher.scalp_bands,
                observabilities=cross_band_observabilities,
                time_masks=cross_band_masks,
                power_weight=self.config.loss.cross_band_power_weight,
                variability_weight=(self.config.loss.cross_band_variability_weight),
                event_weight=self.config.loss.cross_band_event_weight,
                tail_threshold_std=(self.config.loss.cross_band_tail_threshold_std),
                tail_temperature=self.config.loss.cross_band_tail_temperature,
                epsilon=self.config.loss.epsilon,
            )
            raw_losses["cross_band"] = cross_band
            analytic_details.update(cross_band_details)
        else:
            raw_losses["cross_band"] = raw_losses["latent"] * 0.0

        if student.encoder.hpd is not None and teacher.hpd is not None:
            hpd_target_masks = self._hpd_target_masks(
                views.masked_time,
                student,
                teacher,
            )
            target_counts = [mask.sum() for mask in hpd_target_masks]
            analytic_details["hpd_target_blocks"] = torch.stack(target_counts).sum()
            for band_index, count in enumerate(target_counts):
                analytic_details[f"hpd_target_blocks_b{band_index}"] = count
            raw_losses["hpd"] = hpd_geometry_prediction_loss(
                student.hpd_predictions,
                teacher.hpd.bands,
                horizons_seconds=self.config.model.hpd.prediction_horizons_seconds,
                update_rate_hz=self.config.model.hpd.update_rate_hz,
                target_masks=hpd_target_masks,
                epsilon=self.config.loss.epsilon,
            )
            raw_losses["hpd_fast"] = hpd_tangent_prediction_loss(
                student.fast_hpd_predictions,
                teacher.hpd.bands,
                horizons_seconds=self.config.model.hpd.prediction_horizons_seconds,
                update_rate_hz=self.config.model.hpd.update_rate_hz,
                target_masks=hpd_target_masks,
                epsilon=self.config.loss.epsilon,
            )
        else:
            raw_losses["hpd"] = raw_losses["latent"] * 0.0
            raw_losses["hpd_fast"] = raw_losses["latent"] * 0.0

        if self.config.loss.equivariance_weight > 0:
            shifted_batch, delta = self.views.make_time_shifted_view(views.teacher)
            shifted = self.student_encoder(
                shifted_batch,
                compute_hpd=False,
            )
            shared = [
                torch.minimum(first, second)
                for first, second in zip(
                    shifted.observabilities, teacher.observabilities
                )
            ]
            raw_losses["equivariance"] = time_shift_phase_equivariance_loss(
                teacher.ungated_fast_latents,
                shifted.ungated_fast_latents,
                shift_seconds=delta,
                time_steps=teacher.wavelet.time_steps,
                center_frequencies_hz=teacher.wavelet.center_frequencies_hz,
                observabilities=shared,
                original_time_masks=teacher.band_time_masks,
                shifted_time_masks=shifted.band_time_masks,
                epsilon=self.config.loss.epsilon,
            )
        else:
            raw_losses["equivariance"] = raw_losses["latent"] * 0.0

        if use_state:
            self.student_state = student.encoder.state.detach()
            self.teacher_state = teacher.state.detach()
        return raw_losses, student, analytic_details

    @staticmethod
    def _average_details(*details: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        common = set(details[0])
        for values in details[1:]:
            common.intersection_update(values)
        return {
            name: torch.stack([values[name] for values in details]).mean()
            for name in common
        }

    def _all_triplet_losses(
        self,
        batch: Any,
    ) -> tuple[Dict[str, Tensor], Any, Dict[str, Tensor]]:
        full64, subset32, standard19 = self._triplet_batches(batch)
        subset32_views = self.views(subset32)
        standard19_views = self.views(standard19)
        teacher = self.teacher(self.views.make_teacher_view(full64))
        subset32_student = self.model(subset32_views.student)
        standard19_student = self.model(standard19_views.student)

        subset32_latent, subset32_latent_details = self._latent_loss(
            subset32_student,
            teacher,
            subset32_views.masked_time,
        )
        standard19_latent, standard19_latent_details = self._latent_loss(
            standard19_student,
            teacher,
            standard19_views.masked_time,
        )
        latent_losses = (subset32_latent, standard19_latent)
        subset32_analytic, subset32_analytic_details = self._analytic_loss(
            subset32_student,
            teacher,
            subset32_views.masked_time,
        )
        standard19_analytic, standard19_analytic_details = self._analytic_loss(
            standard19_student,
            teacher,
            standard19_views.masked_time,
        )
        subset32_view, subset32_view_details = self._view_loss(
            subset32_student,
            teacher,
            history_name="subset32",
        )
        standard19_view, standard19_view_details = self._view_loss(
            standard19_student,
            teacher,
            history_name="standard19",
        )
        subset32_cross, subset32_cross_details = pooled_cross_montage_contrastive_loss(
            subset32_student.encoder.pooled,
            teacher.pooled,
        )
        standard19_cross, standard19_cross_details = (
            pooled_cross_montage_contrastive_loss(
                standard19_student.encoder.pooled,
                teacher.pooled,
            )
        )

        zero = latent_losses[0] * 0.0
        hpd_details: Dict[str, Tensor] = {}
        if self.config.training.stage == "montage_triplet_full_ssl":
            if teacher.hpd is None:
                raise ValueError("triplet full SSL requires an HPD teacher")
            branch_hpd_losses = []
            branch_fast_hpd_losses = []
            for name, student, views in (
                ("subset32", subset32_student, subset32_views),
                ("standard19", standard19_student, standard19_views),
            ):
                if student.encoder.hpd is None:
                    raise ValueError("triplet full SSL requires HPD student outputs")
                target_masks = self._hpd_target_masks(
                    views.masked_time,
                    student,
                    teacher,
                )
                target_count = torch.stack([mask.sum() for mask in target_masks]).sum()
                branch_loss = hpd_geometry_prediction_loss(
                    student.hpd_predictions,
                    teacher.hpd.bands,
                    horizons_seconds=(
                        self.config.model.hpd.prediction_horizons_seconds
                    ),
                    update_rate_hz=self.config.model.hpd.update_rate_hz,
                    target_masks=target_masks,
                    epsilon=self.config.loss.epsilon,
                )
                branch_hpd_losses.append(branch_loss)
                fast_branch_loss = hpd_tangent_prediction_loss(
                    student.fast_hpd_predictions,
                    teacher.hpd.bands,
                    horizons_seconds=(
                        self.config.model.hpd.prediction_horizons_seconds
                    ),
                    update_rate_hz=self.config.model.hpd.update_rate_hz,
                    target_masks=target_masks,
                    epsilon=self.config.loss.epsilon,
                )
                branch_fast_hpd_losses.append(fast_branch_loss)
                hpd_details[f"hpd_{name}"] = branch_loss.detach()
                hpd_details[f"hpd_fast_{name}"] = fast_branch_loss.detach()
                hpd_details[f"hpd_target_blocks_{name}"] = target_count
            hpd_loss = torch.stack(branch_hpd_losses).mean()
            fast_hpd_loss = torch.stack(branch_fast_hpd_losses).mean()
        else:
            hpd_loss = zero
            fast_hpd_loss = zero
        raw_losses = {
            "latent": torch.stack(latent_losses).mean(),
            "analytic": torch.stack((subset32_analytic, standard19_analytic)).mean(),
            "view": torch.stack((subset32_view, standard19_view)).mean(),
            "cross_montage": torch.stack((subset32_cross, standard19_cross)).mean(),
            "hpd": hpd_loss,
            "hpd_fast": fast_hpd_loss,
            "equivariance": zero,
        }
        details = self._average_details(
            subset32_analytic_details,
            standard19_analytic_details,
        )
        details.update(
            self._average_details(
                subset32_latent_details,
                standard19_latent_details,
            )
        )
        details.update(
            self._average_details(
                subset32_view_details,
                standard19_view_details,
            )
        )
        details.update(hpd_details)
        details.update(
            {
                "cross_montage_subset32": subset32_cross.detach(),
                "cross_montage_standard19": standard19_cross.detach(),
                "cross_montage_top1_subset32": subset32_cross_details[
                    "view_pooled_contrastive_top1"
                ],
                "cross_montage_top1_standard19": standard19_cross_details[
                    "view_pooled_contrastive_top1"
                ],
            }
        )
        return raw_losses, standard19_student, details

    def train_step(self, batch: Any) -> TrainStepResult:
        self.model.train()
        self.teacher.eval()
        self._set_wavelet_trainable()
        self._set_hpd_fusion_weight()
        checked_batches = (
            self._triplet_batches(batch)
            if self.config.training.stage in MONTAGE_TRIPLET_STAGES
            else (batch,)
        )
        for checked_batch in checked_batches:
            self._guard_unlabeled_pretraining_batch(checked_batch)
            _guard_partition_membership(
                checked_batch,
                self.data_provenance,
                partition="pretrain_train",
                require_provenance=(
                    self.config.data.strict_leakage_checks
                    and not self.allow_unprovenanced_synthetic
                ),
            )
        batch = (
            batch.to(self.device, non_blocking=True)
            if hasattr(batch, "to") and not isinstance(batch, dict)
            else move_to_device(batch, self.device)
        )
        self._guard_streaming_boundaries(
            self._triplet_batches(batch)[0]
            if self.config.training.stage in MONTAGE_TRIPLET_STAGES
            else batch
        )

        will_update = (self.micro_step + 1) % self.gradient_accumulation_steps == 0
        synchronization = (
            self.model.no_sync()
            if isinstance(self.model, DistributedDataParallel) and not will_update
            else nullcontext()
        )
        should_log_diagnostics = (
            will_update
            and (self.global_step + 1) % self.config.runtime.log_every_steps == 0
        )
        with synchronization:
            with autocast_context(self.device, self.config.runtime.precision):
                raw_losses, student_output, analytic_details = self._all_losses(batch)
                composed = self.composer(raw_losses, step=self.global_step)
                scaled_loss = composed["total"] / self.gradient_accumulation_steps
            diagnostic_values = None
            if should_log_diagnostics:
                diagnostic_values = collect_encoder_diagnostics(
                    self.student_encoder,
                    student_output.encoder,
                    pooled_batch=self._latest_pooled_batch,
                )
            if not bool(torch.isfinite(scaled_loss)):
                raise FloatingPointError("Non-finite pretraining loss; optimizer was not updated")
            self.scaler.scale(scaled_loss).backward()
        self.micro_step += 1
        optimizer_updated = False
        gradient_details: Dict[str, Tensor] = {}
        if will_update:
            self.scaler.unscale_(self.optimizer)
            if should_log_diagnostics:
                base_model = (
                    self.model.module
                    if isinstance(self.model, DistributedDataParallel)
                    else self.model
                )
                gradient_details["gradient/latent_predictor"] = (
                    self._module_gradient_norm(base_model.latent_predictor)
                )
                gradient_details["gradient/hpd_predictor"] = self._module_gradient_norm(
                    base_model.hpd_predictor
                )
                if base_model.fast_hpd_predictor is not None:
                    gradient_details["gradient/fast_hpd_predictor"] = (
                        self._module_gradient_norm(base_model.fast_hpd_predictor)
                    )
                if base_model.encoder.hpd_module is not None:
                    gradient_details["gradient/hpd_slow_encoder"] = (
                        self._module_gradient_norm(base_model.encoder.hpd_module)
                    )
            total_gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.optimizer.gradient_clip_norm,
                error_if_nonfinite=not self.scaler.is_enabled(),
            )
            if should_log_diagnostics:
                gradient_details["gradient/total_preclip"] = total_gradient_norm
            previous_scale = float(self.scaler.get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            current_scale = float(self.scaler.get_scale())
            overflow_skipped_step = (
                self.scaler.is_enabled() and current_scale < previous_scale
            )
            self.optimizer.zero_grad(set_to_none=True)
            if not overflow_skipped_step:
                self.scheduler.step()
                ema_step = max(0, self.global_step - self.ema_schedule_start_step)
                momentum = cosine_ema_momentum(
                    ema_step,
                    self.ema_schedule_total_steps,
                    self.config.training.ema_momentum_start,
                    self.config.training.ema_momentum_end,
                )
                self.teacher.update(self.student_encoder, momentum=momentum)
                self.global_step += 1
                optimizer_updated = True

        metrics = {
            name: float(distributed_mean(value.detach().float()).cpu())
            for name, value in composed.items()
        }
        metrics.update(
            {
                name: float(distributed_mean(value.detach().float()).cpu())
                for name, value in analytic_details.items()
            }
        )
        metrics.update(
            {
                name: float(distributed_mean(value.detach().float()).cpu())
                for name, value in gradient_details.items()
            }
        )
        if diagnostic_values is not None:
            metrics.update(
                {
                    name: float(distributed_mean(value.float()).cpu())
                    for name, value in diagnostic_values.items()
                }
            )
        if self.student_encoder.hpd_module is not None:
            metrics["hpd_fusion_weight"] = float(
                self.student_encoder.hpd_module.fusion_weight.item()
            )
        if self.device.type == "cuda":
            metrics["memory/max_allocated_gb"] = (
                torch.cuda.max_memory_allocated(self.device) / 1024**3
            )
            metrics["memory/max_reserved_gb"] = (
                torch.cuda.max_memory_reserved(self.device) / 1024**3
            )
        metrics["learning_rate"] = self.optimizer.param_groups[0]["lr"]
        return TrainStepResult(
            composed["total"].detach(),
            metrics,
            optimizer_updated,
        )

"""Physically legal teacher/student views for EEG self-supervision."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Mapping
import math
import random

import torch
from torch import Tensor
import torch.nn.functional as F

from Utils.config import AugmentationConfig


def _to_mapping(batch: Any) -> dict[str, Any]:
    if isinstance(batch, Mapping):
        return dict(batch)
    if is_dataclass(batch):
        return asdict(batch)
    raise TypeError("batch must be a mapping or dataclass")


def _clone_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@dataclass
class AugmentedViews:
    teacher: dict[str, Any]
    student: dict[str, Any]
    masked_time: Tensor
    corrupted_time: Tensor
    dropped_channels: Tensor


class EEGViewGenerator:
    def __init__(self, config: AugmentationConfig):
        self.config = config

    @staticmethod
    def _sampling_rates(batch: Mapping[str, Any]) -> Tensor:
        rates = batch.get("sampling_rates_hz")
        timestamps = batch.get("timestamps")
        time_mask = batch.get("time_mask")

        def infer() -> Tensor:
            if timestamps is None or timestamps.shape[-1] < 2:
                raise ValueError("augmentations require sampling rate or timestamps")
            inferred = []
            for index in range(timestamps.shape[0]):
                values = timestamps[index]
                if time_mask is not None:
                    values = values[time_mask[index]]
                if values.numel() < 2:
                    raise ValueError("at least two valid timestamps are required")
                inferred.append((values[1:] - values[:-1]).median().reciprocal())
            return torch.stack(inferred)

        if rates is None:
            return infer()
        rates = rates.clone()
        if not bool(torch.isfinite(rates).all()):
            inferred = infer()
            rates = torch.where(torch.isfinite(rates), rates, inferred)
        return rates

    def _time_masks(self, batch: Mapping[str, Any]) -> Tensor:
        signal = batch["signal"]
        batch_size, _, steps = signal.shape
        valid_time = batch.get("core_mask")
        if valid_time is None:
            valid_time = batch.get(
                "time_mask",
                torch.ones(
                    batch_size,
                    steps,
                    dtype=torch.bool,
                    device=signal.device,
                ),
            )
        rates = self._sampling_rates(batch)
        masked = torch.zeros_like(valid_time)

        for batch_index in range(batch_size):
            valid_indices = torch.where(valid_time[batch_index])[0]
            valid_length = int(valid_indices.numel())
            if valid_length < 2:
                raise ValueError(
                    "masked pretraining requires at least two core samples "
                    "(one target and one student-visible support sample)"
                )
            ratio = random.uniform(
                self.config.time_mask_ratio_min,
                self.config.time_mask_ratio_max,
            )
            target = min(
                valid_length - 1,
                max(1, int(round(valid_length * ratio))),
            )
            attempts = 0
            while int(masked[batch_index].sum().item()) < target and attempts < 100:
                seconds = random.choice(self.config.time_mask_span_seconds)
                length = max(1, int(round(seconds * float(rates[batch_index]))))
                remaining = target - int(masked[batch_index].sum().item())
                length = min(length, valid_length, remaining)
                start_max = max(0, valid_length - length)
                offset = random.randint(0, start_max) if start_max else 0
                selected = valid_indices[offset : offset + length]
                masked[batch_index, selected] = True
                attempts += 1
            masked[batch_index] &= valid_time[batch_index]
        return masked

    def _channel_dropout(self, batch: Mapping[str, Any]) -> Tensor:
        signal = batch["signal"]
        valid = batch.get(
            "channel_mask",
            torch.ones(
                signal.shape[:2], dtype=torch.bool, device=signal.device
            ),
        )
        positions = batch.get("channel_positions")
        dropped = torch.zeros_like(valid)

        for batch_index in range(signal.shape[0]):
            indices = torch.where(valid[batch_index])[0]
            if indices.numel() <= 2:
                continue
            ratio = random.uniform(
                self.config.channel_drop_ratio_min,
                self.config.channel_drop_ratio_max,
            )
            requested = int(round(indices.numel() * ratio))
            if requested <= 0:
                continue
            count = min(indices.numel() - 2, requested)
            if (
                self.config.spatial_cluster_dropout
                and positions is not None
                and torch.isfinite(positions[batch_index, indices]).all()
            ):
                center = indices[
                    torch.randint(indices.numel(), (1,), device=indices.device)
                ]
                distance = (
                    positions[batch_index, indices]
                    - positions[batch_index, center]
                ).square().sum(-1)
                selected = indices[distance.argsort()[:count]]
            else:
                permutation = torch.randperm(indices.numel(), device=indices.device)
                selected = indices[permutation[:count]]
            dropped[batch_index, selected] = True
        return dropped

    def _dilate_mask(
        self,
        mask: Tensor,
        valid_time: Tensor,
        sampling_rates_hz: Tensor,
    ) -> Tensor:
        """Add a no-peeking guard around raw targets before time-frequency analysis."""

        seconds = float(self.config.post_transform_mask_guard_seconds)
        if seconds <= 0:
            return mask & valid_time
        dilated = torch.zeros_like(mask)
        for batch_index in range(mask.shape[0]):
            radius = int(
                round(seconds * float(sampling_rates_hz[batch_index].detach().cpu()))
            )
            if radius <= 0:
                dilated[batch_index] = mask[batch_index]
                continue
            values = F.max_pool1d(
                mask[batch_index].float().view(1, 1, -1),
                kernel_size=2 * radius + 1,
                stride=1,
                padding=radius,
            )
            dilated[batch_index] = values.view(-1).bool()
        return dilated & valid_time

    @staticmethod
    def _restore_visible_core_support(
        masked_time: Tensor,
        corrupted_time: Tensor,
        core_time: Tensor,
        observation_mask: Tensor,
        channel_mask: Tensor,
    ) -> Tensor:
        """Minimally shrink a guard that erased every visible core sample."""

        restored = corrupted_time.clone()
        observed_time = (
            observation_mask & channel_mask[:, :, None]
        ).any(dim=1)
        for batch_index in range(masked_time.shape[0]):
            visible_core = (
                core_time[batch_index]
                & observed_time[batch_index]
                & ~restored[batch_index]
            )
            if bool(visible_core.any()):
                continue
            candidates = (
                core_time[batch_index]
                & observed_time[batch_index]
                & ~masked_time[batch_index]
            )
            candidate_indices = torch.where(candidates)[0]
            if candidate_indices.numel() == 0:
                raise ValueError(
                    "post-transform mask guard leaves no student-visible "
                    "unmasked core support; use a longer core, reduce the mask "
                    "ratio/guard, or provide a valid retained channel"
                )
            masked_indices = torch.where(masked_time[batch_index])[0]
            if masked_indices.numel() == 0:
                support_index = candidate_indices[0]
            else:
                distance = (
                    candidate_indices[:, None] - masked_indices[None, :]
                ).abs().amin(dim=1)
                support_index = candidate_indices[distance.argmax()]
            restored[batch_index, support_index] = False
        return restored

    @staticmethod
    def _visible_robust_scale(signal: Tensor, visible: Tensor) -> Tensor:
        """Per-example scale computed only from values exposed to the student."""

        scales = []
        for batch_index in range(signal.shape[0]):
            values = signal[batch_index].abs()[visible[batch_index]]
            if values.numel() == 0:
                raise ValueError("student view has no visible EEG values")
            scale = values.median()
            scales.append(scale.clamp_min(torch.finfo(signal.dtype).eps))
        return torch.stack(scales)

    def _random_rereference(
        self,
        signal: Tensor,
        channel_mask: Tensor,
        already_differential: Tensor | None = None,
    ) -> Tensor:
        output = signal.clone()
        for batch_index in range(signal.shape[0]):
            if (
                already_differential is not None
                and bool(already_differential[batch_index])
            ):
                continue
            if random.random() > self.config.random_rereference_probability:
                continue
            valid = torch.where(channel_mask[batch_index])[0]
            if valid.numel() == 0:
                continue
            reference_index = int(valid[
                torch.randint(valid.numel(), (1,), device=valid.device)
            ].item())
            output[batch_index] = (
                output[batch_index]
                - output[batch_index, reference_index : reference_index + 1]
            )
        return output

    def make_teacher_view(self, batch: Any) -> dict[str, Any]:
        """Prepare an uncorrupted teacher view without sampling augmentations."""

        teacher = _clone_batch(_to_mapping(batch))
        signal = teacher["signal"]
        valid_time = teacher.get(
            "time_mask",
            torch.ones(
                signal.shape[0],
                signal.shape[-1],
                dtype=torch.bool,
                device=signal.device,
            ),
        )
        channel_mask = teacher.get(
            "channel_mask",
            torch.ones(
                signal.shape[:2], dtype=torch.bool, device=signal.device
            ),
        )
        observation_mask = teacher.get(
            "observation_mask",
            channel_mask[:, :, None] & valid_time[:, None, :],
        )
        core_time = teacher.get("core_mask", valid_time)
        teacher["acquisition_observation_mask"] = observation_mask.clone()
        teacher["amplitude_scales"] = self._visible_robust_scale(
            signal,
            observation_mask
            & channel_mask[:, :, None]
            & core_time[:, None, :],
        )
        return teacher

    def __call__(self, batch: Any) -> AugmentedViews:
        original = _to_mapping(batch)
        teacher = self.make_teacher_view(original)
        student = _clone_batch(original)
        signal = student["signal"]
        masked_time = self._time_masks(student)
        dropped = self._channel_dropout(student)
        valid_time = student.get(
            "time_mask",
            torch.ones(
                signal.shape[0],
                signal.shape[-1],
                dtype=torch.bool,
                device=signal.device,
            ),
        )
        rates = self._sampling_rates(student)
        corrupted_time = self._dilate_mask(masked_time, valid_time, rates)

        original_channel_mask = student.get(
            "channel_mask",
            torch.ones(
                signal.shape[:2], dtype=torch.bool, device=signal.device
            ),
        )
        student_channel_mask = original_channel_mask & ~dropped
        original_observation_mask = student.get(
            "observation_mask",
            original_channel_mask[:, :, None] & valid_time[:, None, :],
        )
        student["acquisition_observation_mask"] = original_observation_mask.clone()
        core_time = student.get("core_mask", valid_time)
        corrupted_time = self._restore_visible_core_support(
            masked_time,
            corrupted_time,
            core_time,
            original_observation_mask,
            student_channel_mask,
        )
        visible = (
            original_observation_mask
            & student_channel_mask[:, :, None]
            & valid_time[:, None, :]
            & core_time[:, None, :]
            & ~corrupted_time[:, None, :]
        )
        robust_scale = self._visible_robust_scale(signal, visible)
        corrupted = self._random_rereference(
            signal,
            student_channel_mask,
            already_differential=student.get("already_differential"),
        )

        gain = 1.0 + self.config.gain_jitter_std * torch.randn(
            signal.shape[0], 1, 1, device=signal.device
        )
        noise = torch.randn_like(signal) * (
            self.config.sensor_noise_std * robust_scale[:, None, None]
        )
        corrupted = gain * corrupted + noise
        corrupted = corrupted.masked_fill(corrupted_time[:, None, :], 0.0)
        corrupted = corrupted.masked_fill(dropped[:, :, None], 0.0)

        student["signal"] = corrupted
        student["channel_mask"] = student_channel_mask
        student["amplitude_scales"] = robust_scale
        if "observation_mask" in student:
            student["observation_mask"] = (
                student["observation_mask"]
                & student_channel_mask[:, :, None]
                & ~corrupted_time[:, None, :]
            )
        student["pretraining_masked_time"] = masked_time
        student["pretraining_corruption_time"] = corrupted_time
        student["pretraining_dropped_channels"] = dropped
        return AugmentedViews(
            teacher,
            student,
            masked_time,
            corrupted_time,
            dropped,
        )

    def make_time_shifted_view(
        self,
        batch: Any,
        shift_seconds: float | None = None,
    ) -> tuple[dict[str, Any], Tensor]:
        shifted = _clone_batch(_to_mapping(batch))
        signal = shifted["signal"]
        rates = self._sampling_rates(shifted)
        seconds = (
            self.config.time_shift_seconds
            if shift_seconds is None
            else shift_seconds
        )
        if not math.isfinite(float(seconds)) or float(seconds) <= 0:
            raise ValueError("time shift must be a finite positive duration")
        if not bool(torch.isfinite(rates).all()) or bool((rates <= 0).any()):
            raise ValueError("time shift requires finite positive sampling rates")
        shifts = torch.round(rates * seconds).long().clamp_min(1)
        if bool((shifts >= signal.shape[-1]).any()):
            raise ValueError("time shift must leave at least one input sample")
        if not bool((shifts == shifts[0]).all()):
            raise ValueError(
                "time-shift equivariance requires one common integer sample "
                "shift per batch; bucket examples by sampling rate"
            )

        def delay(value: Tensor) -> Tensor:
            if value.shape[0] != signal.shape[0] or value.shape[-1] != signal.shape[-1]:
                raise ValueError("shifted time tensors must match batch and time axes")
            output = torch.zeros_like(value)
            for batch_index, amount in enumerate(shifts.tolist()):
                output[batch_index, ..., amount:] = value[
                    batch_index, ..., :-amount
                ]
            return output

        original_time_mask = shifted.get(
            "time_mask",
            torch.ones(
                signal.shape[0],
                signal.shape[-1],
                dtype=torch.bool,
                device=signal.device,
            ),
        )
        shifted["signal"] = delay(signal)
        shifted["time_mask"] = delay(original_time_mask)
        for name in (
            "core_mask",
            "pretraining_masked_time",
            "pretraining_corruption_time",
        ):
            if name in shifted:
                shifted[name] = delay(shifted[name]) & shifted["time_mask"]
        for name in ("observation_mask", "acquisition_observation_mask"):
            if name in shifted:
                shifted[name] = (
                    delay(shifted[name]) & shifted["time_mask"][:, None, :]
                )
        if "core_mask" in shifted and bool(
            (~shifted["core_mask"].any(dim=1)).any()
        ):
            raise ValueError("time shift removes the entire core region")
        delta = shifts.to(dtype=torch.float32) / rates
        return shifted, delta

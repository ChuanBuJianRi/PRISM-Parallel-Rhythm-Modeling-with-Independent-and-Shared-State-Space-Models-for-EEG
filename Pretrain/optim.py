"""Optimizer and warm-up/cosine schedule construction."""

from __future__ import annotations

import math
from typing import Iterable

from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR


def parameter_groups(
    model: nn.Module,
    weight_decay: float,
    wavelet_learning_rate_scale: float,
) -> list[dict]:
    regular, no_decay, wavelet = [], [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "wavelet" in name or "lifting" in name:
            wavelet.append(parameter)
        elif parameter.ndim < 2 or name.endswith("bias"):
            no_decay.append(parameter)
        else:
            regular.append(parameter)
    return [
        {"params": regular, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
        {
            "params": wavelet,
            "weight_decay": weight_decay,
            "lr_scale": wavelet_learning_rate_scale,
        },
    ]


def build_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    wavelet_learning_rate_scale: float,
) -> Optimizer:
    groups = parameter_groups(
        model,
        weight_decay=weight_decay,
        wavelet_learning_rate_scale=wavelet_learning_rate_scale,
    )
    for group in groups:
        group["lr"] = learning_rate * group.get("lr_scale", 1.0)
    return AdamW(groups, lr=learning_rate, betas=betas)


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_fraction: float,
    min_learning_rate_ratio: float,
) -> LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_fraction))

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_learning_rate_ratio + (1.0 - min_learning_rate_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=multiplier)

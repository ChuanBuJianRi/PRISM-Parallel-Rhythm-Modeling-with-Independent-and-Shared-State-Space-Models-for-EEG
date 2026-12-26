"""Exponential-moving-average teacher used by continuous latent prediction."""

from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn


class EMATeacher(nn.Module):
    def __init__(self, student: nn.Module):
        super().__init__()
        self.model = deepcopy(student)
        self.model.requires_grad_(False)
        self.model.eval()

    @torch.no_grad()
    def update(self, student: nn.Module, momentum: float) -> None:
        student_parameters = dict(student.named_parameters())
        for name, teacher_parameter in self.model.named_parameters():
            teacher_parameter.lerp_(student_parameters[name].detach(), 1.0 - momentum)

        student_buffers = dict(student.named_buffers())
        for name, teacher_buffer in self.model.named_buffers():
            if name in student_buffers:
                teacher_buffer.copy_(student_buffers[name].detach())

    def train(self, mode: bool = True) -> "EMATeacher":
        # The teacher is always an evaluation-only stop-gradient target.
        super().train(False)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def cosine_ema_momentum(
    step: int,
    total_steps: int,
    start: float,
    end: float,
) -> float:
    if total_steps <= 1:
        return end
    progress = min(max(step / (total_steps - 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 - torch.cos(torch.tensor(progress * torch.pi))).item()
    return start + (end - start) * cosine

from __future__ import annotations

from contextlib import nullcontext

import torch


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Complex FFT/eigendecomposition support on MPS varies by PyTorch release.
    # CPU is the safer automatic fallback; MPS can still be requested explicitly.
    return torch.device("cpu")


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32" or device.type == "cpu":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def move_to_device(value, device: torch.device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value

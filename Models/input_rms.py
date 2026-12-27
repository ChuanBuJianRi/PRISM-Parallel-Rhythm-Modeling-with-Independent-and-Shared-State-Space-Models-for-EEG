"""Optional input scaling for the 200 Hz, two-second EEGMMIDB rhythm pilot."""

import torch

INPUT_NORMS = ("raw", "rms", "rms_log", "raw_log")


def normalize_input(batch: dict, mode: str) -> dict:
    """Scale the already referenced, masked prefix once per example.

    Only this pilot has complete, unpadded time windows. Excluded Fourier
    coefficients have already been removed and fully hidden channels have
    false channel_mask. The encoder logs amplitude_scales exactly once.
    """
    if mode == "raw":
        return batch
    if mode not in INPUT_NORMS:
        raise ValueError(f"Unknown input normalization {mode!r}")
    x = batch["signal"]
    if x.ndim != 3 or x.shape[-1] != 400 or not x.is_floating_point():
        raise ValueError("Expected two seconds of real EEG at 200 Hz")
    visible = batch.get("channel_mask")
    if visible is None:
        power = x.square().mean((1, 2))
    else:
        if visible.shape != x.shape[:2] or visible.dtype != torch.bool:
            raise ValueError("Expected boolean channel_mask matching EEG")
        counts = visible.sum(1)
        if (counts == 0).any():
            raise ValueError("At least one visible channel is required for RMS normalization")
        x = x.masked_fill(~visible[..., None], 0.)
        power = x.square().sum((1, 2)) / (counts * x.size(-1))
    scale = (power + 1e-8).sqrt()
    signal = x if mode == "raw_log" else x / scale[:, None, None]
    # log(1) suppresses the existing amplitude feature in the RMS-only control.
    amplitude = torch.ones_like(scale) if mode == "rms" else scale
    return {**batch, "signal": signal, "amplitude_scales": amplitude}

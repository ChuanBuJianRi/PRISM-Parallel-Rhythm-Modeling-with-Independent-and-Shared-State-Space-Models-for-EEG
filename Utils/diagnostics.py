"""Numerical diagnostics tied to the proposal's falsifiable claims."""

from __future__ import annotations

from typing import Dict
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from Models.encoder import PRISMEncoderOutput, PRISMEEGEncoder
from Models.ssm import DiagonalCTSSM


@torch.no_grad()
def collect_encoder_diagnostics(
    encoder: PRISMEEGEncoder,
    output: PRISMEncoderOutput,
    *,
    pooled_batch: Tensor | None = None,
) -> Dict[str, Tensor]:
    metrics: Dict[str, Tensor] = {}
    reconstruction = encoder.wavelet.reconstruct(output.wavelet)
    numerator = (reconstruction - output.reference_signal).square().mean()
    denominator = output.reference_signal.square().mean().clamp_min(1e-12)
    metrics["diagnostic/pr_relative_mse"] = numerator / denominator

    band_energies = torch.stack(
        [band.abs().square().mean() for band in output.scalp_bands]
    )
    normalized_energy = band_energies / band_energies.sum().clamp_min(1e-12)
    metrics["diagnostic/max_band_energy_fraction"] = normalized_energy.max()
    metrics["diagnostic/min_observability"] = torch.stack(
        [value.mean() for value in output.observabilities]
    ).min()

    pole_real, pole_hz = [], []
    for module in encoder.modules():
        if isinstance(module, DiagonalCTSSM):
            poles = module.poles()
            pole_real.append(poles.real.max())
            pole_hz.append(poles.imag.abs().max() / (2.0 * math.pi))
    metrics["diagnostic/max_pole_real"] = torch.stack(pole_real).max()
    metrics["diagnostic/max_nominal_pole_hz"] = torch.stack(pole_hz).max()

    pooled = output.pooled if pooled_batch is None else pooled_batch
    if pooled.ndim != 2 or pooled.shape[-1] != output.pooled.shape[-1]:
        raise ValueError("diagnostic pooled batch has an incompatible shape")
    pooled = pooled.float()
    centered = pooled - pooled.mean(dim=0, keepdim=True)
    metrics["diagnostic/pooled_feature_std_mean"] = pooled.std(
        dim=0, unbiased=False
    ).mean()
    metrics["diagnostic/pooled_centered_relative_energy"] = (
        centered.norm() / pooled.norm().clamp_min(1e-12)
    )
    if pooled.shape[0] > 1:
        normalized = F.normalize(pooled, dim=-1)
        similarities = normalized @ normalized.transpose(0, 1)
        off_diagonal = ~torch.eye(
            pooled.shape[0], dtype=torch.bool, device=pooled.device
        )
        metrics["diagnostic/pooled_offdiag_cosine"] = similarities[
            off_diagonal
        ].mean()
        singular_values = torch.linalg.svdvals(centered)
        probabilities = singular_values / singular_values.sum().clamp_min(1e-12)
        entropy = -(
            probabilities * probabilities.clamp_min(1e-12).log()
        ).sum()
        metrics["diagnostic/pooled_effective_rank"] = entropy.exp()
    else:
        metrics["diagnostic/pooled_offdiag_cosine"] = pooled.new_tensor(1.0)
        metrics["diagnostic/pooled_effective_rank"] = pooled.new_tensor(1.0)

    if output.hpd is not None:
        eigenvalues = torch.cat(
            [
                torch.linalg.eigvalsh(band.covariance).flatten()
                for band in output.hpd.bands
            ]
        )
        metrics["diagnostic/hpd_min_eigenvalue"] = eigenvalues.min()
        metrics["diagnostic/hpd_condition_proxy"] = (
            eigenvalues.max() / eigenvalues.min().clamp_min(1e-12)
        )
    return metrics

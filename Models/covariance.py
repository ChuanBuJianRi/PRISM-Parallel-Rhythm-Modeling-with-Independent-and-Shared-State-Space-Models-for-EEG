"""Differentiable spatial second moments of pre-normalization EEG features."""
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint


class _SymmetricLog(torch.autograd.Function):
    """Matrix log on symmetric positive-definite inputs, including repeated roots."""

    @staticmethod
    def forward(ctx, matrix):
        values, vectors = torch.linalg.eigh(matrix)
        # Protect the known lower bound from floating-point roundoff.
        values = values.clamp_min(0.1)
        ctx.save_for_backward(values, vectors)
        return (vectors * values.log().unsqueeze(-2)) @ vectors.mT

    @staticmethod
    def backward(ctx, grad):
        values, vectors = ctx.saved_tensors
        # The log divided difference tends to 1/x at a repeated eigenvalue.
        # Differentiating eigenvectors individually would divide by zero here.
        a, b = values.unsqueeze(-1), values.unsqueeze(-2)
        gap = (a - b).abs()
        low = torch.minimum(a, b)
        ratio = torch.log1p(gap / low) / torch.where(gap > 0, gap, 1.0)
        divided = torch.where(gap > 0, ratio, low.reciprocal())
        local = vectors.mT @ (0.5 * (grad + grad.mT)) @ vectors
        result = vectors @ (divided * local) @ vectors.mT
        return 0.5 * (result + result.mT)


def _projected_moment(samples: Tensor, grid: Tensor) -> Tensor:
    projected = grid @ samples
    return projected @ projected.mT


def _spatial_moment(z: Tensor, grid: Tensor) -> Tensor:
    # Project before summing outer products. Forming the mode Gram matrix
    # first can suffer catastrophic cancellation in the grid's null space.
    # Stacking real and imaginary columns computes Re(Y Y*) with real GEMMs.
    if z.is_complex():
        z = torch.view_as_real(z.resolve_conj())
    samples = z.flatten(2)
    # Bound the temporary projection to about 1M entries per chunk. Replay
    # long projections during backward rather than saving all of them.
    chunk = max(1, 2**20 // (samples.size(0) * len(grid)))
    if samples.size(-1) <= chunk:
        return _projected_moment(samples, grid)
    gram = 0
    for part in samples.split(chunk, dim=-1):
        if torch.is_grad_enabled() and (part.requires_grad or grid.requires_grad):
            moment = checkpoint(_projected_moment, part, grid, use_reentrant=False)
        else:
            moment = _projected_moment(part, grid)
        gram = gram + moment
    return gram


def spatial_log_covariance(
    latents: Sequence[Tensor],
    masks: Sequence[Tensor],
    basis: Tensor,
    *,
    strict: bool = False,
) -> Tensor:
    """Return concatenated upper triangles of the bandwise spatial matrix logs.

    Each latent has shape [batch, modes, width, time], with its own boolean
    [batch, time] support. The real [electrodes, modes] basis defines a common
    readout grid regardless of the acquisition montage. Empty support in one
    band gives a zero block for that example, or raises in strict probe mode.
    """
    if not latents or len(latents) != len(masks):
        raise ValueError("Expected one time mask per band and at least one band")
    if (basis.ndim != 2 or len(basis) < 2 or not basis.size(1)
            or not basis.is_floating_point() or not torch.isfinite(basis).all()):
        raise ValueError("Expected a finite real reference basis [electrodes, modes]")
    if latents[0].ndim != 4 or not latents[0].size(0):
        raise ValueError("Expected band latents [batch, modes, width, time]")
    batch = latents[0].size(0)
    dtype = torch.float64 if latents[0].dtype in (torch.complex128, torch.float64) else torch.float32
    grams, supports = [], []
    with torch.autocast(device_type=basis.device.type, enabled=False):
        for z, mask in zip(latents, masks, strict=True):
            if (z.ndim != 4 or z.shape[:2] != (batch, basis.size(1)) or not z.size(2)
                    or z.device != basis.device or z.dtype != latents[0].dtype
                    or not (z.is_floating_point() or z.is_complex())):
                raise ValueError("Band latents must match in batch, modes, dtype and device")
            if (mask.dtype != torch.bool or mask.shape != (batch, z.size(-1))
                    or mask.device != z.device):
                raise ValueError("Expected a boolean band mask [batch, time] on the latent device")
            count = mask.sum(-1)
            width = z.size(2)
            supports.append(count > 0)
            if z.dtype in (torch.float16, torch.bfloat16, torch.complex32):
                z = z.cfloat() if z.is_complex() else z.float()
            z = z.masked_fill(~mask[:, None, None, :], 0)
            gram = _spatial_moment(z, basis.to(dtype=dtype))
            grams.append(gram / (count.clamp_min(1) * width)[:, None, None])

        valid = torch.stack(supports, dim=1)
        if strict and not valid.all():
            raise ValueError("Every band needs at least one valid core sample")
        cov = torch.stack(grams, dim=1).double()
        if not torch.isfinite(cov).all():
            raise ValueError("Non-finite covariance on the valid core")
        cov = 0.5 * (cov + cov.mT)
        scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)
        # Shrinking toward identity keeps the log defined on low-rank bands.
        eye = torch.eye(len(basis), device=basis.device, dtype=cov.dtype)
        shrunk = 0.9 * (cov / scale[..., None, None]) + 0.1 * eye
        log_cov = _SymmetricLog.apply(shrunk)
        row, col = torch.triu_indices(len(basis), len(basis), device=basis.device)
        result = log_cov[..., row, col].masked_fill(~valid[..., None], 0)
        return result.flatten(1).to(dtype)

"""Offline spatial covariance readout for a fixed PRISM encoder and reference grid.

Use the same coordinate convention, grid and encoder for every split. Assign
subjects to splits before fitting. Only pass training rows to fit().
"""

from collections.abc import Mapping

import torch
from torch import Tensor

from Models import PRISMEEGEncoder, PRISMEncoderOutput


@torch.no_grad()
def fast_cov_features(out: PRISMEncoderOutput, basis: Tensor) -> Tensor:
    """Return upper-triangular log-covariances, concatenated in wavelet order.

    The reference basis is encoder.scalp_basis(xyz), shaped [electrodes, modes].
    Band masks exclude context, padding and times below the encoder's minimum
    observed-channel fraction. Reject windows with no valid time in any band.
    Masking the readout cannot undo the effect of padding on the earlier FFT.
    Use equal-length unpadded windows when comparing recording protocols.
    """
    if basis.ndim != 2 or len(basis) < 2 or not torch.isfinite(basis).all():
        raise ValueError("Expected a finite reference basis [electrodes, modes]")
    rows, cols = torch.triu_indices(len(basis), len(basis), device=basis.device)
    features = []
    for z, mask in zip(out.pre_norm_fast_latents, out.band_time_masks, strict=True):
        if z.ndim != 4 or z.shape[1] != basis.shape[1] or z.device != basis.device:
            raise ValueError("Reference basis must match the latent modes and device")
        if mask.dtype != torch.bool or mask.shape != (len(z), z.shape[-1]):
            raise ValueError("Expected a boolean band mask [batch, time]")
        count = mask.sum(-1)
        if (count == 0).any():
            raise ValueError("Every band needs at least one valid core sample")
        # Flatten feature and time axes, leaving scalp modes as the spatial axis.
        z = z.masked_fill(~mask[:, None, None, :], 0)
        y = basis.to(z.dtype) @ z.flatten(2)
        cov = (y @ y.mH).real / (count * z.size(2))[:, None, None]
        if not torch.isfinite(cov).all():
            raise ValueError("Non-finite covariance on the valid core")
        # Normalize trace to the channel count, then shrink 10% toward identity.
        scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)
        values, vectors = torch.linalg.eigh((cov / scale[:, None, None]).double())
        log_values = (0.9 * values.clamp_min(0) + 0.1).log()
        log_cov = (vectors * log_values[:, None, :]) @ vectors.mT
        features.append(log_cov[:, rows, cols])
    return torch.cat(features, dim=1)


class SpatialProbe:
    """Extract fixed-grid features and fit a binary ridge readout offline.

    Example:
        probe = SpatialProbe(encoder.eval(), xyz)
        train_x = torch.cat([probe.transform(batch) for batch in train_batches])
        probe.fit(train_x, train_y)
        scores = probe.decision_function(probe.transform(test_batch))

    Scores above zero predict class 1. The encoder must remain fixed throughout.
    """

    @torch.no_grad()
    def __init__(self, encoder: PRISMEEGEncoder, xyz: Tensor):
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2
                or not torch.isfinite(xyz).all() or (xyz.norm(dim=1) <= 1e-6).any()):
            raise ValueError("Expected a fixed grid of finite nonzero positions [electrodes, 3]")
        self.encoder = encoder
        self.basis = encoder.scalp_basis(xyz.to(encoder.scalp_basis.eigenvalues))
        self.coef = None

    @torch.no_grad()
    def transform(self, batch) -> Tensor:
        """Encode clean windows with the encoder in eval mode, without gradients."""
        if self.encoder.training:
            raise ValueError("Call encoder.eval() before extracting features")
        for key in ("pretraining_corruption_time", "pretraining_masked_time"):
            mask = batch.get(key) if isinstance(batch, Mapping) else getattr(batch, key, None)
            if mask is not None and mask.any():
                raise ValueError("Provide clean evaluation windows without pretraining masks")
        return fast_cov_features(self.encoder(batch), self.basis)

    @torch.no_grad()
    def fit(self, x: Tensor, y: Tensor):
        """Fit using training features only. Choose primal or dual by matrix size."""
        if x.ndim != 2 or x.shape[1] == 0 or not torch.isfinite(x).all():
            raise ValueError("Expected finite training features [samples, features]")
        if y.shape != (len(x),) or not ((y == 0) | (y == 1)).all() or y.unique().numel() != 2:
            raise ValueError("Training labels must include both classes 0 and 1")
        x = x.double()
        mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
        a = (x - mean) / std
        t = y.to(a) * 2 - 1
        t -= t.mean()
        n, d = a.shape
        penalty = 0.1 * n * torch.eye(min(n, d), dtype=a.dtype, device=a.device)
        if d <= n:
            coef = torch.linalg.solve(a.T @ a + penalty, a.T @ t)
        else:
            coef = a.T @ torch.linalg.solve(a @ a.T + penalty, t)
        self.mean, self.std, self.coef = mean, std, coef
        return self

    @torch.no_grad()
    def decision_function(self, x: Tensor) -> Tensor:
        """Score with the training statistics and coefficients, without refitting."""
        if self.coef is None:
            raise RuntimeError("Call fit before scoring")
        if x.ndim != 2 or x.shape[1] != len(self.coef) or not torch.isfinite(x).all():
            raise ValueError("Expected finite features matching the fitted dimension")
        return ((x.to(self.coef) - self.mean) / self.std) @ self.coef


@torch.no_grad()
def main(argv=None):
    """Fit on audited training windows and report both held-out partitions."""
    import argparse
    import json
    from pathlib import Path

    from Datasets.leakage import assert_checkpoint_disjoint_from_downstream_holdouts
    from Downstream.finetune_evaluator import add_data_arguments, classification_metrics
    from Downstream.finetune_trainer import load_checkpoint, make_loader, open_split, training_classes
    from Models.encoder import standard19_positions
    from Utils.runtime import resolve_device
    from Utils.seed import seed_everything

    parser = argparse.ArgumentParser(description="Fit a frozen, binary spatial covariance probe")
    add_data_arguments(parser)
    # Processing one window at a time avoids FFT padding for variable-length halos.
    parser.set_defaults(batch_size=1)
    parser.add_argument("--encoder", type=Path, required=True, help="Pretraining export encoder.pt")
    parser.add_argument("--features", choices=("covariance", "pooled"), default="covariance",
                        help="Fit on the spatial summary or on the full pooled representation")
    args = parser.parse_args(argv)
    seed_everything(2026)
    checkpoint, cfg = load_checkpoint(
        args.encoder, classifier=False, demo=args.demo, dataset_root=args.dataset_root
    )
    train, cert = open_split(args.manifest, "train", cfg, args.demo)
    if checkpoint.get("data_provenance") is not None:
        assert_checkpoint_disjoint_from_downstream_holdouts(checkpoint["data_provenance"], cert)
    classes = training_classes(train)
    if len(classes) != 2:
        raise ValueError("Spatial ridge requires exactly two training classes")
    task = getattr(train, "task_id", None) or train[0].task_id
    device = resolve_device(args.device)
    encoder = PRISMEEGEncoder(cfg.model)
    encoder.load_state_dict(checkpoint["encoder"], strict=True)
    probe = SpatialProbe(encoder.to(device).eval(), standard19_positions())

    def batches(dataset, split):
        for batch, labels in make_loader(dataset, split, task, classes, args):
            out = encoder(batch.to(device))
            if args.features == "pooled":
                features = out.pooled
            elif out.spatial_covariance is None:
                features = fast_cov_features(out, probe.basis)
            else:
                if any(not mask.any(-1).all() for mask in out.band_time_masks):
                    raise ValueError("Every band needs at least one valid core sample")
                features = out.spatial_covariance
            # Keep the training feature matrix and the ridge solve off the accelerator.
            yield features.cpu(), labels

    features, labels = zip(*batches(train, "train"))
    probe.fit(torch.cat(features), torch.cat(labels))
    result = {"protocol": "spatial_ridge", "representation": args.features,
              "demo": args.demo, "task_id": task,
              "classes": classes, "train_windows": len(train), "features": len(probe.coef)}
    del features, labels
    for split, key in (("val", "validation"), ("test", "test")):
        dataset, _ = open_split(args.manifest, split, cfg, args.demo, fingerprint=cert.fingerprint)
        matrix = torch.zeros(2, 2, dtype=torch.long)
        for x, target in batches(dataset, split):
            scores = probe.decision_function(x)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Non-finite spatial probe scores")
            matrix += torch.bincount(2 * target + (scores > 0).long(), minlength=4).reshape(2, 2)
        result[key] = classification_metrics(matrix)
    print(json.dumps(result, allow_nan=False))
    return result


if __name__ == "__main__":
    main()

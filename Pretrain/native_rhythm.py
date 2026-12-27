"""Controlled EEGMMIDB masked future-rhythm pretraining on CPU."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from Datasets.eegmmidb.montages import montage_channel_names
from Models.four_segment import FourSegmentPRISM
from Models.input_rms import INPUT_NORMS, normalize_input
from Preprocessing.native_rhythm import TEST_IDS, TRAIN_IDS, VAL_IDS, _TASKS
from Pretrain.rhythm_mask import GRID_INDEX, MONTAGES, RhythmMask

DEFAULT_MONTAGE = "standard19"


def make_model() -> FourSegmentPRISM:
    return FourSegmentPRISM("ssm", coupled_rhythm=True)


def load(cache: Path, part: str, *, montage: str = DEFAULT_MONTAGE):
    """Check participant and recording identity. Never load imagery labels."""
    ids, tasks = {"train": (TRAIN_IDS, _TASKS), "val": (VAL_IDS, _TASKS[:1]),
                  "test": (TEST_IDS, _TASKS[:1])}[part]
    expected = [(s, r) for task in tasks for s in ids for r in task]
    with np.load(cache / f"{part}.npz", allow_pickle=False) as data:
        if list(zip(data["ids"], data["runs"], strict=True)) != expected:
            raise ValueError(f"Unexpected participants or runs in {part}")
        raw, targets, names = data["x"], data["targets"], data["names"].tolist()
    if (raw.shape != (len(expected), 15, 64, 560) or targets.shape != (len(expected), 15, 3, 6, 2)
            or len(names) != 64 or raw.dtype != np.float32 or targets.dtype != np.float32
            or not np.isfinite(raw).all() or not np.isfinite(targets).all()):
        raise ValueError("Expected finite 64-channel native cache and aligned targets")
    if montage != "full64":
        selected = montage_channel_names(montage, source_channel_names=names)
        raw = raw[:, :, [names.index(k) for k in selected]].copy()
        names = selected
    return torch.from_numpy(raw), torch.from_numpy(targets), names


class Predictor(nn.Module):
    """Use one common 6-site output grid even when the input layout changes."""

    def __init__(self, input_norm: str = "raw"):
        super().__init__()
        if input_norm not in INPUT_NORMS:
            raise ValueError(f"Unknown input normalization {input_norm!r}")
        self.input_norm = input_norm
        self.coef = nn.Parameter(torch.full((2, 2, 12), 0.01))
        # This predictor bypasses the pooled amplitude slot. Share its
        # log-RMS slope across sites, separately by mask type and band.
        self.scale_coef = nn.Parameter(torch.zeros(2, 2)) if input_norm.endswith("_log") else None

    def forward(self, net: FourSegmentPRISM, batch: dict, roles: Tensor):
        batch = normalize_input(batch, self.input_norm)
        hidden = net.encoder(batch).pre_norm_fast_latents
        basis = net.encoder.covariance_basis[GRID_INDEX]
        features = []
        for h in (hidden[3], hidden[2]):  # D4 for alpha, D3 for beta
            projected = basis @ torch.view_as_real(h.resolve_conj()).flatten(2)
            z = projected.reshape(len(h), 6, h.size(2), h.size(3), 2)
            power = z.square().sum(-1).mean(2)
            own = torch.stack([(p.mean(-1) + 1e-8).log() for p in power.tensor_split(4, -1)], -1)
            mirror = own[:, [1, 0, 3, 2, 5, 4]]
            rest = (own.sum(1, keepdim=True) - own - mirror) / 4
            features.append(torch.cat((own, mirror, rest), -1))
        both = torch.einsum("bsfk,rfk->bsfr", torch.stack(features, 2), self.coef)
        if self.scale_coef is not None:
            log_s = batch["amplitude_scales"].log()
            both = both + log_s[:, None, None, None] * self.scale_coef.T
        return torch.where((roles == 0)[..., None], both[..., 0], both[..., 1])


def train_loss(net, head, data, mask, policy, dropout, rng, aug_rng):
    """Center residuals within four trials sharing the same recording and view."""
    x, y, _ = data
    rows = torch.randint(len(x), (4,), generator=rng)
    picks = torch.rand((4, 15), generator=rng).argsort(1)[:, :4]
    slot = torch.randint(3, (4,), generator=rng)
    rotation = torch.randint(3, (4,), generator=rng)
    observed = mask.draw(policy, rotation, dropout, aug_rng)
    raw = x[rows[:, None], picks].flatten(0, 1)
    target = y[rows[:, None], picks, slot[:, None]]
    batch = mask.prefix(raw, slot.repeat_interleave(4), rotation.repeat_interleave(4),
                        observed.repeat_interleave(4, dim=0))
    pred = head(net, batch, mask.roles[rotation].repeat_interleave(4, dim=0))
    residual = pred.reshape_as(target) - target
    centered = residual - residual.mean(1, keepdim=True)
    scored = mask.scored[rotation][:, None].expand_as(target)
    return centered.square()[scored].mean() * (4 / 3)


@torch.no_grad()
def validate(net, head, data, mask, *, per_subject=False):
    """Keep the entire loaded validation layout, applying only the prediction mask."""
    net.eval()
    x, y, _ = data
    target = y[:, :, 0]
    rotations = torch.arange(len(x)) % 3
    pred = []
    for raw, rot in zip(x.flatten(0, 1).split(24), rotations.repeat_interleave(15).split(24), strict=True):
        observed = torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device)
        batch = mask.prefix(raw, torch.zeros_like(rot), rot, observed)
        pred.append(head(net, batch, mask.roles[rot]))
    delta = torch.cat(pred).reshape_as(target) - target
    scored = mask.scored[rotations][:, None]

    def sums(q):
        return ((q - q.mean(1, keepdim=True)).square() * scored).reshape(-1, 45, 6, 2).sum((1, 2, 3))

    r2 = 100 * (1 - sums(delta) / sums(target))
    if not torch.isfinite(r2).all():
        raise ValueError("Non-finite validation R²")
    return r2.double().tolist() if per_subject else r2.double().mean().item()


def fit(cache: Path, output: Path, policy: str = DEFAULT_MONTAGE, seed: int = 7401, steps: int = 320,
        dropout: float | None = None, radius_deg: float = 25.0, validation_montage: str = DEFAULT_MONTAGE,
        input_norm: str = "raw"):
    if dropout is None:
        dropout = 0.15 if policy == "mixed" else 0.0
    if (steps < 1 or not 0 <= dropout < 1 or policy not in (*MONTAGES, "mixed")
            or validation_montage not in MONTAGES or not 0 <= radius_deg <= 30):
        raise ValueError("Invalid steps, dropout, montage policy or radius")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    net, head = make_model(), Predictor(input_norm)
    enc = net.encoder
    train = load(cache, "train", montage="full64" if policy == "mixed" else policy)
    val = load(cache, "val", montage=validation_montage)
    mask, val_mask = RhythmMask(train[2], radius_deg), RhythmMask(val[2])
    opt = torch.optim.AdamW([{"params": enc.wavelet.parameters(), "lr": 6e-4},
                             {"params": enc.fast_backbone.parameters(), "lr": 2e-3},
                             {"params": head.parameters(), "lr": 4e-3}], weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-5)
    rng = torch.Generator().manual_seed(seed + 512)
    aug_rng = torch.Generator().manual_seed(seed + 1497)
    config = dict(seed=seed, policy=policy, steps=steps, dropout=dropout, radius_deg=radius_deg, input_norm=input_norm,
                  validation_montage=validation_montage, coupling_scale=enc.fast_backbone.coupling_scale)
    best, history, losses = -math.inf, [], []
    for step in range(1, steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = train_loss(net, head, train, mask, policy, dropout, rng, aug_rng)
        loss.backward()
        nn.utils.clip_grad_norm_([*enc.parameters(), *head.parameters()], 1., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(loss.item())
        if step in {max(1, steps // 4), max(1, steps // 2), steps}:
            score = validate(net, head, val, val_mask)
            history.append(dict(step=step, loss=float(np.mean(losses)), validation_r2_pct=score))
            losses.clear()
            print(policy, seed, history[-1], flush=True)
            if score > best:
                best, best_step = score, step
                state = dict(**config, step=step, validation=best, encoder=enc.state_dict(),
                             predictor=head.state_dict(), mode="coupled")
                torch.save(state, output / "best.pt.tmp")
                (output / "best.pt.tmp").replace(output / "best.pt")
    report = dict(**config, history=history, best_step=best_step, validation_r2_pct=best)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-norm", choices=INPUT_NORMS, default="raw",
                        help="Normalize each visible input window before wavelet analysis")
    parser.add_argument("--policy", choices=(*MONTAGES, "mixed"), default=DEFAULT_MONTAGE,
                        help="Training layout (default: %(default)s)")
    parser.add_argument("--validation-montage", choices=MONTAGES, default=DEFAULT_MONTAGE,
                        help="Validation layout (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--seed", type=int, default=7401)
    parser.add_argument("--dropout", type=float, help="Default 0.15 for mixed and zero for fixed layouts")
    parser.add_argument("--radius-deg", type=float, default=25.0, help="Training neighborhood radius")
    torch.set_num_threads(1)
    return fit(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()

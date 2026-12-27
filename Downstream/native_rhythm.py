"""Fine-tune a masked rhythm encoder on the fixed EEGMMIDB motor imagery split."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from Datasets.eegmmidb.electrodes import normalize_channel_name, positions_for_channels
from Datasets.eegmmidb.montages import montage_channel_names
from Downstream.four_segment import CHECKS, STEPS, digest, subject_scores, training_order
from Downstream.four_segment_data import _RUNS, _resample
from Models.four_segment import FourSegmentPRISM
from Models.input_rms import INPUT_NORMS
from Preprocessing.native_rhythm import TEST_IDS, TRAIN_IDS, VAL_IDS


def load_split(path, subjects, montage="standard19", names=None):
    """Keep only R04/R08/R12 and the initial two seconds of each 3.5 s trial."""
    with np.load(path, allow_pickle=False) as data:
        source = [normalize_channel_name(s) for s in data["names"]]
        if len(source) != 64 or len(set(source)) != 64:
            raise ValueError("Expected 64 unique EEGMMIDB electrodes")
        if names is None:
            names = montage_channel_names(montage, source_channel_names=source)
        ix = [source.index(n) for n in names]
        ids, runs, y = data["ids"], data["runs"], data["y"]
        if ids.ndim != 1 or runs.shape != ids.shape or y.shape != (len(ids), 15):
            raise ValueError("Misaligned recording metadata")
        rows = np.flatnonzero(np.isin(runs, _RUNS))
        if (not np.array_equal(ids[rows], np.repeat(sorted(subjects), len(_RUNS))) or
                not np.array_equal(runs[rows], np.tile(_RUNS, len(subjects)))):
            raise ValueError("Unexpected motor imagery split or run order")
        y = y[rows]
        if not np.isin(y, [0, 1]).all() or np.any(np.ptp(y, axis=1) == 0):
            raise ValueError("Each imagery run needs both binary labels")
        raw = data["x"]
        if raw.shape != (len(ids), 15, 64, 560) or raw.dtype != np.float32:
            raise ValueError("Expected native float32 EEG windows")
        # Advanced indexing produces [run, channel, trial, time].
        x = raw[rows[:, None], :, ix, :320].transpose(0, 2, 1, 3).copy()
    if not np.isfinite(x).all():
        raise ValueError("Non-finite motor imagery input")
    signal = _resample(torch.from_numpy(x.reshape(-1, len(names), 320)))
    labels = torch.tensor(y.ravel(), dtype=torch.float32)
    people = torch.tensor(np.repeat(ids[rows], 15), dtype=torch.int64)
    return (signal, labels, people), names


class NativeClassifier(FourSegmentPRISM):
    """The two readout branches share a bias and a single linear weight vector."""

    def __init__(self, names, input_norm="raw"):
        super().__init__("ssm", coupled_rhythm=True, input_norm=input_norm)
        self.xyz = torch.tensor(positions_for_channels(names), dtype=torch.float32)
        self.register_buffer("center", torch.zeros(self.head.in_features))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.register_buffer("calibrated", torch.tensor(False))

    @torch.no_grad()
    def calibrate(self, train):
        """Fit the 950 pre-normalization covariance columns once on training data."""
        if self.calibrated.item():
            raise RuntimeError("Normalization already fitted")
        self.eval()
        z = torch.cat([self.encode(b) for b in train.split(16)]).double()
        self.center[41:991].copy_(z.mean(0)[41:991])
        self.scale[41:991].copy_(z.std(0, correction=0)[41:991].clamp_min(1e-4))
        self.calibrated.fill_(True)

    @staticmethod
    def parts(z):
        # The first 41 pooled columns and the signed segment terms are temporal.
        return z[..., 41:991], torch.cat((z[..., :41], z[..., 991:]), dim=-1)

    def branches(self, x):
        if not self.calibrated.item():
            raise RuntimeError("Fit training statistics first")
        spatial, temporal = self.parts((self.encode(x) - self.center) / self.scale)
        ws, wt = self.parts(self.head.weight)
        return F.linear(spatial, ws).flatten(), F.linear(temporal, wt).flatten()

    def blend(self, spatial, temporal, alpha):
        return self.head.bias[0] + 2 * (alpha * spatial + (1 - alpha) * temporal)

    def forward(self, x, alpha=0.5):
        return self.blend(*self.branches(x), alpha)

    @torch.no_grad()
    def collect(self, x):
        self.eval()
        pairs = [self.branches(b) for b in x.split(8)]
        return tuple(torch.cat(parts) for parts in zip(*pairs, strict=True))


def fit(net, seed, train, val):
    """Choose the checkpoint with equal branch weights, then tune alpha on validation."""
    x, y, _ = train
    net.calibrate(x)
    order = training_order(len(x), seed)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS)
    record = dict(seed=seed, head=digest(net.head.weight.detach(), net.head.bias.detach()),
                  order=digest(order), trainable=sum(p.numel() for p in params), steps=[])
    best_loss, state = float("inf"), None
    for step, idx in enumerate(order, 1):
        net.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(net(x[idx]), y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step in CHECKS:
            with torch.no_grad():
                pair = net.collect(val[0])
                logits = net.blend(*pair, 0.5)
                bce = F.binary_cross_entropy_with_logits(logits, val[1]).item()
                ba = subject_scores(logits, val[1], val[2]).mean()
                record["steps"].append(dict(step=step, validation_bce=bce, validation_ba=float(ba)))
                if bce < best_loss:
                    best_loss, state = bce, deepcopy(net.state_dict())
                    best_pair = pair
                    record["best_step"] = step
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    net.load_state_dict(state)
    with torch.no_grad():
        grid = np.linspace(0, 1, 21)
        losses = [F.binary_cross_entropy_with_logits(net.blend(*best_pair, float(a)), val[1]).item()
                  for a in grid]
    record.update(validation_alpha=float(grid[np.argmin(losses)]), validation_bce=min(losses))
    return record


def run(cache, weights, montage, output, input_norm=None):
    torch.set_num_threads(1)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    seed = checkpoint["seed"]
    torch.manual_seed(seed)
    train, names = load_split(cache / "train.npz", TRAIN_IDS, montage)
    val, _ = load_split(cache / "val.npz", VAL_IDS, montage, names)
    source_norm = checkpoint.get("input_norm", "raw")
    if input_norm is None:
        input_norm = source_norm
    net = NativeClassifier(names, input_norm=input_norm)
    scale = net.encoder.fast_backbone.coupling_scale
    if checkpoint.get("coupling_scale", scale) != scale:
        raise ValueError("Pretraining and fine-tuning coupling scales differ")
    net.encoder.load_state_dict(checkpoint["encoder"], strict=True)
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    record = fit(net, seed, train, val)
    alpha = record["validation_alpha"]
    policy = checkpoint.get("policy", "legacy19")
    record.update(montage=montage, policy=policy, coupling_scale=scale, input_norm=input_norm,
                  pretrain_input_norm=source_norm)
    torch.save(dict(seed=seed, step=record["best_step"], model=net.state_dict(),
                    names=names, montage=montage, policy=policy, coupling_scale=scale, input_norm=input_norm,
                    pretrain_input_norm=source_norm, validation_alpha=alpha), output / "best.pt")
    (x, y, ids), _ = load_split(cache / "test.npz", TEST_IDS, montage, names)
    record["test_order"] = digest(ids, y)
    with torch.no_grad():
        pair = net.collect(x)
        for key, a in (("fixed", 0.5), ("calibrated", alpha)):
            logits = net.blend(*pair, a)
            record[key] = subject_scores(logits, y, ids).tolist()
            record[key + "_bce"] = F.binary_cross_entropy_with_logits(logits, y).item()
    report = json.dumps(record, indent=2, allow_nan=False)
    (output / "report.json").write_text(report + "\n")
    print(f"{montage} | seed {seed} | alpha {alpha:.2f} | test BA {np.mean(record['calibrated']):.4%}")
    return record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--input-norm", choices=INPUT_NORMS, default=None,
                   help="Override the checkpoint input scaling only at fine-tuning and inference")
    p.add_argument("--montage", choices=("standard19", "subset32", "full64"), default="standard19",
                   help="Layout for training, validation and testing (default: %(default)s)")
    p.add_argument("--output", type=Path, required=True, help="New private run directory")
    return run(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()

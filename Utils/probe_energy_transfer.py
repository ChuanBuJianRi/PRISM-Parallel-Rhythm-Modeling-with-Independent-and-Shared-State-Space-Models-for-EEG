"""Change only the D1 amplitude envelope at the final memory's input."""

import argparse
import json
import math
from pathlib import Path

import torch

from Models import PRISMEEGEncoder
from Pretrain.pretrain_PRISM import load_config


@torch.no_grad()
def probe(seed=2026):
    """Hold all phases, other bands, weights and total D1 power fixed."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cfg = load_config(profile="shared_private_coupled_energy", smoke_test=True)
    net = PRISMEEGEncoder(cfg.model).eval().fast_backbone
    memory = net.memories[-1]
    dt = torch.tensor([0.01])
    width, modes = cfg.model.ssm.model_dim, cfg.model.spatial.num_modes
    phases = [torch.rand(1, modes, width, 1000 // s) * (2 * math.pi) for s in net.strides]
    base = [torch.polar(torch.ones_like(phase), phase) for phase in phases]
    envelope = 0.65 * torch.cos(2 * math.pi * 3 * torch.arange(1000, dtype=torch.float64) * 0.01)
    a = [base[0] * (1 + envelope).float(), *base[1:]]
    b = [base[0] * (1 - envelope).float(), *base[1:]]
    torch.testing.assert_close(a[0].abs().square().mean(), b[0].abs().square().mean())

    def measure():
        def targets(xs):
            out = memory(xs, dt, net.strides, net.coupling_scale)
            return [band.output_norm(h) for band, h in zip(net.bands[1:], out[1:])]
        return {name: float((u - v).norm() / u.norm())
                for name, u, v in zip(("D2", "D3", "D4", "A4"), targets(a), targets(b))}

    enabled = measure()
    # Exact ablation, including the same initial and residual weights.
    for p in memory.energy_write.parameters():
        p.zero_()
    disabled = measure()
    return {
        "scope": "synthetic hidden states, untrained debug final memory and output RMSNorm only",
        "seed": seed, "source": "D1", "envelopes": "1 +/- 0.65 cos(2 pi 3 t)",
        "duration_s": 10, "source_rate_hz": 100,
        "metric": "relative L2 change of each other band after output RMSNorm",
        "energy_enabled": enabled, "energy_weights_zeroed": disabled,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(probe(), indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")

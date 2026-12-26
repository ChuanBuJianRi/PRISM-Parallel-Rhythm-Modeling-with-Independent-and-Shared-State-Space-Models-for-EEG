"""Probe cross-band influence in a randomly initialized PRISM backbone on CPU.

Roll one projected band in time, preserving its values and power spectrum.
Compare each *other* band's output before pooling with coupling on and off.
This measures connectivity, not learned EEG performance or physiological coupling.
"""
import argparse
import json
from pathlib import Path

import torch

from Utils.config import get_config
from Models import PRISMEEGEncoder
from Pretrain.pretrain_PRISM import load_config


PROFILE = "shared_private_coupled"
DT = (0.01, 0.02, 0.04, 0.08, 0.08)
SHIFT_SECONDS = 0.8
THRESHOLD = 1e-7


def measure(backbone, bands):
    reference, _, _ = backbone(bands, DT)
    matrix = []
    for source, band in enumerate(bands):
        shifted = bands.copy()
        shifted[source] = band.roll(round(SHIFT_SECONDS / DT[source]), dims=-1)
        outputs, _, _ = backbone(shifted, DT)
        row = [
            float((y - ref).norm() / ref.norm().clamp_min(1e-12))
            for y, ref in zip(outputs, reference)
        ]
        matrix.append(row)

    cross = [x for i, row in enumerate(matrix) for j, x in enumerate(row) if i != j]
    return {
        "coupling_scale": backbone.coupling_scale,
        "affected_pairs": sum(x > THRESHOLD for x in cross),
        "total_pairs": len(cross),
        "min_cross_change": min(cross),
        "max_cross_change": max(cross),
        "relative_l2_source_by_target": matrix,
    }


@torch.no_grad()
def probe(seed):
    torch.manual_seed(seed)
    cfg = load_config(smoke_test=True, profile=PROFILE)
    backbone = PRISMEEGEncoder(cfg.model).fast_backbone.eval()
    modes = cfg.model.spatial.num_modes
    bands = [torch.randn(1, modes, round(10 / dt), dtype=torch.complex64) for dt in DT]
    enabled = measure(backbone, bands)
    backbone.coupling_scale = 0.0
    disabled = measure(backbone, bands)
    return {
        "synthetic_untrained_smoke_backbone": True,
        "seed": seed,
        "torch_version": str(torch.__version__),
        "input_shapes": [list(band.shape) for band in bands],
        "time_steps_seconds": DT,
        "circular_shift_seconds": SHIFT_SECONDS,
        "relative_l2_threshold": THRESHOLD,
        "enabled": enabled,
        "disabled": disabled,
        "full_encoder_parameters": {
            name: sum(p.numel() for p in PRISMEEGEncoder(get_config(name).model).parameters())
            for name in ("original_10m", PROFILE)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, help="Optional path for the diagnostic JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = probe(args.seed)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    if result["enabled"]["affected_pairs"] != 20 or result["disabled"]["affected_pairs"]:
        raise SystemExit("Unexpected cross-band influence. See the matrices above.")


if __name__ == "__main__":
    main()

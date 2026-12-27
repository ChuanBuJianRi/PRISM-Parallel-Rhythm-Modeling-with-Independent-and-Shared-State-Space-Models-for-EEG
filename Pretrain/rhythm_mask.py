"""Observation and frequency masks for two-second, 160 Hz EEGMMIDB prefixes."""
import math

import torch
from torch import Tensor

from Datasets.eegmmidb.electrodes import normalize_channel_name, positions_for_channels
from Datasets.eegmmidb.montages import STANDARD19_CHANNELS, SUBSET32_CHANNELS
from Preprocessing.native_rhythm import SITES


MONTAGES = ("standard19", "subset32", "full64")
GRID_INDEX = [STANDARD19_CHANNELS.index(site) for site in SITES]


class RhythmMask:
    """Build geometry masks in input coordinates, keeping target indices fixed."""

    def __init__(self, names, radius_deg: float = 25.0):
        if not 0 <= radius_deg <= 90:
            raise ValueError("Expected an angular radius between 0 and 90 degrees")
        self.names = [normalize_channel_name(s) for s in names]
        if len(set(self.names)) != len(names) or len(names) < 2:
            raise ValueError("Expected at least two distinct electrodes")
        self.xyz = torch.tensor(positions_for_channels(self.names), dtype=torch.float32)
        centers = torch.tensor(positions_for_channels(list(SITES)), dtype=torch.float32)
        unit = torch.nn.functional.normalize
        self.near = unit(centers) @ unit(self.xyz).T >= math.cos(math.radians(radius_deg)) - 1e-6

        # Rotating roles: mask the entire site, its alpha, or its beta interval.
        self.roles = (torch.arange(6)[None] // 2 + torch.arange(3)[:, None]) % 3
        hz = torch.arange(161) / 2
        bands = torch.stack([torch.ones_like(hz, dtype=torch.bool),
                             (hz >= 8) & (hz <= 14), (hz >= 16) & (hz <= 28)])
        # A bin must be hidden if ANY overlapping target neighborhood masks it.
        blocked = self.near.T.float() @ bands[self.roles].float() > 0
        self.keep = ~blocked
        self.keep[:, :, [0, 120]] = False
        self.scored = self.roles[..., None].eq(torch.tensor([1, 2])) | (self.roles == 0)[..., None]

    def montage(self, name: str) -> Tensor:
        if name not in MONTAGES:
            raise ValueError(f"Unknown montage {name!r}")
        if name == "full64" and len(self.names) != 64:
            raise ValueError("Full EEGMMIDB layout requires 64 channels")
        selected = {"standard19": STANDARD19_CHANNELS, "subset32": SUBSET32_CHANNELS,
                    "full64": self.names}[name]
        if not set(selected).issubset(self.names):
            raise ValueError(f"Missing electrodes for {name}")
        return torch.tensor([s in selected for s in self.names])

    def draw(self, policy: str, rotation: Tensor, dropout: float, rng: torch.Generator):
        """Sample one layout per recording group. Keep support at all scored bins."""
        if not 0 <= dropout <= 1:
            raise ValueError("Invalid electrode dropout probability")
        if policy == "mixed":
            layouts = torch.stack([self.montage(m) for m in MONTAGES])
            # Half native, one quarter per sparse layout.
            choice = torch.randint(4, rotation.shape, generator=rng).clamp_max(2)
            observed = layouts[choice]
        else:
            observed = self.montage(policy).expand(len(rotation), -1)
        if dropout:
            candidate = observed & (torch.rand(observed.shape, generator=rng) >= dropout)
            # 10 Hz and 20 Hz cover the two nontrivial masks. A sparse draw
            # with fewer than eight visible sensors falls back to its layout.
            visible = self.keep[rotation][:, :, [20, 40]] & candidate[..., None]
            supported = (visible.sum(1) >= 8).all(1)
            observed = torch.where(supported[:, None], candidate, observed)
        return observed

    def prefix(self, raw: Tensor, slot: Tensor, rotation: Tensor, observed: Tensor):
        """Crop before FFT. Exclude dropped electrodes from both CAR and projection."""
        b, c = len(slot), len(self.names)
        if (raw.shape != (b, c, 560) or rotation.shape != (b,) or slot.shape != (b,)
                or observed.shape != (b, c) or observed.dtype != torch.bool):
            raise ValueError("Invalid native EEG or mask shapes")
        if ((slot < 0) | (slot > 2) | (rotation < 0) | (rotation > 2)).any():
            raise ValueError("Slots and rotations must be 0, 1 or 2")
        at = slot[:, None] * 80 + torch.arange(320)
        x = raw.gather(2, at[:, None].expand(-1, c, -1))
        keep = self.keep[rotation] & observed[..., None]
        channel_mask = keep[:, :, 1]
        if (keep[:, :, [20, 40]].sum(1) < 2).any():
            raise ValueError("Not enough visible electrodes for referencing")
        spectrum = torch.fft.rfft(x, norm="forward").masked_fill(~keep, 0.)
        mean = spectrum.sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp_min(1)
        spectrum = (spectrum - mean).masked_fill(~keep, 0.)
        spectrum[..., -1] *= 0.5
        return {
            "signal": torch.fft.irfft(spectrum, n=400, norm="forward"),
            "channel_mask": channel_mask,
            "sampling_rates_hz": 200.,
            "electrode_positions": self.xyz.expand(b, -1, -1),
        }

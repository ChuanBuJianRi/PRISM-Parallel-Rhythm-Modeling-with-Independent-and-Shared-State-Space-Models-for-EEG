"""Four-segment readout for complete, unmasked EEGMMIDB windows."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from Models.encoder import PRISMEEGEncoder, standard19_positions
from Utils.config import get_config

BACKBONES = ("ssm", "no_backbone", "cnn", "transformer")


def four_segment_terms(h: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return four signed complex summaries, each shaped [batch, modes, width].

    Partition the native time grid without overlap or padding. The first
    T % 4 segments have one additional sample. Each segment gets equal weight
    when forming the two half-window summaries, even on an odd-length grid.
    """
    if h.ndim != 4 or h.shape[-1] < 4 or not h.is_complex():
        raise ValueError("Expected complex [batch, modes, width, time] with at least four samples")
    h1, h2, h3, h4 = (part.mean(-1) for part in h.tensor_split(4, dim=-1))
    early = (h1 + h2) * 0.5
    late = (h3 + h4) * 0.5
    return late - early, early + late, h2 - h1, h4 - h3


def temporal_features(bands: Sequence[Tensor]) -> Tensor:
    """Flatten per-term features in band, mode, width, real/imaginary order.

    Use a separate per-window RMS for each of the four terms. No batch or
    subject statistics are fitted. This rescaling is not invertible.
    """
    if not bands:
        raise ValueError("Expected at least one band")
    summaries = [four_segment_terms(band) for band in bands]
    groups = []
    for term in zip(*summaries, strict=True):
        values = torch.cat([torch.view_as_real(z).flatten(1) for z in term], dim=1)
        groups.append(values * torch.rsqrt(values.square().mean(1, keepdim=True) + 1e-6))
    return torch.cat(groups, dim=1)


class FourSegmentPRISM(nn.Module):
    """Small binary classifier for two seconds of 19-channel EEG at 200 Hz.

    Input is common-average referenced EEG in microvolts in STANDARD19_CHANNELS
    order. The projection used for pretraining is bypassed only in this model.
    No input padding, masked time points or streaming state are supported.
    """

    def __init__(self, backbone: str = "ssm"):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"Expected one of {BACKBONES}, got {backbone!r}")
        self.backbone = backbone
        self.register_buffer("xyz", standard19_positions())
        config = get_config("debug_shared_private_lite").model
        self.encoder = PRISMEEGEncoder(config)
        self.base_dim = self.encoder.pooling_head[0].in_features
        self.encoder.pooling_head = nn.Identity()
        bands = config.wavelet.levels + 1
        self.term_dim = 2 * bands * config.spatial.num_modes * config.ssm.model_dim
        self.head = nn.Linear(self.base_dim + 4 * self.term_dim, 1)

        # Keep the front end, classifier and RNG state paired between variants.
        if backbone != "ssm":
            from Models.temporal_controls import make_temporal_control

            with torch.random.fork_rng(devices=[]):
                self.encoder.fast_backbone = make_temporal_control(backbone)
        else:
            for block in self.encoder.fast_backbone.modules():
                if hasattr(block, "set_uniform_batch_time_step"):
                    block.set_uniform_batch_time_step(True)
                    block.set_state_output_enabled(False)

    def encode(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (19, 400) or not x.is_floating_point():
            raise ValueError("Expected floating-point EEG windows [batch, 19, 400]")
        out = self.encoder({
            "signal": x,
            "sampling_rates_hz": 200.0,
            "electrode_positions": self.xyz[None].expand(len(x), -1, -1),
        })
        return torch.cat([out.pooled, temporal_features(out.fast_latents)], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encode(x)).flatten()

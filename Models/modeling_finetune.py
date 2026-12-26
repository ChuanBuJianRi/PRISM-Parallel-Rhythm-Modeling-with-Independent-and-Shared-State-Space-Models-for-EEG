"""Window classification using the PRISM pooled representation."""

from torch import nn

from Models import PRISMEEGEncoder
from Utils.config import ModelConfig


class PRISMForClassification(nn.Module):
    """Train a linear readout or fine-tune the encoder and readout jointly."""

    def __init__(self, config: ModelConfig, num_classes: int, protocol: str):
        super().__init__()
        if protocol not in ("linear", "full"):
            raise ValueError("protocol must be linear or full")
        if num_classes < 2:
            raise ValueError("Classification requires at least two training classes")
        self.protocol = protocol
        self.encoder = PRISMEEGEncoder(config)
        self.head = nn.Linear(config.pooled_dim, num_classes)
        if protocol == "linear":
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.protocol == "linear":
            self.encoder.eval()
        return self

    def forward(self, batch):
        return self.head(self.encoder(batch).pooled)

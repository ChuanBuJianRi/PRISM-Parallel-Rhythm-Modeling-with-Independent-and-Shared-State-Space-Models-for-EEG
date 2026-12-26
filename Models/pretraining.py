"""Student network and prediction heads for PRISM-EEG self-supervision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn

from Utils.config import LossConfig, ModelConfig

from .encoder import PRISMEEGEncoder, PRISMEncoderOutput, PRISMEncoderState
from .heads import (
    ComplexBandPredictor,
    FastHPDTangentPredictor,
    HPDGeometryPredictor,
    MultiHorizonComplexBandPredictor,
)


@dataclass
class PRISMPretrainOutput:
    encoder: PRISMEncoderOutput
    latent_predictions: Dict[str, Tensor]
    analytic_predictions: list[Tensor]
    hpd_predictions: Dict[str, Tensor]
    fast_hpd_predictions: Dict[str, Tensor]


class PRISMPretrainModel(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        loss_config: Optional[LossConfig] = None,
        encoder: Optional[PRISMEEGEncoder] = None,
    ):
        super().__init__()
        self.config = config
        self.loss_config = loss_config or LossConfig()
        self.encoder = encoder or PRISMEEGEncoder(config)
        num_bands = config.wavelet.levels + 1
        self.latent_predictor = MultiHorizonComplexBandPredictor(
            num_bands=num_bands,
            model_dim=config.ssm.model_dim,
            horizons_seconds=self.loss_config.latent_horizons_seconds,
            hidden_multiplier=self.loss_config.latent_predictor_hidden_multiplier,
            context_layers=self.loss_config.latent_predictor_context_layers,
            gradient_checkpointing=config.ssm.gradient_checkpointing,
        )
        self.analytic_predictor = ComplexBandPredictor(
            num_bands=num_bands,
            model_dim=config.ssm.model_dim,
            output_dim=1,
        )
        self.hpd_predictor: Optional[HPDGeometryPredictor] = None
        self.fast_hpd_predictor: Optional[FastHPDTangentPredictor] = None
        # Old core-SSL checkpoints also serialized the frozen prediction heads.
        if not (config.hpd.enabled or config.hpd.legacy_slow_pool):
            return
        self.hpd_predictor = HPDGeometryPredictor(
            num_bands=num_bands,
            slow_dim=config.hpd.slow_dim,
            feature_dim=config.hpd.rank ** 2 + 1,
            horizons_seconds=config.hpd.prediction_horizons_seconds,
        )
        if self.loss_config.hpd_fast_weight > 0:
            # Keep augmentation/dropout RNG streams identical to an ablation
            # without this auxiliary head.
            with torch.random.fork_rng(devices=[]):
                self.fast_hpd_predictor = FastHPDTangentPredictor(
                    num_bands=num_bands,
                    model_dim=config.ssm.model_dim,
                    rank=config.hpd.rank,
                    hidden_dim=config.hpd.slow_dim,
                    horizons_seconds=config.hpd.prediction_horizons_seconds,
                    epsilon=config.hpd.epsilon,
                )

    def forward(
        self,
        batch,
        state: Optional[PRISMEncoderState] = None,
        compute_hpd: bool = True,
    ) -> PRISMPretrainOutput:
        encoded = self.encoder(
            batch,
            state=state,
            compute_hpd=compute_hpd,
        )
        latent_predictions = self.latent_predictor(encoded.fast_latents)
        analytic_predictions = [
            value.squeeze(2)
            for value in self.analytic_predictor(encoded.fast_latents)
        ]
        hpd_predictions: Dict[str, Tensor] = {}
        fast_hpd_predictions: Dict[str, Tensor] = {}
        if encoded.hpd is not None and self.hpd_predictor is not None:
            hpd_predictions = self.hpd_predictor(
                encoded.hpd.slow_embeddings
            )
            if self.fast_hpd_predictor is not None:
                fast_hpd_predictions = self.fast_hpd_predictor(
                    encoded.ungated_fast_latents,
                    [band.sample_indices for band in encoded.hpd.bands],
                )
        return PRISMPretrainOutput(
            encoder=encoded,
            latent_predictions=latent_predictions,
            analytic_predictions=analytic_predictions,
            hpd_predictions=hpd_predictions,
            fast_hpd_predictions=fast_hpd_predictions,
        )

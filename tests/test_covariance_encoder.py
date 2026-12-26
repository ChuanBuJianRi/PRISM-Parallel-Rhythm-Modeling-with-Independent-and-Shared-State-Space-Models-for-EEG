"""Covariance must reach both training routes, without changing the SSM states."""
import pytest
import torch

from Downstream.spatial_probe import fast_cov_features
from Models import PRISMEEGEncoder, PRISMPretrainModel
from Models.modeling_finetune import PRISMForClassification
from Pretrain import PretrainingTrainer
from Pretrain.pretrain_PRISM import SyntheticSource, load_config
from Utils import make_synthetic_batch, seed_everything
from Utils.config import config_from_dict, get_config


@pytest.mark.parametrize("profile,base_features", [
    ("shared_private_lite", 5 * 8 + 1),
    ("shared_private_cov", 5 * (8 + 16) + 1),
])
def test_covariance_uses_pre_norm_features_on_a_common_grid(profile, base_features):
    cfg = load_config(profile=profile, smoke_test=True)
    assert cfg == get_config("debug_" + profile)
    torch.manual_seed(529)
    model = PRISMEEGEncoder(cfg.model).eval()
    assert model.pooling_head[0].in_features == base_features + 950
    for channels in (10, 19):
        batch = make_synthetic_batch(channels=channels, seconds=2)
        batch["core_mask"][:, :32] = False
        out = model(batch)
        assert out.pooled.shape == (2, 256)
        assert out.spatial_covariance.shape == (2, 950)
        ref = fast_cov_features(out, model.covariance_basis)
        torch.testing.assert_close(out.spatial_covariance.double(), ref, atol=2e-5, rtol=2e-5)
        # Isolate the covariance path from the rest of the pooled readout.
        grad, = torch.autograd.grad(out.pooled[0, 0], out.spatial_covariance, retain_graph=True)
        assert grad[0].abs().sum() > 0 and not grad[1].count_nonzero()
        through = torch.autograd.grad(out.spatial_covariance, out.pre_norm_fast_latents, grad)
        for g, valid in zip(through, out.band_time_masks):
            assert torch.isfinite(g).all() and g[0].abs().sum() > 0
            assert not g[1].count_nonzero()
            assert not g[0, :, :, ~valid[0]].count_nonzero()


@pytest.mark.parametrize("profile", ["debug_shared_private_lite", "debug_shared_private_cov"])
def test_corrupted_student_does_not_use_hidden_times_for_covariance(profile):
    model = PRISMEEGEncoder(get_config(profile).model).eval()
    batch = make_synthetic_batch(channels=10)
    corrupt = torch.zeros_like(batch["time_mask"])
    corrupt[0] = True
    corrupt[1, :96] = True
    batch["pretraining_corruption_time"] = corrupt
    out = model(batch)
    assert out.spatial_covariance[0].count_nonzero() == 0
    assert torch.isfinite(out.pooled).all() and out.spatial_covariance[1].abs().sum() > 0
    for g in torch.autograd.grad(out.spatial_covariance.sum(), out.pre_norm_fast_latents):
        blocked = model._downsample_time_mask(corrupt, g.size(-1))
        assert not g.masked_select(blocked[:, None, None, :]).count_nonzero()


def test_encoder_config_and_legacy_state_are_distinct():
    current = get_config()
    assert current.to_dict()["model"]["spatial_covariance"]
    assert config_from_dict(current.to_dict()) == current
    current.model.spatial_covariance = 1
    with pytest.raises(ValueError, match="spatial_covariance"):
        current.validate()

    old = get_config("debug_shared_private_late")
    assert "spatial_covariance" not in old.to_dict()["model"]
    restored = config_from_dict(old.to_dict())
    assert not restored.model.spatial_covariance
    legacy = PRISMEEGEncoder(restored.model).eval()
    assert legacy.pooling_head[0].in_features == 121
    assert legacy(SyntheticSource(old).next_batch()).spatial_covariance is None


@pytest.mark.parametrize("profile", ["shared_private_lite", "shared_private_cov"])
def test_pretraining_updates_covariance_columns_and_ema(profile):
    cfg = load_config(profile=profile, smoke_test=True)
    seed_everything(5334, True)
    trainer = PretrainingTrainer(cfg, PRISMPretrainModel(cfg.model, cfg.loss),
                                 torch.device("cpu"), allow_unprovenanced_synthetic=True)
    weight = trainer.student_encoder.pooling_head[0].weight
    before = weight[:, -950:].detach().clone()
    gradients = []
    handle = weight.register_hook(lambda grad: gradients.append(grad[:, -950:].abs().sum().item()))
    result = trainer.train_step(SyntheticSource(cfg).next_batch())
    handle.remove()
    assert result.optimizer_updated and torch.isfinite(result.total)
    assert gradients and gradients[0] > 0
    assert not torch.equal(before, weight[:, -950:])
    assert not torch.equal(before, trainer.teacher.model.pooling_head[0].weight[:, -950:])
    if not cfg.model.hpd.enabled:
        assert not any("hpd" in key for key in result.metrics)


@pytest.mark.parametrize("profile", ["shared_private_lite", "shared_private_cov"])
def test_classifier_backpropagates_through_all_five_covariance_blocks(profile):
    cfg = load_config(profile=profile, smoke_test=True)
    model = PRISMForClassification(cfg.model, 2, "full")
    logits = model(SyntheticSource(cfg).next_batch())
    logits.square().sum().backward()
    block = model.encoder.pooling_head[0].weight.grad[:, -950:].reshape(256, 5, 190)
    assert torch.isfinite(block).all() and (block.abs().sum((0, 2)) > 0).all()

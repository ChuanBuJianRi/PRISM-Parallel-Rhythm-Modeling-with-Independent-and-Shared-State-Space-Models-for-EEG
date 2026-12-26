"""Offline, fixed-grid readout on synthetic data only."""

from types import SimpleNamespace

import pytest
import torch

from Downstream.spatial_probe import SpatialProbe, fast_cov_features
from Models import PRISMEEGEncoder
from Utils.config import get_config
from Utils.synthetic import fibonacci_scalp_positions, make_synthetic_batch


@pytest.fixture
def probe():
    encoder = PRISMEEGEncoder(get_config("debug_shared_private_late").model)
    return SpatialProbe(encoder.eval(), fibonacci_scalp_positions(1, 6)[0])


def test_readout_on_a_different_reference_grid(probe):
    batch = make_synthetic_batch(channels=10)
    batch["signal"].requires_grad_()
    batch["core_mask"][:, :32] = False
    batch["observation_mask"][:, :, 32:48] = False
    batch["core_mask"][:, -32:] = False
    batch["time_mask"][:, -32:] = False
    batch["observation_mask"][:, :, -32:] = False
    x = probe.transform(batch)
    assert x.shape == (2, 5 * 21)
    assert not x.requires_grad and torch.isfinite(x).all()
    probe.encoder.train()
    with pytest.raises(ValueError, match="eval"):
        probe.transform(batch)


def test_mask_before_projection_and_log_shrinkage():
    # Only t=0 and t=2 are valid. Covariance there is diag(4, 1).
    mask = torch.tensor([[True, False, True]])
    z = torch.tensor([[[[2., float("nan"), 2.]], [[1., 9., -1.]]]], dtype=torch.cfloat)
    out = SimpleNamespace(pre_norm_fast_latents=[z], band_time_masks=[mask])
    result = fast_cov_features(out, torch.eye(2))
    expected = torch.tensor([[1.54, 1., .46]], dtype=torch.double).log()
    torch.testing.assert_close(result, expected)
    mask.fill_(False)
    with pytest.raises(ValueError, match="valid core"):
        fast_cov_features(out, torch.eye(2))


@pytest.mark.parametrize("width", [3, 20])
def test_ridge_scores_are_independent_of_test_batch(probe, width):
    x = torch.randn(12, width, dtype=torch.double, requires_grad=True)
    y = torch.arange(8) % 2
    with pytest.raises(RuntimeError, match="fit"):
        probe.decision_function(x)
    with pytest.raises(ValueError, match="both classes"):
        probe.fit(x[:8], torch.zeros_like(y))
    probe.fit(x[:8], y)
    t = (x - x[:8].mean(0)) / x[:8].std(0)
    a = t[:8]
    expected = torch.linalg.solve(a.T @ a + 0.8 * torch.eye(width, dtype=x.dtype),
                                  a.T @ (2 * y.double() - 1))
    scores = probe.decision_function(x[8:])
    assert not scores.requires_grad
    torch.testing.assert_close(scores, t[8:] @ expected)
    torch.testing.assert_close(probe.decision_function(x[8:9]), scores[:1])

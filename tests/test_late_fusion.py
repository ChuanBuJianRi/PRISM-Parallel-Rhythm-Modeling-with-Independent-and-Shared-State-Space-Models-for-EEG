"""Independent recurrent states with a time-aligned cross-band readout."""
from copy import deepcopy

import pytest
import torch

from Utils.config import config_from_dict, get_config
from Models import PRISMEEGEncoder
from Models.late_fusion import late_band_statistics
from Pretrain.pretrain_PRISM import SyntheticSource, load_config, run_pretraining


PROFILE = "shared_private_late"


def test_late_profile_disables_memory_and_keeps_old_settings():
    cfg = get_config(PROFILE)
    assert cfg.model.ssm.shared_private and cfg.model.ssm.late_fusion
    assert cfg.model.ssm.coupling_rank == 0 and not cfg.model.ssm.coupling_energy
    assert config_from_dict(cfg.to_dict()) == cfg
    encoder = PRISMEEGEncoder(cfg.model)
    assert not encoder.fast_backbone.memories
    assert sum(p.numel() for p in encoder.parameters()) == 11_384_936
    for profile in ("original_10m", "shared_private_coupled", "shared_private_coupled_energy"):
        old = get_config(profile)
        assert "late_fusion" not in old.to_dict()["model"]["ssm"]
        assert config_from_dict(old.to_dict()) == old
    cfg.model.ssm.coupling_rank = 2
    with pytest.raises(ValueError, match="late_fusion"):
        cfg.validate()


def test_alignment_uses_only_joint_valid_ticks_and_preserves_sign():
    # On the D2 grid the D1 powers are 1,4,9,16. Drop the last joint tick
    # and the unmatched endpoint. Only the first three pairs count.
    x = torch.tensor([1, 12, 2, 14, 3, 16, 4, 18], dtype=torch.complex64)[None, None, None]
    y = torch.tensor([1, 4, 9, -76, 321], dtype=torch.complex64)[None, None, None]
    obs = [torch.ones(1, 1)] * 2
    masks = [torch.ones(1, 8, dtype=torch.bool), torch.ones(1, 5, dtype=torch.bool)]
    masks[0][0, 6] = False
    for sign in (-1, 1):
        first, second = late_band_statistics([x, sign * y], obs, masks, (1, 2))
        assert first.item() == 0
        torch.testing.assert_close(second, torch.full_like(second, sign))
    masks[1].fill_(False)
    assert not late_band_statistics([x, y], obs, masks, (1, 2))[1].count_nonzero()


def test_all_pairs_have_gradients_without_crossing_examples_or_masks():
    torch.manual_seed(17)
    xs = [torch.randn(2, 3, 5, t, dtype=torch.complex64, requires_grad=True)
          for t in (64, 32, 16, 8, 9)]
    obs = [torch.tensor([[1., 0., 1.], [0., 1., 1.]])] * 5
    valid = [torch.ones(2, x.size(-1), dtype=torch.bool) for x in xs]
    for v in valid:
        v[:, 0] = False
    stats = late_band_statistics(xs, obs, valid, (1, 2, 4, 8, 8))
    for j in range(1, 5):
        grads = torch.autograd.grad(stats[j][0].sum(), xs[:j+1], retain_graph=True)
        for g in grads:
            assert torch.isfinite(g).all() and g[0].abs().sum() > 0
            assert not g[1].count_nonzero()
            assert not g[0, 1].count_nonzero()
            assert not g[..., 0].count_nonzero()


def test_only_pooled_output_changes_and_all_ssms_remain_separate():
    cfg = load_config(profile=PROFILE, smoke_test=True)
    torch.manual_seed(13)
    model = PRISMEEGEncoder(cfg.model).eval()
    baseline_cfg = deepcopy(cfg.model)
    baseline_cfg.ssm.late_fusion = False
    baseline = PRISMEEGEncoder(baseline_cfg).eval()
    baseline.load_state_dict(model.state_dict(), strict=True)
    batch = SyntheticSource(cfg).next_batch()
    out, reference = model(batch), baseline(batch)
    torch.testing.assert_close(out.fast_latents, reference.fast_latents, rtol=0, atol=0)
    torch.testing.assert_close(out.pre_norm_fast_latents, reference.pre_norm_fast_latents, rtol=0, atol=0)
    assert not torch.allclose(out.pooled, reference.pooled)
    grad = torch.autograd.grad(out.fast_latents[-1].real.sum(), out.scalp_bands,
                               allow_unused=True)
    assert all(g is None or not g.count_nonzero() for g in grad[:-1])
    assert grad[-1].abs().sum() > 0


def test_pretraining_resume_and_export(tmp_path):
    cfg = load_config(profile=PROFILE, smoke_test=True)
    cfg.runtime.device = "cpu"
    cfg.runtime.output_dir = str(tmp_path)
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    result = run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, resume=tmp_path / "latest.pt")
    assert result["completed"]
    export = torch.load(tmp_path / "encoder.pt", weights_only=True)
    assert export["config"]["ssm"]["late_fusion"]
    PRISMEEGEncoder(cfg.model).load_state_dict(export["encoder"], strict=True)

"""Local amplitude restoration, independent gain and legacy checkpoint behavior."""
from copy import deepcopy

import pytest
import torch

from Models.four_segment import FourSegmentPRISM
from Models.ssm import MultiBandSSM, OscillatorySSMBlock
from Downstream import four_segment
from Pretrain.pretrain_PRISM import SyntheticSource, run_pretraining
from Utils.config import config_from_dict, get_config


OPTIONS = ("rms_scaled_residual", "learnable_residual_gain")
ARGS = dict(num_modes=3, model_dim=4, state_dim=2, spatial_rank=2, dropout=0.0,
            min_decay=1e-3, max_pole_hz=100.0, residual_scale=0.5)


@pytest.mark.parametrize("scaled,gain", [(False, False), (False, True), (True, False), (True, True)])
def test_local_rms_changes_only_the_residual(scaled, gain):
    torch.manual_seed(52)
    block = OscillatorySSMBlock(**ARGS, rms_scaled_residual=scaled,
                                learnable_residual_gain=gain).eval()
    x = torch.randn(2, 3, 4, 15, dtype=torch.cfloat)
    x *= torch.linspace(0.1, 30, x.size(-1))
    assert ("residual_gain" in block.state_dict()) == gain
    if gain:
        assert block.residual_gain.shape == () and block.residual_gain.item() == 1
        with torch.no_grad():
            block.residual_gain.fill_(0.3)
    y, _ = block.temporal(block.spatial(block.norm(x)), dt=0.01)
    gate = block.gate(y.abs().clamp_min(1e-6).log().transpose(2, 3)).transpose(2, 3)
    update = block.residual_scale * gate * y
    if scaled:
        update = update * (x.abs().square().mean(2, keepdim=True) + block.norm.eps).sqrt()
    output, _ = block(x, dt=0.01)
    torch.testing.assert_close(output, x + (0.3 if gain else 1.0) * update)
    if gain:
        with torch.no_grad():
            block.residual_gain.zero_()
        torch.testing.assert_close(block(x, dt=0.01)[0], x, rtol=0, atol=0)


def test_scaled_block_tracks_input_scale_and_has_finite_gradients_at_zero():
    torch.manual_seed(53)
    block = OscillatorySSMBlock(**ARGS, rms_scaled_residual=True,
                                learnable_residual_gain=True).eval()
    x = 10 * torch.randn(2, 3, 4, 15, dtype=torch.cfloat)
    torch.testing.assert_close(block(x * 5, dt=0.01)[0], block(x, dt=0.01)[0] * 5,
                               atol=2e-5, rtol=2e-5)
    zeros = torch.zeros_like(x, requires_grad=True)
    out, _ = block(zeros, dt=0.01)
    assert out.count_nonzero() == 0
    out.real.sum().backward()
    for p in (zeros, *block.parameters()):
        assert p.grad is not None and p.grad.isfinite().all()


def test_multiband_default_retains_legacy_keys_and_gain_is_per_block():
    legacy = MultiBandSSM(**ARGS, num_bands=2, num_layers=2)
    assert not any("residual_gain" in k for k in legacy.state_dict())
    scaled = MultiBandSSM(**ARGS, num_bands=2, num_layers=2, rms_scaled_residual=True)
    scaled.load_state_dict(legacy.state_dict(), strict=True)
    assert all(b.rms_scaled_residual for band in scaled.bands for b in band.blocks)
    learned = MultiBandSSM(**ARGS, num_bands=2, num_layers=2, learnable_residual_gain=True)
    assert len({id(b.residual_gain) for band in learned.bands for b in band.blocks}) == 4


def test_lite_classifier_updates_all_ten_residual_gains():
    torch.manual_seed(7401)
    net = FourSegmentPRISM("ssm", rms_scaled_residual=True, learnable_residual_gain=True)
    blocks = [b for band in net.encoder.fast_backbone.bands for b in band.blocks]
    assert len(blocks) == 10 and all(b.rms_scaled_residual for b in blocks)
    logits = net(torch.randn(2, 19, 400))
    assert logits.shape == (2,) and logits.isfinite().all()
    logits.square().sum().backward()
    for b in blocks:
        grad = b.residual_gain.grad
        assert grad is not None and grad.isfinite() and grad.abs() > 0


@pytest.mark.parametrize("option", OPTIONS)
def test_non_ssm_controls_reject_residual_options(option):
    with pytest.raises(ValueError, match="SSM"):
        FourSegmentPRISM("no_backbone", **{option: True})


def test_four_segment_checkpoint_records_parameter_free_scaling(tmp_path, monkeypatch):
    monkeypatch.setattr(four_segment, "STEPS", 1)
    monkeypatch.setattr(four_segment, "BATCH", 2)
    monkeypatch.setattr(four_segment, "CHECKS", (1,))
    x = torch.randn(2, 19, 400)
    split = (x, torch.tensor([0., 1.]), torch.tensor([1, 1]))
    opts = dict(rms_scaled_residual=True, learnable_residual_gain=False)
    result = four_segment.fit("ssm", 13, [split] * 3, tmp_path, True, model_options=opts)
    ckpt = torch.load(tmp_path / "ssm_13.pt", weights_only=True)
    assert ckpt["model_options"] == result["model_options"] == opts
    net = FourSegmentPRISM(ckpt["backbone"], **ckpt["model_options"])
    net.load_state_dict(ckpt["model"], strict=True)
    assert four_segment.evaluate(net, split)[0] == result["test_bce"]


def test_legacy_config_roundtrip_and_resume_rejects_residual_changes(tmp_path):
    cfg = get_config("debug_shared_private_lite")
    cfg.runtime.device = "cpu"
    cfg.runtime.output_dir = str(tmp_path)
    legacy = cfg.to_dict()
    assert all(key not in legacy["model"]["ssm"] for key in OPTIONS)
    assert config_from_dict(legacy).to_dict() == legacy
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    for key in OPTIONS:
        changed = deepcopy(cfg)
        setattr(changed.model.ssm, key, True)
        assert config_from_dict(changed.to_dict()) == changed
        with pytest.raises(ValueError, match="configuration differs"):
            run_pretraining(changed, SyntheticSource(changed), smoke_test=True,
                            resume=tmp_path / "latest.pt")
        setattr(changed.model.ssm, key, 1)
        with pytest.raises(ValueError, match=key):
            changed.validate()

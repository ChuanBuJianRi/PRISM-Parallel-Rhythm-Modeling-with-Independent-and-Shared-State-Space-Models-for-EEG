"""Log-energy messages in the shared multirate memory."""

import pytest
import torch

from Utils.config import config_from_dict, get_config
from Models import PRISMEEGEncoder
from Models.coupled import MultirateMemory
from Pretrain.pretrain_PRISM import SyntheticSource, load_config, run_pretraining


BASE = "shared_private_coupled"
ENERGY = "shared_private_coupled_energy"


def test_message_uses_raw_energy_and_normalized_complex_features():
    memory = MultirateMemory(bands=1, width=2, rank=2, energy=True)
    # Vary phase and gain across modes and include an all-zero time point.
    x = torch.tensor([[[[0, 3j, 6], [0, 4, 8j]],
                       [[2j, -1, 0], [1, 2j, 0]]]], dtype=torch.complex64, requires_grad=True)
    inputs = {}

    def capture(module, args):
        inputs[module] = args[0].detach()

    memory.write[0].register_forward_pre_hook(capture)
    memory.energy_write[0].register_forward_pre_hook(capture)
    y, = memory([x], torch.tensor([0.01]), (1,), scale=0.1)
    magnitude2 = x.real.square() + x.imag.square()
    normalized = x / (magnitude2.mean(dim=2, keepdim=True) + 1e-6).sqrt()
    log_energy = (magnitude2.sum(dim=2) + 1e-6).log()
    torch.testing.assert_close(inputs[memory.write[0]], normalized.transpose(2, 3))
    torch.testing.assert_close(inputs[memory.energy_write[0]], log_energy[..., None].to(x.dtype))
    assert y.isfinite().all()
    y.abs().square().mean().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in memory.parameters())


def test_energy_alone_transfers_past_power_across_clocks_and_backpropagates():
    memory = MultirateMemory(bands=2, width=1, rank=1, energy=True)
    # Isolate the slow writer and fast reader. No complex feature can leak
    # across bands via the ordinary write matrix.
    with torch.no_grad():
        for p in memory.parameters():
            p.zero_()
        memory.energy_write[1].weight_real.fill_(1)
        memory.read[0].weight_real.fill_(1)
    fast = torch.zeros(1, 1, 1, 6, dtype=torch.complex64)
    slow = torch.tensor([[[[2j, 3, -4]]]], dtype=torch.complex64, requires_grad=True)
    dt = torch.tensor([0.1])
    result = memory([fast, slow], dt, (1, 2), scale=1.0)[0]
    # At fast tick 3, slow ticks 0 and 1 have each been held for two updates.
    rho2 = torch.exp(-2 * dt[0])
    expected = (1 - rho2) * (rho2 * torch.log(torch.tensor(4.0 + 1e-6))
                             + torch.log(torch.tensor(9.0 + 1e-6))) / 2
    observed = result[0, 0, 0, 3].real
    torch.testing.assert_close(observed, expected)
    observed.backward()
    assert slow.grad[..., :2].abs().min() > 1e-4
    assert slow.grad[..., 2].abs().max() < 1e-6
    assert memory.energy_write[1].weight_real.grad.abs().item() > 1e-4


def test_zeroed_energy_projection_recovers_paired_backbone_exactly():
    def encoder(profile):
        torch.manual_seed(24)
        return PRISMEEGEncoder(load_config(profile=profile, smoke_test=True).model).eval()

    baseline, enriched = encoder(BASE), encoder(ENERGY)
    old, new = dict(baseline.named_parameters()), dict(enriched.named_parameters())
    assert old.keys() < new.keys()
    for name in old:
        torch.testing.assert_close(old[name], new[name], rtol=0, atol=0)
    with torch.no_grad():
        for name in new.keys() - old.keys():
            assert ".energy_write." in name
            new[name].zero_()
        xs = [torch.randn(1, 8, t, dtype=torch.complex64) for t in (32, 16, 8, 4, 5)]
        dt = (0.01, 0.02, 0.04, 0.08, 0.08)
        torch.testing.assert_close(enriched.fast_backbone(xs, dt)[:2],
                                   baseline.fast_backbone(xs, dt)[:2], rtol=0, atol=0)


def test_energy_configuration_and_legacy_coupled_checkpoints():
    cfg = get_config(ENERGY)
    assert cfg.model.ssm.coupling_energy
    assert config_from_dict(cfg.to_dict()) == cfg
    previous = get_config(BASE).to_dict()
    previous["model"]["ssm"].pop("coupling_energy", None)
    restored = config_from_dict(previous)
    assert restored == get_config(BASE)
    assert not restored.model.ssm.coupling_energy
    assert restored.to_dict() == previous
    cfg.model.ssm.coupling_rank = 0
    with pytest.raises(ValueError, match="coupling_energy requires positive coupling_rank"):
        cfg.validate()


def test_split_writes_match_one_concatenated_projection():
    torch.manual_seed(41)
    memory = MultirateMemory(bands=2, width=5, rank=3, energy=True)
    x = torch.randn(2, 4, 5, 13, dtype=torch.complex64)
    power = x.abs().square()
    feature = x / (power.mean(dim=2, keepdim=True) + 1e-6).sqrt()
    energy = (power.sum(dim=2, keepdim=True) + 1e-6).log().to(x.dtype)
    message = torch.cat((feature, energy), dim=2)
    for band in range(2):
        maps = (memory.write[band], memory.energy_write[band])
        proj = torch.cat([torch.complex(w.weight_real, w.weight_imag) for w in maps], dim=1)
        reference = torch.einsum("rd,bsdt->bsrt", proj, message)
        torch.testing.assert_close(memory._message(band, x), reference)


def test_energy_weights_survive_resume_and_are_updated(tmp_path):
    cfg = load_config(profile=ENERGY, smoke_test=True)
    assert cfg.model.ssm.coupling_energy
    cfg.runtime.device = "cpu"
    cfg.runtime.output_dir = str(tmp_path)
    run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, stop_after_step=1)
    checkpoint = tmp_path / "latest.pt"
    before = torch.load(tmp_path / "encoder.pt", weights_only=True)["encoder"]
    disabled = config_from_dict(cfg.to_dict())
    disabled.model.ssm.coupling_energy = False
    with pytest.raises(ValueError, match="Resume configuration differs"):
        run_pretraining(disabled, SyntheticSource(disabled), smoke_test=True, resume=checkpoint)
    result = run_pretraining(cfg, SyntheticSource(cfg), smoke_test=True, resume=checkpoint)
    assert result["completed"]
    export = torch.load(tmp_path / "encoder.pt", weights_only=True)
    assert export["config"]["ssm"]["coupling_energy"]
    values = export["encoder"]
    PRISMEEGEncoder(cfg.model).load_state_dict(values, strict=True)
    updated = [name for name in values if ".energy_write." in name]
    assert updated and all(values[name].isfinite().all() for name in updated)
    assert any(not torch.equal(values[name], before[name]) for name in updated)

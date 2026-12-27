"""Geometry, masking, split timing and optimization in the EEGMMIDB pilot."""

import pytest
import torch

from Datasets.eegmmidb.electrodes import _ELECTRODE_POSITIONS
from Datasets.eegmmidb.montages import STANDARD19_CHANNELS, SUBSET32_CHANNELS
from Preprocessing.native_rhythm import SITES
from Pretrain import native_rhythm
from Pretrain.native_rhythm import Predictor, make_model, train_loss
from Pretrain.rhythm_mask import MONTAGES, RhythmMask

NAMES = list(_ELECTRODE_POSITIONS)
ROT = torch.arange(3)


@pytest.mark.parametrize("args,train,val,dropout", [
    ([], "standard19", "standard19", 0.0),
    (["--policy", "full64", "--validation-montage", "full64"], "full64", "full64", 0.0),
    (["--policy", "subset32"], "subset32", "standard19", 0.0),
    (["--policy", "mixed", "--validation-montage", "standard19"], "full64", "standard19", 0.15),
])
def test_training_entry_point_keeps_requested_electrodes(monkeypatch, tmp_path, args, train, val, dropout):
    layouts = {"full64": NAMES, "standard19": STANDARD19_CHANNELS, "subset32": SUBSET32_CHANNELS}
    loaded, visible = {}, []
    original = RhythmMask.prefix

    def samples(cache, part, *, montage):
        loaded[part] = montage
        names = layouts[montage]
        return torch.randn(3, 15, len(names), 560), torch.randn(3, 15, 3, 6, 2), names

    def inspect(mask, raw, slot, rotation, observed):
        visible.append(observed.sum(1))
        return original(mask, raw, slot, rotation, observed)

    monkeypatch.setattr(native_rhythm, "load", samples)
    monkeypatch.setattr(RhythmMask, "prefix", inspect)
    out = tmp_path / "run"
    report = native_rhythm.main(["--cache", str(tmp_path), "--output", str(out), "--steps", "1", *args])
    assert loaded == {"train": train, "val": val}
    assert report["validation_montage"] == val and report["dropout"] == dropout
    if dropout == 0:
        assert report["policy"] == train and (visible[0] == len(layouts[train])).all()
    assert (torch.cat(visible[1:]) == len(layouts[val])).all()


def test_geometry_and_overlapping_masks():
    m = RhythmMask(NAMES)
    assert m.scored.sum((1, 2)).tolist() == [8, 8, 8]
    assert m.near.sum(1).tolist() == [5] * 6
    for site, row in zip(SITES, m.near, strict=True):
        for d in [-2, 0, 2]:
            assert row[NAMES.index(site[0] + str(int(site[1]) + d))]
    assert m.near[:, m.montage("standard19")].sum(1).tolist() == [1] * 6
    assert m.near[:, m.montage("subset32")].sum(1).tolist() == [3, 3, 4, 4, 2, 2]
    # Rotation 1 hides frontal alpha and central beta. Fc3 belongs to both.
    assert m.keep[1, NAMES.index("Fc3"), [20, 40, 64]].tolist() == [False, False, True]
    assert not m.keep[0, NAMES.index("Fc3")].any()
    assert not m.keep[:, :, [0, 120]].any()


@pytest.mark.parametrize("montage", MONTAGES)
@torch.no_grad()
def test_layout_padding_matches_physical_slicing_and_channel_permutation(montage):
    mask = RhythmMask(NAMES)
    raw = torch.randn(3, 64, 560)
    kept = mask.montage(montage)
    indices = torch.where(kept)[0].flip(0)
    physical = RhythmMask([NAMES[i] for i in indices])
    full = mask.prefix(raw, ROT, ROT, kept.expand(3, -1))
    sliced = physical.prefix(raw[:, indices], ROT, ROT, torch.ones(3, len(indices), dtype=torch.bool))
    torch.testing.assert_close(full["signal"][:, indices], sliced["signal"])
    assert (full["channel_mask"][:, indices] == sliced["channel_mask"]).all()
    model = make_model().eval()
    head = Predictor()
    torch.testing.assert_close(head(model, full, mask.roles), head(model, sliced, physical.roles),
                               rtol=2e-5, atol=2e-5)


def test_future_and_dropped_samples_cannot_change_inputs():
    m = RhythmMask(NAMES)
    x = torch.randn(3, 64, 560)
    observed = m.draw("mixed", ROT, 0.25, torch.Generator().manual_seed(90))
    clean = m.prefix(x, ROT, ROT, observed)
    for i in range(3):
        x[i, :, :i * 80] = torch.nan
        x[i, :, i * 80 + 320:] = torch.nan
    x[~observed] = torch.nan
    changed = m.prefix(x, ROT, ROT, observed)
    torch.testing.assert_close(clean["signal"], changed["signal"], rtol=0, atol=0)
    v = clean["signal"]
    assert v[~clean["channel_mask"]].count_nonzero() == 0
    torch.testing.assert_close(v.sum(1), torch.zeros_like(v[:, 0]), atol=1e-5, rtol=0)


def test_target_frequency_is_removed_before_average_reference():
    m = RhythmMask(NAMES)
    x = torch.zeros(3, 64, 560)
    hz = torch.tensor([10, 20, 32]).double()
    x[:, NAMES.index("Fc3"), :320] = torch.cos(2 * torch.pi * hz[:, None] * torch.arange(320) / 160)
    samples = m.prefix(x, torch.zeros(3, dtype=torch.long), torch.ones(3, dtype=torch.long),
                       torch.ones(3, 64, dtype=torch.bool))["signal"]
    assert samples[:2].abs().max() < 1e-6
    assert samples[2].abs().max() > 0.9


def test_mixed_draw_and_gradients():
    m = RhythmMask(NAMES)
    r = ROT.repeat(20)
    layout = m.draw("mixed", r, 0., torch.Generator().manual_seed(4))
    a = m.draw("mixed", r, 0.15, torch.Generator().manual_seed(4))
    assert set(layout.sum(1).tolist()) == {19, 32, 64}
    assert not (a & ~layout).any() and (layout & ~a).any()
    assert (a == m.draw("mixed", r, 0.15, torch.Generator().manual_seed(4))).all()
    assert ((m.keep[r][:, :, [20, 40]] & a[..., None]).sum(1) >= 8).all()
    net, head = make_model(), Predictor()
    data = torch.randn(2, 15, 64, 560), torch.randn(2, 15, 3, 6, 2), NAMES
    loss = train_loss(net, head, data, m, "mixed", 0.15, torch.Generator(), torch.Generator())
    loss.backward()
    assert torch.isfinite(loss) and head.coef.grad.abs().sum() > 0
    assert net.encoder.wavelet.lifting.levels[0].predict.kernel.grad.abs().sum() > 0
    for memory in net.encoder.fast_backbone.memories:
        assert torch.isfinite(memory.log_rate.grad).all() and memory.log_rate.grad.abs().sum() > 0


def test_invalid_montage_or_zero_visibility_is_rejected():
    with pytest.raises(ValueError, match="distinct"):
        RhythmMask(["T7", "T3"])
    m = RhythmMask(STANDARD19_CHANNELS)
    with pytest.raises(ValueError, match="64"):
        m.montage("full64")
    with pytest.raises(ValueError, match="visible"):
        m.prefix(torch.randn(3, 19, 560), ROT, ROT, torch.zeros(3, 19, dtype=torch.bool))

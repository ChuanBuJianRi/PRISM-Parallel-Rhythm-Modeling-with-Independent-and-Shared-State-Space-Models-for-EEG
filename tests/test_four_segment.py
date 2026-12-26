import numpy as np
import pytest
import torch

from Downstream.four_segment import SEEDS, subject_scores, summarize, training_order
from Models.four_segment import BACKBONES, FourSegmentPRISM, four_segment_terms, temporal_features


@pytest.mark.parametrize("length", [4, 25, 50, 100, 200])
def test_four_means_recoverable_before_normalizing(length):
    x = torch.randn(3, 8, 8, length, dtype=torch.cfloat)
    delta, total, left, right = four_segment_terms(x)
    restored = ((total - delta - left) / 2, (total - delta + left) / 2,
                (total + delta - right) / 2, (total + delta + right) / 2)
    for part, mean in zip(x.tensor_split(4, dim=-1), restored, strict=True):
        torch.testing.assert_close(mean, part.mean(-1))
    features = temporal_features([x])
    torch.testing.assert_close(features, -temporal_features([-x]))
    torch.testing.assert_close(features[:1], temporal_features([x[:1]]))


def test_four_terms_have_expected_order_and_scale():
    x = torch.tensor([1, 3, 4, 8], dtype=torch.cfloat).view(1, 1, 1, 4)
    actual = four_segment_terms(x)
    assert [item.item() for item in actual] == [4, 8, 2, 4]
    z = torch.zeros_like(x)
    assert not temporal_features([z]).any()
    with pytest.raises(ValueError):
        four_segment_terms(x[..., :3])
    with pytest.raises(ValueError):
        four_segment_terms(x.real)


def test_shared_features_and_training_inputs():
    x = torch.randn(2, 19, 400)
    expected = dict(ssm=9520, cnn=9472, transformer=9472, no_backbone=3592)
    heads = []
    for kind in BACKBONES:
        torch.manual_seed(7401)
        net = FourSegmentPRISM(kind)
        assert sum(p.numel() for p in net.parameters() if p.requires_grad) == expected[kind]
        heads.append(net.head.weight.detach())
        out = net.encode(x)
        assert out.shape == (2, 3551)
        assert torch.isfinite(out).all()
        net.head(out).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters() if p.requires_grad)
    for head in heads[1:]:
        torch.testing.assert_close(head, heads[0], rtol=0, atol=0)


def test_input_validation():
    with pytest.raises(ValueError):
        FourSegmentPRISM("unknown")
    with pytest.raises(ValueError):
        FourSegmentPRISM()(torch.ones(2, 19, 399))


def test_subject_ba_and_order():
    scores = subject_scores(torch.tensor([1, 1, 1, -1, 1]), torch.tensor([0, 1, 1, 0, 1]),
                            torch.tensor([10, 10, 10, 15, 15]))
    np.testing.assert_allclose(scores, [0.5, 1.0])
    with pytest.raises(ValueError):
        subject_scores(torch.ones(3), torch.ones(3), torch.ones(3))
    order = training_order(1080, 7401)
    assert order.shape == (128, 16)
    assert order.flatten()[:1080].unique().numel() == 1080
    assert torch.equal(order, training_order(1080, 7401))


def test_paired_bootstrap_and_run_alignment():
    rows = [dict(backbone=m, seed=s, head_sha256=str(s), order_sha256=str(s), trainable=1,
                 test_order_sha256="common", best_step=32, curve=[dict(step=32, validation_ba=0.5)],
                 test_by_subject=[0.75 if m == "ssm" else 0.5] * 72)
            for m in BACKBONES for s in SEEDS]
    report = summarize(rows)
    assert report["cnn"]["paired_ci95_pp"] == [25, 25]
    with pytest.raises(ValueError):
        summarize(rows[:-1])
    rows[-1]["head_sha256"] = "other"
    with pytest.raises(ValueError):
        summarize(rows)

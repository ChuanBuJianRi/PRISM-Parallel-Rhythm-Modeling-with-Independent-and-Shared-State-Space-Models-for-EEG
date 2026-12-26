"""CPU checks for subject-disjoint linear evaluation and full fine-tuning."""

import json

import pytest
import torch

from Datasets.npz_dataset import build_npz_dataset
from Downstream import finetune_evaluator, finetune_main
from Downstream.finetune_trainer import Collator, load_checkpoint
from Models import PRISMEEGEncoder
from Preprocessing.prepare import prepare
from Utils.config import get_config


def test_metrics_account_for_unequal_class_frequencies():
    result = finetune_evaluator.classification_metrics(torch.tensor([[3, 1], [0, 2]]))
    assert result["accuracy"] == pytest.approx(5 / 6)
    assert result["balanced_accuracy"] == pytest.approx((3 / 4 + 1) / 2)
    assert result["macro_f1"] == pytest.approx((6 / 7 + 4 / 5) / 2)


@pytest.fixture
def demo(tmp_path):
    torch.manual_seed(7)
    manifest = prepare(tmp_path / "data", demo=True)
    # Exercise non-consecutive class IDs and bind the checkpoint to this exact audit.
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    for row in rows:
        if "labels" in row:
            row["labels"] = [3 + 6 * value for value in row["labels"]]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    dataset = build_npz_dataset(manifest, "pretrain_train")
    config = get_config("debug_shared_private_late")
    path = tmp_path / "encoder.pt"
    torch.save({
        "format": "prism-original-encoder-v1", "smoke_test": True, "demo": True,
        "config": config.to_dict()["model"], "step": 2,
        "encoder": PRISMEEGEncoder(config.model).state_dict(),
        "data_provenance": dict(dataset.audit_certificate.to_dict(),
                                consumed_partitions=["pretrain_train"]),
    }, path)
    return manifest, path


@pytest.mark.parametrize("protocol", ["linear", "full"])
def test_select_on_validation_and_reload_on_test(protocol, demo, tmp_path, monkeypatch):
    manifest, path = demo
    output = tmp_path / "run"
    opts = ["--manifest", str(manifest), "--demo", "--device", "cpu", "--batch-size", "2"]
    open_split = finetune_evaluator.open_split

    def test_after_selection(*args, **kwargs):
        assert (output / "best.pt").exists()
        assert len((output / "metrics.jsonl").read_text().splitlines()) == 2
        return open_split(*args, **kwargs)

    monkeypatch.setattr(finetune_evaluator, "open_split", test_after_selection)
    result = finetune_main.main(opts + [
        "--encoder", str(path), "--output", str(output), "--epochs", "2", "--protocol", protocol,
    ])
    assert result["classes"] == [3, 9] and result["split"] == "test"
    best = output / "best.pt"
    assert finetune_evaluator.main(opts + ["--checkpoint", str(best)]) == result
    assert json.loads((output / "test_metrics.json").read_text()) == result
    history = [json.loads(s) for s in (output / "metrics.jsonl").read_text().splitlines()]
    assert result["best_epoch"] == max(history, key=lambda r: r["validation"]["balanced_accuracy"])["epoch"]
    before = torch.load(path, weights_only=True)["encoder"]
    after = torch.load(best, weights_only=True)["model"]
    assert any(not torch.equal(v, after["encoder." + k]) for k, v in before.items()) == (protocol == "full")
    with pytest.raises(ValueError, match="demo"):
        load_checkpoint(best, classifier=True, demo=False)


def test_reject_wrong_task_unknown_class_or_uncertified_window(demo):
    manifest, path = demo
    with pytest.raises(ValueError, match="demo"):
        load_checkpoint(path, classifier=False, demo=False)
    dataset = build_npz_dataset(manifest, "downstream_train", labeled=True)
    sample = dataset[0]
    rows = frozenset(dataset.audit_certificate.row_hashes["downstream_train"])
    collate = Collator("downstream_train", "classification", {3: 0, 9: 1}, rows)
    sample.split = "downstream_test"
    with pytest.raises(ValueError, match="partition"):
        collate([sample])
    sample.split = "downstream_train"
    sample.target = 17
    with pytest.raises(ValueError, match="absent"):
        collate([sample])
    sample.eeg.canonical_subject_id = "different-person"
    with pytest.raises(ValueError, match="audited partition"):
        collate([sample])

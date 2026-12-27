"""Exercise actual corpus layouts and manifest logic using small in-memory readers."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from Datasets import benchmark_tasks, chbmit, eegmmidb, isruc, seedv
from Datasets.adapters import build_pretraining_dataset
from Datasets.base import EEGSample
from Datasets.collate import collate_eeg_samples, collate_labeled_eeg_samples
from Datasets.eegmmidb.electrodes import _ELECTRODE_POSITIONS, positions_for_channels
from Datasets.eegmmidb.reader import load_recording_segment
from Datasets.leakage import LeakageAuditError
from Datasets.pretraining_dataset import ManifestSource, build_labeled_dataset
from Datasets.standard19 import standard19_sample
from Preprocessing.build_manifest import build
from Utils.config import DataConfig, get_config


def _write(path, text=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text or path.as_posix(), encoding="utf-8")


def _use_edf(monkeypatch, names, seconds=60, units=None):
    class Reader:
        signals_in_file = len(names)

        def __init__(self, path):
            self.path = path

        def getSignalLabels(self):
            return names

        def getNSamples(self):
            return [seconds * 200] * len(names)

        def getSampleFrequency(self, index):
            return 200

        def readAnnotations(self):
            return [0, 5, 10], [4, 4, 4], ["T0", "T1", "T2"]

        def getPhysicalDimension(self, index):
            return "uV" if units is None else units[index]

        def readSignal(self, index, start=0, n=None):
            return np.arange(n or seconds * 200, dtype=np.float32) + index + start

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "pyedflib", SimpleNamespace(EdfReader=Reader))


def test_edf_mixed_channel_units(tmp_path, monkeypatch):
    names = ["Fp1", "Fp2", "C3", "C4", "F7", "F8"]
    _use_edf(monkeypatch, names, seconds=1, units=["uV", "mV", "V", "µV", "μV", "nV"])
    path = tmp_path / "mixed.edf"
    selected = names[::-1]
    expected = np.array([
        [0.006, 0.007], [5, 6], [4, 5], [3_000_000, 4_000_000], [2_000, 3_000], [1, 2]
    ])
    benchmark = benchmark_tasks._read_channels(
        path, source_channel_names=selected, start_sample=1, num_samples=2
    )
    eegmmidb_signal, _, _ = load_recording_segment(
        path, channel_names=selected, start_sample=1, num_samples=2
    )
    for signal in (benchmark, eegmmidb_signal):
        np.testing.assert_allclose(signal.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize("unit", ["", "Hz"])
def test_unsupported_edf_units(tmp_path, monkeypatch, unit):
    _use_edf(monkeypatch, ["C3"], units=[unit])
    with pytest.raises(ValueError, match="physical unit"):
        benchmark_tasks._read_channels(
            tmp_path / "bad.edf", source_channel_names=["C3"], start_sample=0, num_samples=1
        )


def _check_inputs(batch, measured):
    assert batch.signal.shape[1] == 19
    assert (batch.channel_counts == measured).all()
    if measured == 19:
        assert all(names == eegmmidb.STANDARD19_CHANNELS for names in batch.channel_names)
    else:
        assert batch.already_differential.all()
        assert not batch.channel_mask[:, measured:].any()
        assert not batch.observation_mask[:, measured:].any()
        assert not batch.observation_matrix[:, measured:].any()
        assert not batch.position_mask[:, measured:].any()
        assert not batch.signal[:, measured:].any()


def _load(root, output, *, pretrain=True, measured=19):
    config = get_config()
    config.data.dataset_root = str(root)
    config.training.batch_size_per_device = 2
    summary = json.loads((output / "summary.json").read_text())
    subjects = json.loads((output / "subject_split.json").read_text())
    assert summary["subjects"] == {key: len(ids) for key, ids in subjects.items()}
    heldout = set(subjects["downstream_validation"] + subjects["downstream_test"])
    assert not heldout.intersection(subjects["downstream_train"])
    if pretrain:
        assert not heldout.intersection(subjects["pretrain_train"])
        source = ManifestSource(config, output / "pretrain.jsonl")
        assert source.identity.endswith(":standard19")
        batch = source.next_batch()
        assert batch.batch_size == 2
        _check_inputs(batch, measured)
        chunks = source.dataset
        assert not chunks.is_demo and chunks.audit_certificate
        eeg = chunks[0]
        assert eeg.num_samples == int(12 * eeg.sampling_rate_hz)
        assert eeg.core_mask.sum().item() == int(10 * eeg.sampling_rate_hz)
    else:
        assert not (output / "pretrain.jsonl").exists()
    labeled = build_labeled_dataset(output / "downstream.jsonl", "test", config=config)
    assert not labeled.is_demo and labeled.audit_certificate
    assert len(labeled.labels) == len(labeled)
    assert labeled.labels[0] == labeled[0].target
    _check_inputs(collate_labeled_eeg_samples([labeled[0]])[0], measured)
    return labeled


def test_isruc(tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    _use_edf(monkeypatch, isruc.DERIVATION_NAMES)
    for i in range(1, 101):
        _write(root / str(i) / f"{i}.rec")
        _write(root / str(i) / f"{i}_1.txt", "0\n5\n")
    summary = build("isruc", root, out)
    assert summary["subjects"]["pretrain_train"] == 80
    assert _load(root, out, measured=6).labels == (0, 4) * 10
    with pytest.raises(FileExistsError):
        build("isruc", root, out)
    config = DataConfig(dataset_root=str(root))
    rows = benchmark_tasks.load_jsonl(out / "pretrain.jsonl")
    assert all("labels_path" not in row and "task_id" not in row for row in rows)
    _write(root / "1" / "1.rec", "changed")
    with pytest.raises(LeakageAuditError, match="SHA-256"):
        build_pretraining_dataset(out / "pretrain.jsonl", data_config=config)
    rows[0]["signal_path"] = "../other.rec"
    benchmark_tasks.write_jsonl(out / "pretrain.jsonl", rows)
    config.verify_content_checksums = False
    with pytest.raises(LeakageAuditError, match="dataset_root"):
        build_pretraining_dataset(out / "pretrain.jsonl", data_config=config)


def test_chbmit_alias_and_holdouts(tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    _use_edf(monkeypatch, chbmit.DERIVATION_NAMES)
    for i in range(1, 25):
        case = f"chb{i:02d}"
        _write(root / case / f"{case}_01.edf")
        _write(root / case / f"{case}-summary.txt", (
            f"File Name: {case}_01.edf\nSeizure Start Time: 1 seconds\n"
            "Seizure End Time: 9 seconds\n"
        ))
    summary = build("chbmit", root, out)
    assert summary["subjects"]["pretrain_train"] == 19
    assert summary["recordings"]["pretrain_train"] == 20
    labeled = _load(root, out, measured=16)
    assert set(labeled.labels) == {0, 1}
    rows = benchmark_tasks.load_jsonl(out / "heldout.jsonl")
    rows[0]["canonical_subject_id"] = "chbmit:chb01"
    benchmark_tasks.write_jsonl(out / "heldout.jsonl", rows)
    with pytest.raises(LeakageAuditError):
        build_pretraining_dataset(
            out / "pretrain.jsonl", data_config=DataConfig(dataset_root=str(root))
        )


def test_eegmmidb(tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    _use_edf(monkeypatch, list(_ELECTRODE_POSITIONS), seconds=15)
    for i in range(1, 110):
        _write(root / f"S{i:03d}" / f"S{i:03d}R04.edf")
    summary = build("eegmmidb", root, out)
    assert summary["subjects"]["pretrain_train"] == 76
    assert _load(root, out).labels == (0, 1) * 17
    cfg = get_config()
    cfg.data.dataset_root = str(root)
    legacy = build_labeled_dataset(out / "downstream.jsonl", "test", config=cfg, input_layout="native")
    assert legacy[0].eeg.num_channels == 64


@pytest.mark.parametrize("corpus", ["tuab", "nmt"])
def test_official_eval_kept_for_test(corpus, tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    _use_edf(monkeypatch, ("A1", *reversed(eegmmidb.STANDARD19_CHANNELS), "A2"), seconds=180)
    csv = ["recordname,label,loc"]
    for i in range(12):
        label = "normal" if i % 2 else "abnormal"
        loc = "train" if i < 10 else "eval"
        name = f"s{i:02d}_001.edf"
        if corpus == "nmt":
            _write(root / label / loc / name)
            csv.append(f"{name},{label},{loc}")
        else:
            _write(root / "edf" / loc / label / "01_tcp_ar" / name)
    if corpus == "nmt":
        _write(root / "Labels.csv", "\n".join(csv))
    summary = build(corpus, root, out)
    assert summary["subjects"]["downstream_test"] == 2
    if corpus == "tuab":
        assert summary["subjects"]["pretrain_validation"] == 2
    assert set(_load(root, out).labels) == {0, 1}


def test_seedv(tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    for i in range(1, 17):
        for session in range(1, 4):
            _write(root / f"{i}_{session}_session.cnt")
    names = seedv.manifest.CHANNEL_NAMES
    monkeypatch.setattr(seedv.manifest, "_cnt_metadata", lambda path: (names, 200, 2_000_000))
    monkeypatch.setattr(seedv.manifest, "_positions_for_channels", lambda names: [[0, 0, 1]] * len(names))
    fake = SimpleNamespace(
        ch_names=names,
        get_data=lambda picks, start, stop, units: np.ones((len(picks), stop - start)),
    )
    monkeypatch.setattr(seedv.dataset, "_open_cnt", lambda path: fake)
    summary = build("seedv", root, out)
    assert summary["subjects"]["downstream_train"] == 12
    assert set(_load(root, out).labels) == set(range(5))


@pytest.mark.parametrize("corpus", ["nm000113", "mat"])
def test_downstream_only(corpus, tmp_path, monkeypatch):
    root, out = tmp_path / "raw", tmp_path / "manifest"
    _use_edf(monkeypatch, eegmmidb.STANDARD19_CHANNELS)
    monkeypatch.setattr(benchmark_tasks, "_positions_for_channels", positions_for_channels)
    if corpus == "nm000113":
        for i in range(15):
            for run in range(3):
                subject = f"sub-{i:02d}"
                prefix = f"{subject}_run-{run:02d}"
                _write(root / subject / "eeg" / f"{prefix}_eeg.edf")
                _write(root / subject / "eeg" / f"{prefix}_events.tsv",
                       "trial_type\tonset\tduration\nYes\t0\t2\n")
    else:
        monkeypatch.setitem(sys.modules, "scipy.signal", SimpleNamespace(resample_poly=lambda x, *a, **kw: x))
        for i in range(36):
            for state in (1, 2):
                _write(root / f"Subject{i:02d}_{state}.edf")
    build(corpus, root, out)
    labels = _load(root, out, pretrain=False).labels
    assert len(labels) == (9 if corpus == "nm000113" else 50)


def test_partial_standard_layout_preserves_names_values_and_masks():
    raw = EEGSample(
        signal=torch.arange(40, dtype=torch.float32).reshape(4, 10),
        channel_positions=torch.tensor(positions_for_channels(["O2", "T7", "Fz", "C4"])),
        channel_names=("O2", "T3", "A1", "C4"), sampling_rate_hz=160.,
        channel_mask=torch.tensor([True, True, True, False]), dataset_id="demo",
        subject_id="s", recording_id="r", canonical_subject_id="demo:s",
        canonical_recording_id="demo:r", content_checksum="a" * 64,
    )
    sample = standard19_sample(raw)
    assert sample.channel_names == ("T7", "C4", "O2")
    assert sample.canonical_subject_id == raw.canonical_subject_id
    batch = collate_eeg_samples([sample])
    assert batch.channel_names[0] == eegmmidb.STANDARD19_CHANNELS
    assert batch.channel_counts.item() == 3
    assert batch.channel_padding_mask[0].nonzero().flatten().tolist() == [7, 10, 18]
    assert batch.channel_mask[0].nonzero().flatten().tolist() == [7, 18]
    torch.testing.assert_close(batch.signal[0, [7, 18]], raw.signal[[1, 0]])
    torch.testing.assert_close(batch.observation_matrix[0, [7, 10, 18]], torch.eye(3))
    assert not batch.observation_matrix[0, ~batch.channel_padding_mask[0]].any()
    assert not batch.observation_mask[0, 10].any()


@torch.no_grad()
def test_masked_padding_preserves_differential_features():
    from Models.encoder import PRISMEEGEncoder

    sample = EEGSample(
        signal=torch.randn(2, 400), channel_names=("Fp1-F7", "Fp1-F3"),
        channel_positions=torch.tensor(positions_for_channels(["Fp1", "Fp1"])),
        electrode_positions=torch.tensor(positions_for_channels(["Fp1", "F7", "F3"])),
        reference_matrix=torch.tensor([[1., -1., 0.], [1., 0., -1.]]),
        sampling_rate_hz=200., already_differential=True, dataset_id="test",
        subject_id="s", recording_id="r", canonical_subject_id="test:s",
        canonical_recording_id="test:r", content_checksum="b" * 64,
    )
    raw = collate_eeg_samples([sample])
    aligned = collate_eeg_samples([standard19_sample(sample)])
    _check_inputs(aligned, 2)
    torch.testing.assert_close(aligned.observation_matrix[:, :2], raw.observation_matrix)
    encoder = PRISMEEGEncoder(get_config("debug_shared_private_lite").model).eval()
    a, b = encoder(raw), encoder(aligned)
    torch.testing.assert_close(a.pooled, b.pooled, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(a.spatial_covariance, b.spatial_covariance, atol=1e-4, rtol=1e-4)

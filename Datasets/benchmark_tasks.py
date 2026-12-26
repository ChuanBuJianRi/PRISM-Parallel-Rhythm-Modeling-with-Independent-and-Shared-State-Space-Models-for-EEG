"""Audited downstream adapters for NM000113 and Mental Arithmetic."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import torch

from Utils.config import DataConfig

from .base import BaseLabeledEEGDataset, EEGSample, LabeledEEGSample
from .eegmmidb.electrodes import normalize_channel_name
from .eegmmidb.reader import read_channel_uv
from .leakage import LeakageAuditCertificate, audit_manifest_partitions


NM000113_DATASET_ID = "nm000113"
MAT_DATASET_ID = "mental_arithmetic"
NM000113_TASK_ID = "imagined_speech"
MAT_TASK_ID = "mental_arithmetic"
NM000113_LABELS = ("Hello", "Help me", "Stop", "Thank you", "Yes")
MAT_OUTPUT_RATE_HZ = 200.0
MAT_WINDOW_SECONDS = 12.0
MAT_WINDOWS_PER_RECORD = 5


def _positions_for_channels(names: Sequence[str]) -> list[tuple[float, float, float]]:
    import mne

    raw_positions = mne.channels.make_standard_montage("standard_1005").get_positions()[
        "ch_pos"
    ]
    by_upper = {name.upper(): np.asarray(value) for name, value in raw_positions.items()}
    positions = []
    for name in names:
        try:
            value = by_upper[name.upper()]
        except KeyError as error:
            raise KeyError(f"unknown standard_1005 electrode label: {name!r}") from error
        value = value / np.linalg.norm(value)
        positions.append(tuple(float(item) for item in value))
    return positions


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _edf_metadata(path: Path) -> tuple[list[str], float, int, list[str]]:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        raw_names = [str(value).strip() for value in reader.getSignalLabels()]
        rates = [float(reader.getSampleFrequency(index)) for index in range(reader.signals_in_file)]
        counts = [int(value) for value in reader.getNSamples()]
        if len(set(rates)) != 1 or len(set(counts)) != 1:
            raise ValueError(f"mixed EDF sampling rates or lengths in {path}")
        names = [normalize_channel_name(name) for name in raw_names]
        return names, rates[0], counts[0], raw_names
    finally:
        reader.close()


def _base_row(
    *,
    dataset_root: Path,
    path: Path,
    dataset_id: str,
    subject_id: str,
    recording_id: str,
    split: str,
    channel_names: Sequence[str],
    sampling_rate_hz: float,
    num_samples: int,
    reference: str,
) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "subject_id": subject_id,
        "recording_id": recording_id,
        "canonical_subject_id": f"{dataset_id}:{subject_id}",
        "canonical_recording_id": f"{dataset_id}:{subject_id}:{recording_id}",
        "content_checksum": _sha256_file(path),
        "split": split,
        "signal_path": path.relative_to(dataset_root).as_posix(),
        "sampling_rate_hz": sampling_rate_hz,
        "num_samples": num_samples,
        "duration": num_samples / sampling_rate_hz,
        "channel_names": list(channel_names),
        "electrode_positions": _positions_for_channels(channel_names),
        "reference": reference,
        "physical_unit": "uV",
        "already_differential": False,
        "montage": "native",
    }


def build_nm000113_manifest_rows(dataset_root: Path) -> list[dict[str, Any]]:
    label_to_target = {label: index for index, label in enumerate(NM000113_LABELS)}
    split_for_run = {
        "00": "downstream_train",
        "01": "downstream_validation",
        "02": "downstream_test",
    }
    rows: list[dict[str, Any]] = []
    for signal_path in sorted(dataset_root.glob("sub-*/eeg/*_eeg.edf")):
        stem = signal_path.name.removesuffix("_eeg.edf")
        subject_id = stem.split("_", 1)[0]
        run = stem.rsplit("run-", 1)[-1]
        if run not in split_for_run:
            raise ValueError(f"unsupported NM000113 run in {signal_path}")
        events_path = signal_path.with_name(stem + "_events.tsv")
        events: list[dict[str, Any]] = []
        with events_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for raw in csv.DictReader(handle, delimiter="\t"):
                label = str(raw["trial_type"]).strip()
                if label not in label_to_target:
                    raise ValueError(f"unknown imagined-speech label {label!r}")
                events.append(
                    {
                        "onset": float(raw["onset"]),
                        "duration": float(raw["duration"]),
                        "target": label_to_target[label],
                        "label": label,
                    }
                )
        names, rate, count, _ = _edf_metadata(signal_path)
        row = _base_row(
            dataset_root=dataset_root,
            path=signal_path,
            dataset_id=NM000113_DATASET_ID,
            subject_id=subject_id,
            recording_id=f"run-{run}",
            split=split_for_run[run],
            channel_names=names,
            sampling_rate_hz=rate,
            num_samples=count,
            reference="unknown",
        )
        row.update({"task_id": NM000113_TASK_ID, "events": events})
        rows.append(row)
    if len(rows) != 45:
        raise ValueError(f"expected 45 NM000113 recordings, found {len(rows)}")
    return rows


def _mat_subject_split(subject_ids: Sequence[str], seed: int = 2026) -> dict[str, str]:
    shuffled = sorted(set(subject_ids))
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) != 36:
        raise ValueError(f"expected 36 MAT subjects, found {len(shuffled)}")
    validation = set(shuffled[:5])
    test = set(shuffled[5:10])
    return {
        subject: (
            "downstream_validation"
            if subject in validation
            else "downstream_test"
            if subject in test
            else "downstream_train"
        )
        for subject in shuffled
    }


def build_mat_manifest_rows(dataset_root: Path, seed: int = 2026) -> list[dict[str, Any]]:
    signal_paths = sorted(dataset_root.glob("Subject??_[12].edf"))
    split = _mat_subject_split([path.stem.split("_")[0] for path in signal_paths], seed)
    rows: list[dict[str, Any]] = []
    for signal_path in signal_paths:
        subject_id, state = signal_path.stem.split("_")
        _, source_rate, source_count, raw_names = _edf_metadata(signal_path)
        selected_raw = [
            name
            for name in raw_names
            if "ECG" not in name.upper() and "A2-A1" not in name.upper()
        ]
        channel_names = [normalize_channel_name(name) for name in selected_raw]
        output_count = int(round(source_count * MAT_OUTPUT_RATE_HZ / source_rate))
        row = _base_row(
            dataset_root=dataset_root,
            path=signal_path,
            dataset_id=MAT_DATASET_ID,
            subject_id=subject_id,
            recording_id=f"state-{state}",
            split=split[subject_id],
            channel_names=channel_names,
            sampling_rate_hz=MAT_OUTPUT_RATE_HZ,
            num_samples=output_count,
            reference="interconnected_ears",
        )
        row.update(
            {
                "task_id": MAT_TASK_ID,
                "target": 0 if state == "1" else 1,
                "source_sampling_rate_hz": source_rate,
                "source_num_samples": source_count,
                "source_channel_names": selected_raw,
            }
        )
        rows.append(row)
    if len(rows) != 72:
        raise ValueError(f"expected 72 MAT recordings, found {len(rows)}")
    return rows


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _certificate(
    rows: Sequence[dict[str, Any]],
    *,
    dataset_root: Path,
    split_unit: str,
    verify_content_files: bool,
) -> LeakageAuditCertificate:
    partitions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        partitions.setdefault(str(row["split"]), []).append(row)
    return audit_manifest_partitions(
        partitions,
        split_unit=split_unit,
        require_content_checksums=True,
        dataset_root=dataset_root,
        verify_content_files=verify_content_files,
    )


def _read_channels(
    path: Path,
    *,
    source_channel_names: Sequence[str],
    start_sample: int,
    num_samples: int,
) -> torch.Tensor:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        labels = [str(value).strip() for value in reader.getSignalLabels()]
        lookup = {name: index for index, name in enumerate(labels)}
        lookup.update(
            {normalize_channel_name(name): index for index, name in enumerate(labels)}
        )
        channels = [
            read_channel_uv(reader, lookup[name], start=start_sample, n=num_samples)
            for name in source_channel_names
        ]
    finally:
        reader.close()
    return torch.from_numpy(np.stack(channels))


@dataclass(frozen=True)
class _Trial:
    row_index: int
    start_sample: int
    num_samples: int
    target: int
    label: str


class NM000113Dataset(BaseLabeledEEGDataset):
    def __init__(self, rows, dataset_root, split, task_id, certificate):
        if task_id != NM000113_TASK_ID:
            raise ValueError(f"unsupported NM000113 task_id: {task_id!r}")
        self.rows = [row for row in rows if row["split"] == split]
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self.trials: list[_Trial] = []
        for row_index, row in enumerate(self.rows):
            rate = float(row["sampling_rate_hz"])
            for event in row["events"]:
                self.trials.append(
                    _Trial(
                        row_index,
                        int(round(float(event["onset"]) * rate)),
                        int(round(float(event["duration"]) * rate)),
                        int(event["target"]),
                        str(event["label"]),
                    )
                )

    def __len__(self):
        return len(self.trials)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(item.target for item in self.trials)

    @property
    def trial_sampling_rates_hz(self):
        return tuple(float(self.rows[item.row_index]["sampling_rate_hz"]) for item in self.trials)

    @property
    def class_counts(self):
        targets = [trial.target for trial in self.trials]
        return tuple(targets.count(index) for index in range(len(NM000113_LABELS)))

    def __getitem__(self, index):
        trial = self.trials[index]
        row = self.rows[trial.row_index]
        names = tuple(str(value) for value in row["channel_names"])
        signal = _read_channels(
            self.dataset_root / row["signal_path"],
            source_channel_names=names,
            start_sample=trial.start_sample,
            num_samples=trial.num_samples,
        )
        positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
        eeg = EEGSample(
            signal=signal,
            dataset_id=row["dataset_id"], subject_id=row["subject_id"],
            recording_id=row["recording_id"], canonical_subject_id=row["canonical_subject_id"],
            canonical_recording_id=row["canonical_recording_id"], content_checksum=row["content_checksum"],
            channel_positions=positions, electrode_positions=positions.clone(),
            channel_names=names, electrode_names=names,
            channel_mask=torch.ones(len(names), dtype=torch.bool),
            sampling_rate_hz=float(row["sampling_rate_hz"]), reference=row["reference"],
            already_differential=False, amplitude_scale=None,
            core_mask=torch.ones(trial.num_samples, dtype=torch.bool),
            metadata={"montage": "native", "physical_unit": "uV", "split": self.split, "event_label": trial.label},
        )
        return LabeledEEGSample(eeg=eeg, target=trial.target, task_id=self.task_id, split=self.split)


@dataclass(frozen=True)
class _MATWindow:
    row_index: int
    source_start_sample: int
    source_num_samples: int


class MATDataset(BaseLabeledEEGDataset):
    def __init__(self, rows, dataset_root, split, task_id, certificate):
        if task_id != MAT_TASK_ID:
            raise ValueError(f"unsupported MAT task_id: {task_id!r}")
        self.rows = [row for row in rows if row["split"] == split]
        self.dataset_root = dataset_root
        self.split = split
        self.task_id = task_id
        self.leakage_audit_certificate = certificate
        self.windows: list[_MATWindow] = []
        for row_index, row in enumerate(self.rows):
            rate = float(row["source_sampling_rate_hz"])
            window = int(round(MAT_WINDOW_SECONDS * rate))
            maximum = int(row["source_num_samples"]) - window
            for window_index in range(MAT_WINDOWS_PER_RECORD):
                start = int(round(maximum * window_index / (MAT_WINDOWS_PER_RECORD - 1)))
                self.windows.append(_MATWindow(row_index, start, window))

    def __len__(self):
        return len(self.windows)

    @property
    def labels(self) -> tuple[int, ...]:
        return tuple(int(self.rows[item.row_index]["target"]) for item in self.windows)

    @property
    def trial_sampling_rates_hz(self):
        return (MAT_OUTPUT_RATE_HZ,) * len(self.windows)

    @property
    def class_counts(self):
        targets = [int(row["target"]) for row in self.rows]
        return tuple(targets.count(index) for index in (0, 1))

    def __getitem__(self, index):
        from scipy.signal import resample_poly

        item = self.windows[index]
        row = self.rows[item.row_index]
        signal = _read_channels(
            self.dataset_root / row["signal_path"],
            source_channel_names=row["source_channel_names"],
            start_sample=item.source_start_sample,
            num_samples=item.source_num_samples,
        )
        source_rate = int(round(float(row["source_sampling_rate_hz"])))
        output_rate = int(round(MAT_OUTPUT_RATE_HZ))
        signal = torch.from_numpy(
            resample_poly(signal.numpy(), output_rate, source_rate, axis=-1).astype(np.float32)
        )
        names = tuple(str(value) for value in row["channel_names"])
        positions = torch.tensor(row["electrode_positions"], dtype=torch.float32)
        eeg = EEGSample(
            signal=signal,
            dataset_id=row["dataset_id"], subject_id=row["subject_id"],
            recording_id=row["recording_id"], canonical_subject_id=row["canonical_subject_id"],
            canonical_recording_id=row["canonical_recording_id"], content_checksum=row["content_checksum"],
            channel_positions=positions, electrode_positions=positions.clone(),
            channel_names=names, electrode_names=names,
            channel_mask=torch.ones(len(names), dtype=torch.bool),
            sampling_rate_hz=MAT_OUTPUT_RATE_HZ, reference=row["reference"],
            already_differential=False, amplitude_scale=None,
            core_mask=torch.ones(signal.shape[-1], dtype=torch.bool),
            metadata={"montage": "native", "physical_unit": "uV", "split": self.split},
        )
        return LabeledEEGSample(eeg=eeg, target=int(row["target"]), task_id=self.task_id, split=self.split)


def build_downstream_dataset_from_manifest(
    manifest_path: Path,
    *,
    split: str,
    task_id: str,
    data_config: DataConfig,
    montage: str = "native",
):
    if montage != "native":
        raise ValueError("NM000113 and MAT adapters require montage='native'")
    rows = load_jsonl(manifest_path)
    root = Path(data_config.dataset_root).expanduser().resolve()
    certificate = _certificate(
        rows,
        dataset_root=root,
        split_unit=data_config.split_unit,
        verify_content_files=data_config.verify_content_checksums,
    )
    dataset_id = str(rows[0]["dataset_id"])
    dataset_type = {
        NM000113_DATASET_ID: NM000113Dataset,
        MAT_DATASET_ID: MATDataset,
    }.get(dataset_id)
    if dataset_type is None:
        raise ValueError(f"unsupported benchmark dataset_id: {dataset_id!r}")
    return dataset_type(rows, root, split, task_id, certificate)

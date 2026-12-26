"""Prepare recording-level EEG from a split CSV and numeric NPZ files."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from Datasets.leakage import KNOWN_PARTITIONS, REQUIRED_ID_FIELDS, _sha256_file
from Datasets.npz_dataset import FORMAT, audit_records


def _sources(csv_path):
    required = {"path", "split", *REQUIRED_ID_FIELDS}
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if not required <= fields or fields - required - {"label"}:
            raise ValueError(f"Expected CSV fields {sorted(required)} and optional label")
        for line, item in enumerate(reader, start=2):
            if None in item or not all((item.get(k) or "").strip() for k in required):
                raise ValueError(f"Missing or extra CSV value on line {line}")
            row = {k: (v or "").strip() for k, v in item.items()}
            path = csv_path.parent / row.pop("path")
            if path.suffix.lower() != ".npz":
                raise ValueError(f"Expected an NPZ file on line {line}")
            with np.load(path, allow_pickle=False) as arrays:
                yield row, arrays


def _demo_sources():
    """Synthetic binary classification example for CLI integration tests."""
    rng = np.random.default_rng(2026)
    positions = rng.standard_normal((10, 3))
    positions[:, 2] = np.abs(positions[:, 2])
    positions /= np.linalg.norm(positions, axis=1, keepdims=True)
    time = np.arange(1024) / 128
    for split in sorted(KNOWN_PARTITIONS):
        for i in range(2):
            identity = f"synthetic-{split}-{i}"
            row = dict(dataset_id="prism_demo", subject_id=identity, recording_id=identity,
                       canonical_subject_id=identity, canonical_recording_id=identity, split=split)
            if split.startswith("downstream_"):
                row["label"] = str(i)
            signal = 10 * positions[:, :1] * np.sin(2 * np.pi * (8 + i * 6) * time)
            signal += rng.standard_normal(signal.shape)
            yield row, {"signal": signal, "positions": positions, "sampling_rate_hz": 128.0}


def _record(row, arrays, window, halo, destination, demo):
    split = row["split"]
    if split not in KNOWN_PARTITIONS:
        raise ValueError(f"Unknown partition {split!r}")
    required = {"signal", "positions", "sampling_rate_hz"}
    allowed = required | {"channel_names", "channel_mask", "observation_mask", "labels"}
    if not required <= set(arrays) or set(arrays) - allowed:
        raise ValueError(f"Missing or unknown NPZ fields in {row['recording_id']}")
    raw = arrays["signal"]
    if raw.ndim != 2 or raw.dtype.kind not in "fiu" or raw.shape[0] < 2:
        raise ValueError("Expected real signal [channels, samples] with at least two channels")
    signal = np.array(raw, dtype=np.float32, order="C", copy=True)
    channels, length = signal.shape
    positions = np.asarray(arrays["positions"], dtype=np.float32)
    if (positions.shape != (channels, 3) or not np.isfinite(positions).all()
            or (np.linalg.norm(positions, axis=1) < 1e-8).any()):
        raise ValueError("Expected finite nonzero positions [channels, 3]")
    rate = float(np.asarray(arrays["sampling_rate_hz"]).item())
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Expected a positive finite sampling rate")
    width = round(window * rate)
    if width < 16 or length < width:
        raise ValueError(f"Each recording needs at least one full core of 16+ samples, got {length}")
    names = []
    if "channel_names" in arrays:
        keys = arrays["channel_names"]
        if keys.shape != (channels,) or keys.dtype.kind != "U":
            raise ValueError("Expected one Unicode channel name per channel")
        names = keys.tolist()
    for key, shape in (("channel_mask", (channels,)), ("observation_mask", signal.shape)):
        if key in arrays:
            valid = arrays[key]
            if valid.shape != shape or valid.dtype.kind != "b":
                raise ValueError(f"{key} must be boolean with shape {shape}")
            signal[~valid] = np.nan
    finite = np.isfinite(signal)
    signal[~finite] = np.nan
    for start in range(0, length - width + 1, width):
        if finite[:, start:start + width].any(axis=1).sum() < 2:
            raise ValueError(f"Fewer than two visible channels at sample {start}")
    label = row.pop("label", "")
    if split.startswith("pretrain_"):
        if label or "labels" in arrays:
            raise ValueError("Remove labels from pretraining recordings")
    else:
        if bool(label) == ("labels" in arrays):
            raise ValueError("Provide either a CSV label or per-core NPZ labels for downstream data")
        values = np.full(length // width, int(label)) if label else arrays["labels"]
        if values.shape != (length // width,) or values.dtype.kind not in "iu" or (values < 0).any():
            raise ValueError("Expected one nonnegative class ID per full core")
        row["labels"] = values.tolist()
    np.save(destination, signal, allow_pickle=False)
    return dict(row, format=FORMAT, is_demo=demo, signal_path=f"recordings/{destination.name}",
                content_checksum=_sha256_file(destination), samples=length, positions=positions.tolist(),
                channel_names=names, sampling_rate_hz=rate, window_samples=width, halo_samples=round(halo * rate))


def prepare(output, *, csv_path=None, demo=False, window_seconds=None, halo_seconds=None):
    """Stage all recordings and publish the directory only after an audit."""
    if (csv_path is not None) == demo:
        raise ValueError("Provide exactly one of csv_path and demo")
    window = (2.0 if demo else 10.0) if window_seconds is None else window_seconds
    halo = (0.25 if demo else 1.0) if halo_seconds is None else halo_seconds
    if not math.isfinite(window) or window <= 0 or not math.isfinite(halo) or halo < 0:
        raise ValueError("Window must be positive and halo must be nonnegative")
    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose an empty output directory, found {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = _demo_sources() if demo else _sources(Path(csv_path).expanduser())
    with TemporaryDirectory(dir=output.parent) as staging:
        root = Path(staging) / "prepared"
        (root / "recordings").mkdir(parents=True)
        rows = [
            _record(row, data, window, halo, root / "recordings" / f"{i:08d}.npy", demo)
            for i, (row, data) in enumerate(sources)
        ]
        audit_records(rows, root)
        with (root / "manifest.jsonl").open("w", encoding="utf-8") as handle:
            for record in rows:
                handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + "\n")
        root.rename(output)
    return output / "manifest.jsonl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Create a deterministic synthetic fixture")
    source.add_argument("--csv", type=Path, help="Input recording index")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-seconds", type=float, help="Core duration, default 10 s or 2 s for demo")
    parser.add_argument("--halo-seconds", type=float, help="Context on each side, default 1 s or 0.25 s for demo")
    args = parser.parse_args()
    print(prepare(args.output, csv_path=args.csv, demo=args.demo, window_seconds=args.window_seconds,
                  halo_seconds=args.halo_seconds))


if __name__ == "__main__":
    main()

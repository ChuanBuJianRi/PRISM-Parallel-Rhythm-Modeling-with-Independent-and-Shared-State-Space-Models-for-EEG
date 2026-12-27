"""Extract 64-channel EEGMMIDB trials and disjoint future rhythm targets."""

import argparse
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from Datasets.eegmmidb.electrodes import normalize_channel_name, positions_for_channels
from Downstream.four_segment_data import _FS, _RUNS, _VALID, _partitions, _private_opener


SITES = ("F3", "F4", "C3", "C4", "P3", "P4")
_TASKS = (_RUNS, (3, 7, 11), (6, 10, 14), (5, 9, 13))
_EVENT = re.compile(rb"([+]\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14T([012])\x14")
_EDF = re.compile(r"(?:.*/)?S(\d{3})/S\1R(\d{2})\.edf")


def _participants():
    people = np.repeat(_VALID, 45)
    return tuple(tuple(map(int, np.unique(people[m]))) for m in _partitions(people))


TRAIN_IDS, VAL_IDS, TEST_IDS = _participants()


def _targets(trials: np.ndarray, names: list[str]) -> np.ndarray:
    """For each 2 s prefix at offset 0, 0.5 or 1 s, score the next 0.5 s."""
    centers = [names.index(s) for s in SITES]
    neighbors = [[names.index(s[0] + str(int(s[1]) + d)) for d in (-2, 2)] for s in SITES]
    # The label uses the original calibrated samples, before montage selection,
    # referencing, resampling or rounding to float32.
    future = trials[:, :, 320:]
    local = future[:, centers] - future[:, neighbors].mean(axis=2)
    frames = local.reshape(15, 6, 3, 80).transpose(0, 2, 1, 3)
    window = np.hanning(80)
    spectrum = np.fft.rfft((frames - frames.mean(-1, keepdims=True)) * window)
    power = np.abs(spectrum) ** 2 / (window @ window)
    # 2 Hz per bin, inclusive 10–12 Hz and 18–26 Hz.
    bands = np.stack((power[..., 5:7].mean(-1), power[..., 9:14].mean(-1)), axis=-1)
    return np.log(bands + 1e-8).astype(np.float32)


def _read_run(data: bytes):
    """Decode 15 complete cue windows with all physical electrodes in EDF order."""
    header, n = int(data[184:192]), int(data[236:244])
    if (data[192:197] != b"EDF+C" or int(data[252:256]) != 65
            or header != 256 * 66 or n < 1 or float(data[244:252]) != 1):
        raise ValueError("Expected 64 electrodes and annotations in one-second EDF+C records")

    def fields(offset, width=8):
        start = 256 + 65 * offset
        return [data[i:i + width].decode("ascii").strip()
                for i in range(start, start + 65 * width, width)]

    labels = fields(0, 16)
    names = [normalize_channel_name(s) for s in labels[:-1]]
    if len(set(names)) != 64 or labels[-1] != "EDF Annotations":
        raise ValueError("Invalid or duplicate channel names")
    positions_for_channels(names)
    samples = list(map(int, fields(216)))
    if set(samples[:-1]) != {_FS} or samples[-1] <= 0 or set(fields(96)[:-1]) != {"uV"}:
        raise ValueError("Expected 64 EEG channels in microvolts at 160 Hz")
    if len(data) != header + 2 * n * sum(samples):
        raise ValueError("Invalid EEG record length")
    limits = np.array([fields(k)[:-1] for k in (104, 112, 120, 128)], dtype=float)
    lo, hi, dmin, dmax = limits[:, :, None]
    if not np.isfinite(limits).all() or np.any(hi <= lo) or np.any(dmax <= dmin):
        raise ValueError("Invalid EDF calibration")

    raw = np.frombuffer(data, dtype="<i2", offset=header).reshape(n, sum(samples))
    events = _EVENT.findall(raw[:, 64 * _FS:].tobytes())
    times = [round(float(onset) * _FS) for onset, _, _ in events] + [n * _FS]
    starts, y = [], []
    for i, (_, duration, code) in enumerate(events):
        if code == b"0":
            continue
        start = times[i] + 80
        if float(duration) < 4 or start + 560 > min(times[i + 1], n * _FS):
            raise ValueError("Cue does not cover the complete 0.5–4 s trial")
        starts.append(start)
        y.append(int(code) - 1)
    if len(y) != 15 or set(y) != {0, 1} or np.any(np.diff(starts) < 560):
        raise ValueError("Expected 15 non-overlapping trials with both labels")

    eeg = raw[:, :64 * _FS].reshape(n, 64, _FS).transpose(1, 0, 2).reshape(64, -1)
    uv = (eeg - dmin) * ((hi - lo) / (dmax - dmin)) + lo
    trials = np.stack([uv[:, i:i + 560] for i in starts])
    targets = _targets(trials, names)
    x = trials.astype(np.float32)
    if not np.isfinite(x).all() or not np.isfinite(targets).all():
        raise ValueError("Non-finite samples or targets")
    return x, targets, np.asarray(y, dtype=np.int64), names


def prepare(archive: Path, output: Path) -> None:
    """Write task-major training records and imagery-only validation and test sets."""
    if output.exists():
        raise FileExistsError(output)
    plan = {
        "train": (TRAIN_IDS, _TASKS),
        "val": (VAL_IDS, (_RUNS,)),
        "test": (TEST_IDS, (_RUNS,)),
    }
    with ZipFile(archive) as source:
        members = {}
        for entry in source.infolist():
            match = _EDF.fullmatch(entry.filename)
            if match:
                key = tuple(map(int, match.groups()))
                if key in members:
                    raise ValueError("Duplicate EDF recording")
                members[key] = entry
        order = {part: [(s, r) for task in tasks for s in people for r in task]
                 for part, (people, tasks) in plan.items()}
        if any(key not in members for rows in order.values() for key in rows):
            raise ValueError("Missing required EEGMMIDB recordings")
        output.mkdir(mode=0o700, parents=True)
        first_names = None
        for part, rows in order.items():
            x = np.empty((len(rows), 15, 64, 560), dtype=np.float32)
            targets = np.empty((len(rows), 15, 3, 6, 2), dtype=np.float32)
            y = np.empty((len(rows), 15), dtype=np.int64)
            for i, key in enumerate(rows):
                x[i], targets[i], y[i], names = _read_run(source.read(members[key]))
                if first_names is None:
                    first_names = names
                if names != first_names:
                    raise ValueError(f"Inconsistent electrode order in {members[key].filename}")
            ids, runs = np.asarray(rows, dtype=np.int64).T
            with open(output / f"{part}.npz", "xb", opener=_private_opener) as f:
                np.savez(f, x=x, targets=targets, y=y, ids=ids, names=first_names, runs=runs)
            print(f"Saved {part} with {len(rows)} recordings and 64 electrodes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)

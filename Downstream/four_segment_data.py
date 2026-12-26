"""Prepare the 19-channel, two-second EEGMMIDB left/right imagery pilot."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch
from torch import Tensor

from Datasets.eegmmidb.electrodes import normalize_channel_name, positions_for_channels
from Datasets.eegmmidb.montages import STANDARD19_CHANNELS


_FS = 160
_RUNS = (4, 8, 12)
_EDF = re.compile(r"(?:.*/)?S([0-9]{3})/S\1R(04|08|12)\.edf")
_CUE = re.compile(rb"([+]\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14T([12])\x14")
# In v1.0.0 S088, S092 and S100 have other sample rates. S104R08 lacks
# the full set of 15 cues. Only participants with all three runs are used.
_VALID = sorted(set(range(1, 110)) - {88, 92, 100, 104})
_DEV = [
    2, 4, 6, 8, 17, 19, 20, 24, 27, 28, 29, 31, 39, 40, 42, 43,
    45, 47, 48, 57, 61, 70, 72, 76, 83, 90, 93, 96, 98, 102, 103, 105,
]
_XYZ = np.asarray(positions_for_channels(STANDARD19_CHANNELS), dtype=np.float32)


def _read_run(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode the fixed EDF+C layout of EEGMMIDB v1.0.0 in memory."""
    header = int(data[184:192])
    records, seconds, channels = int(data[236:244]), float(data[244:252]), int(data[252:256])
    if (data[192:197] != b"EDF+C" or seconds != 1 or channels != 65
            or header != 256 * (channels + 1)):
        raise ValueError("Expected 64 EEG signals and an annotation channel in 1 s EDF+C records")

    def fields(offset: int, width: int = 8) -> list[str]:
        start = 256 + channels * offset
        return [data[i:i + width].decode("ascii").strip()
                for i in range(start, start + channels * width, width)]

    names = [normalize_channel_name(name) for name in fields(0, 16)]
    if names[-1] != "EDF Annotations" or len(set(names)) != channels:
        raise ValueError("Unexpected EDF labels")
    indices = [names.index(name) for name in STANDARD19_CHANNELS]
    samples = list(map(int, fields(216)))
    if set(samples[:-1]) != {_FS} or samples[-1] <= 0:
        raise ValueError("Expected 160 Hz signals and EDF annotations")
    if records < 1 or len(data) != header + 2 * records * sum(samples):
        raise ValueError("Invalid EDF record length")
    units = fields(96)
    if any(units[i] != "uV" for i in indices):
        raise ValueError("Expected EEG in microvolts")
    lo, hi, dmin, dmax = (np.asarray(fields(k), dtype=float)[indices, None]
                          for k in (104, 112, 120, 128))
    if np.any(hi <= lo) or np.any(dmax <= dmin):
        raise ValueError("Invalid EDF calibration")

    raw = np.frombuffer(data, dtype="<i2", offset=header).reshape(records, sum(samples))
    eeg = raw[:, :64 * _FS].reshape(records, 64, _FS)[:, indices]
    eeg = eeg.transpose(1, 0, 2).reshape(len(indices), -1)
    uv = (lo + (eeg - dmin) * ((hi - lo) / (dmax - dmin))).astype(np.float32)
    if not np.isfinite(uv).all():
        raise ValueError("Non-finite calibrated EEG")
    cues = _CUE.findall(raw[:, 64 * _FS:].tobytes())
    if len(cues) != 15 or {label for _, _, label in cues} != {b"1", b"2"}:
        raise ValueError("Expected 15 left/right imagery cues per run")
    if any(float(duration) < 2.5 for _, duration, _ in cues):
        raise ValueError("Cue ends before the end of the imagery window")
    starts = [round((float(onset) + 0.5) * _FS) for onset, _, _ in cues]
    if starts[-1] + 2 * _FS > uv.shape[1] or np.any(np.diff(starts) < 2 * _FS):
        raise ValueError("Overlapping or truncated imagery windows")
    x = np.stack([uv[:, i:i + 2 * _FS] for i in starts])
    y = np.asarray([int(label) - 1 for _, _, label in cues], dtype=np.int64)
    return x, y


def prepare_mi(archive: Path, output: Path) -> None:
    """Extract one window per cue in subject, run and onset order."""
    if output.exists():
        raise FileExistsError(output)
    with ZipFile(archive) as source:
        members = {}
        for entry in source.infolist():
            match = _EDF.fullmatch(entry.filename)
            if match:
                key = tuple(map(int, match.groups()))
                if key in members:
                    raise ValueError("Duplicate imagery recording")
                members[key] = entry
        if members.keys() != {(s, r) for s in range(1, 110) for r in _RUNS}:
            raise ValueError("Expected R04, R08 and R12 for all 109 EEGMMIDB participants")
        runs = [_read_run(source.read(members[s, r])) for s in _VALID for r in _RUNS]

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "xb", opener=_private_opener) as f:
        np.savez(f, x=np.concatenate([x for x, _ in runs]),
                 y=np.concatenate([y for _, y in runs]),
                 subject=np.repeat(np.asarray(_VALID, dtype=np.int64), 45),
                 fs=np.asarray(_FS), xyz=_XYZ, names=np.asarray(STANDARD19_CHANNELS))


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _partitions(subject: np.ndarray) -> list[np.ndarray]:
    if not np.array_equal(subject, np.repeat(_VALID, 45)):
        raise ValueError("Expected 45 consecutive trials for each of 105 eligible participants")
    # Preserve the development cohort of the earlier pilot. S109 also
    # appeared in a prior eyes-open/closed experiment and stays out of test.
    order = np.random.default_rng(3719).permutation(_DEV)
    return [np.isin(subject, order[:24]), np.isin(subject, order[24:]),
            ~np.isin(subject, _DEV + [109])]


def _resample(x: Tensor) -> Tensor:
    """Interpolate each window to 200 Hz, then apply common average reference."""
    freq = torch.fft.rfft(x, norm="forward")
    freq[..., [0, 120]] = 0  # DC and 60 Hz in a 2 s window
    freq[..., -1] *= 0.5  # the old Nyquist bin becomes a conjugate pair
    signal = torch.fft.irfft(freq, n=400, norm="forward")
    signal -= signal.mean(1, keepdim=True)
    return signal


def load_mi(path: Path) -> tuple[list[tuple[Tensor, Tensor, Tensor]], Tensor]:
    """Return train/validation/test triples (microvolts, label, subject) and XYZ."""
    with np.load(path, allow_pickle=False) as data:
        if (data["fs"].item() != _FS or not np.array_equal(data["names"], STANDARD19_CHANNELS)
                or not np.array_equal(data["xyz"], _XYZ)):
            raise ValueError("Expected EEGMMIDB standard 19-channel montage at 160 Hz")
        subject = data["subject"]
        masks = _partitions(subject)
        x, y = data["x"], data["y"]
        if (x.shape != (len(subject), 19, 320) or x.dtype != np.float32
                or not np.isfinite(x).all()):
            raise ValueError("Expected finite float32 EEG windows of shape [trials, 19, 320]")
        if (y.shape != subject.shape or not np.isin(y, (0, 1)).all()
                or np.any(np.ptp(y.reshape(-1, 15), axis=1) == 0)):
            raise ValueError("Expected both binary labels in every imagery run")
    x = torch.from_numpy(x)
    y = torch.as_tensor(y, dtype=torch.float32)
    ids = torch.as_tensor(subject, dtype=torch.int64)
    return [(_resample(x[m]), y[m], ids[m]) for m in masks], torch.from_numpy(_XYZ.copy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Complete EEGMMIDB v1.0.0 ZIP")
    parser.add_argument("--output", type=Path, required=True, help="New mi.npz file")
    args = parser.parse_args()
    prepare_mi(args.archive, args.output)
    print(f"Saved {len(_VALID) * 45} imagery windows to {args.output}")


if __name__ == "__main__":
    main()

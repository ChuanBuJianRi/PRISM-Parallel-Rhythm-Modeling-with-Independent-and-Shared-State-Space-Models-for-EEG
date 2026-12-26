"""EDF reading helpers for EEGMMIDB."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .electrodes import normalize_channel_name, positions_for_channels


def read_channel_uv(reader, index: int, *, start: int = 0, n: int | None = None) -> np.ndarray:
    """Read EDF physical samples and convert the selected channel to microvolts."""
    unit = reader.getPhysicalDimension(index)
    normalized = (unit or "").strip().replace("µ", "u").replace("μ", "u").lower()
    factors = {"uv": 1.0, "mv": 1_000.0, "v": 1_000_000.0, "nv": 0.001}
    if normalized not in factors:
        raise ValueError(f"Unsupported EDF physical unit {unit!r} on channel {index}")
    samples = reader.readSignal(index, start=start, n=n)
    return np.asarray(samples, dtype=np.float32) * factors[normalized]


@dataclass(frozen=True)
class EDFRecording:
    signal: Tensor
    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    physical_unit: str


@lru_cache(maxsize=32)
def _read_edf(path: Path) -> EDFRecording:
    import pyedflib

    reader = pyedflib.EdfReader(str(path))
    try:
        channel_names = tuple(
            normalize_channel_name(label)
            for label in reader.getSignalLabels()
        )
        sampling_rate_hz = float(reader.getSampleFrequency(0))
        if any(
            abs(float(reader.getSampleFrequency(index)) - sampling_rate_hz) > 1e-6
            for index in range(reader.signals_in_file)
        ):
            raise ValueError(f"mixed sampling rates are unsupported in {path}")
        stacked = np.stack(
            [read_channel_uv(reader, index) for index in range(reader.signals_in_file)],
            axis=0,
        )
    finally:
        reader.close()
    signal = torch.from_numpy(stacked.astype(np.float32, copy=False))
    return EDFRecording(
        signal=signal,
        channel_names=channel_names,
        sampling_rate_hz=sampling_rate_hz,
        physical_unit="uV",
    )


def load_recording_segment(
    path: Path,
    *,
    channel_names: list[str],
    start_sample: int,
    num_samples: int,
) -> tuple[Tensor, Tensor, tuple[str, ...]]:
    recording = _read_edf(path)
    lookup = {name: index for index, name in enumerate(recording.channel_names)}
    indices = [lookup[name] for name in channel_names]
    end = start_sample + num_samples
    if end > recording.signal.shape[1]:
        raise IndexError(
            f"segment [{start_sample}:{end}) exceeds recording length "
            f"{recording.signal.shape[1]} for {path}"
        )
    segment = recording.signal.index_select(0, torch.tensor(indices))[
        :, start_sample:end
    ].clone()
    positions = torch.tensor(
        positions_for_channels(channel_names),
        dtype=torch.float32,
    )
    return segment, positions, tuple(channel_names)

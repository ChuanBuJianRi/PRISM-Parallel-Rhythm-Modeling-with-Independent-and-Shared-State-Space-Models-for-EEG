"""NMT channel normalization and standard 10-20 electrode positions."""

from __future__ import annotations

from math import sqrt
import re

from ..eegmmidb.electrodes import lookup_electrode_position


_CANONICAL_NAMES = {
    name.upper(): name
    for name in (
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "O1",
        "O2",
        "A1",
        "A2",
    )
}
_LEGACY_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_REFERENCE_SUFFIX = re.compile(r"-(?:REF|LE|AVG|AR)$", re.IGNORECASE)

# MNE standard_1005 coordinates. They are normalized below to match PRISM's
# unit-sphere coordinate convention.
_AURICULAR_RAW = {
    "A1": (-0.0860761, -0.0249897, -0.0679860),
    "A2": (0.0857939, -0.0250093, -0.0680310),
}


def normalize_channel_name(name: str) -> str:
    cleaned = name.strip().rstrip(".")
    if cleaned.upper().startswith("EEG "):
        cleaned = cleaned[4:].strip()
    cleaned = _REFERENCE_SUFFIX.sub("", cleaned).strip()
    upper = _LEGACY_ALIASES.get(cleaned.upper(), cleaned.upper())
    try:
        return _CANONICAL_NAMES[upper]
    except KeyError as error:
        raise KeyError(f"unsupported NMT EEG channel label: {name!r}") from error


def _unit_vector(values: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = sqrt(sum(value * value for value in values))
    return tuple(value / norm for value in values)  # type: ignore[return-value]


def position_for_channel(name: str) -> tuple[float, float, float]:
    canonical = normalize_channel_name(name)
    if canonical in _AURICULAR_RAW:
        return _unit_vector(_AURICULAR_RAW[canonical])
    return lookup_electrode_position(canonical)


def positions_for_channels(names: list[str]) -> list[tuple[float, float, float]]:
    return [position_for_channel(name) for name in names]

"""Fixed montage definitions for EEGMMIDB robustness experiments."""

from __future__ import annotations

from typing import Literal

MontageName = Literal["full64", "subset32", "standard19"]

STANDARD19_CHANNELS: tuple[str, ...] = (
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
)

SUBSET32_CHANNELS: tuple[str, ...] = (
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "Af7",
    "Af3",
    "Af4",
    "Fc5",
    "Fc3",
    "Fcz",
    "Fc4",
    "Fc6",
    "C5",
    "C3",
    "Cz",
    "C4",
    "C6",
    "Cp5",
    "Cp3",
    "Cpz",
    "Cp4",
    "Cp6",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
)

MONTAGE_CHANNELS: dict[MontageName, tuple[str, ...]] = {
    "standard19": STANDARD19_CHANNELS,
    "subset32": SUBSET32_CHANNELS,
}

MONTAGE_SAMPLE_WEIGHTS: dict[MontageName, float] = {
    "full64": 0.40,
    "subset32": 0.30,
    "standard19": 0.30,
}


def montage_channel_names(
    montage: MontageName,
    *,
    source_channel_names: list[str],
) -> list[str]:
    if montage == "full64":
        return list(source_channel_names)
    requested = MONTAGE_CHANNELS[montage]
    lookup = {name.upper(): name for name in source_channel_names}
    selected: list[str] = []
    for channel in requested:
        resolved = lookup.get(channel.upper())
        if resolved is None:
            raise KeyError(
                f"montage {montage!r} requires channel {channel!r}, "
                f"which is absent from {source_channel_names!r}"
            )
        selected.append(resolved)
    return selected

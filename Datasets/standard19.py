"""Align the built-in datasets to 19 inputs without inventing measurements."""

from dataclasses import replace

import torch

from .base import BaseEEGDataset, BaseLabeledEEGDataset, EEGSample, LabeledEEGSample
from .eegmmidb.montages import STANDARD19_CHANNELS
from .nmt.electrodes import normalize_channel_name


def standard19_sample(sample: EEGSample) -> EEGSample:
    """Select named scalp electrodes. Leave differential operators in their own basis."""
    metadata = dict(sample.metadata)
    if sample.reference_matrix is not None:
        if sample.num_channels > len(STANDARD19_CHANNELS):
            raise ValueError("More than 19 differential measurements require an explicit layout")
        # A pair such as Fp1-F7 is not a reading at Fp1. Keep the operator,
        # physical electrode list and observation order intact until collation.
        metadata["batch_channel_names"] = sample.channel_names + ("",) * (19 - sample.num_channels)
        return replace(sample, metadata=metadata)

    lookup = {}
    for i, raw in enumerate(sample.channel_names):
        try:
            name = normalize_channel_name(raw)
        except KeyError:
            continue
        if name in STANDARD19_CHANNELS:
            if name in lookup:
                raise ValueError(f"Duplicate standard electrode {name}")
            lookup[name] = i
    names = tuple(n for n in STANDARD19_CHANNELS if n in lookup)
    if len(names) < 2:
        raise ValueError("Fewer than two recognized standard scalp electrodes")
    metadata["montage"] = "standard19"
    if names != STANDARD19_CHANNELS:
        metadata["batch_channel_names"] = STANDARD19_CHANNELS
    if names == sample.channel_names:
        return replace(sample, electrode_names=names, metadata=metadata)
    indices = torch.tensor([lookup[n] for n in names], device=sample.signal.device)
    return replace(
        sample, signal=sample.signal[indices], channel_names=names, electrode_names=names,
        channel_positions=sample.channel_positions[indices],
        electrode_positions=sample.electrode_positions[indices],
        observation_mask=sample.observation_mask[indices], channel_mask=sample.channel_mask[indices],
        amplitude_scale=None, metadata=metadata,
    )


class _Standard19:
    """Apply selection after file verification, retaining the original audit and labels."""

    input_layout = "standard19"

    def __init__(self, source):
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "source"), name)


class Standard19Windows(_Standard19, BaseEEGDataset):
    def __getitem__(self, index: int) -> EEGSample:
        return standard19_sample(self.source[index])


class Standard19Trials(_Standard19, BaseLabeledEEGDataset):
    def __getitem__(self, index: int) -> LabeledEEGSample:
        item = self.source[index]
        return replace(item, eeg=standard19_sample(item.eeg))

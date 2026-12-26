"""EEGMMIDB adapter for PRISM-EEG."""

from .dataset import (
    EEGMMIDBChunkDataset,
    EEGMMIDBMontageTripletDataset,
    EEGMMIDBMotorImageryDataset,
    build_certificate,
    build_downstream_dataset_from_manifest,
    build_pretrain_dataset_from_manifest,
)
from .manifest import (
    build_downstream_manifest_rows,
    build_pretrain_manifest_rows,
    discover_recordings,
    load_jsonl,
    rows_by_partition,
    write_jsonl,
)
from .montages import (
    MONTAGE_CHANNELS,
    MONTAGE_SAMPLE_WEIGHTS,
    STANDARD19_CHANNELS,
    SUBSET32_CHANNELS,
    MontageName,
    montage_channel_names,
)
from .split import SubjectSplit, build_subject_split, load_or_create_subject_split

__all__ = [
    "EEGMMIDBChunkDataset",
    "EEGMMIDBMontageTripletDataset",
    "EEGMMIDBMotorImageryDataset",
    "MONTAGE_CHANNELS",
    "MONTAGE_SAMPLE_WEIGHTS",
    "MontageName",
    "STANDARD19_CHANNELS",
    "SUBSET32_CHANNELS",
    "SubjectSplit",
    "build_certificate",
    "build_downstream_dataset_from_manifest",
    "build_downstream_manifest_rows",
    "build_pretrain_dataset_from_manifest",
    "build_pretrain_manifest_rows",
    "build_subject_split",
    "discover_recordings",
    "load_jsonl",
    "load_or_create_subject_split",
    "montage_channel_names",
    "rows_by_partition",
    "write_jsonl",
]

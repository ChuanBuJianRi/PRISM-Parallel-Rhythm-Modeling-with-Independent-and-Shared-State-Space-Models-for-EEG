# Prepare EEG recordings

Run all commands from the repository root. `Preprocessing.prepare` accepts one
NPZ per continuous recording and a CSV that assigns each recording to a split.
It uses NumPy and PyTorch. The native dataset adapters have their own input
conventions.

## Try the synthetic fixture

```bash
python -m Preprocessing.prepare --demo --output data/demo
```

This creates `data/demo/manifest.jsonl` and ten deterministic synthetic
recordings. Each of the five partitions has two subjects, each with four
2-second cores sampled at 128 Hz over ten channels. Each downstream split
contains both example classes. The available context extends up to 0.25 s on
each side. All rows carry `is_demo=true`. Use this fixture for integration
checks only.

## Prepare your own recordings

Save real-valued EEG in microvolts with one row per electrode. Use a common
head-centered coordinate convention across all recordings. For example, given
your NumPy arrays `signal_uv` and `xyz`, save a recording sampled at 256 Hz.

```python
import numpy as np

np.savez("session_01.npz", signal=signal_uv, positions=xyz, sampling_rate_hz=256.)
```

| NPZ field | Shape | Meaning |
| --- | --- | --- |
| `signal` | C × T | Continuous EEG in µV. Invalid numbers are masked. |
| `positions` | C × 3 | Finite, nonzero electrode coordinates in signal row order. |
| `sampling_rate_hz` | scalar | Positive native sampling rate. |
| `channel_names` | C | Optional Unicode strings in electrode order. |
| `channel_mask` | C | Optional Boolean mask. True keeps the channel. |
| `observation_mask` | C × T | Optional Boolean mask. True marks a usable observation. |
| `labels` | N | Optional downstream class per complete core, in chronological order. |

NPZ files are opened with `allow_pickle=False`. Keep answers and event channels
out of the signal. Use a specialized adapter for bipolar derivations or a
montage that requires a measurement matrix.

Create `recordings.csv` with one row per recording. Paths are resolved relative
to the CSV. The table illustrates both training stages. Each referenced NPZ
must exist.

```csv
path,dataset_id,subject_id,recording_id,canonical_subject_id,canonical_recording_id,split,label
session_01.npz,labA,S01,R01,study-P01,study-001,pretrain_train,
session_02.npz,labA,S02,R02,study-P02,study-002,pretrain_validation,
session_03.npz,labA,S03,R03,study-P03,study-003,downstream_train,0
session_04.npz,labA,S04,R04,study-P04,study-004,downstream_train,1
session_05.npz,labA,S05,R05,study-P05,study-005,downstream_validation,0
session_06.npz,labA,S06,R06,study-P06,study-006,downstream_test,1
```

- Choose the splits before creating windows. Keep a stable pseudonymous
  canonical ID for a participant or recording that appears in multiple sources.
- Use nonnegative, zero-based integer classes. A CSV `label` applies to every
  core in a recording. For time-varying classes leave that cell blank and store
  an integer `labels` array in the corresponding NPZ. Omit both forms of answers
  for pretraining. A pretraining-only CSV can omit the entire `label` column.
- For downstream evaluation include train, validation and test subjects. Use
  representative class distributions for your task. The CSV above only
  illustrates the schema.

```bash
python -m Preprocessing.prepare --csv recordings.csv --output data/study \
    --window-seconds 10 --halo-seconds 1
```

The output directory must be new or empty. The converter stores each recording
once in `recordings/*.npy` as float32, retaining its native sample rate. It
checks split identities and SHA-256 hashes of the prepared signals before
publishing the manifest. Keep the recording files with the manifest. All
partitions are verified when a dataset is opened.

## Read windows

```python
from Datasets.npz_dataset import build_npz_dataset
from Datasets.collate import collate_eeg_samples

dataset = build_npz_dataset("data/demo/manifest.jsonl", "pretrain_train")
batch = collate_eeg_samples([dataset[0], dataset[1]])
print(batch.signal.shape, batch.core_mask.sum(-1))

train = build_npz_dataset("data/demo/manifest.jsonl", "downstream_train", labeled=True)
print(train[0].target)
```

The reader memory-maps each selected window. Cores are consecutive and
non-overlapping. The first core starts at sample zero. The number of complete
cores is `T // round(window_seconds * sampling_rate_hz)`. A shorter tail can
provide context for the final complete core. Context stops at recording
boundaries. The core mask excludes this context from targets, and the
observation mask excludes invalid values. The collator pads channels and time
when examples have different lengths. For mixed sampling rates, group
recordings by rate when an augmentation requires the same time shift in samples.

# Native EEG datasets

Run from the repository root. Obtain each corpus separately under its own data
agreement. These adapters index recordings in place and read the requested
signal windows during training. Keep the raw data, manifests, participant IDs
and run artifacts private.

The native readers use optional packages. Install the ones your corpus needs
after installing the core project requirements.

```bash
python -m pip install pyedflib mne scipy
```

- EDF and ISRUC REC readers use `pyedflib`.
- SEED-V uses MNE for CNT files. SEED-V, NM000113 and MAT use MNE electrode positions.
- SEED-V, MAT and rate-capped TUAB use SciPy for resampling.

## Index and train

For EEGMMIDB, put the subject directories directly under `data/raw/eegmmidb`.
Use an empty output directory. Pass the same recording root to each training
command so that relative manifest paths resolve correctly.

```bash
python -m Preprocessing.build_manifest --dataset eegmmidb \
  --root data/raw/eegmmidb --output data/index/eegmmidb

python -m Pretrain.pretrain_PRISM --dataset-root data/raw/eegmmidb \
  --manifest data/index/eegmmidb/pretrain.jsonl --output runs/eegmmidb-pretrain

python -m Downstream.finetune_main --dataset-root data/raw/eegmmidb \
  --manifest data/index/eegmmidb/downstream.jsonl \
  --encoder runs/eegmmidb-pretrain/encoder.pt --protocol linear \
  --output runs/eegmmidb-linear
```

Use `--protocol full` for end-to-end fine-tuning with a new output directory.
For TUAB, `--workers 4` on the indexing command parallelizes metadata reads.

## Input layouts and splits

Counts give train, validation and test subjects, in that order. The table
describes the protocols implemented in this repository. Check the split,
window length and evaluation unit before comparing results across studies.

| `--dataset` | Files under `--root` | Downstream examples | Split |
| --- | --- | --- | --- |
| `eegmmidb` | `S001/S001R*.edf` through S109 | Left vs right motor imagery from T1 and T2 annotations in runs 04, 08 and 12 | 76 / 16 / 17 |
| `isruc` | Group 1, with `1/1.rec` and `1/1_1.txt` through subject 100 | Six derivations at 200 Hz, 30 s sleep epochs, stages 0, 1, 2, 3 and 5 mapped to classes 0–4 | IDs 1–80 / 81–90 / 91–100 |
| `chbmit` | `chb01/chb01-summary.txt` and EDF files through chb24 | Non-overlapping 10 s windows, positive for any seizure overlap | 19 / 2 / 2. chb21 shares the identity of chb01. Validation uses chb20 and chb22, test uses chb23 and chb24. |
| `nmt` | `Labels.csv` with `recordname`, `label`, `loc` and files at `<label>/<loc>/<recordname>` | Normal vs abnormal | Hold out approximately 10% of train per class for validation. Keep eval for test. |
| `tuab` | `edf/<train or eval>/<normal or abnormal>/01_tcp_ar/*.edf` | Normal vs abnormal using 19 channels, with 60 s trimmed at each end | Stratified 20% validation from train. Keep eval for test. |
| `seedv` | `<subject>_<session>_*.cnt` for IDs 1–16 and sessions 1–3 | Five emotion classes, 1 s windows within stimulus trials, 19 of 62 EEG channels at 200 Hz | 12 / 2 / 2 |
| `nm000113` | `sub-*/eeg/*_eeg.edf` and corresponding `*_events.tsv`, runs 00–02 | Five imagined speech categories from event timings | 10 / 2 / 3 |
| `mat` | `Subject??_1.edf` and `Subject??_2.edf` for 36 subjects | Rest vs mental arithmetic, five 12 s windows per recording at 200 Hz | 26 / 5 / 5 |

NM000113 and MAT are downstream-only. Supply an encoder trained on a separate,
compatible corpus. For NM000113, the CLI shuffles sorted subject IDs with
seed 2026 and keeps every run of each person together. The lower-level
`Datasets.benchmark_tasks.build_nm000113_manifest_rows` function retains the
original run-based split for protocol inspection. That split repeats subjects
and cannot be passed directly to the cross-subject fine-tuning command.

The EEGMMIDB, NM000113 and MAT readers convert each EDF channel from its
declared physical unit to µV before downstream processing. They reject
missing or unsupported units. Check the EDF header if conversion fails.

## Participant identity across recordings and datasets

The NMT adapter uses the filename stem of each `recordname` in `Labels.csv`
as the participant ID. This assumes one recording per participant. Different
filenames for multiple visits by the same person would put that person at risk
of appearing in more than one split. Check the source participant mapping and
group all visits by participant before splitting a different NMT release.

By default, each adapter prefixes its local IDs with a corpus namespace.
When two corpora share participants, use a verified local mapping to assign
the same pseudonymous `canonical_subject_id` to each person across both
corpora. Assign the same `canonical_recording_id` to each copy of a recording.
Apply this mapping before creating the splits and rerun the audits. File
checksums can detect byte-identical copies but cannot identify a participant
from a separate session or a reprocessed file. Without a shared mapping,
cross-corpus checks cannot establish participant independence.

## Manifests and leakage checks

- `downstream.jsonl` contains the three downstream partitions and task labels
  or references to annotation files. Keep the partitions together for auditing.
- `pretrain.jsonl` contains unlabeled recording metadata for the six corpora
  with pretraining support. A pretraining recording may also occur in the
  downstream training partition. The validation and test participants are
  excluded from all pretraining partitions. TUAB additionally holds out
  approximately 10% of the downstream training pool for pretraining validation.
- `heldout.jsonl` contains downstream validation and test rows. The pretraining
  adapter checks their subject identities automatically when this file is
  alongside the pretraining manifest. Use `--exclude` for additional holdout
  manifests. Cross-corpus identity checks rely on consistent canonical IDs.
- `subject_split.json` lists the actual participant assignments.
  `summary.json` gives recording and subject counts and audit fingerprints.

The indexer computes SHA-256 digests of the signal files and checks participant,
recording and content separation. Training verifies signal files against the
manifest. Regenerate the index in a new directory after changing the source
files, annotations or protocol.

## Standard 19-channel batches

Each generic pretraining example has a 10 s core and 1 s of context on
either side. The core mask identifies the supervised samples. The built-in
training and evaluation adapters use 19 input rows by default.

- EEGMMIDB, SEED-V, TUAB, NMT, NM000113 and MAT use named electrodes in
  [standard order](../Datasets/eegmmidb/montages.py). The order is Fp1, Fp2,
  F7, F3, Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2.
  Legacy T3/T4/T5/T6 labels map to T7/T8/P7/P8. Source coordinates stay
  aligned with the values. Absent positions are masked at collation.
- CHB-MIT and ISRUC retain up to 16 and 6 measured derivations respectively.
  The batch has 19 rows with masked padding. The observation matrix still
  contains the original electrode differences. The 19-point covariance
  grid is a separate model readout.
- The generic EMA trainer can temporarily mask the student view. The
  source recording and the teacher's selected channels stay intact.
- Pass `montage="native"` to the generic Python adapters for their original
  layouts. EEGMMIDB also accepts `full64` and `subset32`. New classifier
  checkpoints record the selected layout. Classifiers saved before this
  change use their original reader layout. Custom [NPZ](README.md) and
  demo manifests keep the channels provided by the caller.

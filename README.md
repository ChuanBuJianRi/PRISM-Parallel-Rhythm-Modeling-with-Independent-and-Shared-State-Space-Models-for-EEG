# PRISM: Parallel Rhythm Modeling with Independent and Shared State-Space Models for EEG

This repository is the official implementation of **PRISM**. It includes EEG preprocessing, self-supervised pretraining, linear probing, fine-tuning and evaluation.

## Introduction

PRISM decomposes EEG into five continuous wavelet bands. Each band updates its own state at its native sampling rate. The bands share some of their dynamics and contribute separate temporal and spatial features to one window representation.

![A signal separating into the five PRISM wavelet bands](./assets/intro.png)

## Methodology

![Five parallel continuous-time SSMs with temporal pooling and a spatial covariance readout](./assets/model.png)

- **Signal representation.** The [encoder](./Models/encoder.py) accounts for the recording reference, applies four levels of [lifting wavelets](./Models/wavelet.py), and projects the analytic coefficients onto 24 [spherical modes](./Models/spatial.py) using electrode coordinates.
- **Independent and shared dynamics.** At each depth, five [continuous-time SSMs](./Models/coupled.py) share decay and frequency tables. Each band retains its own bounded parameter offsets, input and output maps, skip connections and recurrent state.
- **Spatial covariance.** The [spatial readout](./Models/covariance.py) projects each band's complex SSM features from before the final RMSNorm onto a fixed 19-position reference grid. The input montage may have a different number of electrodes. For each window it computes the real, uncentered second moment across features and valid times, normalizes the mean diagonal to one, shrinks 10% toward the identity and takes the matrix logarithm. Each band's upper triangle contributes 190 numbers. The five summaries are available directly as `out.spatial_covariance` and enter the pooling layer alongside the other features. Context and masked student times are excluded. A band with no visible support contributes zeros.
- **Window representation.** Each band contributes a 192-dimensional temporal summary after its final RMSNorm. The encoder concatenates these 960 features, one log-amplitude value and the 950 spatial features. A linear layer, GELU and LayerNorm map the resulting 1,911 values to a 256-dimensional vector.
- **Self-supervision.** A masked student learns from continuous latent targets, analytic reconstruction and view consistency. An exponential moving average (EMA) of the student provides teacher targets. The FFT-based analytic transform uses the full window. Masked targets are evaluated at the same time indices.

The default `shared_private_lite` encoder has **10,449,256 parameters**, 12 layers per band, model width 192, state dimension 64 and a 256-dimensional window representation. The model consumes continuous features without a discrete tokenizer.

### Four-segment readout for motor imagery

The [small supervised model](./Models/four_segment.py) uses the five-band
`debug_shared_private_lite` encoder with eight scalp modes and two layers per
band. It has **9,520 trainable parameters** including its binary head. The
pretraining model and its 256-dimensional checkpoint interface are unchanged.

```mermaid
flowchart TD
    A["19 electrodes, 2 seconds at 200 Hz"] --> B["Wavelets and spatial projection"]
    B --> C["Five native-rate streams"]
    C --> D["Selected backbone"]
    D --> E["Pre-normalization covariance, 950"]
    D --> F["Band summaries, 40"]
    D --> G["Four signed temporal terms, 2560"]
    A --> H["Log amplitude, 1"]
    E --> I["Concatenate, 3551"]
    F --> I
    G --> I
    H --> I
    I --> J["Linear classifier, 1 logit"]
```

Each band keeps its own sampling grid. Divide its normalized complex hidden
sequence into four consecutive segments. Let their means be H1 through H4.
Define A = (H1 + H2) / 2 and B = (H3 + H4) / 2. Keep **B − A**, **A + B**,
**H2 − H1** and **H4 − H3** separately for each mode and feature. These
four terms recover the four segment means before normalization. Each term
uses its own per-window RMS across bands, modes, features and quadratures.
If a length is not divisible by four, the earliest segments receive the
extra samples, one each. This implementation is for complete, unpadded windows.

The [controlled comparison](./Downstream/four_segment.py) reuses this readout,
the same 40-parameter wavelet front end, spatial projection and initial linear
head. It swaps the whole sequence model. The [CNN and Transformer](./Models/temporal_controls.py)
use independent band weights and the same low-rank spatial mixer design.
The comparison does not isolate the effect of parameter sharing.

| Backbone | Sequence parameters | Total trainable | Temporal operation |
| --- | ---: | ---: | --- |
| SSM | 5,928 | 9,520 | Shared poles and private state-space dynamics |
| CNN | 5,880 | 9,472 | Causal depthwise and pointwise convolutions |
| Transformer | 5,880 | 9,472 | Causal attention with rotary positions |
| No learned backbone | 0 | 3,592 | Fixed pointwise complex expansion |

The last control still learns the wavelets and linear classifier. Its repeated
feature channels share information, so a matched readout size does not imply
the same effective feature rank.

## Visualization

![Real lifting coefficients of a synthetic example, shown separately at each native rate](./assets/rhythms.png)

The plot shows one channel of a two-second [synthetic input](./Utils/synthetic.py) and its real lifting coefficients at initialization. Each row is scaled independently. The rates on the left are sample rates. D1–D4 are detail levels and A4 is the final approximation. Their frequency ranges depend on the input rate and learned filters.

## Getting Started

Run all commands from the repository root. The CPU tests use Python 3.12, PyTorch 2.7.1 and NumPy 2.3.5.

```bash
git clone https://github.com/ChuanBuJianRi/PRISM-Parallel-Rhythm-Modeling-with-Independent-and-Shared-State-Space-Models-for-EEG.git PRISM
cd PRISM
python -m pip install -r requirements.txt
```

### Run a CPU example

The following commands exercise the full pipeline with generated data and a reduced encoder. Use empty output directories for a new run.

```bash
python -m Preprocessing.prepare --demo --output data/demo

python -m Pretrain.pretrain_PRISM --demo --device cpu \
  --manifest data/demo/manifest.jsonl --steps 3 --output runs/demo-pretrain

python -m Downstream.finetune_main --demo --device cpu \
  --manifest data/demo/manifest.jsonl --encoder runs/demo-pretrain/encoder.pt \
  --protocol linear --epochs 2 --output runs/demo-linear

python -m Downstream.finetune_evaluator --demo --device cpu \
  --manifest data/demo/manifest.jsonl --checkpoint runs/demo-linear/best.pt
```

### Prepare EEG data

| Input | Pretraining | Downstream | Instructions |
| --- | --- | --- | --- |
| Custom recordings with electrode coordinates | Yes | Yes, with class labels | [NPZ and CSV schema](./Preprocessing/README.md) |
| EEGMMIDB, ISRUC, CHB-MIT, TUAB, NMT, SEED-V | Yes | Yes | [Native readers and split protocols](./Preprocessing/ADAPTERS.md) |
| NM000113, Mental Arithmetic | No | Yes | [Downstream protocols](./Preprocessing/ADAPTERS.md) |

For custom data, assign participants to splits before windowing. Provide EEG in microvolts and a three-dimensional coordinate for each electrode. The converter verifies recording checksums and split identities.

```bash
python -m Preprocessing.prepare --csv recordings.csv --output data/study \
  --window-seconds 10 --halo-seconds 1
```

### Compare four backbones on EEGMMIDB

Use the complete EEGMMIDB v1.0.0 archive. The [data module](./Downstream/four_segment_data.py)
reads runs 04, 08 and 12, takes 0.5 to 2.5 seconds after each left/right
imagery cue, and selects the project’s standard 19 electrodes. It removes DC
and the 60 Hz Fourier bin, interpolates to 200 Hz and applies average reference.

```bash
python -m Downstream.four_segment_data --archive /path/to/eegmmidb.zip --output data/mi.npz
python -m Downstream.four_segment --data data/mi.npz --output runs/four --workers 1
```

The run trains from scratch on CPU. Use a new output directory. Set
`--workers 3` to parallelize the three seeds or add `--save-weights` to keep
selected model states. The fixed pilot uses 24 training, 8 validation and 72
test participants. Four participants fail the acquisition or event checks,
and one more participant was used in an earlier development experiment.
Seeds 7401, 7402 and 7403 share the same per-seed batch order across models.
Each run uses AdamW for 128 updates with batch size 16, a cosine schedule
starting at 0.0003, weight decay 0.01 and gradient clipping at norm 1.
The lowest validation BCE among steps 32, 64 and 128 selects the checkpoint.

Each run writes its validation curve and test balanced accuracy by participant.
The summary averages over seeds and participants. It reports paired differences
in percentage points (SSM minus each control) with 20,000 participant bootstrap
resamples. These intervals condition on a single split and the fitted models.
This test cohort has appeared in past experiments. Use independent data to
confirm any architecture ranking.

### Pretrain the PRISM encoder

```bash
python -m Pretrain.pretrain_PRISM --profile shared_private_lite \
  --config Pretrain/pretrain.json --manifest data/study/manifest.jsonl \
  --device cuda --output runs/pretrain
```

[Pretrain/pretrain.json](./Pretrain/pretrain.json) specifies the training schedule. [Utils/config.py](./Utils/config.py) defines the model and validates overrides. The example uses one GPU and accumulates 32 single-window microbatches per optimizer update. Use `--steps` to set the total number of updates before starting a run. See [checkpoint handling](./Checkpoints/README.md) for exact resume and encoder export.

### Fine-tune and evaluate

```bash
python -m Downstream.finetune_main --protocol full \
  --manifest data/study/manifest.jsonl --encoder runs/pretrain/encoder.pt \
  --device cuda --epochs 20 --output runs/finetune

python -m Downstream.finetune_evaluator --manifest data/study/manifest.jsonl \
  --checkpoint runs/finetune/best.pt --device cuda
```

Use `--protocol linear` with a fresh output directory to freeze the encoder. The trainer selects the checkpoint by validation balanced accuracy, then reports window-level accuracy, balanced accuracy, macro F1 and the confusion matrix on the test split. The evaluator can reproduce that test pass independently.

### Compare frozen readouts on a binary task

Use the same encoder and participant splits for both runs. The first command fits ridge regression on the 256-dimensional pooled vector. The second uses the 950 spatial features directly. Both fit scaling and regression coefficients on the training split only, then report validation and held-out metrics.

```bash
python -m Downstream.spatial_probe --demo --device cpu --features pooled \
  --manifest data/demo/manifest.jsonl --encoder runs/demo-pretrain/encoder.pt
python -m Downstream.spatial_probe --demo --device cpu --features covariance \
  --manifest data/demo/manifest.jsonl --encoder runs/demo-pretrain/encoder.pt
```

For real recordings, omit `--demo` and supply the matching encoder and downstream manifest. The reference grid fixes feature order across montages. The probe defaults to one window per batch to avoid FFT padding in variable-length examples.

## Notes

- The training entry point supports one process on CPU or a single CUDA device. Demo metrics only check execution. This release includes source code and tests. Recordings, trained weights and real-data benchmark scores are unavailable here.
- `shared_private_lite` uses the five SSMs and the spatial readout. It omits the slow covariance trackers, GRUs, slow gates, HPD prediction heads and the explicit pairwise cross-band statistic.
- `shared_private_cov` retains the earlier HPD branch and [late fusion](./Models/late_fusion.py) with spatial covariance. `shared_private_late` retains HPD and late fusion without spatial covariance. Select the matching profile to resume an earlier run.
- `shared_private_coupled` and `shared_private_coupled_energy` enable layer-wise state exchange for comparison. `original`, `original_10m` and `prism_xl` retain earlier configurations.
- Run `python -m pytest -q` for regression tests. Run `python -m Utils.probe_band_gradients --steps 1` to inspect the band contributions to a joint pretraining gradient on synthetic inputs. Shared parameters can still receive opposing gradients.
- This repository is publicly viewable. No open-source license is granted.

## Acknowledgement

The repository structure and module-style training commands follow [CodeBrain](https://github.com/jingyingma01/CodeBrain).

## Reference

When referring to this implementation, please include the repository URL, Git commit and model profile used for your experiment.

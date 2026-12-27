# PRISM: Parallel Rhythm Modeling with Independent and Shared State-Space Models for EEG

This repository is the official implementation of **PRISM**. It includes EEG preprocessing, self-supervised pretraining, linear probing, fine-tuning and evaluation.

## Reproduce PRISM R3

The Git tag `prism-r3` pins the **19-channel masked rhythm model**. The
[reproduction command](./Utils/reproduce_r3.py) runs preprocessing, masked
pretraining, motor imagery fine-tuning and future rhythm evaluation for
seeds 7401, 7402 and 7403. Use the original EEGMMIDB v1.0.0 ZIP and a new
output directory. The reference environment uses Python 3.12 on CPU.

```bash
git clone --branch prism-r3 https://github.com/ChuanBuJianRi/PRISM-Parallel-Rhythm-Modeling-with-Independent-and-Shared-State-Space-Models-for-EEG.git PRISM
cd PRISM
python -m pip install torch==2.7.1 numpy==2.3.5
python -m Utils.reproduce_r3 --archive /path/to/eegmmidb.zip --output runs/r3
```

| Stage | R3 configuration |
| --- | --- |
| Input | Standard 19 electrodes, two seconds at 200 Hz after resampling, original amplitude after referencing (`raw`) |
| Encoder | Five wavelet bands, eight spatial modes, two blocks, eight complex features and four poles per feature |
| Cross-band memory | Rank two, normalized complex features and log energy, gain 3 |
| Pretraining | 320 steps, future local log power, checkpoint selected by validation R² |
| Fine-tuning | 128 steps, spatial second moments before final RMSNorm and a four-segment temporal readout, 10,204 trainable parameters |

The input stays at 19 electrodes. The full recordings supply the neighboring
electrodes used to compute future targets. Training, validation and test sets
contain 24, 8 and 72 distinct participants respectively. This split was used
during development, so results on it are exploratory.

`runs/r3/summary.json` reports mean participant balanced accuracy in percent
and forecast R² multiplied by 100. The classifier uses a validation-selected
spatial weight. To replay it on a batch of two-second, 160 Hz traces in
microvolts, arrange the channels in the order stored in `ck["names"]`.

```python
import torch
from Downstream.four_segment_data import _resample
from Downstream.native_rhythm import NativeClassifier

ck = torch.load("runs/r3/ft_raw_7401/best.pt", map_location="cpu", weights_only=True)
model = NativeClassifier(ck["names"], input_norm=ck["input_norm"])
model.load_state_dict(ck["model"])
model.eval()
with torch.inference_mode():
    logits = model(_resample(x), alpha=ck["validation_alpha"])  # x is float32 [B, 19, 320]
```

Keep the cache, checkpoints and participant-level reports private. For the
individual training commands and optional controls, see the
[masked rhythm protocol](#standard-19-channel-inputs-for-masked-rhythm-prediction).

## Introduction

PRISM decomposes EEG into five continuous wavelet bands. Each band updates its own state at its native sampling rate. The bands share some of their dynamics and contribute separate temporal and spatial features to one window representation.

![A signal separating into the five PRISM wavelet bands](./assets/intro.png)

## Other model configurations

### General-purpose encoder with a teacher and student

![Five parallel continuous-time SSMs with temporal pooling and a spatial covariance readout](./assets/model.png)

- **Signal representation.** The [encoder](./Models/encoder.py) accounts for the recording reference, applies four levels of [lifting wavelets](./Models/wavelet.py), and projects the analytic coefficients onto 24 [spherical modes](./Models/spatial.py) using electrode coordinates.
- **Independent and shared dynamics.** At each depth, five [continuous-time SSMs](./Models/coupled.py) share decay and frequency tables. Each band retains its own bounded parameter offsets, input and output maps, skip connections and recurrent state.
- **Spatial covariance.** The [spatial readout](./Models/covariance.py) projects each band's complex SSM features from before the final RMSNorm onto a fixed 19-position reference grid. The input montage may have a different number of electrodes. For each window it computes the real, uncentered second moment across features and valid times, normalizes the mean diagonal to one, shrinks 10% toward the identity and takes the matrix logarithm. Each band's upper triangle contributes 190 numbers. The five summaries are available directly as `out.spatial_covariance` and enter the pooling layer alongside the other features. Context and masked student times are excluded. A band with no visible support contributes zeros.
- **Window representation.** Each band contributes a 192-dimensional temporal summary after its final RMSNorm. The encoder concatenates these 960 features, one log-amplitude value and the 950 spatial features. A linear layer, GELU and LayerNorm map the resulting 1,911 values to a 256-dimensional vector.
- **Self-supervision.** A masked student learns from continuous latent targets, analytic reconstruction and view consistency. An exponential moving average (EMA) of the student provides teacher targets. The FFT-based analytic transform uses the full window. Masked targets are evaluated at the same time indices.

The default `shared_private_lite` encoder has **10,449,256 parameters**, 12 layers per band, model width 192, state dimension 64 and a 256-dimensional window representation. The model consumes continuous features without a discrete tokenizer.

### Four-segment readout for motor imagery from scratch

The [uncoupled supervised baseline](./Models/four_segment.py) uses the five-band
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

#### Optional SSM residual scaling

The default retains the original update. To restore the input amplitude on
the SSM residual path and learn one scalar gain per block, run

```bash
python -m Downstream.four_segment --data data/mi.npz --output runs/four_scaled \
  --rms-scaled-residual --learnable-residual-gain --save-weights
```

The switches are independent and affect only the SSM in this comparison.
For each example, spatial mode and native timestamp, the block computes
`r = sqrt(mean(abs(x)**2, feature) + eps)` using the same denominator as
its complex RMS normalization. With both switches on the output is
`x + r * gain * update`, where `update` includes the original residual
scale, gating and dropout. The identity path and the temporal recurrence
are unchanged. The gain starts at one and adds ten scalars across the
five two-layer branches. This setting does not enable cross-band memory.

The corresponding configuration fields are `model.ssm.rms_scaled_residual`
and `model.ssm.learnable_residual_gain`. Both default to false. Preserve
the model options when reloading a four-segment training checkpoint,
since RMS scaling alone does not add any parameters.

```python
import torch
from Models.four_segment import FourSegmentPRISM

checkpoint = torch.load("runs/four_scaled/ssm_7401.pt", map_location="cpu", weights_only=True)
net = FourSegmentPRISM(checkpoint["backbone"], **checkpoint.get("model_options", {}))
net.load_state_dict(checkpoint["model"])
net.eval()
```

Each run writes its validation curve and test balanced accuracy by participant.
The summary averages over seeds and participants. It reports paired differences
in percentage points (SSM minus each control) with 20,000 participant bootstrap
resamples. These intervals condition on a single split and the fitted models.
This test cohort has appeared in past experiments. Use independent data to
confirm any architecture ranking.

### Standard 19-channel inputs for masked rhythm prediction

The [EEGMMIDB pilot](./Pretrain/native_rhythm.py) defaults to the same
19 scalp electrodes for pretraining, validation, fine-tuning and testing.
The cache retains the original recording to compute local differential
targets and support optional layout comparisons. The encoder receives
only the selected inputs. The pilot uses the small five-band model with eight
spatial modes, rank-two cross-band memory, energy messages and a coupling
scale of 3. The pretraining readout predicts local rhythms at six sites.
The downstream classifier has 10,204 trainable parameters and uses
the same 19-position covariance grid for every input layout.

The [built-in dataset readers](./Preprocessing/ADAPTERS.md) also use a
19-channel batch layout. For differential recordings, unused positions
are masked while the observed derivations retain their reference matrix.
Random electrode dropout is off by default in the rhythm pilot. The
prediction task still masks selected locations and frequencies.

```bash
set -e
cache=data/native-rhythm
root=runs/native-rhythm
python -m Preprocessing.native_rhythm --archive /path/to/eegmmidb.zip --output "$cache"
python -m Pretrain.native_rhythm --cache "$cache" --output "$root/pre"
python -m Downstream.native_rhythm --cache "$cache" --weights "$root/pre/best.pt" --output "$root/ft"
```

#### Optional input RMS comparison

Use `--input-norm rms_log` during rhythm pretraining to divide the visible
two-second prefix by a single RMS value before wavelet analysis. The scale
is `sqrt(mean(x**2) + 1e-8)` across time and visible electrodes after
masking, resampling and referencing. Future targets keep their original
units. Fine-tuning reads this setting from the checkpoint. Earlier
checkpoints default to `raw`.

| Mode | Wavelet input | Classifier amplitude feature | Forecast amplitude input |
| --- | --- | --- | --- |
| `raw` (default) | x | log median absolute signal | none |
| `raw_log` | x | log RMS | log RMS |
| `rms` | x / RMS | zero | none |
| `rms_log` | x / RMS | log RMS | log RMS |

The two log-RMS variants reuse the classifier's existing amplitude feature.
The forecast head bypasses pooling, so it learns four log-RMS coefficients
shared across sites, one per mask type and target band. Comparing
`rms_log` with `raw_log` isolates dividing the waveform by its RMS.

Reuse the private cache above with a new output directory.

```bash
set -e
cache=data/native-rhythm
root=runs/input-rms
for mode in raw raw_log rms rms_log; do
  for seed in 7401 7402 7403; do
    tag=${mode}_${seed}
    python -m Pretrain.native_rhythm --cache "$cache" --input-norm "$mode" \
      --seed "$seed" --output "$root/pre_$tag"
    python -m Downstream.native_rhythm --cache "$cache" \
      --weights "$root/pre_$tag/best.pt" --output "$root/ft_$tag"
    python -m Utils.evaluate_rhythm_forecast --cache "$cache" \
      --weights "$root/pre_$tag/best.pt" --output "$root/forecast_$tag.json"
  done
done
# Follow-up control using original pretraining and RMS + log RMS at fine-tuning only.
for seed in 7401 7402 7403; do
  python -m Downstream.native_rhythm --input-norm rms_log --cache "$cache" \
    --weights "$root/pre_raw_$seed/best.pt" --output "$root/ft_late_$seed"
done
python -m Utils.summarize_input_rms "$root" --include-late > "$root/summary.json"
python -m Utils.check_input_gain --root "$root" --cache "$cache" --include-late > "$root/gain.json"
```

The summary averages seed differences within participants, then resamples
72 matched participants 20,000 times. The separate gain check rescales
each validation window by 0.5 and 2 with frozen parameters and reports
changes in decisions relative to the original window.

#### Optional controlled layout comparison

The earlier nine-run experiment explicitly fine-tuned on 64 channels.
Reuse the cache with a separate output directory for this comparison.

```bash
set -e
cache=data/native-rhythm
root=runs/layout-comparison
for policy in standard19 full64 mixed; do
  for seed in 7401 7402 7403; do
    tag=${policy}_${seed}
    python -m Pretrain.native_rhythm --cache "$cache" --policy "$policy" \
      --validation-montage standard19 --seed "$seed" --output "$root/pre_$tag"
    python -m Downstream.native_rhythm --cache "$cache" --montage full64 \
      --weights "$root/pre_$tag/best.pt" --output "$root/ft_$tag"
    python -m Downstream.native_transfer --cache "$cache" \
      --run "$root/ft_$tag" --output "$root/transfer_$tag.json"
  done
done
python -m Utils.summarize_native_rhythm "$root" > "$root/summary.json"
```

- The [reader](./Preprocessing/native_rhythm.py) checks the EEGMMIDB v1.0.0
  EDF layout and extracts 0.5 to 4 seconds after each cue in microvolts.
  Pretraining uses four motor tasks from 24 participants. The validation
  and test sets contain left/right imagery from 8 and 72 distinct participants.
  Keep the cache and per-participant results private.
- Each pretraining update draws four groups of four trials. Trials within
  a group share one recording, crop, montage, dropout pattern and masking
  rotation. The mixed policy draws 64, 32 and 19 electrodes with probability
  0.50, 0.25 and 0.25, then drops each observed electrode with probability
  0.15. Draws leaving fewer than eight observable electrodes at either
  masked frequency revert to the chosen layout. Fixed policies default to
  zero dropout. Use `--dropout` to control it separately.
- The [mask](./Pretrain/rhythm_mask.py) uses electrode positions. It hides
  either the entire signal, 8–14 Hz or 16–28 Hz around each of three
  bilateral pairs (F3/F4, C3/C4, P3/P4). The default 25-degree radius covers
  each site and four neighbors on the 64-electrode layout. It covers the
  site alone on the standard 19. Overlapping exclusions are combined before
  computing a separate visible-electrode mean for each frequency bin.
  Only the two-second prefix enters the FFT and the 200 Hz resampling step.
- Targets use the following half second. At each site, subtract the average of
  its two lateral neighbors on the original 64-channel recording. Compute
  10–12 and 18–26 Hz log power with a Hann window. Score only the eight
  masked site-band combinations after centering residuals within each group.
  The trainer uses 320 updates and selects the best checkpoint at steps
  80, 160 and 320 by mean within-recording validation R² on the selected
  validation layout with dropout disabled.
- [Fine-tuning](./Downstream/native_rhythm.py) uses the first two seconds
  and the same 128-step schedule as the baseline. Fit the spatial feature
  statistics on training participants and select the checkpoint and branch
  weight by validation BCE. The [layout switch](./Downstream/native_transfer.py)
  uses the same full64 classifier, statistics and branch weight at 19 and
  32 channels. Only sensor geometry and input referencing change. This
  evaluates subsets of a common recording device. The summary reports
  participant-paired differences with 20,000 bootstrap resamples.

### Pretrain the general-purpose encoder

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

# PRISM: Parallel Rhythm Modeling with Independent and Shared State-Space Models for EEG

This repository is the official implementation of **PRISM**. It includes EEG preprocessing, self-supervised pretraining, linear probing, fine-tuning and evaluation.

## Introduction

An EEG window contains rhythms that evolve at different rates. PRISM decomposes each window into five continuous bands. Each band updates its own state at its own sampling rate while sharing part of its dynamics with the other bands.

![A signal separating into the five PRISM wavelet bands](./assets/intro.png)

## Methodology

![The PRISM encoder with parallel continuous-time state-space models and late fusion](./assets/model.png)

- **Signal representation.** The [encoder](./Models/encoder.py) accounts for the recording reference, applies four levels of [lifting wavelets](./Models/wavelet.py), and projects the analytic coefficients onto 24 [spherical modes](./Models/spatial.py) using electrode coordinates.
- **Independent and shared dynamics.** At each depth, five [continuous-time SSMs](./Models/coupled.py) share decay and frequency tables. Each band retains its own bounded parameter offsets, input and output maps, skip connections and recurrent state.
- **Late fusion.** For each of the ten band pairs, [the readout](./Models/late_fusion.py) correlates higher-band power with signed lower-band features at jointly valid times. The correlations enter the window summary alongside the fast features and slow Hermitian positive-definite (HPD) covariance features. This operation adds no trainable parameters. The recurrent states stay separate.
- **Self-supervision.** In one pretraining stage, a masked student learns from continuous latent targets, analytic reconstruction, view consistency and HPD supervision. An exponential moving average (EMA) of the student provides teacher targets. The FFT-based analytic transform uses the full window. Masked targets are evaluated at the same time indices.

The default `shared_private_late` encoder has **11,384,936 parameters**, 12 layers per band, model width 192, state dimension 64 and a 256-dimensional window representation. The model consumes continuous features without a discrete tokenizer.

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

### Pretrain the PRISM encoder

```bash
python -m Pretrain.pretrain_PRISM --profile shared_private_late \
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

## Notes

- The training entry point supports one process on CPU or a single CUDA device. Demo metrics only check execution. This release includes source code and tests. Recordings, trained weights and real-data benchmark scores are unavailable here.
- `shared_private_coupled` and `shared_private_coupled_energy` enable layer-wise state exchange for comparison. `original`, `original_10m` and `prism_xl` retain earlier configurations.
- Run `python -m pytest -q` for regression tests. Run `python -m Utils.probe_band_gradients --steps 1` to inspect the band contributions to a joint pretraining gradient on synthetic inputs. Shared parameters can still receive opposing gradients.
- This repository is publicly viewable. No open-source license is granted.

## Acknowledgement

The repository structure and module-style training commands follow [CodeBrain](https://github.com/jingyingma01/CodeBrain).

## Reference

When referring to this implementation, please include the repository URL, Git commit and model profile used for your experiment.

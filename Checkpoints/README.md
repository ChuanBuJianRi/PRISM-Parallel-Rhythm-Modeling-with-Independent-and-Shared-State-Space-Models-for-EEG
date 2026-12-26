# Checkpoints

Training writes artifacts under `--output`. This repository does not distribute pretrained weights. Use only trusted checkpoints. Treat run directories as private because they can contain local paths and data provenance.

| File | Purpose |
| --- | --- |
| `resolved_config.json` | Validated settings for this run |
| `metrics.jsonl` | One pretraining record per optimizer update or one downstream record per epoch |
| `latest.pt`, `step_XXXXXXXX.pt` | Student, EMA teacher, optimizer, scheduler, scaler, trainer, random state, data identity and cursor |
| `encoder.pt` | Standalone student encoder, architecture and source provenance for downstream use |
| `run_summary.json` | Completed steps, schedule length and parameter count |
| `best.pt` | Classifier and encoder selected on validation balanced accuracy |
| `test_metrics.json` | Held-out window classification metrics |

## Resume pretraining

Prepare the [synthetic data](../Preprocessing/README.md), then stop after one update of a three-update schedule.

```bash
python -m Pretrain.pretrain_PRISM --demo --device cpu \
  --manifest data/demo/manifest.jsonl --output runs/resume \
  --steps 3 --stop-after-step 1

python -m Pretrain.pretrain_PRISM --demo --device cpu \
  --manifest data/demo/manifest.jsonl --output runs/resume \
  --steps 3 --resume runs/resume/latest.pt
```

Keep the profile, total schedule, optimizer settings, source, precision and batch sizes unchanged. Use an empty output directory to branch from an older numbered checkpoint. A standalone encoder lacks the optimizer and source cursor required by `--resume`.

## Architecture compatibility

New runs use `shared_private_lite`. All three profiles export 256 features per window. Their first pooling layers have different input sizes.

| Profile | HPD and pairwise late fusion | Spatial covariance | Full pooling input |
| --- | --- | --- | ---: |
| `shared_private_lite` | Off | 950 | 1,911 |
| `shared_private_cov` | On | 950 | 2,871 |
| `shared_private_late` | On | None | 1,921 |

For an exact resume, specify the original profile and schedule. For example, pass `--profile shared_private_cov` for an older run with HPD and the 950 spatial features. Downstream evaluation reads the architecture from `encoder.pt`. Legacy `core_ssl` exports without an HPD tracker retain their original gates and fallback pooling columns. New fast-only exports explicitly omit those columns.

The binary spatial probe can also compute spatial features from an older encoder's pre-normalization activations without changing its weights.

## Load the encoder

```python
from pathlib import Path

import torch

from Datasets.collate import collate_eeg_samples
from Datasets.npz_dataset import build_npz_dataset
from Downstream.finetune_trainer import load_checkpoint
from Models import PRISMEEGEncoder

payload, cfg = load_checkpoint(Path("runs/resume/encoder.pt"), classifier=False, demo=True)
encoder = PRISMEEGEncoder(cfg.model)
encoder.load_state_dict(payload["encoder"], strict=True)
encoder.eval()
windows = build_npz_dataset("data/demo/manifest.jsonl", "pretrain_train")
with torch.no_grad():
    features = encoder(collate_eeg_samples([windows[0]]))
print(features.pooled.shape)  # [1, 256]
print(features.spatial_covariance.shape)  # [1, 950] for shared_private_lite and shared_private_cov
```

For a real pretraining export, pass `demo=False` and use the corresponding dataset reader. The downstream trainer additionally checks that the encoder's pretraining data exclude downstream validation and test identities.

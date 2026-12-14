# FER-2013 TensorFlow Customization & Ablation Study

Facial expression recognition on **FER-2013** across 7 emotion classes (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) using TensorFlow/Keras. This project compares baseline CNNs, data augmentation, custom architectures (`ResidualConv`, `SqueezeExciteBlock`, custom activations, and focal/cross-entropy losses), controlled ablations, and transfer learning (`MobileNetV2`).

## Submission & Access Info

- **Repository Visibility:** Public (`https://github.com/jmort04/fer2013-tf-customization-final`)
- **Release Tag:** `v1.0-submission`
- **Pinned Commit Hash:** `ab00f47aaefc60bb4fb224b0e88ed493839c9faf` *(update to match `git rev-parse HEAD` after your final commit)*
- **Full Report:** See [report.md](report.md) for architecture details, ablation takeaways, error analysis, and model recommendations.

## Repository Structure

```text
fer2013-tf-customization-final/
|-- artifacts/               # Saved checkpoints, training histories, and test metrics (ignored in Git)
|-- data/                    # Local FER-2013 dataset directory with train/ and test/ splits (ignored in Git)
|-- src/
|   |-- custom/
|   |   |-- __init__.py
|   |   `-- components.py    # Custom layers, activations, and losses
|   |-- data/
|   |   `-- dataset.py       # FER-2013 loading, split handling, and augmentation pipeline
|   |-- models/
|   |   |-- __init__.py
|   |   `-- architectures.py # custom_cnn and transfer_cnn model builders
|   |-- utils/
|   |   `-- seed.py          # Reproducible random seeding utilities
|   `-- train.py             # CLI entry point for training, validation, and test evaluation
|-- tests/                   # Unit and smoke tests
|-- .gitignore
|-- README.md
|-- report.md                # Full experiment results, ablation analysis, and model recommendation
`-- requirements.txt
```

## Setup

1. Navigate to the project directory and activate the virtual environment:

   ```powershell
   cd C:\Users\justi\Projects\fer2013-tf-customization-final
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies (if setting up a fresh environment):

   ```powershell
   pip install -r requirements.txt
   ```

3. Dataset layout: Place the FER-2013 dataset under `data/` containing `train/` and `test/` subdirectories (24,402 train, 4,307 validation, and 7,178 test samples across the 7 classes).

## Running Experiments

Run training and evaluation via `python -m src.train`. Each run writes `best_model.keras`, `history.csv`, and `test_metrics.json` to `artifacts/<run-name>/`.

### Baseline & Augmented CNNs

```powershell
# Baseline CNN (no augmentation, 20 epochs)
python -m src.train --model custom_cnn --run-name baseline_cnn --activation relu --loss ce --no-use-residual --no-use-se --no-augment --epochs 20 --batch-size 64 --lr 0.001 --seed 42

# Augmented CNN (12 epochs)
python -m src.train --model custom_cnn --run-name augmented_cnn --activation relu --loss ce --no-use-residual --no-use-se --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42
```

### CustomNet & Controlled Ablations

```powershell
# Full CustomNet (Swish, Focal loss, ResidualConv + SE, augmented)
python -m src.train --model custom_cnn --run-name custom_net --activation swish --loss focal --use-residual --use-se --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42

# Activation ablation: HardSwish
python -m src.train --model custom_cnn --run-name ablate_hard_swish --activation hard_swish --loss focal --use-residual --use-se --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42

# Loss ablation: Cross-Entropy (CE)
python -m src.train --model custom_cnn --run-name ablate_loss_ce --activation swish --loss ce --use-residual --use-se --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42

# Layer ablation: Disable ResidualConv and Squeeze-and-Excitation blocks
python -m src.train --model custom_cnn --run-name ablate_no_res_se --activation swish --loss focal --no-use-residual --no-use-se --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42
```

### Transfer Learning

```powershell
# MobileNetV2 (frozen backbone, 224x224x3 inputs)
python -m src.train --model transfer_cnn --run-name transfer_mobilenet_frozen --backbone mobilenet_v2 --loss ce --augment --epochs 12 --batch-size 64 --lr 0.001 --seed 42
```

Run `python -m src.train --help` to view all available CLI flags (`--backbone`, `--unfreeze-backbone`, `--loss label_smoothing`, `--label-smoothing`, `--gamma`, `--alpha`, `--dropout`, `--data-dir`, and `--output-dir`).

## Results & Ablation Tables

### Overall Run Summary

| Run Name | Config Highlights | Epochs | Best Val Macro F1 | Test Top-1 Acc | Test Macro F1 | Test Top-5 Acc |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_cnn` | ReLU, CE, no Res/SE, no aug | 20 | 0.5495 (Ep 20) | 0.6095 | 0.5764 | 0.9808 |
| `augmented_cnn` | ReLU, CE, no Res/SE, aug | 12 | 0.4847 (Ep 10) | 0.5698 | 0.4839 | 0.9802 |
| `custom_net` | Swish, Focal, Res + SE, aug | 12 | 0.4826 (Ep 9) | 0.5185 | 0.4771 | 0.9687 |
| `ablate_hard_swish` | HardSwish, Focal, Res + SE, aug | 12 | 0.5143 (Ep 9) | 0.5795 | 0.5256 | 0.9805 |
| `ablate_loss_ce` | Swish, CE, Res + SE, aug | 12 | 0.4953 (Ep 11) | 0.5861 | 0.4964 | 0.9783 |
| `ablate_no_res_se` | Swish, Focal, no Res/SE, aug | 12 | 0.4852 (Ep 10) | 0.5645 | 0.4932 | 0.9733 |
| `transfer_mobilenet_frozen` | MobileNetV2 (frozen), CE, aug | 12 | 0.4259 (Ep 12) | 0.5084 | 0.4341 | 0.9654 |

### Controlled Ablation Tables (12 Epochs, Augmented, Seed 42)

**Activation (`custom_net` vs. `ablate_hard_swish`, with Focal loss + Residual + SE):**

| Run Name | Activation | Best Val Macro F1 | Test Top-1 Acc | Test Macro F1 | Test Top-5 Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_net` | `swish` | 0.4826 (Ep 9) | 0.5185 | 0.4771 | 0.9687 |
| `ablate_hard_swish` | `hard_swish` | 0.5143 (Ep 9) | 0.5795 | 0.5256 | 0.9805 |

**Loss Function (`custom_net` vs. `ablate_loss_ce`, with Swish + Residual + SE):**

| Run Name | Loss | Best Val Macro F1 | Test Top-1 Acc | Test Macro F1 | Test Top-5 Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_net` | `focal` | 0.4826 (Ep 9) | 0.5185 | 0.4771 | 0.9687 |
| `ablate_loss_ce` | `ce` | 0.4953 (Ep 11) | 0.5861 | 0.4964 | 0.9783 |

**Residual + Squeeze-and-Excitation Blocks (`custom_net` vs. `ablate_no_res_se`, with Swish + Focal loss):**

| Run Name | Residual + SE | Best Val Macro F1 | Test Top-1 Acc | Test Macro F1 | Test Top-5 Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `custom_net` | Enabled | 0.4826 (Ep 9) | 0.5185 | 0.4771 | 0.9687 |
| `ablate_no_res_se` | Disabled | 0.4852 (Ep 10) | 0.5645 | 0.4932 | 0.9733 |

## Artifacts Location

Local experiment outputs are written to `artifacts/<run-name>/` (ignored in Git via `.gitignore`):

- `artifacts/<run-name>/best_model.keras` — Best saved Keras model weights/checkpoint by validation Macro F1.
- `artifacts/<run-name>/history.csv` — Per-epoch training and validation loss, accuracy, Top-1/Top-5 accuracy, Macro F1, and learning rate log.
- `artifacts/<run-name>/test_metrics.json` — Held-out test set evaluation metrics (`accuracy`, `loss`, `macro_f1`, `top_1_acc`, `top_5_acc`).

*(No standalone plot image files are generated or committed; `history.csv` and `test_metrics.json` contain the tabular training and evaluation logs.)*

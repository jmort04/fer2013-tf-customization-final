# FER-2013 Facial Expression Recognition: Custom Architectures, Ablations, and Transfer Learning

## 1. Dataset and Experimental Setup
- **Dataset:** FER-2013 across 7 emotion classes (`angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`) with 24,402 training samples, 4,307 validation samples, and 7,178 test samples.
- **Class Imbalance:** Sample counts are heavily skewed—ranging from `happy` (6,133 train / 1,082 val / 1,774 test) and `neutral` (4,220 train / 745 val / 1,233 test) down to `disgust` (371 train / 65 val / 1,11 test). Because of this skew, **Macro F1** is tracked alongside **Top-1 Accuracy** and **Top-5 Accuracy**.
- **Reproducibility & Training Budget:** All comparative runs used `--seed 42` and `--batch-size 64`, with a 12-epoch budget on most runs (`baseline_cnn` ran for 20 epochs). Each run saved `best_model.keras`, `history.csv`, and `test_metrics.json` under `artifacts/<run_name>/`.

## 2. Model Families and Custom Components
- **Baseline CNN (`baseline_cnn`):** Convolutional blocks (`Conv -> BN -> ReLU`) on `48x48x1` grayscale inputs followed by Global Average Pooling and a 7-class dense head without data augmentation (20 epochs).
- **Augmented CNN (`augmented_cnn`):** Same backbone and training loss (`ce`) as the baseline, with training data augmentation enabled (12 epochs).
- **Custom CNN (`custom_cnn` / `custom_net`):** Custom components in `src/custom/components.py` and `src/models/architectures.py`, including custom activations (`swish` and `hard_swish`), residual convolution blocks (`ResidualConv`), squeeze-and-excitation channel attention (`SqueezeExciteBlock`), and focal loss (`focal`) vs. cross-entropy (`ce`).
- **Transfer Learning (`transfer_mobilenet_frozen`):** Pretrained `mobilenet_v2` backbone (`transfer_cnn`) on `224x224x3` inputs with frozen backbone weights, cross-entropy loss, and data augmentation (12 epochs).

## 3. Experiment Summary

| Run Name | Key Configuration | Epochs | Best Val Macro F1 | Test Top-1 Acc | Test Macro F1 | Test Top-5 Acc | Checkpoint Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_cnn` | ReLU, CE, no Res/SE, no aug | 20 | 0.5495 (Ep 20) | 0.6095 | 0.5764 | 0.9808 | ~3.57 MB |
| `augmented_cnn` | ReLU, CE, no Res/SE, aug | 12 | 0.4847 (Ep 10) | 0.5698 | 0.4839 | 0.9802 | ~3.57 MB |
| `custom_net` | Swish, Focal, Res + SE, aug | 12 | 0.4826 (Ep 9) | 0.5185 | 0.4771 | 0.9687 | ~6.06 MB |
| `ablate_hard_swish` | HardSwish, Focal, Res + SE, aug | 12 | 0.5143 (Ep 9) | 0.5795 | 0.5256 | 0.9805 | ~6.05 MB |
| `ablate_loss_ce` | Swish, CE, Res + SE, aug | 12 | 0.4953 (Ep 11) | 0.5861 | 0.4964 | 0.9783 | ~6.06 MB |
| `ablate_no_res_se` | Swish, Focal, no Res/SE, aug | 12 | 0.4852 (Ep 10) | 0.5645 | 0.4932 | 0.9733 | ~3.57 MB |
| `transfer_mobilenet_frozen` | MobileNetV2 (frozen), CE, aug | 12 | 0.4259 (Ep 12) | 0.5084 | 0.4341 | 0.9654 | ~14.68 MB |

## 4. Controlled Ablation Findings
1. **Activation (`ablate_hard_swish` vs. `custom_net`):** Switching from `swish` to `hard_swish` under identical settings (`focal`, `ResidualConv`, `SE`, augmentation, 12 epochs) improved best validation Macro F1 from `0.4826` to `0.5143`, test accuracy from `0.5185` to `0.5795` (+0.0610), and test Macro F1 from `0.4771` to `0.5256` (+0.0485).
2. **Loss Function (`ablate_loss_ce` vs. `custom_net`):** Replacing `focal` loss with standard cross-entropy (`ce`) under `swish` + `ResidualConv` + `SE` + augmentation improved test accuracy from `0.5185` to `0.5861` (+0.0676) and test Macro F1 from `0.4771` to `0.4964` (+0.0193).
3. **Residual + SE Blocks (`custom_net` vs. `ablate_no_res_se`):** Disabling `ResidualConv` and `SE` reduced checkpoint size from ~6.06 MB to ~3.57 MB and sped up epoch times (~136–147s vs. ~230–251s for `ablate_hard_swish`/`ablate_loss_ce`). Within the 12-epoch focal-loss setup, `ablate_no_res_se` achieved higher test accuracy (`0.5645` vs. `0.5185`) and Macro F1 (`0.4932` vs. `0.4771`) than `custom_net`, though `ablate_hard_swish` (`0.5256` Macro F1) and `ablate_loss_ce` (`0.5861` accuracy) showed that combining `ResidualConv` + `SE` with `hard_swish` or `ce` yields stronger results.
4. **Transfer Learning (`transfer_mobilenet_frozen`):** Freezing `MobileNetV2` on upscaled `224x224x3` inputs reached `0.5084` test accuracy and `0.4341` Macro F1 in 12 epochs, taking ~500s per epoch on CPU with a ~14.68 MB checkpoint—slower and lower-scoring on native `48x48` grayscale expressions than the custom `48x48` models under a 12-epoch budget.

## 5. Error Analysis, Deployment & Model Recommendations

### Error Analysis
- **Class Imbalance Impact:** Because `happy` (1,774 test samples) and `neutral` (1,233 test samples) dominate FER-2013 while `disgust` has only 111 test samples, a model can reach solid Top-1 accuracy while losing Macro F1 if minority emotions are under-predicted.
- **Expression Overlap & Low Resolution:** Native `48x48` grayscale inputs lack high-frequency texture and color cues, making subtle facial muscle shifts—such as distinguishing `fear` from `surprise` or separating `sad`, `angry`, and `neutral`—prone to confusion.

### Latency, Size & On-Device Deployment
- **Footprint & Runtime Trade-offs:** Native `48x48` custom models stay compact (~3.57 MB without residual/SE blocks; ~6.05–6.06 MB with residual/SE blocks) and avoid upscaling overhead to `224x224x3`, whereas frozen `MobileNetV2` is larger (~14.68 MB) and much slower per epoch on CPU (~500s/epoch). Removing `ResidualConv` and `SE` lowers parameter and compute cost when strict latency or memory limits apply.
- **Deployment Path:** Each run saves its best checkpoint to `artifacts/<run-name>/best_model.keras`. For assistive HCI or kiosk deployment, that saved Keras model can be converted and quantized (for example, to TensorFlow Lite) and paired with face detection/cropping prior to inference.

### Recommended Model & Limitations
- **Recommended Model:**
  - **Best overall score:** `baseline_cnn` achieved the highest test accuracy (`0.6095`) and Macro F1 (`0.5764`), aided by unaugmented `48x48` inputs and a 20-epoch schedule.
  - **Best 12-epoch augmented custom balance:** `ablate_hard_swish` offers the strongest Macro F1 (`0.5256`) alongside `0.5795` test accuracy and a compact ~6.05 MB checkpoint when balancing class coverage and custom component performance.
- **Limitations:**
  - **Epoch & hardware constraints:** Most runs were capped at 12 epochs on CPU, before some validation curves had fully plateaued.
  - **Severe class imbalance:** Low representation in `disgust` and visual overlap among negative/ambiguous expressions constrain Macro F1.
  - **Unexplored fine-tuning / smoothing variants:** Backbone unfreezing (`--unfreeze-backbone`) and explicit `--loss label_smoothing` runs were not executed in this pass.

## 6. Future Work
- Run a fine-tuned transfer learning pass (`--unfreeze-backbone` with a lower learning rate) and evaluate `efficientnet_b0` or longer training schedules on GPU.
- Test explicit label smoothing (`--loss label_smoothing --label-smoothing 0.1`) and class-imbalance strategies (such as class weights or targeted sampling) to boost minority-class F1.
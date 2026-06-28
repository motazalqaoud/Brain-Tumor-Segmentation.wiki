# Evaluation Results

Trained on the Kaggle Brain Tumor 12K dataset — 3,577 train / 766 val / 767 test images.

---

## Metrics

**Primary metric:** Dice coefficient (tumor vs background)  
**Secondary metric:** Overfitting gap (train − val Dice)

| Metric | Value |
|---|---|
| **Val Dice (best)** | **0.7894** |
| Train Dice (epoch 50) | 0.9000 |
| Overfitting gap | 0.11 ✓ (threshold < 0.15) |
| Background Dice | 0.9948 |
| Tumor Dice (epoch 8) | 0.7196 |
| Tumor Dice (epoch 50) | 0.7894 |

---

## Training Curves

Val Dice climbed from **0.51 → 0.79** across 50 epochs with no catastrophic overfitting.

![Training Curves](https://raw.githubusercontent.com/motazalqaoud/Brain-Tumor-Segmentation/main/results/training_curves.png)

---

## Validation Sample (Epoch 50)

Ground truth (top right) vs prediction (bottom left). Errors are confined to the tumor boundary.

![Epoch 50 Validation Sample](https://raw.githubusercontent.com/motazalqaoud/Brain-Tumor-Segmentation/main/results/epoch50_validation.png)

---

## Inference Output

![Glioma Inference](https://raw.githubusercontent.com/motazalqaoud/Brain-Tumor-Segmentation/main/results/glioma_prediction.png)

---

## Training Configuration

| Parameter | Value |
|---|---|
| Model | 3D Attention U-Net |
| Depth | 2 |
| Base filters | 16 |
| Parameters | 559K |
| Image size | 64×64 |
| D-frames (pseudo-3D) | 2 |
| Epochs | 50 |
| Batch size | 4 |
| Optimizer | Adam, lr=1e-3 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Loss | HybridLoss (α=0.5 Dice, β=0.3 Focal, γ=0.2 Boundary) |
| Dataset split | 70% train / 15% val / 15% test |
| Hardware | CPU (~7 min/epoch) |

---

## Trained Model Download

The best checkpoint (`best_model_dice_0.7894.pt`, 6.6 MB) is attached to the [GitHub Release v1.0.0](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/releases/tag/v1.0.0).

Download and run inference directly without training from scratch:

```bash
# Download checkpoint (or grab from the Releases page)
wget https://github.com/motazalqaoud/Brain-Tumor-Segmentation/releases/download/v1.0.0/best_model_dice_0.7894.pt \
     -O checkpoints/best_model_dice_0.7894.pt

# Run inference
python scripts/predict3d.py \
  --checkpoint checkpoints/best_model_dice_0.7894.pt \
  --image path/to/brain_mri.jpg \
  --out prediction.png
```

# Evaluation Results

Trained on the full Kaggle Brain Tumor 12K dataset — 8,673 train / 1,858 val / 1,860 test images.
All modalities loaded: T1, T1C+, T2.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Model | 3D Attention U-Net |
| Parameters | 2.2M |
| Base filters | 32 |
| Depth | 2 |
| Image size | 64×64 |
| D-frames (pseudo-3D) | 2 |
| Epochs | 50 |
| Batch size | 4 |
| Optimizer | Adam, lr=1e-3 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Loss | HybridLoss (α=0.5 Dice, β=0.3 Focal, γ=0.2 Boundary) |
| Classes | 8 (background + 7 WHO tumor categories) |
| Dataset split | 70% train / 15% val / 15% test |
| Hardware | CPU (~15 min/epoch) |

---

## Per-Class Metrics

> Results will be published here after training completes.

| Class | Val Dice | Test Dice |
|---|---|---|
| **Mean Tumor Dice** | — | — |
| Glioma | — | — |
| Meningioma | — | — |
| Nerve Sheath | — | — |
| Embryonic | — | — |
| Mixed Neuronal | — | — |
| Mesenchymal | — | — |
| Germ Cell | — | — |
| Background | — | — |

---

## Training Curves

![Training Curves](https://raw.githubusercontent.com/motazalqaoud/Brain-Tumor-Segmentation/main/results/training_curves.png)

---

## Inference Output

![Glioma Inference](https://raw.githubusercontent.com/motazalqaoud/Brain-Tumor-Segmentation/main/results/glioma_prediction.png)

---

## Trained Model Download

The best checkpoint is attached to the [GitHub Release v1.0.0](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/releases/tag/v1.0.0).

Download and run inference directly without training from scratch:

```bash
# Run inference on a real image
python scripts/predict3d.py \
  --checkpoint checkpoints/best_model_dice_X.XXXX.pt \
  --image data/raw/Images_/Gliomas/T1C+/subtype/image.jpg \
  --out prediction.png
```

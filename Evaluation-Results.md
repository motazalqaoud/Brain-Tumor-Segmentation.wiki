# Evaluation Results

> This page will be updated after the full training run completes on the Kaggle Brain Tumor 12K dataset.

---

## Metrics

**Primary metric:** Per-class Dice coefficient  
**Secondary metric:** Mean Dice across tumor classes (excluding background)

| Class | Dice | Notes |
|---|---|---|
| Background | — | Not tracked (trivially high) |
| Glioma | TBD | |
| Meningioma | TBD | |
| Pituitary | TBD | |
| **Mean (tumor)** | **TBD** | |

---

## Run the Evaluation

After training, run inference on the validation split:

```bash
python scripts/predict.py \
  --checkpoint checkpoints/best_model_dice_X.pt \
  --image path/to/image.jpg
```

For a full validation set sweep, use `test_model.py`:

```bash
python scripts/test_model.py --data-root data/raw/Images_
```

---

## Training Configuration Used

| Parameter | Value |
|---|---|
| Model | 3D Attention U-Net |
| Depth | 3 |
| Base filters | 32 |
| Epochs | TBD |
| Batch size | TBD |
| Optimizer | Adam, lr=1e-3 |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Loss | HybridLoss (α=0.5 Dice, β=0.3 Focal, γ=0.2 Boundary) |
| Dataset split | 70% train / 15% val / 15% test |

---

## Trained Model Download

A trained checkpoint will be attached to the [GitHub Release](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/releases) once training is complete. Download it and run inference directly without training from scratch.

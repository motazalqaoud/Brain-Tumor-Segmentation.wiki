# Evaluation Results

Trained on the Medical Segmentation Decathlon, Task01_BrainTumour -- 484 4D MRI volumes (train split), sourced from the BraTS 2016/2017 challenge. Four co-registered modalities: FLAIR, T1w, T1gd, T2w.

---

## Training Configuration

| Parameter | Value |
|---|---|
| Model | 3D Attention U-Net (MONAI AttentionUnet) |
| Input channels | 4 (FLAIR, T1w, T1gd, T2w) |
| Output channels | 3 (TC, WT, ET -- multi-label) |
| Patch size | 96x96x96 (auto-selected for available GPU) |
| Batch size | 1 |
| Epochs | 150 |
| Loss | Dice (sigmoid, per nested region) |
| Precision | Mixed (AMP) |
| LR schedule | Cosine annealing |

## Final Results (src/evaluate.py, full sliding-window inference on held-out volumes)

| Region | Dice | HD95 (mm) |
|---|---|---|
| TC (Tumor Core) | 0.7915 | 14.18 |
| WT (Whole Tumor) | 0.8712 | 15.80 |
| ET (Enhancing Tumor) | 0.7582 | 7.53 |
| **Mean** | **0.8069** | -- |

Dice is bounded [0,1], higher is better. HD95 (95th-percentile Hausdorff distance) is in mm, lower is better. These are the two standard BraTS leaderboard metrics.

For rough context, published results on similar architectures and this dataset family often land around Dice 0.85-0.90 for WT, 0.80-0.85 for TC, 0.70-0.80 for ET -- ET is consistently the hardest region across the field, since it's the smallest of the three. These numbers are from heavily-tuned, ensembled pipelines, not a claim about what a single-model, single-GPU checkpoint should hit -- our results land right in that range despite no ensembling.

## Notable bug fixed during this project

Early training runs showed ET Dice stuck at exactly 0.0000 for the entire run. Root cause: this dataset copy uses the Decathlon-remapped label convention (enhancing tumor = raw label 3), not the original BraTS convention (raw label 4) that MONAI's built-in label-conversion transform assumes. ET was an empty ground-truth mask for every sample, before the model ever saw any data. Fixed by remapping label 3 to 4 right after loading. See [src/dataset.py](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/blob/main/src/dataset.py) for the fix and full explanation.
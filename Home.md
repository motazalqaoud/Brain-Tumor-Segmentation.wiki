# Brain-Tumor-Segmentation Wiki

3D multi-class brain tumor segmentation from MRI. Trained on the Medical Segmentation Decathlon (Task01_BrainTumour), segmenting into Tumor Core, Whole Tumor, and Enhancing Tumor -- the three standard BraTS evaluation regions.

## Pages

- [[Dataset Setup]] -- Downloading and structuring Task01_BrainTumour (Decathlon), label conventions
- [[Model Architecture]] -- 3D Attention U-Net (MONAI AttentionUnet), TC/WT/ET multi-label design
- [[Training Guide]] -- Full training run walkthrough, GPU-memory-aware sizing, SLURM usage
- [[Evaluation Results]] -- Real Dice + HD95 scores from the completed training run

## Current results

| Region | Dice | HD95 (mm) |
|---|---|---|
| TC | 0.7915 | 14.18 |
| WT | 0.8712 | 15.80 |
| ET | 0.7582 | 7.53 |
| **Mean** | **0.8069** | -- |

## Quick Links

- [README](https://github.com/motazalqaoud/Brain-Tumor-Segmentation#readme)
- [src/dataset.py](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/blob/main/src/dataset.py) -- data pipeline, including the label-convention fix that resolved an ET Dice=0 bug
- [src/evaluate.py](https://github.com/motazalqaoud/Brain-Tumor-Segmentation/blob/main/src/evaluate.py) -- full sliding-window evaluation
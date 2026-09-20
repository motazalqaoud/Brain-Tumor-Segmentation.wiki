# Dataset Setup

## Source

**Medical Segmentation Decathlon, Task01_BrainTumour** -- 750 4D MRI volumes (484 train / 266 test), sourced from the BraTS 2016/2017 challenge. Publicly downloadable with no registration wall.

Four co-registered modalities per subject, stacked as one 4D NIfTI file:
- FLAIR
- T1w
- T1gd (contrast-enhanced T1)
- T2w

## Download

```bash
python data_prep.py --root_dir ./data
```

This uses MONAI's built-in DecathlonDataset downloader and creates:

```
./data/Task01_BrainTumour/
  imagesTr/   484 4D volumes (H, W, D, 4)
  labelsTr/   484 matching segmentation masks
```

## Label convention -- important

Raw (per-voxel) label values in **this specific release of the dataset** are **0, 1, 2, 3** (Decathlon-remapped), not the original BraTS convention of 0, 1, 2, 4:

| Raw label | Meaning |
|---|---|
| 0 | Background |
| 1 | Necrotic / non-enhancing tumor core |
| 2 | Peritumoral edema |
| 3 | GD-enhancing tumor (Decathlon remap -- original BraTS uses 4 here) |

`src/dataset.py` remaps label 3 -> 4 immediately after loading (`MapLabelValued`), so the rest of the pipeline -- including MONAI's built-in `ConvertToMultiChannelBasedOnBratsClassesd`, which is hardcoded to expect the original BraTS convention -- works correctly. Skipping this step is exactly what caused an early bug where Enhancing Tumor Dice was stuck at 0.0000 for an entire 150-epoch run (see [[Evaluation Results]] for the full story).

## The three BraTS evaluation regions

After remapping, labels are converted to the standard 3-channel multi-label encoding:

| Region | Combined from (post-remap) labels | Meaning |
|---|---|---|
| TC (Tumor Core) | 1 + 4 | necrotic core + enhancing tumor |
| WT (Whole Tumor) | 1 + 2 + 4 | everything abnormal |
| ET (Enhancing Tumor) | 4 | actively enhancing tissue only |

These regions are nested (ET inside TC inside WT), which is why this is a 3-channel multi-label (independent sigmoid) problem, not a 4-class softmax problem -- matching exactly how the official BraTS leaderboard scores submissions.

## Citation

> Simpson, A. L. et al. A large annotated medical image dataset for the development and evaluation of segmentation algorithms. Medical Segmentation Decathlon (2019). http://medicaldecathlon.com/
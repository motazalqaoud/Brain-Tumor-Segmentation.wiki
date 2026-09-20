# Model Architecture

## 3D Attention U-Net

The model is MONAI's `AttentionUnet` (`spatial_dims=3`):

- **Input**: 4 channels (FLAIR, T1w, T1gd, T2w), full 3D patches
- **Output**: 3 channels (TC, WT, ET), independent sigmoid per channel (multi-label, not softmax -- the regions are nested and overlap)
- **Attention gates** on each skip connection, letting the decoder focus on relevant spatial regions from the encoder features rather than passing them through unfiltered

See `src/model.py` for the `build_model()` function; patch size and batch size are chosen automatically based on available GPU memory (see `recommend_patch_and_batch_size` in `src/dataset.py`), so the same code runs safely on anything from a laptop GPU to a full A100.

## Why 3D, not 2D or pseudo-3D

Input and output are full `(H, W, D)` volumes -- never a 2D slice stack, and never a "pseudo-3D" pipeline that stacks a handful of 2D slices into a fake depth dimension. Real 3D convolutions see the actual spatial context in every direction, which matters for a structure like a tumor that has real geometry in all three axes.

## Loss and metrics

- **Loss**: Dice loss (sigmoid activation, computed independently per region -- TC, WT, ET each contribute to the loss with no interaction between them)
- **Metrics**: Dice and 95th-percentile Hausdorff distance (HD95), the two official BraTS leaderboard metrics, computed via full sliding-window inference at evaluation time (not on training patches)

## Alternative worth trying

MONAI's `SegResNet` -- the architecture that won BraTS 2018 (Myronenko, 2018) -- is a well-documented, strong alternative worth trying on this exact dataset. Swapping `src/model.py`'s `build_model()` to use it is a small change if you want to compare both architectures on identical data.

See [[Evaluation Results]] for the actual numbers this architecture achieved on a full training run.
# Training Guide

## Basic usage

```bash
python src/train.py --data_dir ./data/Task01_BrainTumour --epochs 150
```

## Requirements

A GPU with at least 8-16GB VRAM for a real run. Patch size and batch size auto-detect from whatever GPU is available (`recommend_patch_and_batch_size` in `src/dataset.py`), so a run will not crash from running out of memory partway through a multi-hour job. Override with `--patch_size` / `--batch_size` once you know your GPU and want to tune for throughput instead of safety.

A CPU can verify the pipeline runs end-to-end (tiny patch size, a couple of epochs), but a full run needs a GPU.

## What happens during training

- **Mixed precision (AMP)** for speed and memory efficiency
- **Dice loss**, sigmoid activation, computed per nested region (TC, WT, ET independently)
- **Cosine LR annealing** over the full run
- **Checkpointing**: the best model (by mean validation Dice across all three regions) is saved to `checkpoints/best_model.pth`
- **Full-volume validation**: every `--val_interval` epochs (default 5), validation runs sliding-window inference over entire held-out volumes -- not just training patches -- since a model that only ever sees small patches still has to work on a whole clinical scan at inference time

## Running on a SLURM cluster

If you have access to a SLURM-managed GPU cluster, `slurm/train_job.slurm` is a ready-to-edit batch script:

```bash
sbatch slurm/train_job.slurm
```

Edit the module names and paths at the top of the script to match your specific cluster before submitting.

## What a real run looks like

The completed 150-epoch run referenced in [[Evaluation Results]] took several hours on a single GPU. Training loss decreased steadily from ~0.70 to ~0.20 over the run; validation Dice for all three regions (TC, WT, ET) improved together once the label-convention fix was in place (see [[Dataset Setup]] for that bug's full story) -- before the fix, ET Dice was stuck at exactly 0.0000 regardless of how long training ran, since the ground truth for that region was empty.

## Monitoring a run

```bash
squeue -u $USER                       # job status
tail -f logs/<job-name>_<job-id>.out  # live training log
```

Each logged epoch shows train loss, validation Dice per region (when computed), and the current learning rate.
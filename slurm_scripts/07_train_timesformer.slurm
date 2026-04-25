#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=train_timesformer
#SBATCH --output=./slurm_scripts/logs/train_timesformer/output_%j.log
#SBATCH --error=./slurm_scripts/logs/train_timesformer/error_%j.log
#SBATCH --time=48:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# Train TimeSformer — SUPERVISED ink detection
# Labels:  data/scroll1/pseudo_labels/  (9 labeled segments, inklabels.png)
# Data:    data_hpc/scroll1/segments/   (layers 28-36, compute-node accessible)
# Split:   Train=4segs, Val=1seg(093154), Test=1seg(223647, held out)
# Stride 64 → ~30K samples/epoch → ~2.5h/epoch → 100 epochs ~250h total
# Submit: sbatch slurm_scripts/07_train_timesformer.slurm
# ============================================================================

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

mkdir -p slurm_scripts/logs/train_timesformer

echo "========================================="
echo "Training TimeSformer"
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "========================================="

# Supervised segments (have inklabels.png with actual ink > 0 AND layers in data_hpc)
# Train 4 segments, Val 1, Test held out (20230504223647 — never in training)
python trainer.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    "train.train_segments=[20230504125349,20230504171956,20230504225948,20230504231922]" \
    "train.val_segments=[20230504093154]" \
    tiling.stride=64 \
    train.num_epochs=100 \
    train.lr=3e-4 \
    train.batch_size=16 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=1

echo "========================================="
echo "Completed: $(date)"
echo "=========================================="

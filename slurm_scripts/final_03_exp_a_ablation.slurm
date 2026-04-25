#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_a_fin
#SBATCH --output=./slurm_scripts/logs/final/exp_a_%j.log
#SBATCH --error=./slurm_scripts/logs/final/exp_a_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL RUN 3 — Experiment A: Layer-Count Ablation (N=3,5,7,9)
# Expected run numbers: run_58 (N=3), run_59 (N=5), run_60 (N=7), run_61 (N=9)
# Each N: trains fresh UNet2D for 30ep centered on layer 32, then infers.
# Data:  same 4 train segs, val=093154, test=223647
# Answers: When does adding more layers stop improving predictions?
# Run AFTER final_01 and final_02 complete (independent experiments).
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 3/5 — Exp A: Layer-Count Ablation (N=3,5,7,9)"

# This script is superseded by the per-N parallel scripts:
#   final_03a_n5_ablation.slurm
#   final_03b_n7_ablation.slurm
#   final_03c_n9_ablation.slurm
#   final_03d_n11_ablation.slurm
# Submit all 4 in parallel instead of this sequential script.
echo "Use per-N parallel scripts. Exiting."
exit 0


python trainer.py \
    $BASE_CONFIG configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    tiling.stride=64 \
    train.num_epochs=30 \
    train.batch_size=16 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=5 \
    train.lr=3e-4

echo "Completed: $(date)"

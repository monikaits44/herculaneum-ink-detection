#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_a_n5
#SBATCH --output=./slurm_scripts/logs/final/exp_a_n5_%j.log
#SBATCH --error=./slurm_scripts/logs/final/exp_a_n5_%j.err
#SBATCH --time=4:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL 3a — Exp A: Layer-Count Ablation N=5 (parallel with N=7, N=9, N=11)
# Trains fresh UNet2D for 30ep with N=5 layers centered on layer 32.
# Output: outputs/final_100ep/exp_a_ablation/n5/
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 3a — Exp A: Layer-Count Ablation N=5"

python experiments/run_ablation.py \
    $BASE_CONFIG configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    arch.encoder_weights=null \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    --segments $TEST_SEG 20230504093154 \
    --layer_counts 5 \
    --train_epochs 30 \
    --out_base ./outputs/final_100ep/exp_a_ablation

echo "Exp A N=5 ablation complete: $(date)"

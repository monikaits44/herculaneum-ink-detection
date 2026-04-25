#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=final_100ep
#SBATCH --output=./slurm_scripts/logs/final_100ep/output_%j.log
#SBATCH --error=./slurm_scripts/logs/final_100ep/error_%j.log
#SBATCH --time=48:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL 100-EPOCH TRAINING — Both Models (UNet2D + TimeSformer)
# ============================================================================
# Data split (verified, no leakage):
#   Train: 20230504125349, 20230504171956, 20230504225948, 20230504231922
#   Val:   20230504093154
#   Test:  20230504223647 (held out — never seen during training)
#
# Trains UNet2D first (~1.5h/ep = ~150h for 100ep, but auto-checkpoints),
# then TimeSformer (~2.5h/ep). With 48h wall time and resume checkpoints,
# re-submit this job until both complete.
#
# Submit: sbatch slurm_scripts/09_final_100ep_train.slurm
# Re-submit: sbatch slurm_scripts/09_final_100ep_train.slurm (auto-resumes)
# ============================================================================

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

mkdir -p slurm_scripts/logs/final_100ep

COMMON_ARGS=(
    device=cuda
    data.scroll1_segments=./data_hpc/scroll1/segments
    data.labels_dir=./data/scroll1/pseudo_labels
    "train.train_segments=[20230504125349,20230504171956,20230504225948,20230504231922]"
    "train.val_segments=[20230504093154]"
    tiling.stride=64
    train.num_epochs=100
    train.num_workers=8
    eval.num_workers=4
    train.save_every_k_epochs=10
    train.eval_every_k_epochs=1
    train.lr=3e-4
)

echo "=============================================="
echo "FINAL 100-EPOCH TRAINING"
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "=============================================="

# --- Safety: validate resume checkpoints before training ---
# If a resume checkpoint exists from a different run (e.g., ablation), remove it
# to avoid corrupting the new training run.
for CKPT_FILE in checkpoints/resume_unet2d.pt checkpoints/resume_timesformer.pt; do
    if [[ -f "$CKPT_FILE" ]]; then
        RUN_DIR=$(python3 -c "
import torch
s = torch.load('$CKPT_FILE', map_location='cpu', weights_only=False)
print(s.get('run_dir', ''))
" 2>/dev/null)
        CKPT_EPOCHS=$(python3 -c "
import torch
s = torch.load('$CKPT_FILE', map_location='cpu', weights_only=False)
print(s.get('epoch', 0))
" 2>/dev/null)
        echo "[CHECK] $CKPT_FILE: epoch=$CKPT_EPOCHS run_dir=$RUN_DIR"

        # If from an ablation or non-standard run, remove to start fresh
        if echo "$RUN_DIR" | grep -qE "exp_a|exp_b|exp_c|exp_d|ablation|sweep|loo|cross"; then
            echo "[WARN] Removing stale checkpoint from experiment run: $CKPT_FILE"
            rm -f "$CKPT_FILE"
        fi
    fi
done

# --- UNet2D (100 epochs, ~1.5h/epoch) ---
UNET_RESUME="checkpoints/resume_unet2d.pt"
if [[ -f "$UNET_RESUME" ]]; then
    echo "[UNet2D] Resuming from checkpoint"
    UNET_RESUME_ARG="resume=${UNET_RESUME}"
else
    echo "[UNet2D] Starting fresh"
    UNET_RESUME_ARG=""
fi

echo ""
echo "=== Training UNet2D (100 epochs) ==="
python trainer.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    ${UNET_RESUME_ARG:+"$UNET_RESUME_ARG"} \
    arch.encoder_weights=null \
    train.batch_size=32 \
    "${COMMON_ARGS[@]}" || echo "[UNet2D] Training interrupted — will resume on next submission"

# --- TimeSformer (100 epochs, ~2.5h/epoch) ---
TS_RESUME="checkpoints/resume_timesformer.pt"
if [[ -f "$TS_RESUME" ]]; then
    echo "[TimeSformer] Resuming from checkpoint"
    TS_RESUME_ARG="resume=${TS_RESUME}"
else
    echo "[TimeSformer] Starting fresh"
    TS_RESUME_ARG=""
fi

echo ""
echo "=== Training TimeSformer (100 epochs) ==="
python trainer.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    ${TS_RESUME_ARG:+"$TS_RESUME_ARG"} \
    train.batch_size=16 \
    "${COMMON_ARGS[@]}" || echo "[TimeSformer] Training interrupted — will resume on next submission"

echo ""
echo "=============================================="
echo "Completed: $(date)"
echo "=============================================="

#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=unet100_fin
#SBATCH --output=./slurm_scripts/logs/final/unet100_%j.log
#SBATCH --error=./slurm_scripts/logs/final/unet100_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL RUN 1 — UNet2D 100 epochs SUPERVISED
# Expected run number: run_56
# Data:  Train=4segs, Val=20230504093154, Test=20230504223647 (held out)
# Arch:  UNet2D EfficientNet-B4, in_channels=5 (layers 30-34)
# Mode:  SUPERVISED (labels_dir set, DiceLoss+SoftBCE)
# Auto-resume: checkpoints/resume_unet2d.pt (every epoch)
# Re-submit this job if wall-time exceeded — auto-resumes from last epoch.
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 1/5 — Train UNet2D 100 epochs (SUPERVISED)"

# Validate/clear stale resume checkpoint from ablation runs
if [ -f checkpoints/resume_unet2d.pt ]; then
    CKPT_RUN=$(python3 -c "import torch; s=torch.load('checkpoints/resume_unet2d.pt',map_location='cpu',weights_only=False); print(s.get('run_dir',''))" 2>/dev/null)
    CKPT_EP=$(python3 -c "import torch; s=torch.load('checkpoints/resume_unet2d.pt',map_location='cpu',weights_only=False); print(s.get('epoch',0))" 2>/dev/null)
    echo "Resume checkpoint: epoch=$CKPT_EP run_dir=$CKPT_RUN"
    if echo "$CKPT_RUN" | grep -qE 'exp_a|exp_b|ablation|sweep|run_49|run_48|run_45'; then
        echo "WARNING: Stale checkpoint from ablation — removing to start fresh"
        rm -f checkpoints/resume_unet2d.pt
    fi
fi

RESUME_ARG=""
if [ -f checkpoints/resume_unet2d.pt ]; then
    RESUME_ARG="resume=checkpoints/resume_unet2d.pt"
    echo "Resuming from: checkpoints/resume_unet2d.pt"
else
    echo "Starting fresh"
fi

python trainer.py \
    $BASE_CONFIG configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    arch.encoder_weights=null \
    tiling.stride=64 \
    train.num_epochs=100 \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=1 \
    train.lr=3e-4 \
    train.warmup_epochs=3 \
    ${RESUME_ARG}

echo "UNet2D 100ep training complete: $(date)"

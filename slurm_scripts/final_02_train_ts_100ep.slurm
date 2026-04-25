#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=ts100_fin
#SBATCH --output=./slurm_scripts/logs/final/ts100_%j.log
#SBATCH --error=./slurm_scripts/logs/final/ts100_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL RUN 2 — TimeSformer 100 epochs SUPERVISED
# Expected run number: run_57
# Data:  Train=4segs, Val=20230504093154, Test=20230504223647 (held out)
# Arch:  TimeSformer dim=512 depth=8 heads=6 num_frames=5
# Mode:  SUPERVISED (labels_dir set, DiceLoss+SoftBCE)
# Auto-resume: checkpoints/resume_timesformer.pt (every epoch)
# Re-submit if wall-time exceeded — auto-resumes from last epoch.
# Run AFTER final_01 completes (independent, but submit sequentially to
# avoid competing for the same GPU nodes).
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 2/5 — Train TimeSformer 100 epochs (SUPERVISED)"

RESUME_ARG=""
if [ -f checkpoints/resume_timesformer.pt ]; then
    CKPT_EP=$(python3 -c "import torch; s=torch.load('checkpoints/resume_timesformer.pt',map_location='cpu',weights_only=False); print(s.get('epoch',0))" 2>/dev/null)
    echo "Resuming TimeSformer from epoch $CKPT_EP"
    RESUME_ARG="resume=checkpoints/resume_timesformer.pt"
else
    echo "Starting TimeSformer fresh"
fi

python trainer.py \
    $BASE_CONFIG configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    tiling.stride=64 \
    train.num_epochs=100 \
    train.batch_size=16 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=1 \
    train.lr=3e-4 \
    train.warmup_epochs=3 \
    ${RESUME_ARG}

echo "TimeSformer 100ep training complete: $(date)"


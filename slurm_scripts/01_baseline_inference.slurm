#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=baseline_infer
#SBATCH --output=./slurm_scripts/logs/baseline/output_%j.log
#SBATCH --error=./slurm_scripts/logs/baseline/error_%j.log
#SBATCH --time=02:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# Baseline Inference — TimeSformer on all training + validation segments
# Cluster: tinyx (a100). Fallback: change to --partition=rtx3080 --gres=gpu:rtx3080:1
# Submit from tinyx: cd ~/herculaneum_Z_layer_ink_detection && sbatch slurm_scripts/01_baseline_inference.slurm
# ============================================================================

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

mkdir -p slurm_scripts/logs/baseline

echo "========================================="
echo "Baseline Inference — TimeSformer"
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "========================================="

# All training + validation segments
TRAIN_SEGS="20230503225234 20230522181603 20230531121653 20230620230619 20230504093154"
VAL_SEGS="20230702185753 20230504094316"

python inference.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/timesformer_100epoch.pt \
    --segments $TRAIN_SEGS $VAL_SEGS \
    --out_dir ./outputs/baseline_predictions

echo "========================================="
echo "Completed: $(date)"
echo "=========================================="

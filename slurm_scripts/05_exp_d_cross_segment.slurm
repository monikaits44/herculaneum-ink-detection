#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_d_stability
#SBATCH --output=./slurm_scripts/logs/exp_d/output_%j.log
#SBATCH --error=./slurm_scripts/logs/exp_d/error_%j.log
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# Experiment D — Cross-Segment Stability (ALL 176 Scroll 1 segments)
# Runs best config (N=5, start=30) on every available segment
# Answers: Which settings are stable without manual tuning?
# Fallback: --partition=rtx3080 --gres=gpu:rtx3080:1
# Submit from tinyx: sbatch slurm_scripts/05_exp_d_cross_segment.slurm
# Note: ~8-24h on GPU depending on segment sizes

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
mkdir -p slurm_scripts/logs/exp_d

echo "===== Experiment D — Cross-Segment Stability (ALL segments) ====="
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

python experiments/run_cross_segment.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/timesformer_100epoch.pt \
    eval.num_workers=8 \
    --max_segments 0 \
    --out_base ./outputs/exp_d_cross_segment_gpu

echo "Completed: $(date)"

#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_e_failure
#SBATCH --output=./slurm_scripts/logs/exp_e/output_%j.log
#SBATCH --error=./slurm_scripts/logs/exp_e/error_%j.log
#SBATCH --time=01:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=4

# Experiment E — Failure Analysis (10 worst predictions)
# Run AFTER Experiment D (05_exp_d_cross_segment.slurm)
# Submit from tinyx: sbatch slurm_scripts/08_exp_e_failure_analysis.slurm

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
mkdir -p slurm_scripts/logs/exp_e

echo "===== Experiment E — Failure Analysis ====="
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"

python experiments/run_failure_analysis.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    --pred_dir ./outputs/exp_d_cross_segment_gpu/predictions \
    --n_failures 10 \
    --out_base ./outputs/exp_e_failure_analysis_gpu

echo "Completed: $(date)"

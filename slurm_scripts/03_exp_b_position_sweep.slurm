#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_b_sweep
#SBATCH --output=./slurm_scripts/logs/exp_b/output_%j.log
#SBATCH --error=./slurm_scripts/logs/exp_b/error_%j.log
#SBATCH --time=04:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# Experiment B — Window Position Sweep
# N=5 fixed, start sweeps from 24 to 38 in steps of 2
# Answers: Where does ink signal peak across Z-axis?
# Fallback: --partition=rtx3080 --gres=gpu:rtx3080:1
# Submit from tinyx: sbatch slurm_scripts/03_exp_b_position_sweep.slurm

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
mkdir -p slurm_scripts/logs/exp_b

echo "===== Experiment B — Window Position Sweep ====="
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

python experiments/run_position_sweep.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/timesformer_100epoch.pt \
    eval.num_workers=8 \
    --segments 20230503225234 20230522181603 20230531121653 20230620230619 20230504093154 \
    --start_positions 24 26 28 30 32 34 36 38 \
    --num_layers 5 \
    --out_base ./outputs/exp_b_position_sweep_gpu

echo "Completed: $(date)"

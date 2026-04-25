#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_a_ablation
#SBATCH --output=./slurm_scripts/logs/exp_a/output_%j.log
#SBATCH --error=./slurm_scripts/logs/exp_a/error_%j.log
#SBATCH --time=08:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# Experiment A — Layer-Count Ablation (train-per-N design)
# N = 3, 5, 7, 11 layers centered on layer 32
# Trains fresh self-supervised model per N, then infers
# Fallback: --partition=rtx3080 --gres=gpu:rtx3080:1
# Submit from tinyx: sbatch slurm_scripts/02_exp_a_layer_count.slurm

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
mkdir -p slurm_scripts/logs/exp_a

echo "===== Experiment A — Layer-Count Ablation ====="
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

python experiments/run_ablation.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    --segments 20230503225234 20230522181603 20230531121653 20230620230619 20230504093154 \
    --layer_counts 3 5 7 11 \
    --train_epochs 30 \
    --out_base ./outputs/exp_a_ablation_gpu

echo "Completed: $(date)"

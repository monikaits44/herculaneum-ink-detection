#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_c_loo
#SBATCH --output=./slurm_scripts/logs/exp_c/output_%j.log
#SBATCH --error=./slurm_scripts/logs/exp_c/error_%j.log
#SBATCH --time=02:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# Experiment C — Leave-One-Out Sensitivity (layer masking)
# Zeros each input channel one at a time, measures prediction delta
# Answers: Which individual layers contribute most?
# Fallback: --partition=rtx3080 --gres=gpu:rtx3080:1
# Submit from tinyx: sbatch slurm_scripts/04_exp_c_leave_one_out.slurm

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
mkdir -p slurm_scripts/logs/exp_c

echo "===== Experiment C — Leave-One-Out Sensitivity ====="
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"

for SEG in 20230504094316 20230522181603 20230531121653; do
    echo "--- Segment: $SEG ---"
    python experiments/run_leave_one_out.py \
        configs/config.yaml \
        configs/models/model_timesformer.yaml \
        device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
        resume=./checkpoints/timesformer_100epoch.pt \
        eval.num_workers=8 \
        --segment $SEG \
        --baseline_start 30 \
        --baseline_n 5 \
        --out_base ./outputs/exp_c_gpu_${SEG}
done

echo "Completed: $(date)"

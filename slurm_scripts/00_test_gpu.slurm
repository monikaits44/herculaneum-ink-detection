#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=test_gpu
#SBATCH --output=./slurm_scripts/logs/test/output_%j.log
#SBATCH --error=./slurm_scripts/logs/test/error_%j.log
#SBATCH --time=00:05:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=4

# ============================================================================
# GPU Sanity Test — Run this FIRST to verify GPU access works
# Submit from tinyx: sbatch slurm_scripts/00_test_gpu.slurm
# If a100 is busy, try: --partition=rtx3080 --gres=gpu:rtx3080:1
# ============================================================================

echo "========================================="
echo "GPU Test Job"
echo "Started: $(date)"
echo "Node: $SLURMD_NODENAME"
echo "Job ID: $SLURM_JOB_ID"
echo "========================================="

# GPU info
nvidia-smi
echo ""
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# Python + CUDA check
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate

cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'GPU name: {torch.cuda.get_device_name(0)}')
    x = torch.randn(1000, 1000, device=\"cuda\")
    print(f'GPU tensor test: {x.mean():.4f} — OK')
"

echo "========================================="
echo "Completed: $(date)"
echo "========================================="

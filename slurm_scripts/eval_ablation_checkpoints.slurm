#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=eval_abl
#SBATCH --output=./slurm_scripts/logs/final/eval_ablation_%j.log
#SBATCH --error=./slurm_scripts/logs/final/eval_ablation_%j.err
#SBATCH --time=1:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=4

# ============================================================================
# Evaluate existing ablation checkpoints (N=5,7,9) on test+val segments.
# These checkpoints were saved by the timed-out ablation jobs.
# Runs inference from best_model.pt and computes F0.5/Dice/Precision/Recall.
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh

EVAL_SEGS="20230504223647 20230504093154"
OUT_BASE="./outputs/final_100ep/exp_a_ablation"

for N in 5 7 9; do
    CKPT="outputs/experiments/run_$( [[ $N -eq 5 ]] && echo 66 || [[ $N -eq 7 ]] && echo 67 || echo 68 )_n${N}_ablation/best_model.pt"
    START=$(( 32 - N / 2 ))
    END=$(( START + N - 1 ))
    OUTDIR="${OUT_BASE}/n${N}"
    
    echo "============================================"
    echo "Evaluating N=${N}: layers ${START}-${END}"
    echo "Checkpoint: ${CKPT}"
    echo "Output: ${OUTDIR}"
    echo "============================================"
    
    mkdir -p "${OUTDIR}"
    
    python inference.py \
        configs/config.yaml configs/models/model_unet2d.yaml \
        device=cuda \
        data.scroll1_segments=$SEGS_DIR \
        zlayer.start=${START} \
        zlayer.num_layers=${N} \
        arch.in_channels=${N} \
        arch.encoder_weights=null \
        resume="${CKPT}" \
        --segments ${EVAL_SEGS} \
        --out_dir "${OUTDIR}"
    
    python evaluate.py \
        --pred_dir "${OUTDIR}" \
        --labels_dir "$LABELS_DIR" \
        --threshold 0.4 \
        --out_json "${OUTDIR}/evaluation_results.json"
    
    echo "N=${N} evaluation complete"
done

echo "All ablation evaluations complete: $(date)"

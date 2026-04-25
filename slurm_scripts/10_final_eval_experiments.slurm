#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=final_eval
#SBATCH --output=./slurm_scripts/logs/final_100ep/eval_output_%j.log
#SBATCH --error=./slurm_scripts/logs/final_100ep/eval_error_%j.log
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL EVALUATION + ALL EXPERIMENTS (100-epoch models)
# ============================================================================
# Run AFTER 09_final_100ep_train.slurm completes.
# This script:
#   1. Finds the latest UNet2D + TimeSformer run dirs (best_model.pt)
#   2. Runs inference on test segment (20230504223647) for each model
#   3. Evaluates predictions (F0.5, Dice, Precision, Recall)
#   4. Runs GP Winner benchmark comparison
#   5. Runs Experiment B (position sweep) with best checkpoint
#   6. Runs Experiment C (leave-one-out) on 3 segments
#   7. Runs Experiment D (cross-segment) on available segments
#   8. Runs Experiment E (failure analysis) on cross-segment predictions
#
# Submit: sbatch --dependency=afterok:<train_job_id> slurm_scripts/10_final_eval_experiments.slurm
# Or standalone: sbatch slurm_scripts/10_final_eval_experiments.slurm
# ============================================================================

set -e

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

mkdir -p slurm_scripts/logs/final_100ep

echo "=============================================="
echo "FINAL EVALUATION + EXPERIMENTS (100ep models)"
echo "Started: $(date) | Node: $SLURMD_NODENAME | Job: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
echo "=============================================="

# --- Auto-detect latest run directories for UNet2D and TimeSformer ---
UNET_RUN=$(python3 -c "
import os, yaml
base = 'outputs/experiments'
best = None
for d in sorted(os.listdir(base)):
    cfg_path = os.path.join(base, d, 'config.yaml')
    model_path = os.path.join(base, d, 'best_model.pt')
    if os.path.exists(cfg_path) and os.path.exists(model_path):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        if cfg.get('arch', {}).get('type') == 'unet2d':
            epochs = cfg.get('train', {}).get('num_epochs', 0)
            if epochs >= 100:
                best = d
if best:
    print(os.path.join(base, best))
else:
    # Fallback: latest unet run with best_model.pt
    for d in sorted(os.listdir(base), reverse=True):
        cfg_path = os.path.join(base, d, 'config.yaml')
        model_path = os.path.join(base, d, 'best_model.pt')
        if os.path.exists(cfg_path) and os.path.exists(model_path):
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            if cfg.get('arch', {}).get('type') == 'unet2d':
                print(os.path.join(base, d))
                break
")

TS_RUN=$(python3 -c "
import os, yaml
base = 'outputs/experiments'
best = None
for d in sorted(os.listdir(base)):
    cfg_path = os.path.join(base, d, 'config.yaml')
    model_path = os.path.join(base, d, 'best_model.pt')
    if os.path.exists(cfg_path) and os.path.exists(model_path):
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        if cfg.get('arch', {}).get('type') == 'timesformer':
            epochs = cfg.get('train', {}).get('num_epochs', 0)
            if epochs >= 100:
                best = d
if best:
    print(os.path.join(base, best))
else:
    for d in sorted(os.listdir(base), reverse=True):
        cfg_path = os.path.join(base, d, 'config.yaml')
        model_path = os.path.join(base, d, 'best_model.pt')
        if os.path.exists(cfg_path) and os.path.exists(model_path):
            with open(cfg_path) as f:
                cfg = yaml.safe_load(f)
            if cfg.get('arch', {}).get('type') == 'timesformer':
                print(os.path.join(base, d))
                break
")

echo "UNet2D run dir:       $UNET_RUN"
echo "TimeSformer run dir:  $TS_RUN"

UNET_CKPT="${UNET_RUN}/best_model.pt"
TS_CKPT="${TS_RUN}/best_model.pt"

if [[ ! -f "$UNET_CKPT" || ! -f "$TS_CKPT" ]]; then
    echo "ERROR: Missing checkpoints. Run 09_final_100ep_train.slurm first."
    echo "  UNet: $UNET_CKPT (exists: $(test -f "$UNET_CKPT" && echo yes || echo NO))"
    echo "  TS:   $TS_CKPT (exists: $(test -f "$TS_CKPT" && echo yes || echo NO))"
    exit 1
fi

# Shared test/eval parameters
TEST_SEG="20230504223647"
SEGS_DIR="./data_hpc/scroll1/segments"
LABELS_DIR="./data/scroll1/pseudo_labels"
FINAL_OUT="./outputs/final_100ep"
mkdir -p "$FINAL_OUT"

# ============================================================
# STEP 1: Test-set inference for both models
# ============================================================
echo ""
echo "=== STEP 1: Test-set inference ==="

for MODEL_NAME in unet2d timesformer; do
    if [[ "$MODEL_NAME" == "unet2d" ]]; then
        CKPT="$UNET_CKPT"
        MODEL_YAML="configs/models/model_unet2d.yaml"
        EXTRA="arch.encoder_weights=null"
    else
        CKPT="$TS_CKPT"
        MODEL_YAML="configs/models/model_timesformer.yaml"
        EXTRA=""
    fi

    OUT="${FINAL_OUT}/test_${MODEL_NAME}_100ep"
    mkdir -p "$OUT"

    echo "--- Inferring ${MODEL_NAME} on ${TEST_SEG} ---"
    python inference.py \
        configs/config.yaml "$MODEL_YAML" \
        device=cuda \
        data.scroll1_segments=${SEGS_DIR} \
        data.labels_dir=${LABELS_DIR} \
        resume="${CKPT}" \
        eval.num_workers=4 \
        ${EXTRA:+"$EXTRA"} \
        --segments ${TEST_SEG} \
        --out_dir "$OUT"
done

# ============================================================
# STEP 2: Evaluate test predictions
# ============================================================
echo ""
echo "=== STEP 2: Evaluate test predictions ==="

TEST_RESULTS="${FINAL_OUT}/test_results.txt"
> "$TEST_RESULTS"  # clear existing
echo "Test segment: ${TEST_SEG}" >> "$TEST_RESULTS"
echo "Date: $(date)" >> "$TEST_RESULTS"
echo "" >> "$TEST_RESULTS"

for MODEL_NAME in unet2d timesformer; do
    PRED_DIR="${FINAL_OUT}/test_${MODEL_NAME}_100ep"
    echo "" >> "$TEST_RESULTS"
    echo "=== ${MODEL_NAME}_100ep ===" | tee -a "$TEST_RESULTS"

    python evaluate.py \
        --pred_dir "$PRED_DIR" \
        --labels_dir "$LABELS_DIR" \
        --threshold 0.4 \
        --out_json "${PRED_DIR}/evaluation_results.json" \
        2>&1 | tee -a "$TEST_RESULTS"
done

cat "$TEST_RESULTS"

# ============================================================
# STEP 3: GP Winner Benchmark Comparison
# ============================================================
echo ""
echo "=== STEP 3: GP Winner Benchmark Comparison ==="

GP_CKPT="checkpoints/gp_winner/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt"
if [[ -f "$GP_CKPT" ]]; then
    python experiments/compare_with_gp_winner.py \
        --gp_checkpoint "$GP_CKPT" \
        --our_unet_ckpt "$UNET_CKPT" \
        --our_ts_ckpt "$TS_CKPT" \
        --segments $TEST_SEG \
        --segments_dir "$SEGS_DIR" \
        --labels_dir "$LABELS_DIR" \
        --out_dir "${FINAL_OUT}/benchmark_comparison" \
        --device cuda \
        --batch_size 32 \
        2>&1 | tee "${FINAL_OUT}/benchmark_log.txt"
else
    echo "WARNING: GP Winner checkpoint not found at $GP_CKPT. Skipping benchmark."
fi

# ============================================================
# STEP 4: Experiment B — Position Sweep (best model)
# ============================================================
echo ""
echo "=== STEP 4: Experiment B — Position Sweep ==="

python experiments/run_position_sweep.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=${SEGS_DIR} \
    data.labels_dir=${LABELS_DIR} \
    resume="${UNET_CKPT}" \
    arch.encoder_weights=null \
    eval.num_workers=4 \
    --segments ${TEST_SEG} 20230504093154 20230504231922 \
    --start_positions 28 29 30 31 32 33 34 \
    --num_layers 5 \
    --out_base "${FINAL_OUT}/exp_b_sweep"

# ============================================================
# STEP 5: Experiment C — Leave-One-Out (best model)
# ============================================================
echo ""
echo "=== STEP 5: Experiment C — Leave-One-Out ==="

for SEG in ${TEST_SEG} 20230504093154 20230504231922; do
    echo "--- LOO: $SEG ---"
    python experiments/run_leave_one_out.py \
        configs/config.yaml \
        configs/models/model_unet2d.yaml \
        device=cuda \
        data.scroll1_segments=${SEGS_DIR} \
        data.labels_dir=${LABELS_DIR} \
        resume="${UNET_CKPT}" \
        arch.encoder_weights=null \
        eval.num_workers=4 \
        --segment "$SEG" \
        --baseline_start 30 \
        --baseline_n 5 \
        --out_base "${FINAL_OUT}/exp_c_loo_${SEG}"
done

# ============================================================
# STEP 6: Experiment D — Cross-Segment Stability
# ============================================================
echo ""
echo "=== STEP 6: Experiment D — Cross-Segment ==="

python experiments/run_cross_segment.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=${SEGS_DIR} \
    data.labels_dir=${LABELS_DIR} \
    resume="${UNET_CKPT}" \
    arch.encoder_weights=null \
    eval.num_workers=4 \
    --max_segments 0 \
    --out_base "${FINAL_OUT}/exp_d_cross"

# ============================================================
# STEP 7: Experiment E — Failure Analysis
# ============================================================
echo ""
echo "=== STEP 7: Experiment E — Failure Analysis ==="

python experiments/run_failure_analysis.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=${SEGS_DIR} \
    data.labels_dir=${LABELS_DIR} \
    --pred_dir "${FINAL_OUT}/exp_d_cross/predictions" \
    --n_failures 10 \
    --out_base "${FINAL_OUT}/exp_e_failure_analysis"

echo ""
echo "=============================================="
echo "ALL EVALUATIONS AND EXPERIMENTS COMPLETE"
echo "Results in: ${FINAL_OUT}/"
echo "Completed: $(date)"
echo "=============================================="

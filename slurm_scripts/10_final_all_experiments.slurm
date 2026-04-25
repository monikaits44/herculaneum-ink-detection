#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=final_exp
#SBATCH --output=./slurm_scripts/logs/final/output_%j.log
#SBATCH --error=./slurm_scripts/logs/final/error_%j.log
#SBATCH --time=24:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL EXPERIMENT — Complete Pipeline (Single GPU Job)
# ============================================================================
#
# DATA REALITY (verified April 9, 2026):
#   data_hpc/scroll1/segments/: 13 segments, layers 28-36 (9 layers each)
#   Pseudo labels with actual ink (>0 pixels): 6 segments ONLY
#     20230504093154:  583,854 ink px (6.9%)
#     20230504231922:  202,836 ink px (7.6%)
#     20230504225948:  114,031 ink px (17.3%)
#     20230504171956:   87,944 ink px (3.6%)
#     20230504125349:   31,772 ink px (8.8%)
#     20230504223647:   21,217 ink px (26.5%)
#   2 segments have inklabels.png but 0 ink: 094316, 503225234
#   2 pseudo_label dirs are empty: 505093556, 522181603
#   3 segments have no pseudo labels: 531121653, 620230619, 702185753
#
# SPLIT:
#   Train: 4 segments (231922, 225948, 171956, 125349) — 436K ink px
#   Val:   1 segment  (093154) — 584K ink px (largest, best for val)
#   Test:  1 segment  (223647) — 21K ink px (held out, never in train/val)
#
# EXPERIMENTS:
#   1-4:  Train UNet + TimeSformer at 30 and 80 epochs
#   5:    Exp A — Layer-count ablation (N=3,5,7,9)
#   6:    Exp B — Position sweep (start=28..32, N=5)
#   7:    Exp C — Leave-one-out (3 segments)
#   8:    Exp D — Cross-segment stability (all 13 segments)
#   9:    Exp E — Failure analysis (10 worst)
#   10:   Final evaluation on held-out test
#
# ESTIMATED RUNTIME: ~8-10 hours on RTX 3080
# Submit: ssh tinyx && cd ~/herculaneum_Z_layer_ink_detection && sbatch slurm_scripts/10_final_all_experiments.slurm
# ============================================================================

set -euo pipefail

source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

mkdir -p slurm_scripts/logs/final
mkdir -p outputs/final

echo "============================================================"
echo "FINAL EXPERIMENT PIPELINE"
echo "Started: $(date)"
echo "Node: ${SLURMD_NODENAME:-$(hostname)} | Job: ${SLURM_JOB_ID:-local}"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'CPU')"
echo "============================================================"

# ---- Paths ----
SEGS_DIR="./data_hpc/scroll1/segments"
LABELS_DIR="./data/scroll1/pseudo_labels"
CONFIG="configs/config.yaml"
DEVICE="${1:-cuda}"

# ---- Data split ----
TRAIN_SEGS="[20230504231922,20230504225948,20230504171956,20230504125349]"
VAL_SEGS="[20230504093154]"
TEST_SEG="20230504223647"

echo "Train: 4 segs | Val: 093154 | Test: $TEST_SEG | Device: $DEVICE"

# ============================================================
# STEP 1: Train UNet2D — 30 epochs
# ============================================================
echo -e "\n============================================================"
echo "STEP 1/10: UNet2D — 30 epochs | $(date)"
echo "============================================================"

python trainer.py \
    $CONFIG configs/models/model_unet2d.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    arch.encoder_weights=null \
    tiling.stride=64 \
    train.num_epochs=30 \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=5 \
    train.lr=3e-4

UNET_30_DIR=$(ls -td outputs/experiments/run_* | head -1)
UNET_30_BEST="$UNET_30_DIR/best_model.pt"
echo ">> UNet 30ep done: $UNET_30_BEST"

# ============================================================
# STEP 2: Train UNet2D — 80 epochs
# ============================================================
echo -e "\n============================================================"
echo "STEP 2/10: UNet2D — 80 epochs | $(date)"
echo "============================================================"

python trainer.py \
    $CONFIG configs/models/model_unet2d.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    arch.encoder_weights=null \
    tiling.stride=64 \
    train.num_epochs=80 \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=20 \
    train.eval_every_k_epochs=10 \
    train.lr=3e-4

UNET_80_DIR=$(ls -td outputs/experiments/run_* | head -1)
UNET_80_BEST="$UNET_80_DIR/best_model.pt"
echo ">> UNet 80ep done: $UNET_80_BEST"

# ============================================================
# STEP 3: Train TimeSformer — 30 epochs
# ============================================================
echo -e "\n============================================================"
echo "STEP 3/10: TimeSformer — 30 epochs | $(date)"
echo "============================================================"

python trainer.py \
    $CONFIG configs/models/model_timesformer.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    tiling.stride=64 \
    train.num_epochs=30 \
    train.batch_size=16 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=10 \
    train.eval_every_k_epochs=5 \
    train.lr=3e-4

TS_30_DIR=$(ls -td outputs/experiments/run_* | head -1)
TS_30_BEST="$TS_30_DIR/best_model.pt"
echo ">> TimeSformer 30ep done: $TS_30_BEST"

# ============================================================
# STEP 4: Train TimeSformer — 80 epochs
# ============================================================
echo -e "\n============================================================"
echo "STEP 4/10: TimeSformer — 80 epochs | $(date)"
echo "============================================================"

python trainer.py \
    $CONFIG configs/models/model_timesformer.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    tiling.stride=64 \
    train.num_epochs=80 \
    train.batch_size=16 \
    train.num_workers=8 \
    eval.num_workers=4 \
    train.save_every_k_epochs=20 \
    train.eval_every_k_epochs=10 \
    train.lr=3e-4

TS_80_DIR=$(ls -td outputs/experiments/run_* | head -1)
TS_80_BEST="$TS_80_DIR/best_model.pt"
echo ">> TimeSformer 80ep done: $TS_80_BEST"

# ============================================================
# STEP 5: Exp A — Layer-Count Ablation (N=3,5,7,9)
# Answers: When does adding layers stop improving predictions?
# ============================================================
echo -e "\n============================================================"
echo "STEP 5/10: Exp A — Layer-Count Ablation | $(date)"
echo "============================================================"

python experiments/run_ablation.py \
    $CONFIG configs/models/model_unet2d.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    arch.encoder_weights=null \
    "train.train_segments=$TRAIN_SEGS" \
    "train.val_segments=$VAL_SEGS" \
    train.batch_size=32 \
    train.num_workers=8 \
    eval.num_workers=4 \
    --segments $TEST_SEG 20230504093154 \
    --layer_counts 3 5 7 9 \
    --train_epochs 30 \
    --out_base ./outputs/final/exp_a_ablation

echo ">> Exp A complete"

# ============================================================
# STEP 6: Exp B — Position Sweep (start=28..32, N=5)
# Answers: Where does ink signal peak across Z-axis?
# ============================================================
echo -e "\n============================================================"
echo "STEP 6/10: Exp B — Position Sweep | $(date)"
echo "============================================================"

python experiments/run_position_sweep.py \
    $CONFIG configs/models/model_unet2d.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    resume=$UNET_30_BEST \
    arch.encoder_weights=null \
    eval.num_workers=8 \
    --segments $TEST_SEG 20230504093154 20230504231922 \
    --start_positions 28 29 30 31 32 \
    --num_layers 5 \
    --out_base ./outputs/final/exp_b_sweep

echo ">> Exp B complete"

# ============================================================
# STEP 7: Exp C — Leave-One-Out (3 segments × 5 layers)
# Answers: Which individual layers contribute most?
# ============================================================
echo -e "\n============================================================"
echo "STEP 7/10: Exp C — Leave-One-Out | $(date)"
echo "============================================================"

for SEG in $TEST_SEG 20230504093154 20230504231922; do
    echo "--- LOO segment: $SEG ---"
    python experiments/run_leave_one_out.py \
        $CONFIG configs/models/model_unet2d.yaml \
        device=$DEVICE \
        data.scroll1_segments=$SEGS_DIR \
        data.labels_dir=$LABELS_DIR \
        resume=$UNET_30_BEST \
        arch.encoder_weights=null \
        eval.num_workers=8 \
        --segment $SEG \
        --baseline_start 30 \
        --baseline_n 5 \
        --out_base ./outputs/final/exp_c_loo_${SEG}
done

echo ">> Exp C complete"

# ============================================================
# STEP 8: Exp D — Cross-Segment (all 13 HPC segments)
# Answers: Which settings are stable across ROIs?
# ============================================================
echo -e "\n============================================================"
echo "STEP 8/10: Exp D — Cross-Segment Stability | $(date)"
echo "============================================================"

python experiments/run_cross_segment.py \
    $CONFIG configs/models/model_unet2d.yaml \
    device=$DEVICE \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    resume=$UNET_30_BEST \
    arch.encoder_weights=null \
    eval.num_workers=8 \
    --max_segments 0 \
    --out_base ./outputs/final/exp_d_cross

echo ">> Exp D complete"

# ============================================================
# STEP 9: Exp E — Failure Analysis (10 worst from Exp D)
# Answers: Which depth patterns cause false positives?
# ============================================================
echo -e "\n============================================================"
echo "STEP 9/10: Exp E — Failure Analysis | $(date)"
echo "============================================================"

PRED_DIR="./outputs/final/exp_d_cross/predictions"
if [ ! -d "$PRED_DIR" ]; then
    PRED_DIR=$(find ./outputs/ -path "*/exp_d_cross*/predictions" -type d 2>/dev/null | tail -1)
fi

if [ -n "${PRED_DIR:-}" ] && [ -d "$PRED_DIR" ]; then
    python experiments/run_failure_analysis.py \
        $CONFIG configs/models/model_unet2d.yaml \
        resume=$UNET_30_BEST \
        data.scroll1_segments=$SEGS_DIR \
        data.labels_dir=$LABELS_DIR \
        device=$DEVICE \
        --pred_dir "$PRED_DIR" \
        --n_failures 10 \
        --out_base ./outputs/final/exp_e_failures
    echo ">> Exp E complete"
else
    echo "WARNING: Predictions dir not found, skipping Exp E"
fi

# ============================================================
# STEP 10: Final Evaluation — 4 models × test segment
# ============================================================
echo -e "\n============================================================"
echo "STEP 10/10: Final Test Evaluation | $(date)"
echo "============================================================"

> ./outputs/final/test_results.txt

for PAIR in \
    "unet_30ep|$UNET_30_BEST|configs/models/model_unet2d.yaml|arch.encoder_weights=null" \
    "unet_80ep|$UNET_80_BEST|configs/models/model_unet2d.yaml|arch.encoder_weights=null" \
    "ts_30ep|$TS_30_BEST|configs/models/model_timesformer.yaml|" \
    "ts_80ep|$TS_80_BEST|configs/models/model_timesformer.yaml|"; do

    IFS='|' read -r NAME CKPT MODEL_YAML EXTRA <<< "$PAIR"
    OUT="./outputs/final/test_${NAME}"
    echo "--- $NAME ---"

    python inference.py $CONFIG $MODEL_YAML \
        resume=$CKPT \
        device=$DEVICE \
        data.scroll1_segments=$SEGS_DIR \
        data.labels_dir=$LABELS_DIR \
        $EXTRA \
        --segments $TEST_SEG \
        --out_dir $OUT 2>&1 | tail -5

    echo "=== $NAME ===" >> ./outputs/final/test_results.txt
    python evaluate.py \
        --pred_dir $OUT \
        --labels_dir $LABELS_DIR \
        --threshold 0.4 2>&1 | tee -a ./outputs/final/test_results.txt
    echo "" >> ./outputs/final/test_results.txt
done

# ============================================================
# SUMMARY
# ============================================================
echo -e "\n============================================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "Finished: $(date)"
echo "============================================================"
echo ""
echo "Results:"
echo "  Training:   outputs/experiments/run_*/"
echo "  Exp A:      outputs/final/exp_a_ablation/"
echo "  Exp B:      outputs/final/exp_b_sweep/"
echo "  Exp C:      outputs/final/exp_c_loo_*/"
echo "  Exp D:      outputs/final/exp_d_cross/"
echo "  Exp E:      outputs/final/exp_e_failures/"
echo "  Test eval:  outputs/final/test_*/  + test_results.txt"
echo ""
echo "Collect all JSON metrics:"
echo "  find outputs/final/ -name '*.json' | sort"

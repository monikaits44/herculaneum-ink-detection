#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=final_eval100
#SBATCH --output=./slurm_scripts/logs/final/eval100_%j.log
#SBATCH --error=./slurm_scripts/logs/final/eval100_%j.err
#SBATCH --time=06:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL RUN 5 — Full Evaluation + GP Winner Benchmark Comparison
# Dependency: final_01 (UNet 100ep) + final_02 (TS 100ep) MUST be complete.
# Expected run numbers: none (evaluation only, no new training)
#
# Evaluates both 100ep models on held-out test segment (20230504223647).
# Runs GP Winner benchmark comparison.
# Writes final test_results.txt with all metrics.
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 5/5 — Evaluate both 100ep models on test segment"

mkdir -p outputs/final_100ep

# ---- Auto-locate 100ep checkpoints ----
UNET_CKPT=$(python3 - <<'PYEOF'
import os, yaml
base = 'outputs/experiments'
for d in sorted(os.listdir(base)):
    cfg_p, mdl_p = f'{base}/{d}/config.yaml', f'{base}/{d}/best_model.pt'
    if not (os.path.exists(cfg_p) and os.path.exists(mdl_p)): continue
    with open(cfg_p) as f: cfg = yaml.safe_load(f)
    if cfg.get('arch',{}).get('type')=='unet2d' and cfg.get('train',{}).get('num_epochs',0)>=100:
        best=d
if 'best' in dir():
    print(f'{base}/{best}/best_model.pt')
PYEOF
)

TS_CKPT=$(python3 - <<'PYEOF'
import os, yaml
base = 'outputs/experiments'
best=None
for d in sorted(os.listdir(base)):
    cfg_p, mdl_p = f'{base}/{d}/config.yaml', f'{base}/{d}/best_model.pt'
    if not (os.path.exists(cfg_p) and os.path.exists(mdl_p)): continue
    with open(cfg_p) as f: cfg = yaml.safe_load(f)
    if cfg.get('arch',{}).get('type')=='timesformer' and cfg.get('train',{}).get('num_epochs',0)>=100:
        best=d
if best: print(f'{base}/{best}/best_model.pt')
PYEOF
)

echo "UNet2D  100ep checkpoint: ${UNET_CKPT:-NOT FOUND}"
echo "TimeSformer 100ep checkpoint: ${TS_CKPT:-NOT FOUND}"

> outputs/final_100ep/test_results.txt
echo "Test segment: $TEST_SEG" | tee -a outputs/final_100ep/test_results.txt
echo "Date: $(date)" | tee -a outputs/final_100ep/test_results.txt
echo "" >> outputs/final_100ep/test_results.txt

# ---- UNet2D 100ep ----
if [ -n "${UNET_CKPT:-}" ] && [ -f "$UNET_CKPT" ]; then
    print_header "Inference: UNet2D 100ep → $TEST_SEG"
    OUT_DIR="./outputs/final_100ep/test_unet2d_100ep"
    python inference.py $BASE_CONFIG configs/models/model_unet2d.yaml \
        device=cuda data.scroll1_segments=$SEGS_DIR data.labels_dir=$LABELS_DIR \
        resume=$UNET_CKPT arch.encoder_weights=null tiling.stride=32 \
        --segments $TEST_SEG --out_dir $OUT_DIR
    echo "=== unet2d_100ep ===" | tee -a outputs/final_100ep/test_results.txt
    python evaluate.py --pred_dir $OUT_DIR --labels_dir $LABELS_DIR --threshold 0.4 \
        2>&1 | tee -a outputs/final_100ep/test_results.txt
    echo "" >> outputs/final_100ep/test_results.txt
else
    echo "WARNING: UNet2D 100ep checkpoint not found — skipping"
fi

# ---- TimeSformer 100ep ----
if [ -n "${TS_CKPT:-}" ] && [ -f "$TS_CKPT" ]; then
    print_header "Inference: TimeSformer 100ep → $TEST_SEG"
    OUT_DIR="./outputs/final_100ep/test_timesformer_100ep"
    python inference.py $BASE_CONFIG configs/models/model_timesformer.yaml \
        device=cuda data.scroll1_segments=$SEGS_DIR data.labels_dir=$LABELS_DIR \
        resume=$TS_CKPT tiling.stride=32 \
        --segments $TEST_SEG --out_dir $OUT_DIR
    echo "=== timesformer_100ep ===" | tee -a outputs/final_100ep/test_results.txt
    python evaluate.py --pred_dir $OUT_DIR --labels_dir $LABELS_DIR --threshold 0.4 \
        2>&1 | tee -a outputs/final_100ep/test_results.txt
    echo "" >> outputs/final_100ep/test_results.txt
else
    echo "WARNING: TimeSformer 100ep checkpoint not found — skipping"
fi

# ---- GP Winner Benchmark Comparison ----
GP_CKPT="checkpoints/gp_winner/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt"
if [ -f "$GP_CKPT" ] && [ -n "${UNET_CKPT:-}" ] && [ -n "${TS_CKPT:-}" ]; then
    print_header "GP Winner Benchmark Comparison"
    python experiments/compare_with_gp_winner.py \
        --gp_checkpoint "$GP_CKPT" \
        --our_unet_ckpt "$UNET_CKPT" \
        --our_ts_ckpt "$TS_CKPT" \
        --segments $TEST_SEG \
        --segments_dir $SEGS_DIR \
        --labels_dir $LABELS_DIR \
        --out_dir ./outputs/final_100ep/benchmark_comparison \
        --device cuda --batch_size 32 \
        2>&1 | tee outputs/final_100ep/benchmark_log.txt
    echo "Benchmark comparison complete: $(date)"
else
    echo "WARNING: GP checkpoint or model checkpoints missing — skipping benchmark"
fi

echo ""
cat outputs/final_100ep/test_results.txt
echo ""
echo "ALL EVALUATION COMPLETE: $(date)"
echo "Results → outputs/final_100ep/"


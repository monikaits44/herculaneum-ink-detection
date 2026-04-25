#!/bin/bash
#SBATCH --account=iwi5
#SBATCH --job-name=exp_bcde_fin
#SBATCH --output=./slurm_scripts/logs/final/exp_bcde_%j.log
#SBATCH --error=./slurm_scripts/logs/final/exp_bcde_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=rtx3080
#SBATCH --gres=gpu:rtx3080:1
#SBATCH --cpus-per-task=8

# ============================================================================
# FINAL RUN 4 — Experiments B, C, D, E using UNet2D 100ep best_model.pt
# Dependency: final_01 (UNet 100ep) MUST be complete.
# Expected run numbers: run_62 (LOO seg1), run_63 (LOO seg2), run_64 (LOO seg3),
#                       run_65 (cross-segment), run_66 (failure analysis)
#
# EXP B: Position sweep — where does ink signal peak across Z-axis?
# EXP C: Leave-one-out — which individual layers contribute most?
# EXP D: Cross-segment stability — which settings work without manual tuning?
# EXP E: Failure analysis — which depth patterns cause false positives?
# ============================================================================
set -euo pipefail
source /home/hpc/iwi5/iwi5369h/HTR-Pipeline/.venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source slurm_scripts/final_common.sh
print_header "FINAL 4/5 — Experiments B+C+D+E (using UNet2D 100ep checkpoint)"

# ---- Auto-locate UNet2D 100ep best_model.pt ----
UNET_CKPT=$(python3 - <<'PYEOF'
import os, yaml
base = 'outputs/experiments'
best_run = None
for d in sorted(os.listdir(base)):
    cfg_p = f'{base}/{d}/config.yaml'
    mdl_p = f'{base}/{d}/best_model.pt'
    if not (os.path.exists(cfg_p) and os.path.exists(mdl_p)):
        continue
    with open(cfg_p) as f:
        cfg = yaml.safe_load(f)
    if cfg.get('arch',{}).get('type') == 'unet2d' and cfg.get('train',{}).get('num_epochs',0) >= 100:
        best_run = d
if best_run:
    print(f'{base}/{best_run}/best_model.pt')
else:
    # Fallback to known run_56 (first 100ep submission)
    import pathlib
    candidates = sorted(pathlib.Path(base).glob('run_*/best_model.pt'))
    for c in reversed(candidates):
        with open(c.parent / 'config.yaml') as f:
            cfg = yaml.safe_load(f)
        if cfg.get('arch',{}).get('type') == 'unet2d':
            print(c)
            break
PYEOF
)

if [ -z "$UNET_CKPT" ] || [ ! -f "$UNET_CKPT" ]; then
    echo "ERROR: UNet2D 100ep checkpoint not found. Run final_01 first."
    exit 1
fi
echo "UNet2D 100ep checkpoint: $UNET_CKPT"
mkdir -p outputs/final_100ep

# ============================================================
# EXP B — Position Sweep (start=28..34, N=5, fixed UNet100ep model)
# ============================================================
print_header "EXP B — Position Sweep (start=28,29,30,31,32,33,34)"

python experiments/run_position_sweep.py \
    $BASE_CONFIG configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    resume=$UNET_CKPT \
    arch.encoder_weights=null \
    eval.num_workers=8 \
    --segments $TEST_SEG 20230504093154 20230504231922 \
    --start_positions 28 29 30 31 32 33 34 \
    --num_layers 5 \
    --out_base ./outputs/final_100ep/exp_b_sweep

echo "Exp B done: $(date)"

# ============================================================
# EXP C — Leave-One-Out (3 segments × 5 layers)
# ============================================================
print_header "EXP C — Leave-One-Out sensitivity (3 segments)"

for SEG in $TEST_SEG 20230504093154 20230504231922; do
    echo "--- LOO: $SEG ---"
    python experiments/run_leave_one_out.py \
        $BASE_CONFIG configs/models/model_unet2d.yaml \
        device=cuda \
        data.scroll1_segments=$SEGS_DIR \
        data.labels_dir=$LABELS_DIR \
        resume=$UNET_CKPT \
        arch.encoder_weights=null \
        eval.num_workers=8 \
        --segment "$SEG" \
        --baseline_start 30 \
        --baseline_n 5 \
        --out_base ./outputs/final_100ep/exp_c_loo_${SEG}
done

echo "Exp C done: $(date)"

# ============================================================
# EXP D — Cross-Segment Stability (all HPC segments)
# ============================================================
print_header "EXP D — Cross-Segment Stability"

python experiments/run_cross_segment.py \
    $BASE_CONFIG configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=$SEGS_DIR \
    data.labels_dir=$LABELS_DIR \
    resume=$UNET_CKPT \
    arch.encoder_weights=null \
    eval.num_workers=8 \
    --max_segments 0 \
    --out_base ./outputs/final_100ep/exp_d_cross

echo "Exp D done: $(date)"

# ============================================================
# EXP E — Failure Analysis (10 worst from Exp D)
# ============================================================
print_header "EXP E — Failure Analysis"

PRED_DIR="./outputs/final_100ep/exp_d_cross/predictions"
if [ -d "$PRED_DIR" ]; then
    python experiments/run_failure_analysis.py \
        $BASE_CONFIG configs/models/model_unet2d.yaml \
        device=cuda \
        data.scroll1_segments=$SEGS_DIR \
        data.labels_dir=$LABELS_DIR \
        resume=$UNET_CKPT \
        --pred_dir "$PRED_DIR" \
        --n_failures 10 \
        --out_base ./outputs/final_100ep/exp_e_failures
    echo "Exp E done: $(date)"
else
    echo "WARNING: exp_d predictions not found at $PRED_DIR — skipping Exp E"
fi

echo "ALL B+C+D+E COMPLETE: $(date)"


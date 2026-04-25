#!/bin/bash
# ============================================================================
# Shared configuration for all final experiment SLURM scripts
# Source this file: source slurm_scripts/final_common.sh
# ============================================================================

# ---- Paths ----
export SEGS_DIR="./data_hpc/scroll1/segments"
export LABELS_DIR="./data/scroll1/pseudo_labels"
export BASE_CONFIG="configs/config.yaml"

# ---- Data split (verified April 9 2026) ----
# Only 6 segments have pseudo labels with actual ink pixels > 0
# Train: 4 segments (436K ink pixels total)
export TRAIN_SEGS="[20230504231922,20230504225948,20230504171956,20230504125349]"
# Val: 1 segment (584K ink pixels — largest)
export VAL_SEGS="[20230504093154]"
# Test: 1 held-out segment (21K ink pixels — never used in training)
export TEST_SEG="20230504223647"

# ---- Common SLURM preamble ----
print_header() {
    echo "============================================================"
    echo "$1"
    echo "Started: $(date)"
    echo "Node: ${SLURMD_NODENAME:-$(hostname)} | Job: ${SLURM_JOB_ID:-local}"
    echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
    echo "============================================================"
}

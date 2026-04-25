#!/bin/bash
# =============================================================================
# train_loop.sh — Auto-restart training wrapper for login nodes
#
# Runs training with a 50-minute timeout. If the process times out (killed by
# the 1-hour login-node limit), it automatically restarts from the last saved
# full checkpoint. Repeat until training finishes all epochs.
#
# USAGE (run inside tmux so the session survives SSH disconnects):
#   tmux new-session -s train_ts  './train_loop.sh configs/models/model_timesformer.yaml'
#   tmux new-session -s train_un  './train_loop.sh configs/models/model_unet2d.yaml'
#
# Extra config overrides can be appended:
#   ./train_loop.sh configs/models/model_timesformer.yaml train.num_epochs=100
#
# To attach to a running session:
#   tmux attach -t train_ts
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODEL_CFG="${1:?Usage: $0 <model_yaml> [extra overrides...]}"
shift
EXTRA_ARGS=("$@")

CONFIG="configs/config.yaml"
TIMEOUT_MIN=50   # Stop 10 min before the 1-hour login-node kill

# Activate venv if present
if [[ -f "venv/bin/activate" ]]; then
    source venv/bin/activate
fi

attempt=0
while true; do
    attempt=$((attempt + 1))
    echo ""
    echo "================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Attempt #${attempt}"
    echo "================================================================"

    # Determine arch type from model YAML to find resume checkpoint
    ARCH_TYPE=$(python3 -c "
import yaml, sys
with open(sys.argv[1]) as f:
    d = yaml.safe_load(f)
arch = d.get('arch', {}).get('type', 'unknown')
print(arch.replace('/', '_').replace(' ', '_'))
" "$MODEL_CFG" 2>/dev/null || echo "unknown")

    RESUME_PT="checkpoints/resume_${ARCH_TYPE}.pt"
    RESUME_ARG=""
    if [[ -f "$RESUME_PT" ]]; then
        RESUME_ARG="resume=${RESUME_PT}"
        echo "[INFO] Resuming from: ${RESUME_PT}"
    else
        echo "[INFO] Starting fresh (no checkpoint found at ${RESUME_PT})"
    fi

    # Run training with timeout
    EXIT_CODE=0
    timeout "${TIMEOUT_MIN}m" python trainer.py \
        "$CONFIG" "$MODEL_CFG" \
        ${RESUME_ARG:+"$RESUME_ARG"} \
        "${EXTRA_ARGS[@]}" \
        || EXIT_CODE=$?

    if [[ $EXIT_CODE -eq 0 ]]; then
        echo ""
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training COMPLETE after attempt #${attempt}."
        # Clean up resume checkpoint on successful completion
        [[ -f "$RESUME_PT" ]] && rm -f "$RESUME_PT" && echo "[INFO] Removed resume checkpoint."
        break
    elif [[ $EXIT_CODE -eq 124 ]]; then
        echo ""
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Timeout reached. Will resume from checkpoint in 10s..."
        sleep 10
    else
        echo ""
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Training exited with code ${EXIT_CODE}."
        echo "Waiting 30s before retry (press Ctrl+C to abort)..."
        sleep 30
    fi
done

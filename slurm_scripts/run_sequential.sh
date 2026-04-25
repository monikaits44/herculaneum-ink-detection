#!/bin/bash
# Sequential job submission script.
# Submits final_01 through final_05 one at a time.
# Each job must COMPLETE successfully before the next is submitted.
# Usage: nohup bash slurm_scripts/run_sequential.sh [START_INDEX] &> slurm_scripts/logs/final/sequential.log &
#   START_INDEX: 0-based index into SCRIPTS array (default 0). Use 1 to start from final_02, etc.

set -euo pipefail

WORKDIR="/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection"
LOGFILE="$WORKDIR/slurm_scripts/logs/final/sequential.log"
POLL_INTERVAL=120  # seconds between squeue polls
START_INDEX="${1:-0}"  # which script to start from (0-based)

SCRIPTS=(
    "slurm_scripts/final_01_train_unet_100ep.slurm"
    "slurm_scripts/final_02_train_ts_100ep.slurm"
    "slurm_scripts/final_03_exp_a_ablation.slurm"
    "slurm_scripts/final_04_exp_bcde.slurm"
    "slurm_scripts/final_05_evaluate.slurm"
)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGFILE" >&2
}

wait_for_job() {
    local JID="$1"
    local NAME="$2"
    log "  Monitoring job $JID ($NAME) — polling every ${POLL_INTERVAL}s ..."
    while true; do
        QUEUE_LINE=$(ssh -q -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "squeue -j $JID --noheader -o '%.8T %.15R' 2>/dev/null" || true)
        if [ -z "$QUEUE_LINE" ]; then
            # Job left queue — check final state
            FINAL=$(ssh -q -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "sacct -j $JID --format=State --noheader -X 2>/dev/null | head -1 | tr -d ' '" || echo "UNKNOWN")
            log "  Job $JID finished with state: $FINAL"
            echo "$FINAL"  # only this line goes to stdout — captured by caller
            return
        fi
        STATE=$(echo "$QUEUE_LINE" | awk '{print $1}')
        REASON=$(echo "$QUEUE_LINE" | awk '{print $2}')
        log "  Job $JID: $STATE  ($REASON)"
        sleep "$POLL_INTERVAL"
    done
}

submit_job() {
    local SCRIPT="$1"
    local JID
    JID=$(ssh -q -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "cd $WORKDIR && sbatch --parsable $SCRIPT 2>&1")
    if echo "$JID" | grep -qi "error\|failed"; then
        log "ERROR: sbatch failed for $SCRIPT: $JID"
        exit 1
    fi
    echo "$JID"
}

# ── Main sequential loop ────────────────────────────────────────────────────

mkdir -p "$WORKDIR/slurm_scripts/logs/final"
log "======================================================"
log "Sequential runner started. Scripts ${START_INDEX}..${#SCRIPTS[@]} of ${#SCRIPTS[@]}."
log "======================================================"

for i in "${!SCRIPTS[@]}"; do
    if [ "$i" -lt "$START_INDEX" ]; then
        log "Skipping [${i}] ${SCRIPTS[$i]} (already done)"
        continue
    fi
    SCRIPT="${SCRIPTS[$i]}"
    log ""
    log ">>> Submitting: $SCRIPT"
    JID=$(submit_job "$SCRIPT")
    SCRIPT_NAME=$(basename "$SCRIPT" .slurm)
    log "    SLURM Job ID: $JID"

    # Append to tracking log
    echo "$SCRIPT_NAME  JID=$JID  submitted=$(date '+%Y-%m-%d %H:%M:%S')" \
        >> "$WORKDIR/slurm_scripts/logs/final/job_ids.txt"

    FINAL_STATE=$(wait_for_job "$JID" "$SCRIPT_NAME")

    if [ "$FINAL_STATE" = "COMPLETED" ]; then
        log "    $SCRIPT_NAME COMPLETED successfully. Moving to next script."
    else
        log "ERROR: $SCRIPT_NAME ended with state '$FINAL_STATE'. Stopping."
        log "Check SLURM logs in: slurm_scripts/logs/final/"
        exit 1
    fi
done

log ""
log "======================================================"
log "All 5 scripts completed successfully."
log "Check outputs/final_100ep/ for results."
log "======================================================"

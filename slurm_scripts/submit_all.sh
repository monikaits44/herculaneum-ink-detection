#!/bin/bash
# ============================================================================
# Submit all SLURM jobs to tinyx GPU cluster
# Run this FROM tinyx: ssh tinyx.nhr.fau.de
#   cd ~/herculaneum_Z_layer_ink_detection
#   bash slurm_scripts/submit_all.sh
#
# GPU options (change PARTITION and GRES if a100 is full):
#   a100:   --partition=a100 --gres=gpu:a100:1       (fastest)
#   rtx3080: --partition=rtx3080 --gres=gpu:rtx3080:1
#   v100:   --partition=v100 --gres=gpu:v100:1
# ============================================================================

set -e
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

echo "=============================================="
echo "Submitting Herculaneum Z-layer experiment jobs"
echo "Cluster: $(hostname)"
echo "Date: $(date)"
echo "=============================================="

# Step 1: GPU sanity test (run first, wait for it)
echo ""
echo "--- Step 0: GPU test ---"
JID_TEST=$(sbatch --parsable slurm_scripts/00_test_gpu.slurm)
echo "Submitted GPU test: job $JID_TEST"
echo "Check: squeue -j $JID_TEST"
echo "Log:   tail -f slurm_scripts/logs/test/output_${JID_TEST}.log"
echo ""
echo "Wait for test to succeed before submitting training jobs."
echo "Run: squeue -u \$USER to monitor"
echo ""

# Uncomment below AFTER confirming 00_test_gpu.slurm succeeds:

# --- Training jobs (run in parallel, independent) ---
#echo "--- Training jobs ---"
#JID_TS=$(sbatch --parsable slurm_scripts/07_train_timesformer.slurm)
#JID_UN=$(sbatch --parsable slurm_scripts/06_train_unet.slurm)
#echo "TimeSformer training: job $JID_TS"
#echo "UNet training:        job $JID_UN"

# --- Experiment A: ablation (needs no prior checkpoint, trains its own) ---
#JID_A=$(sbatch --parsable slurm_scripts/02_exp_a_layer_count.slurm)
#echo "Experiment A (ablation):      job $JID_A"

# --- Experiment B: position sweep (needs timesformer_100epoch.pt) ---
#JID_B=$(sbatch --parsable slurm_scripts/03_exp_b_position_sweep.slurm)
#echo "Experiment B (pos sweep):     job $JID_B"

# --- Experiment C: leave-one-out (needs timesformer_100epoch.pt) ---
#JID_C=$(sbatch --parsable slurm_scripts/04_exp_c_leave_one_out.slurm)
#echo "Experiment C (leave-one-out): job $JID_C"

# --- Experiment D: cross-segment ALL 176 segs (needs timesformer_100epoch.pt) ---
#JID_D=$(sbatch --parsable slurm_scripts/05_exp_d_cross_segment.slurm)
#echo "Experiment D (cross-segment): job $JID_D"

# --- Experiment E: failure analysis (depends on D) ---
# Run only after D completes:
# JID_E=$(sbatch --parsable --dependency=afterok:$JID_D slurm_scripts/08_exp_e_failure_analysis.slurm)
# echo "Experiment E (failure):       job $JID_E"

echo ""
echo "=============================================="
echo "FINAL 100-EPOCH WORKFLOW"
echo "=============================================="
echo ""
echo "Option 1 (recommended): Two-step submission with dependency chaining"
echo ""
echo "  # Step 1: Train both models (auto-resumes if wall-time reached)"
echo "  JID_TRAIN=\$(sbatch --parsable slurm_scripts/09_final_100ep_train.slurm)"
echo "  echo \"Training job: \$JID_TRAIN\""
echo ""
echo "  # Step 2: Evaluate + all experiments (submitted now, but waits for training)"
echo "  JID_EVAL=\$(sbatch --parsable --dependency=afterok:\$JID_TRAIN slurm_scripts/10_final_eval_experiments.slurm)"
echo "  echo \"Eval+experiments job: \$JID_EVAL (depends on \$JID_TRAIN)\""
echo ""
echo "  # Re-submit training if it times out (check with squeue -u \$USER):"
echo "  # sbatch slurm_scripts/09_final_100ep_train.slurm"
echo ""
echo "Option 2: Run eval independently (if models already trained):"
echo "  sbatch slurm_scripts/10_final_eval_experiments.slurm"
echo ""

echo ""
echo "Monitor all jobs: watch squeue -u \$USER"
echo "Cancel all:       scancel -u \$USER"

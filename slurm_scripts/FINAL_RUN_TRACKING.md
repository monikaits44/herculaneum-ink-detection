# Final 100-Epoch Experiment Run Tracking Log
# Project: Herculaneum Z-Layer Ink Detection
# Frozen: April 10, 2026

## Pre-Existing Results (30ep + 80ep)

| Run Dir | Script | Model | Epochs | Val F0.5 | Test F0.5 | Status |
|---------|--------|-------|--------|----------|-----------|--------|
| run_41 | final_xx (historical) | UNet2D | 30 | 0.1448 | 0.1705 | ✅ Complete |
| run_42 | final_xx (historical) | UNet2D | 80 | 0.1260 | 0.4739 | ✅ Complete |
| run_44 | final_xx (historical) | TimeSformer | 30 | 0.1075 | 0.3461 | ✅ Complete |
| run_46 | final_xx (historical) | TimeSformer | 80 | 0.1272 | 0.4034 | ✅ Complete |

## Final 100-Epoch Run Plan

All 5 scripts to submit from **tinyx.nhr.fau.de** in order.
Next available run number: **run_56**

### Submission Commands (copy-paste to tinyx)

```bash
cd ~/herculaneum_Z_layer_ink_detection

# --- Step 1: Train UNet2D 100ep (independent) ---
JID1=$(sbatch --parsable slurm_scripts/final_01_train_unet_100ep.slurm)
echo "01 UNet2D 100ep: job $JID1  (expected: run_56)"

# --- Step 2: Train TimeSformer 100ep (runs after UNet to avoid GPU contention) ---
JID2=$(sbatch --parsable --dependency=afterok:$JID1 slurm_scripts/final_02_train_ts_100ep.slurm)
echo "02 TS 100ep: job $JID2  (expected: run_57)"

# --- Step 3: Exp A ablation (independent, can run alongside TS training) ---
JID3=$(sbatch --parsable slurm_scripts/final_03_exp_a_ablation.slurm)
echo "03 Exp A ablation: job $JID3  (expected runs: run_58..run_61 for N=3,5,7,9)"

# --- Step 4: Exp B+C+D+E (depends on UNet 100ep, i.e. JID1) ---
JID4=$(sbatch --parsable --dependency=afterok:$JID1 slurm_scripts/final_04_exp_bcde.slurm)
echo "04 Exp BCDE: job $JID4  (expected runs: run_62..run_66)"

# --- Step 5: Final evaluation + GP benchmark (depends on both training jobs) ---
JID5=$(sbatch --parsable --dependency=afterok:$JID1,afterok:$JID2 slurm_scripts/final_05_evaluate.slurm)
echo "05 Evaluation: job $JID5"

echo ""
echo "All jobs submitted. Monitor: watch squeue -u iwi5369h"
echo "Logs: ls slurm_scripts/logs/final/"
```

> **Note:** Jobs 01 and 02 can be re-submitted if they hit the 48h wall-time limit — the auto-resume checkpoint (`checkpoints/resume_*.pt`) ensures they continue from the last epoch.

---

## Expected Run Number Assignment

| Run Number | Script | Purpose |
|-----------|--------|---------|
| run_56 | final_01 | UNet2D 100ep training |
| run_57 | final_02 | TimeSformer 100ep training |
| run_58 | final_03 | Exp A: UNet N=3 ablation (30ep) |
| run_59 | final_03 | Exp A: UNet N=5 ablation (30ep) |
| run_60 | final_03 | Exp A: UNet N=7 ablation (30ep) |
| run_61 | final_03 | Exp A: UNet N=9 ablation (30ep) |
| run_62 | final_04 | Exp C: LOO segment 20230504223647 |
| run_63 | final_04 | Exp C: LOO segment 20230504093154 |
| run_64 | final_04 | Exp C: LOO segment 20230504231922 |
| run_65 | final_04 | Exp D: Cross-segment stability |
| run_66 | final_04 | Exp E: Failure analysis |

*Actual run numbers may differ by ±N depending on concurrently running jobs.*

---

## Expected Output Artifacts (100ep)

After all 5 scripts complete, `outputs/final_100ep/` will contain:

| Directory | Contents | Research Question |
|-----------|----------|-------------------|
| `test_results.txt` | F0.5, Dice, P, R for UNet+TS 100ep | Primary evaluation |
| `test_unet2d_100ep/` | Prediction PNG + evaluation_results.json | Primary evaluation |
| `test_timesformer_100ep/` | Prediction PNG + evaluation_results.json | Primary evaluation |
| `benchmark_comparison/` | GP Winner vs our models (27-col CSV, charts, report) | Benchmark comparison |
| `exp_a_ablation/n{3,5,7,9}/` | Prediction PNGs + ablation_results.json + Pareto plot | When does adding layers stop helping? |
| `exp_b_sweep/s{28..34}/` | Prediction PNGs + position_sweep_results.json + plots | Where does ink signal peak? |
| `exp_c_loo_{segid}/` | Sensitivity JSON + heatmap per segment | Which layers contribute most? |
| `exp_d_cross/` | Cross-segment results + stability_summary.json | Stable across ROIs? |
| `exp_e_failures/` | failure_analyses.json + ranked failure report | False positive patterns |

---

## Job Status Tracking

Submitted: April 10, 2026

| Step | Script | SLURM Job ID | Status | Run Dir | Notes |
|------|--------|-------------|--------|---------|-------|
| 1 | final_01_train_unet_100ep | **1573553** | PENDING (Priority) | run_56 (expected) | |
| 2 | final_02_train_ts_100ep | **1573554** | PENDING (Dependency) | run_57 (expected) | Depends on 1573553 |
| 3 | final_03_exp_a_ablation | **1573551** | RUNNING (tg083) | run_58..61 (expected) | Independent |
| 4 | final_04_exp_bcde | **1573555** | PENDING (Dependency) | run_62..66 (expected) | Depends on 1573553 |
| 5 | final_05_evaluate | **1573556** | PENDING (Dependency) | — | Depends on 1573553+1573554 |

Monitor: `ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de 'squeue -u iwi5369h'`
Logs:    `ls slurm_scripts/logs/final/`

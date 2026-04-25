# Final 100-Epoch Experiment — Execution Guide

## Data Split (Verified, No Leakage)

| Role | Segments | Rationale |
|------|----------|-----------|
| **Train** | 20230504125349, 20230504171956, 20230504225948, 20230504231922 | 4 segments with pseudo-labels and layers in data_hpc |
| **Val** | 20230504093154 | Largest label (583K ink pixels) — stable validation signal |
| **Test** | 20230504223647 | Held out — never seen during training |

**Total Z-layers per segment:** 9 (layers 28–36 in `data_hpc/scroll1/segments/`)

---

## How to Run the Final 100-Epoch Experiment

### Step 1: Submit training (from tinyx)

```bash
ssh tinyx.nhr.fau.de
cd ~/herculaneum_Z_layer_ink_detection

# Submit training job (both UNet2D + TimeSformer sequentially)
JID_TRAIN=$(sbatch --parsable slurm_scripts/09_final_100ep_train.slurm)
echo "Training job: $JID_TRAIN"
```

The script trains UNet2D first, then TimeSformer. Both use auto-resume checkpoints, so re-submit if the 48h wall-time is reached:

```bash
# Check status
squeue -u $USER

# Re-submit if timed out (auto-resumes from last epoch)
sbatch slurm_scripts/09_final_100ep_train.slurm
```

### Step 2: Submit evaluation + experiments (after training completes)

```bash
# Option A: dependency chaining (best — submits now, waits for training)
JID_EVAL=$(sbatch --parsable --dependency=afterok:$JID_TRAIN slurm_scripts/10_final_eval_experiments.slurm)

# Option B: manual (after confirming training is done)
sbatch slurm_scripts/10_final_eval_experiments.slurm
```

### Step 3: Verify outputs

After both jobs complete:
```bash
ls outputs/final_100ep/
# Expected:
#   test_unet2d_100ep/       — prediction + evaluation_results.json
#   test_timesformer_100ep/  — prediction + evaluation_results.json
#   test_results.txt         — summary of all evaluations
#   benchmark_comparison/    — GP Winner comparison
#   exp_b_sweep/             — position sweep results
#   exp_c_loo_*/             — leave-one-out sensitivity per segment
#   exp_d_cross/             — cross-segment generalization
#   exp_e_failure_analysis/  — 10 worst predictions + hypotheses
```

---

## How Results Compare with GP Winner Benchmark

The GP Winner (Vesuvius Grand Prize) used a TimeSformer trained on the same scroll data with:
- **Architecture**: TimeSformer (dim=512, depth=8, heads=6, patch_size=16)
- **Z-layers**: N=5, start≈27-32 (varies per segment)
- **Training**: Self-supervised center-layer reconstruction + supervised fine-tuning
- **Checkpoint**: `timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt`

**Our models differ by:**
- Supervised-only training (no self-supervised pretext)
- Fixed Z-window (start=30, N=5) vs GP's per-segment adaptive positioning
- UNet2D as additional architecture (no temporal attention)

The benchmark comparison script (`experiments/compare_with_gp_winner.py`) produces:
- Side-by-side prediction images
- 27-column CSV with training + inference metrics
- Gap analysis report (Δ = ours − GP per metric)
- Metric bar charts and training curves

**Existing results (80ep):**

| Model | F0.5 | Precision | Recall |
|-------|------|-----------|--------|
| GP Winner TimeSformer | 0.4285 | 0.6976 | 0.1685 |
| Our UNet2D 80ep | **0.4739** | 0.4444 | 0.6453 |
| Our TimeSformer 80ep | 0.4034 | 0.5037 | 0.2246 |

---

## Research Questions → Experiment Mapping

| Question | Experiment | Output Artifact | Key Metric |
|----------|-----------|----------------|------------|
| How are layers selected/ordered? | Position Sweep (B) | `exp_b_sweep/` bar charts | F0.5 per start position |
| When does adding layers stop helping? | Ablation (A) | `exp_a_ablation/` + Pareto plot | F0.5 vs N-layers |
| Which depths → false positives vs true ink? | Failure Analysis (E) + LOO (C) | `exp_e_failure_analysis/` + heatmaps | Failure hypotheses, per-layer sensitivity |
| Stable across ROIs without tuning? | Cross-Segment (D) | `exp_d_cross/` stability chart | CV (coefficient of variation) |
| Drop one layer → output change? | Leave-One-Out (C) | `exp_c_loo_*/` sensitivity JSON + heatmaps | Mean absolute difference per channel |

---

## Output Artifacts Checklist

Per the 100-epoch final run, these artifacts must be collected:

| Artifact | Format | Location |
|----------|--------|----------|
| Best model checkpoint | `.pt` | `outputs/experiments/run_*/best_model.pt` |
| Training loss CSV | `.csv` | `outputs/experiments/run_*/results.csv` |
| Test prediction images | `.png` | `outputs/final_100ep/test_*/` |
| Evaluation results | `.json` | `outputs/final_100ep/test_*/evaluation_results.json` |
| Test results summary | `.txt` | `outputs/final_100ep/test_results.txt` |
| GP benchmark comparison | `.csv, .png, .txt` | `outputs/final_100ep/benchmark_comparison/` |
| Position sweep plots | `.png, .json` | `outputs/final_100ep/exp_b_sweep/` |
| LOO sensitivity | `.json, .png` | `outputs/final_100ep/exp_c_loo_*/` |
| Cross-segment stability | `.json, .png` | `outputs/final_100ep/exp_d_cross/` |
| Failure analysis | `.json, .csv` | `outputs/final_100ep/exp_e_failure_analysis/` |

---

## Existing Results (30ep + 80ep)

These remain in `outputs/final/` and `outputs/analysis/` as valid intermediate results:

| Run | Model | Epochs | Val F0.5 | Test F0.5 |
|-----|-------|--------|----------|-----------|
| run_41 | UNet2D | 30 | 0.1448 | 0.1705 |
| run_42 | UNet2D | 80 | 0.1260 | **0.4739** |
| run_44 | TimeSformer | 30 | 0.1075 | 0.3461 |
| run_46 | TimeSformer | 80 | 0.1272 | 0.4034 |

---

## Known Limitations

1. **Exp A ablation incomplete**: Only N=3 and N=5 completed (SLURM timeout). N=7 and N=11 missing. The 100-epoch eval script does not re-run ablation (it uses the best checkpoint, not per-N retraining).
2. **Single test segment**: All test metrics on 1 segment (20230504223647). Limited statistical confidence.
3. **Pseudo-labels, not ground truth**: Labels are model-generated approximations from the Thaumato pipeline, not expert-annotated.
4. **Fixed Z-window**: All experiments use start=30, N=5. GP Winner uses adaptive per-segment positioning.

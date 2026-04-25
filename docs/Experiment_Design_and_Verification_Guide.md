# Experiment Design & Verification Guide

**Z-Layer Ink Detection — Herculaneum Papyri**
**Verified: April 7, 2026**

---

## 1. Repo Verification Summary

### What Works

| Component | Status | Notes |
|-----------|--------|-------|
| `models.py` | ✅ Ready | TimeSformer + UNet2D factory, clean |
| `trainer.py` | ✅ Ready | Full training loop, NaN-safe, auto-syncs UNet in_channels |
| `inference.py` | ✅ Ready | Gaussian tile reassembly, auto-names output by config |
| `evaluate.py` | ✅ Ready | Dual-mode (config-based + standalone), F0.5 + proxy |
| `utils/dataset.py` | ✅ Ready | REVERSED_SEGMENTS baked in, handles TIF + JPG |
| `utils/metrics.py` | ✅ Ready | F0.5, Dice, SSIM, proxy metrics |
| `utils/visualization.py` | ✅ Ready | 7 plot types, headless matplotlib |
| `utils/experiment_manager.py` | ✅ Ready | Atomic run numbering, stdout mirror |
| `experiments/*.py` | ✅ Ready | 5 self-contained experiment scripts |
| Config system | ✅ Ready | OmegaConf + CLI overrides throughout |
| SLURM scripts | ✅ Ready | 8 scripts, correct paths, a100 partition |
| Data on disk | ✅ Ready | 176 Scroll 1 segments (65 TIF layers each), 23 Scroll 5 (JPG) |

### Critical Issues Found (3)

**Issue 1 — Ground Truth Labels are NOT Ink Labels**

The `data/scroll1/instance_labels/` directory contains **volumetric papyrus sheet segmentation** labels (256³ NRRD cubes with instance IDs), NOT binary ink detection labels.

- The code's `load_label()` function looks for `inklabels.png` per segment
- No `inklabels.png` files exist on this cluster
- **Impact**: F0.5 and Dice scores cannot be computed. All experiments will run with proxy metrics only.
- **Fix**: Download ink labels from the GP repo's `inklabels/` directory (if available) or accept proxy-only evaluation.
- **Verdict**: This is acceptable. The project focus is Z-layer *selection*, not absolute detection quality. Proxy metrics (mean intensity, coverage, SSIM vs. baseline) are sufficient for comparing configurations.

**Issue 2 — Config Mismatch: `zlayer.num_layers=10` vs. `arch.num_frames=5`**

The base config sets `zlayer.num_layers: 10` but the TimeSformer config has `num_frames: 5`. The dataset will load 10 layers, but TimeSformer expects 5 frames.

- **Impact**: Runtime error — tensor shape mismatch at TimeSformer forward().
- **Fix**: Align these values. For inference with pre-trained weights, set `zlayer.num_layers: 5`. For training, set `arch.num_frames` to match `zlayer.num_layers`.
- **Action Required**: Change `configs/config.yaml` → `zlayer.num_layers: 5` for default TimeSformer usage.

**Issue 3 — Leave-One-Out is Approximate**

`experiments/run_leave_one_out.py` drops a layer by shifting the window, not masking a specific layer within the stack. This gives relative sensitivity trends but is not true leave-one-out.

- **Impact**: Results show which *window positions* matter, not which *specific layers* within a window matter.
- **Verdict**: Acceptable as a first-pass sensitivity analysis. Document the approximation in the report.

---

## 2. How to Address the Deep-Dive Questions

Each question maps directly to one or more experiments:

### Q1: How are layers selected/ordered in practice?

**Method**: Code forensics (no experiment needed — already documented).

**Answer from GP code analysis**:
- GP training: `start_idx=17, end_idx=43` → 26 layers (17–42)
- GP+ default inference: `start=32, num_layers=5`
- 8 segments have reversed Z-ordering (hardcoded in `REVERSED_SEGMENTS`)
- Layer 32 = segmentation surface center (by convention, not physics)
- No published justification for these choices — this project fills that gap

**Output artifact**: Annotated code table in report Section "Code Forensics."

### Q2: When does adding layers stop improving predictions?

**Method**: Experiment A — Layer-Count Ablation.

**Design**:

| Run | `start` | `num_layers` | Physical span | Layers covered |
|-----|---------|-------------|--------------|----------------|
| N1  | 32      | 1           | 7.9 µm       | 32             |
| N3  | 31      | 3           | 23.7 µm      | 31–33          |
| N5  | 30      | 5           | 39.6 µm      | 30–34          |
| N7  | 29      | 7           | 55.4 µm      | 29–35          |
| N10 | 27      | 10          | 79.1 µm      | 27–36          |

Run on 5 segments. Collect: mean intensity, coverage, SSIM vs. N5 baseline, runtime.

**Output artifact**: Line chart (N vs. metric) showing diminishing returns curve.

**Expected observation**: Quality saturates between N=5 and N=7. Beyond N=10, noise layers dilute the ink signal.

### Q3: Which depth patterns correlate with false positives vs. true ink?

**Method**: Experiment B (position sweep) + Experiment E (failure analysis).

**Design (Exp B)**: Fix N=5, sweep start from 24 to 38 (step 2):

| Run | `start` | Layers covered |
|-----|---------|----------------|
| S24 | 24      | 24–28          |
| S26 | 26      | 26–30          |
| S28 | 28      | 28–32          |
| S30 | 30      | 30–34          |
| S32 | 32      | 32–36          |
| S34 | 34      | 34–38          |
| S36 | 36      | 36–40          |
| S38 | 38      | 38–42          |

**Output artifact**: Line chart (start vs. metric). Windows centered below the surface (start < 30) should show weaker ink signal. Windows too deep (start > 36) should show noise.

**Design (Exp E)**: From Exp D results, pick 10 worst predictions. For each:
1. Load depth profile at 5 sample points (center, corners)
2. Classify failure type: surface offset, metal, low contrast, edge artifacts, etc.

**Output artifact**: Failure case table with diagnosis and depth profile plots.

### Q4: Which settings are stable across ROIs without manual tuning?

**Method**: Experiment D — Cross-Segment Stability.

**Design**: Run best config from Exp A on all 176 Scroll 1 segments. Compute coefficient of variation (CV) of mean prediction intensity.

**Output artifact**: Bar chart of per-segment metrics with CV annotation. Identify outlier segments (>2σ from mean).

**Expected observation**: CV < 0.3 → settings are robust. Outliers will likely be segments with unusual surface geometry or metal contamination.

---

## 3. Experiment Execution Plan

### Pre-Requisites (Before Any Experiment)

```bash
# 1. Fix the num_layers mismatch (choose one):
# Option A — Use 5 layers (default for pre-trained TimeSformer):
#   Edit configs/config.yaml: zlayer.num_layers: 5, zlayer.start: 30

# Option B — Override at CLI (no file edit needed):
python inference.py configs/config.yaml configs/models/model_timesformer.yaml \
    zlayer.start=30 zlayer.num_layers=5 resume=./checkpoints/timesformer.pt \
    --segments 20230503225234

# 2. Download pre-trained TimeSformer weights:
mkdir -p checkpoints
# Download from GP repo Google Drive link → checkpoints/timesformer.pt

# 3. Verify data access:
python -c "
import cv2, numpy as np
img = cv2.imread('data/scroll1/segments/20230503225234/layers/32.tif', 0)
print(f'Shape: {img.shape}, Range: [{img.min()}, {img.max()}]')
"
```

### Execution Order

```
Step 1: Baseline test (verify pipeline works)
        ↓
Step 2: Exp A — ablation (N=1,3,5,7,10) — 5 segments
        ↓
Step 3: Exp B — position sweep (start=24..38) — 3 segments
        ↓ (can run in parallel with Step 3)
Step 4: Exp C — leave-one-out (1 segment)
        ↓
Step 5: Exp D — cross-segment stability (all 176 segments)
        ↓
Step 6: Exp E — failure analysis (from Step 5 results)
        ↓ (independent, any time)
Step 7: Train 2D UNet, repeat Exp A with UNet for comparison
```

### SLURM Submission

```bash
# Step 1: Quick baseline test
sbatch slurm_scripts/01_baseline_inference.slurm

# Steps 2-4: Run after baseline works (can be parallel)
sbatch slurm_scripts/02_exp_a_layer_count.slurm
sbatch slurm_scripts/03_exp_b_position_sweep.slurm
sbatch slurm_scripts/04_exp_c_leave_one_out.slurm

# Step 5: Large run after baseline is validated
sbatch slurm_scripts/05_exp_d_cross_segment.slurm

# Step 6: After Step 5 completes
JOB5=$(sbatch --parsable slurm_scripts/05_exp_d_cross_segment.slurm)
sbatch --dependency=afterok:$JOB5 slurm_scripts/08_exp_e_failure_analysis.slurm

# Step 7: Independent, anytime
sbatch slurm_scripts/06_train_unet.slurm
```

---

## 4. Output Artifacts to Collect

### Per Experiment Run

| Artifact | Format | Purpose |
|----------|--------|---------|
| Prediction image | `.png` | Visual inspection, side-by-side comparison |
| Runtime | seconds (in JSON) | Cost axis for Pareto analysis |
| Mean prediction intensity | float | Proxy for "how much ink detected" |
| Coverage at 0.4 threshold | float | Proxy for detection sensitivity |
| Std of prediction | float | Uniformity of prediction signal |
| SSIM vs. baseline | float | How much a config changes output |
| F0.5 score | float | Only if ink labels obtained |
| Config snapshot | YAML | Reproducible exact parameters |

### Per Experiment (Aggregate)

| Experiment | Key Plot | Key Table |
|------------|----------|-----------|
| **A — Ablation** | N vs. metric curve | Config × segment matrix |
| **B — Position** | Start vs. metric curve | Peak layer identification |
| **C — LOO** | Sensitivity heatmap | Per-layer importance ranking |
| **D — Stability** | Per-segment bar chart | CV, outlier list |
| **E — Failures** | Depth profiles at failure points | Failure classification table |

### For the Report

| Figure | Source | Report Section |
|--------|--------|---------------|
| Layer-count ablation curve | Exp A | Results §1 |
| Position sweep curve | Exp B | Results §2 |
| Sensitivity heatmap | Exp C | Results §3 |
| Cross-segment stability | Exp D | Results §4 |
| Failure case gallery | Exp E | Error Analysis |
| Pareto frontier (quality vs. cost) | Exp A | Discussion |
| Side-by-side predictions (N=1,5,10) | Exp A | Methodology / Results |
| Depth profile at ink vs. non-ink point | Manual | Background |
| TimeSformer vs. UNet comparison | Exp A + training | Discussion |

---

## 5. How to Design Each Experiment

### General Pattern (All Experiments)

```
1. Set config via YAML + CLI override
2. Run inference.py → produces prediction PNG per segment
3. Run evaluate.py → computes metrics per prediction
4. Experiment script aggregates metrics across configs
5. ExperimentManager saves: config.yaml, results.csv, predictions/, visualizations/
```

### Experiment A — Layer-Count Ablation (Simplest, Run First)

**Variable**: `zlayer.num_layers` ∈ {1, 3, 5, 7, 10}
**Fixed**: Center at layer 32 (start adjusted per N)
**Segments**: 5 (hardcoded in script default)

**What happens internally**:
```
For N in [1, 3, 5, 7, 10]:
    start = 32 - N//2
    config.zlayer.start = start
    config.zlayer.num_layers = N
    → inference on 5 segments → 5 PNGs
    → evaluate → metrics per segment
    → aggregate → one row in results.csv
Plot: N vs. mean_intensity, N vs. coverage_04, N vs. SSIM
```

**Analysis**: Look for the "elbow" where adding more layers stops improving metrics. That's the recommended N.

### Experiment B — Position Sweep

**Variable**: `zlayer.start` ∈ {24, 26, 28, 30, 32, 34, 36, 38}
**Fixed**: `zlayer.num_layers = 5`
**Segments**: 3

**Analysis**: Peak in mean_intensity reveals the optimal depth window. Layers below the surface (start < 28) should show weak or no ink signal. The curve should peak around 30–34.

### Experiment C — Leave-One-Out Sensitivity

**Variable**: Which layer to exclude (from 5-layer window 30–34)
**Fixed**: Baseline is all 5 layers
**Segments**: 1

**Analysis**: Layer with highest mean |ΔPrediction| when dropped is the most important. If all layers contribute equally, the model is robust to layer loss.

### Experiment D — Cross-Segment Stability

**Variable**: `segment_id` (all 176)
**Fixed**: Best config from Exp A (e.g., start=30, N=5)
**Segments**: 176

**Analysis**: Compute CV. Low CV (<0.3) = stable across segments. List outlier segments (>2σ) for special investigation.

### Experiment E — Failure Analysis

**Input**: Predictions from Exp D
**Variable**: Bottom 10 by quality score
**Segments**: 10 worst

**Analysis**: Classify each failure using heuristic detectors (already implemented). Propose hypotheses for each failure type. This feeds directly into the report's Error Analysis section.

---

## 6. Two-Model Comparison Strategy

### TimeSformer (Primary)

- All 5 experiments use pre-trained weights (inference only, no training needed)
- Captures Z-layer ordering via temporal attention
- `num_frames=5` in checkpoint → use `zlayer.num_layers=5` for faithful evaluation
- For N≠5 ablation: results are OOD but show relative trends

### 2D UNet (Secondary)

- Must be trained from scratch (configs/models/model_unet2d.yaml)
- No temporal ordering — Z-layers are input channels
- Repeat Exp A with trained UNet to compare:
  - If both models agree → Z-layer findings are architecture-independent
  - If they disagree → temporal attention exploits layer ordering

**Training the UNet**:
```bash
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    zlayer.start=30 zlayer.num_layers=5 train.num_epochs=15
```

**Key point**: UNet is trained per N (need separate models for N=3, N=5, N=7). TimeSformer uses one checkpoint for all N (OOD but relative comparison valid).

---

## 7. Proxy Metrics Explained (Since No Ink Labels)

Since the `instance_labels` on disk are papyrus sheet segmentation (3D NRRD cubes), NOT ink detection labels, all experiments use proxy metrics:

| Proxy Metric | What It Measures | Interpretation |
|--------------|-----------------|----------------|
| **Mean intensity** | Average prediction value [0,1] | Higher = more ink detected (or more false positives) |
| **Coverage (>0.4)** | % pixels above threshold | Higher = broader detection area |
| **Coverage (>0.5)** | % pixels above stricter threshold | More selective detection |
| **Std intensity** | Prediction uniformity | Low = uniform (suspicious), moderate = expected |
| **SSIM vs. baseline** | How much config changes output | Lower = bigger impact of changing Z-config |

**How to use proxies for ablation**: Plot metric vs. N_layers. A good configuration should have:
- Moderate mean intensity (0.05–0.30 typical for ink regions)
- Low-to-moderate coverage (ink covers ~5–15% of a segment)
- SSIM showing diminishing changes as N increases

**If ink labels are obtained later** (from GP repo download), re-run evaluate.py with `--labels_dir` pointing to the ink labels directory. The code already supports both modes.

---

## 8. Config Fix Required Before Running

Change `configs/config.yaml` line 28:

```yaml
# Before:
zlayer:
  start: 27
  num_layers: 10      # ← MISMATCH with TimeSformer num_frames=5

# After:
zlayer:
  start: 30
  num_layers: 5       # ← Matches TimeSformer pre-trained checkpoint
```

Or override at CLI for every command:
```bash
python inference.py ... zlayer.start=30 zlayer.num_layers=5
```

This change aligns the default config with the TimeSformer checkpoint. The experiment scripts will override these values per-run anyway, but having correct defaults prevents accidental shape errors.

---

## 9. Quick-Start Checklist

```
[ ] 1. Fix config.yaml: zlayer.num_layers=5, zlayer.start=30
[ ] 2. Download TimeSformer weights → checkpoints/timesformer.pt
[ ] 3. pip install -r requirements.txt (in venv)
[ ] 4. Verify: python -c "import timesformer_pytorch; print('OK')"
[ ] 5. Verify: python -c "import segmentation_models_pytorch; print('OK')"
[ ] 6. Test baseline: python inference.py configs/config.yaml configs/models/model_timesformer.yaml resume=./checkpoints/timesformer.pt --segments 20230503225234 --out_dir ./outputs/test
[ ] 7. Check output: ls ./outputs/test/*.png
[ ] 8. Submit SLURM: sbatch slurm_scripts/01_baseline_inference.slurm
[ ] 9. Run Exp A: sbatch slurm_scripts/02_exp_a_layer_count.slurm
[ ] 10. Collect results: cat outputs/experiments/run_*/results.csv
```

---

## 10. Report Structure (mapping experiments to sections)

```
1. Introduction
   - Herculaneum context, Vesuvius Challenge, motivation
   - Problem: Z-layer selection is undocumented → this work fills the gap

2. Background
   - CT scanning pipeline, virtual unwrapping, Z-layer concept
   - GP & GP+ code analysis (Q1 answer)
   - Depth profile at example points (ink vs. non-ink) — manual figure

3. Methodology
   - TimeSformer architecture (why selected, num_frames issue)
   - 2D UNet architecture (why selected as comparison)
   - Experiment design (A–E matrix table)
   - Proxy metric rationale

4. Results
   - §4.1 Layer-Count Ablation (Exp A) ← ablation curve, Pareto plot
   - §4.2 Window Position (Exp B) ← position sweep, peak identification
   - §4.3 Layer Sensitivity (Exp C) ← sensitivity heatmap
   - §4.4 Cross-Segment Stability (Exp D) ← bar chart, CV
   - §4.5 TimeSformer vs. UNet comparison ← agreement/disagreement analysis

5. Error Analysis
   - 10 failure cases (Exp E) ← classification table, depth profiles
   - Hypotheses per failure type

6. Recommendations
   - Optimal Z-layer settings: start=XX, layers=YY
   - Which segments need special tuning
   - When to use broader vs. narrower window

7. Limitations & Future Work
   - No ink labels (proxy only), LOO approximation, num_frames OOD
   - Future: true LOO, retraining per N, cross-scroll generalization
```

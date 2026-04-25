# End-to-End Experiment Execution Guide

**Project:** Herculaneum Z-Layer Ink Detection  
**Research Question:** Which Z-depth layers and window configurations optimally capture the ink signal in CT scans of carbonised papyrus scrolls?  
**Date:** April 2026 | Jobs submitted: April 9, 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Pipeline Architecture](#2-pipeline-architecture)
3. [Data Setup & Split](#3-data-setup--split)
4. [Training (`trainer.py`)](#4-training-trainerpy)
5. [Inference (`inference.py`)](#5-inference-inferencepy)
6. [Evaluation (`evaluate.py`)](#6-evaluation-evaluatepy)
7. [Experiment A — Layer-Count Ablation](#7-experiment-a--layer-count-ablation)
8. [Experiment B — Window Position Sweep](#8-experiment-b--window-position-sweep)
9. [Experiment C — Leave-One-Out Sensitivity](#9-experiment-c--leave-one-out-sensitivity)
10. [Experiment D — Cross-Segment Stability](#10-experiment-d--cross-segment-stability)
11. [Experiment E — Failure Analysis](#11-experiment-e--failure-analysis)
12. [Final Evaluation (Job 07)](#12-final-evaluation-job-07)
13. [Metrics Reference](#13-metrics-reference)
14. [Result Interpretation & Deliverable Criteria](#14-result-interpretation--deliverable-criteria)
15. [Monitoring Running Jobs](#15-monitoring-running-jobs)
16. [Troubleshooting](#16-troubleshooting)

---

## 1. Project Overview

The Herculaneum scrolls are ancient papyrus documents carbonized by the Vesuvius eruption in 79 AD. Modern X-ray CT scanning produces 3D volumetric data. A key question is: **at which depth (Z-layer) within the CT volume does the ink signal appear most clearly?**

This project trains deep learning models to detect ink in 2D slices taken from different Z depths, then systematically characterises how choice of Z-layer window affects detection quality.

### Scroll Segment Structure
Each scroll segment is a directory with this layout:
```
segments/<SEGMENT_ID>/
├── layers/          ← 65 .tif files (layers 00 to 64), each is a 2D grayscale CT slice
├── mask.png         ← binary mask of valid papyrus area
├── surface_volume/  ← alternative volumetric representation
└── inklabels.png    ← (when available) binary ground truth: white=ink, black=no-ink
```

Layer files are named `<NN>.tif` (zero-padded). The model reads a contiguous window of `num_layers` slices starting at `start` (e.g. layers 30-34 → start=30, num_layers=5) and predicts a full-resolution ink probability map.

---

## 2. Pipeline Architecture

```
CT Volume (65 Z-layers)
        │
        ▼ Z-layer windowing
 N × H × W tensor (loader reads N layers)
        │
        ▼ Tile into 64×64 patches (stride=64 GPU / stride=32 eval)
 [B × N × 64 × 64] tiles
        │
        ▼  Model: UNet2D or TimeSformer
 [B × 1 × 64 × 64] logits
        │
        ▼ Gaussian-weighted reassembly → H × W probability map
 prediction.png  (0–255 grayscale, byte-scaled from [0,1])
        │
        ▼ evaluate.py
 F0.5 / Dice / Precision / Recall (vs. inklabels.png)
 proxy metrics when no GT available
```

### Models

| Model | Input | Key Config | Parameters |
|-------|-------|-----------|-----------|
| **UNet2D** (EfficientNet-B4 encoder) | `[B, N, H, W]` — N channels | `arch.type=unet2d`, `arch.in_channels=N` | ~20M |
| **TimeSformer** (divided space-time) | `[B, N, H, W]` — N frames | `arch.type=timesformer`, `arch.num_frames=N` | ~38M |

In supervised mode (labels available), the model receives all N layers as input.  
In self-supervised mode (`labels_dir=null`), the center layer is removed from input and becomes the reconstruction target; effectively N−1 channels → 1 channel prediction.

---

## 3. Data Setup & Split

### Data Locations on Cluster

| Location | Accessible From | Contents |
|----------|----------------|---------|
| `data/scroll1/segments/` | Login node (woody4) only | Full 65-layer stacks, symlink to /home/atuin |
| `data_hpc/scroll1/segments/` | Compute nodes (tinyx) | **Layers 28–36 only** (9 layers), local copy — use this in all SLURM jobs |
| `data/scroll1/pseudo_labels/` | Both | Pseudo ground-truth `inklabels.png` files |

### Final Data Split (Verified April 9, 2026)

Only **6 of 13 segments** have pseudo labels with actual ink pixels > 0.

| Role | Segment IDs | Ink Pixels | Notes |
|------|------------|-----------|-------|
| **Train** | 20230504231922, 20230504225948, 20230504171956, 20230504125349 | ~436K total | 4 segments |
| **Val** | 20230504093154 | ~584K | 1 segment (largest by ink coverage) |
| **Test** | 20230504223647 | ~21K | **Held-out — never seen during training** |
| Excluded | 20230503225234, 20230504094316 | 0 | Labels exist but 0 ink pixels |
| Excluded | 20230505093556, 20230522181603 | 0 | Empty pseudo_label directories |

> **Critical rule:** `20230504223647` is the test segment. Do not include it in `train.train_segments` or `train.val_segments` in any config override.

### Config Overrides for Compute Nodes

Always pass these two overrides in SLURM scripts to redirect data paths:
```
data.scroll1_segments=./data_hpc/scroll1/segments
data.labels_dir=./data/scroll1/pseudo_labels
```

---

## 4. Training (`trainer.py`)

### Purpose
Train a model to predict ink probability at each pixel of a scroll segment, supervised by pseudo-label `inklabels.png` files.

### CLI Syntax
```bash
python trainer.py <base_config.yaml> <model_config.yaml> [OVERRIDES...]

# Example — UNet2D 30 epochs:
python trainer.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    "train.train_segments=[20230504231922,20230504225948,20230504171956,20230504125349]" \
    "train.val_segments=[20230504093154]" \
    arch.encoder_weights=null \
    tiling.stride=64 \
    train.num_epochs=30 \
    train.batch_size=32 \
    train.lr=3e-4
```

### Key Config Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `zlayer.start` | int | First layer index in window (0-indexed) |
| `zlayer.num_layers` | int | Width of Z-layer window (e.g. 5 = layers 30–34) |
| `zlayer.center_layer` | int | Used by Exp A to choose symmetric window |
| `tiling.tile_size` | int | Patch size in pixels (default: 64) |
| `tiling.stride` | int | Stride for tiling: 64 for training (faster), 32 for final inference (denser) |
| `train.batch_size` | int | 32 on RTX 3080; reduce to 8 on CPU |
| `train.lr` | float | Peak learning rate (warmup-cosine scheduler) |
| `arch.encoder_weights` | str or null | `null` = train from scratch (required when no ImageNet pretrain) |

### Outputs

All outputs land in an auto-numbered run directory:

```
outputs/experiments/run_NN/
├── config.yaml          ← Full resolved config for reproducibility
├── results.csv          ← Per-epoch: train_loss, lr, epoch_time_s, val metrics every K epochs
├── training.log         ← Human-readable epoch-by-epoch log
├── best_model.pt        ← State dict of best epoch by val F0.5
└── visualizations/      ← Loss curves (generated at end of training)
```

Additionally, after every epoch:
```
checkpoints/
├── resume_unet2d.pt     ← Rolling checkpoint for auto-resume
└── resume_timesformer.pt
```

### Reading `results.csv`

```
epoch, train_loss, lr, epoch_time_s
1, 0.794, 0.0002, 33.8
...
5, 0.736, 0.000296, 17.6, 0.745, 0.0333, 0.0166   ← val metrics appear every eval_every_k_epochs=5
```
Columns (after val starts): `train_loss, lr, epoch_time_s, val_loss, val_f05, val_dice`

### What to Expect During Training

| Epoch Range | Expected Behavior |
|-------------|------------------|
| 1–3 (warmup) | Loss drops fast: 0.8 → 0.73; LR ramps from 2e-4 → 3e-4 |
| 3–15 | Loss gradually decreases: 0.73 → 0.68; val F0.5 may stay at 0 initially |
| 15–30 | Loss plateau ~0.65–0.70; val F0.5 should rise above 0.05 if ink is visible |
| 30–80 | Further improvement; best val F0.5 for UNet on these segs ~0.12–0.25 expected |

> **Note:** F0.5 values of 0.0 in early epochs are normal. The model first learns the background distribution, then gradually detects ink pixels. If F0.5 remains 0.0 after 20 epochs, verify that val segment `20230504093154` has ink pixels in `data/scroll1/pseudo_labels/20230504093154/inklabels.png`.

---

## 5. Inference (`inference.py`)

### Purpose
Apply a trained model to scroll segments, producing full-resolution prediction images via Gaussian-weighted tile reassembly.

### CLI Syntax
```bash
python inference.py <base_config.yaml> <model_config.yaml> \
    resume=<path/to/best_model.pt> \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    [zlayer.start=NN zlayer.num_layers=N] \
    --segments <SEG_ID1> [SEG_ID2 ...] \
    --out_dir <output_directory>
```

### Inputs

| Input | Source | Description |
|-------|--------|-------------|
| `resume=` | `outputs/experiments/run_NN/best_model.pt` | Trained model weights |
| `--segments` | Segment ID strings | Which scroll segments to run inference on |
| `zlayer.start/num_layers` | Config or override | Z-window (must match training config) |
| `tiling.stride` | Config | Use 32 for denser (better quality) inference |

### Outputs
```
<out_dir>/
├── <SEGID>_s<start>_n<nlayers>.png   ← Full-resolution prediction (0=background, 255=ink)
└── inference_results.json            ← Per-segment runtime and dimensions
```

Prediction image format: **8-bit grayscale PNG** where pixel value = `probability × 255`. Threshold at 0.4 (i.e. pixel value > 102) to produce binary ink/no-ink.

### Gaussian Tile Reassembly

Tiles overlap by `tile_size - stride` pixels. Each tile's prediction is multiplied by a 2D Gaussian kernel (peak at center, zero at edges) before accumulation, then divided by the accumulated kernel weight. This eliminates hard seams at tile boundaries.

---

## 6. Evaluation (`evaluate.py`)

### Purpose
Compare prediction images against ground truth labels (`inklabels.png`) and compute ink detection quality metrics.

### CLI Syntax

**Mode 1 — Run inference then evaluate (full pipeline):**
```bash
python evaluate.py configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./outputs/experiments/run_NN/best_model.pt \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels
```

**Mode 2 — Evaluate pre-existing prediction images:**
```bash
python evaluate.py \
    --pred_dir ./outputs/final/test_unet2d_30ep \
    --labels_dir ./data/scroll1/pseudo_labels \
    --threshold 0.4
```

### Outputs

Printed to stdout:
```
Evaluating 1 predictions from ./outputs/final/test_unet2d_30ep
  20230504223647: mean=0.1823 cov=0.0912 f05=0.1450  [GT]
```

If a `--pred_dir` is used along with `labels_dir`, a `evaluation_results.json` is saved alongside.

### Evaluation Logic

For each prediction PNG:
1. Load image as float `[0,1]`
2. Extract `SEGMENT_ID` from filename prefix (before `_s`)
3. Load `<labels_dir>/<SEGMENT_ID>/inklabels.png` if present → ground truth
4. Crop both to common `(min_h, min_w)` if sizes differ
5. Compute all metrics (see §13)

---

## 7. Experiment A — Layer-Count Ablation

**Script:** `experiments/run_ablation.py`  
**SLURM Job:** `final_05_exp_a_ablation.slurm` (Job 1571469)  
**Research Question:** How does the number of Z-layers (N) affect ink detection quality?

### What It Does
1. For each N in `{3, 5, 7, 9}`: compute a symmetric window centered at `zlayer.center_layer` (e.g. center=32 → N=5 uses layers 30–34)
2. Train a **fresh** supervised model with that N (architecture channel count is adjusted automatically)
3. Run inference on test/val segments
4. Collect F0.5, Dice, mean_intensity, runtime

### CLI Syntax
```bash
python experiments/run_ablation.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    "train.train_segments=[20230504231922,20230504225948,20230504171956,20230504125349]" \
    "train.val_segments=[20230504093154]" \
    arch.encoder_weights=null \
    --segments 20230504223647 20230504093154 \
    --layer_counts 3 5 7 9 \
    --train_epochs 30 \
    --out_base ./outputs/final/exp_a_ablation
```

> **Important:** Use `--out_base`, not `--out_dir`. The script creates subdirectories `n3/`, `n5/`, `n7/`, `n9/` internally.

### Inputs Summary

| Input | Value | Notes |
|-------|-------|-------|
| `--layer_counts` | `3 5 7 9` | N values to test |
| `--train_epochs` | 30 | Epochs per N (shorter = faster but noisier) |
| `--segments` | test + val segs | Segments for inference (not training) |
| `zlayer.center_layer` | 32 (from config) | Window centered here |

### Outputs
```
outputs/final/exp_a_ablation/
├── n3/   <SEGID>_s31_n3.png   ← inference for N=3
├── n5/   <SEGID>_s30_n5.png   ← inference for N=5
├── n7/   <SEGID>_s29_n7.png   ← inference for N=7
├── n9/   <SEGID>_s28_n9.png   ← inference for N=9
outputs/experiments/<run_XX>/   ← one training run per N
    ablation_results.json
    visualizations/
        ablation_mean_intensity_mean.png
        ablation_coverage_04_mean.png
        pareto_quality_vs_cost.png
```

### Interpreting Results

Look at `ablation_results.json`:
```json
[
  {"num_layers": 3, "f05_mean": 0.08, "train_time_s": 1200, "mean_runtime_s": 4.2},
  {"num_layers": 5, "f05_mean": 0.14, "train_time_s": 1400, "mean_runtime_s": 5.8},
  {"num_layers": 7, "f05_mean": 0.13, "train_time_s": 1650, "mean_runtime_s": 7.9},
  {"num_layers": 9, "f05_mean": 0.12, "train_time_s": 2100, "mean_runtime_s": 11.3}
]
```

| Pattern | Interpretation |
|---------|---------------|
| F0.5 peaks at N=5 then drops | **Sweet spot found.** Report N=5 as optimal. Include in deliverable. |
| F0.5 increases monotonically | More layers always help — but check if marginal gains justify cost |
| F0.5 flat across all N | Z-sampling doesn't matter much; model relies on spatial features only |
| F0.5 = 0 for all N | Check that pseudo labels are loading correctly; verify `labels_dir` is set |

The **Pareto frontier plot** (`pareto_quality_vs_cost.png`) shows quality vs. inference time — the optimal N lies on the frontier (highest quality per unit time).

---

## 8. Experiment B — Window Position Sweep

**Script:** `experiments/run_position_sweep.py`  
**SLURM Job:** `final_06_exp_bcde.slurm` (Job 1571470, waits for Job 1571465)  
**Research Question:** At which Z depth is the ink signal strongest — does shifting the window earlier or later change detection quality?

### What It Does
Uses a **pre-trained** model (frozen weights from Exp 01). Sweeps `zlayer.start` from 28 to 32 (in 1-step increments), keeping N=5 fixed. Each position generates a prediction with the same model — inference only, no retraining.

### CLI Syntax
```bash
python experiments/run_position_sweep.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./outputs/experiments/run_NN/best_model.pt \
    arch.encoder_weights=null \
    --segments 20230504223647 20230504093154 20230504231922 \
    --start_positions 28 29 30 31 32 \
    --num_layers 5 \
    --out_base ./outputs/final/exp_b_sweep
```

### Outputs
```
outputs/final/exp_b_sweep/
├── s28/   <SEGID>_s28_n5.png
├── s29/   <SEGID>_s29_n5.png
├── s30/   <SEGID>_s30_n5.png   ← baseline
├── s31/   <SEGID>_s31_n5.png
├── s32/   <SEGID>_s32_n5.png
outputs/experiments/<run_XX>/exp_b_position_sweep/
    position_sweep_results.json
    visualizations/
        position_sweep_mean_intensity_mean.png
        position_sweep_f05_mean.png
```

### Interpreting Results

`position_sweep_results.json`:
```json
[
  {"start_layer": 28, "f05_mean": 0.07, "mean_intensity_mean": 0.15},
  {"start_layer": 30, "f05_mean": 0.14, "mean_intensity_mean": 0.19},
  {"start_layer": 32, "f05_mean": 0.09, "mean_intensity_mean": 0.12}
]
```

| Pattern | Interpretation |
|---------|---------------|
| Clear peak at one position | That start position captures the papyrus surface. Report this as optimal depth. |
| Gradual decline as position increases | Ink signal is above the default position — try extending sweep to 26–28 |
| Flat curve | Model is position-insensitive within the tested range (possibly memorizing texture, not depth) |
| Peak differs across segments | Scroll segments have different physical depths — per-segment tuning may be needed |

The key plot is `position_sweep_f05_mean.png` — a curve of F0.5 vs. start layer. The peak = best Z window.

---

## 9. Experiment C — Leave-One-Out Sensitivity

**Script:** `experiments/run_leave_one_out.py`  
**SLURM Job:** `final_06_exp_bcde.slurm`  
**Research Question:** Which individual layers within the window contribute most to the ink prediction?

### What It Does
For a baseline N=5 window (layers 30–34) with a pre-trained model:
1. Run **baseline** inference (all 5 layers)
2. For each layer i in the window: zero it out (replace with 0) and re-run inference
3. Compute |prediction_baseline − prediction_masked_i| per pixel → sensitivity for layer i
4. Aggregate into sensitivity scores and produce a heatmap

Unlike window shifting, this tests true layer contribution with the architecture held constant.

### CLI Syntax
```bash
python experiments/run_leave_one_out.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./outputs/experiments/run_NN/best_model.pt \
    arch.encoder_weights=null \
    --segment 20230504223647 \
    --baseline_start 30 \
    --baseline_n 5 \
    --out_base ./outputs/final/exp_c_loo
```

Note: `--segment` is **singular** (one segment per run). The SLURM script loops over 3 segments.

### Outputs
```
outputs/final/exp_c_loo_<SEGID>/
outputs/experiments/<run_XX>/exp_c_leave_one_out/
    leave_one_out_results.json
    visualizations/
        sensitivity_heatmap.png        ← spatial heatmap of per-layer sensitivity
        sensitivity_bar_chart.png      ← per-layer sensitivity bar chart
```

### Interpreting Results

`leave_one_out_results.json`:
```json
{
  "baseline_f05": 0.14,
  "layer_sensitivity": [
    {"layer_idx": 0, "abs_layer": 30, "mean_delta": 0.023},
    {"layer_idx": 1, "abs_layer": 31, "mean_delta": 0.087},  ← most important
    {"layer_idx": 2, "abs_layer": 32, "mean_delta": 0.065},
    {"layer_idx": 3, "abs_layer": 33, "mean_delta": 0.031},
    {"layer_idx": 4, "abs_layer": 34, "mean_delta": 0.012}
  ]
}
```

| Pattern | Interpretation |
|---------|---------------|
| One layer has >> higher `mean_delta` | Model relies heavily on that layer — it carries the ink signal |
| Central layer (layer 2 in N=5) is most sensitive | Ink signal peaks near scroll surface, consistent with CT physics |
| Uniform sensitivity across layers | Model uses all layers equally — depth signal is distributed |
| Outer layers most sensitive | Possible edge artifacts or the ink is near the back of the scroll |

Combine with Exp B: if Exp B peaks at start=31 and Exp C shows layer_idx=1 (abs=32) is most important, the ink signal is concentrated around layer 32.

---

## 10. Experiment D — Cross-Segment Stability

**Script:** `experiments/run_cross_segment.py`  
**SLURM Job:** `final_06_exp_bcde.slurm`  
**Research Question:** Are the chosen Z-layer settings consistent across different scroll regions, or does each segment need individual tuning?

### What It Does
Runs the fixed pre-trained model (Z-window start=30, N=5) across all available segments in `data_hpc/scroll1/segments/`. Computes per-segment metrics and the **coefficient of variation (CV)** across segments.

### CLI Syntax
```bash
python experiments/run_cross_segment.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./outputs/experiments/run_NN/best_model.pt \
    arch.encoder_weights=null \
    --max_segments 20 \
    --out_base ./outputs/final/exp_d_cross
```

### Outputs
```
outputs/final/exp_d_cross/
    predictions/   <SEGID>_s30_n5.png   ← one per segment
outputs/experiments/<run_XX>/exp_d_cross_segment/
    cross_segment_results.json
    stability_summary.json
    visualizations/
        cross_segment_stability.png    ← bar chart: per-segment mean_intensity
```

`stability_summary.json`:
```json
{
  "n_segments": 13,
  "mean": 0.182,
  "std": 0.067,
  "cv": 0.368,
  "outliers": ["20230522181603"]
}
```

### Interpreting Results

| CV Value | Interpretation |
|---------|---------------|
| CV < 0.2 | **Stable** — fixed Z config works well across all segments |
| CV 0.2–0.4 | **Moderate** — some segments need tuning but defaults are reasonable |
| CV > 0.4 | **Unstable** — significant per-segment variation; Z-window selection is scroll-region-specific |

For outlier segments: inspect the `stability.png` bar chart. Check whether outliers are in the train set (data leakage risk) or are genuinely novel scroll areas.

---

## 11. Experiment E — Failure Analysis

**Script:** `experiments/run_failure_analysis.py`  
**SLURM Job:** `final_06_exp_bcde.slurm`  
**Research Question:** Why does the model fail on certain segments?

### What It Does
Takes existing prediction images (from Exp D), ranks them by quality, selects the bottom `--n_failures` worst predictions, and applies heuristic classifiers to categorize each failure type.

### Failure Types Defined

| Code | Description |
|------|-------------|
| `surface_offset` | Papyrus surface is shifted from expected depth |
| `metal_contamination` | High-intensity metal artifacts (mean pred > 0.7) |
| `over_detection` | Large fraction of pixels predicted as ink (coverage > 0.5) |
| `under_detection` | Almost no pixels detected as ink (coverage < 0.01) |
| `low_contrast` | Prediction std < 0.05 — model sees uniform image |
| `edge_artifacts` | Prediction intensity higher at borders than center |
| `jpeg_compression` | Lossy artifacts (relevant for Scroll 5) |
| `cross_layer_bleed` | Ink signal spread across many layers |
| `reversed_ordering` | Z-axis orientation inverted |

### CLI Syntax
```bash
python experiments/run_failure_analysis.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./outputs/experiments/run_NN/best_model.pt \
    arch.encoder_weights=null \
    --pred_dir ./outputs/final/exp_d_cross/predictions \
    --n_failures 5 \
    --out_base ./outputs/final/exp_e_failures
```

### Outputs
```
outputs/final/exp_e_failures/
outputs/experiments/<run_XX>/exp_e_failure_analysis/
    failure_analysis_results.json
    visualizations/
        failure_<SEGID>_pred.png        ← prediction of worst segments
        failure_<SEGID>_overlay.png     ← prediction overlaid on CT layer
        failure_type_distribution.png   ← pie chart of failure categories
```

### Interpreting Results

`failure_analysis_results.json`:
```json
[
  {
    "segment_id": "20230522181603",
    "rank": 1,
    "mean_intensity": 0.021,
    "hypotheses": [
      {"type": "under_detection", "evidence": "coverage 0.003 < 0.01"},
      {"type": "surface_offset", "evidence": "depth profile anomaly at layers 31-33"}
    ]
  }
]
```

Use this to identify systematic patterns (e.g. "7 of 10 failures are `over_detection`") and propose dataset-level fixes (e.g. label threshold adjustment, data augmentation).

---

## 12. Final Evaluation (Job 07)

**SLURM Job:** `final_07_evaluate.slurm` (Job 1571471, depends on all training jobs)  
**Purpose:** Unbiased test-set evaluation of all 4 trained models on the held-out segment `20230504223647`.

### What It Does
1. Discovers `best_model.pt` for each of the 4 models (by matching `arch.type` in `config.yaml`)
2. Runs inference at stride=32 (dense, high-quality) on `TEST_SEG=20230504223647`
3. Evaluates against `data/scroll1/pseudo_labels/20230504223647/inklabels.png`
4. Appends all results to `outputs/final/test_results.txt`

### Output Location
```
outputs/final/
├── test_results.txt                     ← Summary of all model F0.5 scores
├── test_unet2d_30ep/   <SEGID>.png      ← UNet 30ep prediction
├── test_unet2d_80ep/   <SEGID>.png      ← UNet 80ep prediction
├── test_timesformer_30ep/               ← TimeSformer 30ep
├── test_timesformer_80ep/               ← TimeSformer 80ep
└── test_unet2d_30ep_eval.json           ← Metrics per model
```

### Expected `test_results.txt`
```
Test segment: 20230504223647
Date: ...

=== unet2d_30ep ===
  F0.5: 0.1450
  Dice: 0.1130
  Precision: 0.2010
  Recall: 0.0910
  mean_intensity: 0.1823

=== unet2d_80ep ===
  F0.5: 0.1820  ← expect improvement with more training
  ...
```

---

## 13. Metrics Reference

All metrics use **threshold=0.4** (pixel probability > 0.4 → predicted ink).

### Primary Metrics (require ground truth `inklabels.png`)

| Metric | Formula | Range | Competition Use |
|--------|---------|-------|----------------|
| **F0.5** | $(1+0.25) \cdot \frac{P \cdot R}{0.25P + R}$ | 0–1 | **Primary** — Vesuvius Challenge scoring metric; weights precision 2× over recall |
| **Dice** (F1) | $\frac{2 \cdot TP}{2 \cdot TP + FP + FN}$ | 0–1 | Secondary — balanced P/R trade-off |
| **Precision** | $\frac{TP}{TP+FP}$ | 0–1 | How many predicted ink pixels are correct |
| **Recall** | $\frac{TP}{TP+FN}$ | 0–1 | How many real ink pixels were found |

> F0.5 > F1 means **false positives penalized more than false negatives**. It is better to miss some ink than to predict ink where there is none (noisy pseudo-labels make FP assessment harder).

### Proxy Metrics (no ground truth needed)

| Metric | Description | High value means |
|--------|-------------|-----------------|
| `mean_intensity` | Mean probability over entire prediction | Model predicts more pixels as ink |
| `coverage_04` | Fraction of pixels predicted as ink (> 0.4) | Higher ink coverage estimate |
| `coverage_05` | Same but stricter threshold | High-confidence predictions |
| `std_intensity` | Spatial variation in prediction | High contrast between ink/background regions |

Proxy metrics do not directly measure quality but allow comparisons when GT is absent.

### Performance Benchmarks

Based on prior runs (run_39, run_40) and Vesuvius Challenge public leaderboard:

| Model | Training | F0.5 (Test Seg) | Status |
|-------|----------|----------------|--------|
| UNet2D (run_39) | 30 ep, old split | 0.1274 | Baseline reference |
| TimeSformer (run_40) | 30 ep, old split | 0.1172 | Baseline reference |
| **UNet2D 30ep** (new) | 30 ep, corrected split | ~0.13–0.18 (expected) | Job 1571465 |
| **UNet2D 80ep** (new) | 80 ep, corrected split | ~0.18–0.25 (expected) | Job 1571466 |
| **TimeSformer 30ep** (new) | 30 ep, corrected split | ~0.12–0.17 (expected) | Job 1571467 |
| **TimeSformer 80ep** (new) | 80 ep, corrected split | ~0.16–0.23 (expected) | Job 1571468 |

> **What constitutes a good result:** For the Vesuvius Challenge, top submissions achieve F0.5 > 0.6. For this project scope (9 Z-layers only, small training set), F0.5 > 0.15 on the test segment with a clear experimental story (Exp A/B/C showing interpretable Z-layer effects) is a complete scientific deliverable.

---

## 14. Result Interpretation & Deliverable Criteria

### The Complete Scientific Story

Your project deliverable is a coherent answer to: **"How should Z-layers be selected for ink detection?"**

| Experiment | Question | Deliverable Statement |
|-----------|---------|----------------------|
| A | How many layers? | "N=X layers is optimal; quality degrades below and above" |
| B | Which position? | "Layers Z to Z+N-1 contain peak ink signal" |
| C | Which layers matter? | "Layer Z+k is the most informative; outer layers contribute less" |
| D | Stable across scroll? | "The optimal window generalises / does not generalise to other scroll regions" |
| E | Why does it fail? | "The main failure mode is X, occurring in Y% of segments" |

### Minimum Viable Deliverable

1. ✅ At least 2 trained models (UNet 30ep + TimeSformer 30ep) with logged metrics
2. ✅ Test-set F0.5 reported for each model (from Job 07 output)
3. ✅ Exp A ablation curve showing F0.5 vs. N
4. ✅ Exp B position sweep curve showing F0.5 vs. Z-start
5. ✅ Exp C leave-one-out heatmap for at least 1 segment
6. ✅ Exp D cross-segment CV score
7. ✅ Exp E at least 3 failure cases characterised

### Interpreting Poor F0.5 Scores (< 0.05)

If test-set F0.5 is near zero:
1. **Check prediction images visually** — open `outputs/final/test_unet2d_30ep/<SEGID>.png` in an image viewer. Does it show any white regions?
2. **Check label quality** — open `data/scroll1/pseudo_labels/20230504223647/inklabels.png`. Does it have any white pixels?
3. **Check threshold** — try `--threshold 0.2` in evaluate.py; if F0.5 jumps, the model is under-confident
4. **Check data split** — ensure test segment was NOT in train or val
5. **Check Z-window** — compute nodes only have layers 28–36; if model was trained expecting layer 0–64, predictions may be noise

### Reading the Training Log for Convergence

In `outputs/experiments/run_NN/training.log`:
- **Good convergence**: loss decreases from ~0.79 → ~0.65 over 30 epochs; val F0.5 rises and eventual plateau
- **Bad sign**: loss oscillates (unstable LR, try reducing `train.lr` to 1e-4)
- **Bad sign**: loss < 0.3 but F0.5 = 0 (model is predicting background only; possibly all-zero labels)
- **Bad sign**: loss stuck at exactly 0.693 (binary cross-entropy for all-zero predictions from 50/50 prior)

---

## 15. Monitoring Running Jobs

### Check Queue Status
```bash
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de \
    "squeue -u iwi5369h -o '%.10i %.20j %.8T %.10M %.20S %.30R'"
```

### Current Job Map (submitted April 9, 2026)

| Job ID | Name | Depends On | Status | Log File |
|--------|------|-----------|--------|---------|
| 1571465 | `train_unet30` | — | RUNNING on tg082 | `logs/final/unet30_1571465.log` |
| 1571466 | `train_unet80` | — | PENDING | `logs/final/unet80_1571466.log` |
| 1571467 | `train_ts30` | — | PENDING | `logs/final/ts30_1571467.log` |
| 1571468 | `train_ts80` | — | PENDING | `logs/final/ts80_1571468.log` |
| 1571469 | `exp_a_abl` | — | PENDING | `logs/final/ablation_1571469.log` |
| 1571470 | `exp_bcd` | afterok:1571465 | PENDING (Dependency) | `logs/final/exp_bcd_1571470.log` |
| 1571471 | `final_eval` | afterany:1571465–1571468 | PENDING (Dependency) | `logs/final/eval_1571471.log` |

### Watch a Log in Real-Time
```bash
# From login node (woody4):
tail -f slurm_scripts/logs/final/unet30_1571465.log
```

### Check If a Job Completed Successfully
```bash
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de \
    "sacct -j 1571465 --format=JobID,State,ExitCode,Elapsed"
```

Expected output for success:
```
   JobID      State ExitCode    Elapsed
1571465   COMPLETED      0:0   02:47:13
```

### If a Job Failed
1. Check the `.err` file: `cat slurm_scripts/logs/final/unet30_1571465.err`
2. Common errors:
   - `CUDA out of memory` → reduce `train.batch_size` (32→16) and resubmit
   - `FileNotFoundError: ...inklabels.png` → pseudo labels directory mismatch; check `data.labels_dir`
   - `assert n_input == config.arch.in_channels` → training config channel mismatch (regression in run_ablation)
   - Job times out → increase `#SBATCH --time` in the .slurm script

---

## 16. Troubleshooting

### Common Issues

**Q: Training F0.5 stays at 0.0 for all epochs**  
A: Verify pseudo labels exist and have ink: `python -c "import cv2,numpy as np; lbl=cv2.imread('data/scroll1/pseudo_labels/20230504093154/inklabels.png',0); print(np.sum(lbl>0), 'ink pixels')"` — should print > 0.

**Q: Inference produces blank white or black images**  
A: Check that `zlayer.start` and `zlayer.num_layers` in inference match the training window (stored in `outputs/experiments/run_NN/config.yaml`). Mismatched window → garbage input.

**Q: `run_ablation.py` says "No module named trainer"**  
A: Run from project root, not from `experiments/`. The script inserts `../` via `sys.path.insert`.

**Q: Job dependency never triggers (stuck in PENDING)**  
A: Check if the parent job failed: `sacct -j PARENT_ID --format=State`. If FAILED, the dependent job stays DependencyNeverSatisfied. Cancel and resubmit the child without `--dependency`.

**Q: Compute node cannot find `data_hpc/` path**  
A: Verify the path exists on the compute node: add `ls -la data_hpc/scroll1/segments/ | head` to the SLURM script before running Python.

**Q: `OmegaConf` raises "Key ... is not in struct"**  
A: Add `OmegaConf.set_struct(config, False)` before overriding keys, or use `+key=value` syntax for new keys.

### Validate Local (CPU) Before Re-Submitting

Quick smoke test on login node (no GPU, 2 epochs, small segment):
```bash
source venv/bin/activate
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    device=cpu \
    data.scroll1_segments=./data/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    "train.train_segments=[20230504125349]" \
    "train.val_segments=[20230504093154]" \
    arch.encoder_weights=null \
    tiling.stride=128 \
    train.num_epochs=2 \
    train.batch_size=4
```
Expected: 2 epochs complete, loss decreasing from ~0.79, run directory created in `outputs/experiments/`.

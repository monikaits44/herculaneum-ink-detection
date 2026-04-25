# Depth/Z Sampling for Ink Detection — End-to-End Implementation Guide

**10 ECTS Project | Herculaneum Papyri**

---

## Table of Contents

1. [Project Summary](#1-project-summary)
2. [Core Concepts & Background](#2-core-concepts--background)
3. [Available Data & Infrastructure](#3-available-data--infrastructure)
4. [Competition Code Analysis](#4-competition-code-analysis)
5. [Research Questions → Experiment Map](#5-research-questions--experiment-map)
6. [Project Plan & Phases](#6-project-plan--phases)
7. [Phase I: Code Forensics & Setup](#7-phase-i-code-forensics--setup)
8. [Phase II: Baseline Reproduction](#8-phase-ii-baseline-reproduction)
9. [Phase III: Z-Layer Ablation Experiments](#9-phase-iii-z-layer-ablation-experiments)
10. [Phase IV: Failure Analysis](#10-phase-iv-failure-analysis)
11. [Phase V: Visualization Pipeline](#11-phase-v-visualization-pipeline)
12. [Phase VI: Technical Report](#12-phase-vi-technical-report)
13. [Phase VII: Presentation](#13-phase-vii-presentation)
14. [Initial Assumptions](#14-initial-assumptions)
15. [Experiment Design Details](#15-experiment-design-details)
16. [Pre-Processing Pipeline](#16-pre-processing-pipeline)
17. [Models: Selection & Justification](#17-models-selection--justification)
18. [Metrics & Evaluation](#18-metrics--evaluation)
19. [Risk Mitigation](#19-risk-mitigation)
20. [Appendix: Key File Paths & Commands](#20-appendix-key-file-paths--commands)

---

## 1. Project Summary

| Item | Detail |
|---|---|
| **Title** | Depth/Z Sampling for Ink Detection |
| **Aim** | Understand how Z-layer selection affects ink detection; derive recommended selection rules balancing quality and runtime |
| **Scope** | Z-layer ablation studies on the Grand Prize winning pipeline |
| **Input** | Pre-computed Z-layer stacks (65 layers per segment, Scroll 1 TIF / Scroll 5 JPG) |
| **Output** | Ablation results, recommended layer configs, technical report, annotated code, visualizations |
| **Tool Bench** | [Vesuvius-Grandprize-Winner](https://github.com/younader/Vesuvius-Grandprize-Winner), [GP-Winner-Plus](https://github.com/jaredlandau/Vesuvius-Grandprize-Winner-Plus), [Tutorial 5](https://scrollprize.org/tutorial5) |

### Deep-Dive Questions

| # | Question | Experiment |
|---|---|---|
| Q1 | How are layers selected/ordered in practice? | Code forensics of GP solution |
| Q2 | When does adding layers stop improving predictions? | Layer-count ablation |
| Q3 | Which depth patterns correlate with false positives vs true ink? | Depth profile analysis |
| Q4 | Which settings are stable across ROIs without manual tuning? | Cross-segment stability test |

---

## 2. Core Concepts & Background

### 2.1 What Are Z-Layers?

Each segment of the scroll is a virtually unwrapped papyrus surface. The `layers/` directory contains 65 images (00–64) sampled along the surface normal at each pixel:

```
Z-layer structure (65 layers, 1 voxel = 7.91 µm apart):

Layer 00  ──── Deep below surface (~253 µm below)
  ...
Layer 23  ──── Bottom of papyrus body
  ...
Layer 30  ──── Ink zone begins
Layer 32  ──── Nominal surface (segmentation center)
Layer 35  ──── Ink zone ends
  ...
Layer 41  ──── Top of papyrus body
  ...
Layer 64  ──── Far above surface (~253 µm above)

Papyrus thickness: ~150 µm ≈ 19 voxels → layers 23–41
Ink expected:  layers 30–35 (at/near surface)
Total span:    65 × 7.91 µm = 514 µm ≈ 3.4× papyrus thickness
```

### 2.2 How the GP Winner Uses Z-Layers

The Grand Prize (GP) winning solution by Nader, Farritor & Schilliger uses:

1. **Input**: A subset of Z-layers stacked as a multi-channel "video" volume
2. **Model**: TimeSformer (divided space-time attention transformer) treating Z-layers as temporal frames
3. **Output**: 2D ink probability map (binary segmentation at 1/16 resolution, upsampled)

**Key parameters extracted from competition code:**

| Parameter | GP Training (`train_timesformer_og.py`) | GP Inference (`inference_timesformer.py`) | GP+ Inference |
|---|---|---|---|
| `in_chans` | 26 | 26 | `--num_layers` (user-set, default 5) |
| `start_idx` | 17 | 17 | `--start` (user-set, default 32) |
| `end_idx` | 43 | 43 | `start + num_layers` |
| `num_frames` (TimeSformer) | 26 | 30 | 5 (comment: "useless?") |
| Tile size | 64×64 | 64×64 | 64×64 |
| Patch size | 16 | 16 | 16 |

**Critical observation**: The `num_frames` parameter in TimeSformer init does NOT need to match the actual number of input layers — TimeSformer uses positional embeddings that can handle variable-length sequences. The GP+ repo exploits this to run inference with any number of layers.

### 2.3 The Layer Selection Problem

The competition code hardcodes `start_idx=17, end_idx=43` (26 layers). This raises:
- **Why 17–43?** These span ~3 voxels below the papyrus bottom to ~2 above the top, centered near the surface
- **Is 26 optimal?** Could fewer layers (faster) or more layers (more context) be better?
- **Is the window position optimal?** Should the window shift per segment?
- **Robustness**: Do the same settings work across all segments?

---

## 3. Available Data & Infrastructure

### 3.1 What's Ready

| Data | Status | Location |
|---|---|---|
| Scroll 1 Z-layers | ✅ 176 segments × 65 TIF layers | `data/scroll1/segments/*/layers/` |
| Scroll 5 Z-layers | ✅ 23 segments × 65 JPG layers | `data/scroll5/segments/*/layers/` |
| Segment masks | ✅ Present | `data/scroll*/segments/*_mask.png` |
| Instance labels | ✅ Unpacked (Scroll 1) | `data/scroll1/instance_labels/` |
| Raw volumes | ❌ Missing | Stream via `vesuvius` Python library |

### 3.2 Infrastructure

- **Cluster**: NHR@FAU HPC
- **Storage**: `/home/hpc/b292dc/b292dc14/` (workspace, limited quota)
- **Shared data**: `/home/atuin/b292dc/b292dc10/Herculaneum/` (read-only)
- **GPU**: Available via SLURM scheduler
- **Python**: Use virtual environment in `venv/`

### 3.3 Key Constraint

No ink label ground truth (`*_inklabels.png`) is currently on the cluster. These must be obtained from:
- The GP repo's `all_labels/` directory
- The Vesuvius Challenge data server
- Generated from the `vesuvius` Python library

Without ink labels, training is not possible. **Inference-only experiments using pre-trained weights are the primary path.**

---

## 4. Competition Code Analysis

### 4.1 Architecture: TimeSformer

```
Input: (B, 1, Z, H, W) → B=batch, Z=num_layers, H=W=64
                          ↓
              BatchNorm3d (optional)
                          ↓
              Permute to (B, Z, 1, H, W) → "video frames"
                          ↓
         ┌─────────────────────────────────────┐
         │  TimeSformer (Small)                │
         │  ├─ dim = 512                       │
         │  ├─ image_size = 64                 │
         │  ├─ patch_size = 16  → 4×4 patches  │
         │  ├─ depth = 8 (transformer layers)  │
         │  ├─ heads = 6                       │
         │  ├─ dim_head = 64                   │
         │  ├─ attn_dropout = 0.1              │
         │  └─ ff_dropout = 0.1                │
         └─────────────────────────────────────┘
                          ↓
              Output: (B, 16) → reshape to (B, 1, 4, 4)
                          ↓
              Sigmoid → Bilinear upsample ×16 → (B, 1, 64, 64)
                          ↓
              Ink probability map (per tile)
```

**Loss**: 0.5 × DiceLoss + 0.5 × SoftBCEWithLogitsLoss(smooth=0.25)

### 4.2 Architecture: ResNet3D-101 (Secondary Model)

```
Input: (B, 1, Z, H, W) → H=W=256
                          ↓
         ┌─────────────────────────────────────┐
         │  ResNet3D-101 (Pretrained, Kinetics)│
         │  ├─ Modified conv1: 3ch → 1ch       │
         │  ├─ Forward features mode           │
         │  └─ Multi-scale feature maps        │
         └─────────────────────────────────────┘
                          ↓
              Max-pool along Z dimension
                          ↓
         ┌─────────────────────────────────────┐
         │  Decoder (FPN-style)                │
         │  ├─ Concatenate + Conv at each scale│
         │  └─ 1×1 conv → Upsample             │
         └─────────────────────────────────────┘
                          ↓
              Ink probability map (per tile)
```

**Key difference**: ResNet3D uses `in_chans=30`, `size=256`, `start_idx=15, end_idx=45`.

### 4.3 Data Augmentation (Z-axis specific)

The `fourth_augment` function performs **temporal augmentation** on Z-layers:
1. Randomly select a contiguous window of 18–26 layers (from the full 26)
2. Paste it at a random position within the channel dimension
3. Randomly zero out 0–2 layers ("temporal cutout")

This makes the model robust to Z-layer offset variations — directly relevant to our research question.

### 4.4 Layer Reversal Logic

Some segments have reversed layer ordering (ink on the "back" side). The code hardcodes a list of segment IDs that need reversal via `images[:,:,::-1]`. This is a manual per-segment tuning — one of the fragility points we should analyze.

---

## 5. Research Questions → Experiment Map

| Question | Experiment | Method | Metric |
|---|---|---|---|
| **Q1**: How are layers selected? | Code forensics | Read & annotate GP code | Documented findings |
| **Q2**: Diminishing returns of layers | **Layer-count ablation** | Inference with N={1,3,5,10,15,20,26,35} layers | Visual quality, pixel-mean intensity, structural similarity |
| **Q3**: False positive depth patterns | **Depth profile analysis** | Compare Z-intensity curves at ink vs non-ink vs false-positive loci | Profile shape metrics |
| **Q4**: Cross-ROI stability | **Cross-segment sweep** | Same config on 10+ segments | Variance in output quality |
| **+E1**: Layer-count ablation | Systematic sweep | Train/infer with varying `n_layers` | Loss, IoU if labels available |
| **+E2**: 10 failure cases | Manual inspection | Identify worst predictions, classify failure modes | Hypothesis table |
| **+E3**: Leave-one-out | Drop each layer, measure Δ | |Prediction_full - Prediction_drop_i| | Sensitivity heatmap |

---

## 6. Project Plan & Phases

```
Week 1–2:  Phase I   — Code Forensics & Environment Setup
Week 3–4:  Phase II  — Baseline Reproduction (inference with pre-trained weights)
Week 5–7:  Phase III — Z-Layer Ablation Experiments
Week 8:    Phase IV  — Failure Analysis (10 cases)
Week 9–10: Phase V   — Visualization Pipeline
Week 11–12: Phase VI — Technical Report (4–6 pages)
Week 13:   Phase VII — Final Presentation
```

---

## 7. Phase I: Code Forensics & Setup

### 7.1 Environment Setup

```bash
# Clone repos
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
git clone https://github.com/younader/Vesuvius-Grandprize-Winner.git repos/gpw
git clone https://github.com/jaredlandau/Vesuvius-Grandprize-Winner-Plus.git repos/gpw_plus

# Create/activate environment
source venv/bin/activate  # or create new one

# Core dependencies
pip install torch torchvision pytorch-lightning
pip install timesformer-pytorch
pip install segmentation-models-pytorch
pip install albumentations opencv-python-headless
pip install warmup-scheduler wandb
pip install vesuvius
pip install matplotlib seaborn tqdm

# Download pre-trained weights
# TimeSformer weights from: https://drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp
# Place in: repos/gpw/timesformer_weights.ckpt
```

### 7.2 Code Annotation Task

Annotate these files with conceptual comments:

| File | Purpose | Priority |
|---|---|---|
| `inference_timesformer.py` (GPW+) | Inference pipeline with layer control | **HIGH** |
| `train_timesformer_og.py` (GPW) | Training pipeline, data loading, Z-layer handling | **HIGH** |
| `train_timesformer_deduped.py` (GPW) | Cleaned training script | MEDIUM |
| `train_resnet3d.py` (GPW) | Alternative model for comparison | MEDIUM |

**Focus annotation areas:**
1. `read_image_mask()` — How layers are loaded, clipped (`np.clip(image,0,200)`), and stacked
2. `fourth_augment()` — Temporal augmentation strategy for Z-axis
3. `RegressionPLModel.__init__()` — TimeSformer configuration
4. `predict_fn()` — Gaussian kernel weighting for tile assembly
5. Layer reversal logic — Per-segment manual overrides

### 7.3 Key Code Forensics Findings (Pre-documented)

**Q1 Answer: How are layers selected/ordered in practice?**

1. **Training**: Layers 17–42 (26 layers) are hardcoded in `read_image_mask(start_idx=17, end_idx=43)`
2. **Inference** (original): Same defaults, layers 17–42
3. **Inference** (GP+): User-configurable via `--start` and `--num_layers` flags
4. **Ordering**: Layers are stacked in numerical order (00→64) along axis=2, then some segments are reversed (`::-1`)
5. **Clipping**: All pixel values clipped to [0, 200] — discards high-intensity outliers (voids, metal)
6. **No normalization per layer**: Zero-mean, unit-std normalization applied globally, not per-layer

---

## 8. Phase II: Baseline Reproduction

### 8.1 Inference with Pre-trained Weights

Use the GP+ script (cleaner, supports variable layers):

```bash
cd repos/gpw_plus

# Baseline: 5 layers starting at 32 (default GP+ config)
python inference_timesformer.py \
    --segment_id 20230503225234 \
    --segment_path ../../data/scroll1/segments \
    --model_path ./checkpoints/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt \
    --out_path ../../outputs/baseline \
    --start 32 \
    --num_layers 5

# Full 26-layer config (original GP setting)
python inference_timesformer.py \
    --segment_id 20230503225234 \
    --segment_path ../../data/scroll1/segments \
    --model_path ./checkpoints/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt \
    --out_path ../../outputs/baseline_26 \
    --start 17 \
    --num_layers 26
```

### 8.2 Baseline Validation Checklist

- [ ] Model loads without errors
- [ ] Inference produces non-zero output image
- [ ] Output dimensions match segment dimensions
- [ ] Output visually shows plausible papyrus structure
- [ ] Different layer configs produce visually different results

---

## 9. Phase III: Z-Layer Ablation Experiments

### 9.1 Experiment A: Layer-Count Ablation

**Goal**: Determine when adding layers stops improving predictions.

**Design**: Fix center at layer 32, expand window symmetrically.

| Config ID | Start | End | Num Layers | Window (µm) | Rationale |
|---|---|---|---|---|---|
| `N1` | 32 | 33 | 1 | 7.9 | Single surface layer |
| `N3` | 31 | 34 | 3 | 23.7 | Minimal context |
| `N5` | 30 | 35 | 5 | 39.6 | GP+ default |
| `N10` | 27 | 37 | 10 | 79.1 | Half-papyrus |
| `N15` | 25 | 40 | 15 | 118.7 | Near-full papyrus |
| `N20` | 22 | 42 | 20 | 158.2 | Full papyrus + margin |
| `N26` | 17 | 43 | 26 | 205.7 | GP original config |
| `N35` | 15 | 50 | 35 | 276.9 | Extended context |
| `N45` | 10 | 55 | 45 | 356.0 | Near-maximum |
| `N65` | 0 | 65 | 65 | 514.2 | All available layers |

**Run on**: 5–10 Scroll 1 segments (start with `20230503225234`)

**Output per config**: Prediction image + runtime measurement

### 9.2 Experiment B: Window Position Sweep

**Goal**: Test if shifting the window center matters.

| Config ID | Center | Start | End | Num Layers |
|---|---|---|---|---|
| `C25` | 25 | 20 | 30 | 10 |
| `C28` | 28 | 23 | 33 | 10 |
| `C30` | 30 | 25 | 35 | 10 |
| `C32` | 32 | 27 | 37 | 10 |
| `C35` | 35 | 30 | 40 | 10 |
| `C38` | 38 | 33 | 43 | 10 |
| `C40` | 40 | 35 | 45 | 10 |

### 9.3 Experiment C: Leave-One-Out Sensitivity

**Goal**: Identify which individual layers contribute most.

**Method**: Start with the GP 26-layer config (17–42). For each layer `i` in [17, 42]:
1. Create a 25-layer stack excluding layer `i`
2. Run inference
3. Compute `Δ_i = |Prediction_26 - Prediction_25_without_i|`
4. Aggregate `Δ_i` across segments

**Output**: Sensitivity heatmap showing each layer's importance.

### 9.4 Experiment D: Cross-Segment Stability

**Goal**: Find settings that work without per-segment tuning.

**Method**: Take 3 best configs from Experiment A, run on all 176 Scroll 1 segments. Measure:
- Output mean intensity
- Output standard deviation
- Percentage of non-zero pixels
- Runtime

**Stability metric**: `coefficient_of_variation = std(metric) / mean(metric)` across segments.

### 9.5 Automation Script Structure

```python
# experiments/run_ablation.py
import itertools, subprocess, time, json

CONFIGS = {
    "N1":  {"start": 32, "num_layers": 1},
    "N3":  {"start": 31, "num_layers": 3},
    "N5":  {"start": 30, "num_layers": 5},
    "N10": {"start": 27, "num_layers": 10},
    "N15": {"start": 25, "num_layers": 15},
    "N20": {"start": 22, "num_layers": 20},
    "N26": {"start": 17, "num_layers": 26},
    "N35": {"start": 15, "num_layers": 35},
}

SEGMENTS = ["20230503225234", "20230702185753", ...]  # 5-10 segments

results = []
for seg in SEGMENTS:
    for name, cfg in CONFIGS.items():
        t0 = time.time()
        # Run inference
        subprocess.run([...])
        elapsed = time.time() - t0
        results.append({"segment": seg, "config": name, "time_s": elapsed})

# Save results
with open("outputs/ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)
```

---

## 10. Phase IV: Failure Analysis

### 10.1 Protocol for 10 Failure Cases

1. **Select segments**: Run baseline inference on all 176 Scroll 1 segments
2. **Rank by quality**: Visual inspection or automated metric (e.g., mean prediction intensity, entropy)
3. **Pick bottom 10**: Segments with worst/noisiest predictions
4. **Analyze each case**:

| Case | Segment ID | Failure Mode | Observed Pattern | Hypothesis |
|---|---|---|---|---|
| 1 | TBD | e.g., All-black output | No signal in layers 17–42 | Surface mis-segmented; ink at different depth |
| 2 | TBD | e.g., Heavy noise/artifacts | High-intensity speckles | Metal inclusions or air bubbles in papyrus |
| ... | ... | ... | ... | ... |

### 10.2 Failure Categories to Look For

1. **Surface offset**: Segmentation surface doesn't align with true papyrus → ink not in expected layers
2. **Metal contamination**: High-density inclusions create false positives
3. **Cross-layer bleed**: Adjacent papyrus sheets leak signal into the layer window
4. **Low contrast**: Ink signal too weak to distinguish from papyrus
5. **Reversed layers**: Segment needs reversal but isn't in the hardcoded list (or vice versa)
6. **Edge artifacts**: Segment mask doesn't fully cover valid area
7. **JPEG compression** (Scroll 5 only): Lossy compression destroys subtle ink signal

---

## 11. Phase V: Visualization Pipeline

### 11.1 Required Visualizations

| # | Visualization | Purpose | Tool |
|---|---|---|---|
| V1 | Z-depth intensity profile | Show how voxel intensity varies across layers at specific (x,y) points | Matplotlib line plot |
| V2 | Layer-count vs. quality curve | Main ablation result | Line plot with error bars |
| V3 | Layer-count vs. runtime curve | Performance tradeoff | Dual-axis plot |
| V4 | Leave-one-out sensitivity heatmap | Which layers matter most | Seaborn heatmap |
| V5 | Side-by-side predictions (N=1,5,10,26) | Visual comparison | Image grid |
| V6 | Cross-segment stability box plots | Variance across segments | Box plot |
| V7 | False positive depth profiles | Compare ink vs FP intensity curves | Overlay line plot |
| V8 | Failure case gallery | 10 failure cases with annotations | Image grid + text |

### 11.2 Key Visualization: Z-Depth Profile

```python
# viz/depth_profile.py
import numpy as np, matplotlib.pyplot as plt, cv2

def plot_depth_profile(segment_path, points, layer_range=(0, 65)):
    """Plot intensity across Z-layers at specified (x,y) points."""
    profiles = {f"({x},{y})": [] for x, y in points}

    for z in range(*layer_range):
        layer = cv2.imread(f"{segment_path}/layers/{z:02}.tif", 0)
        for x, y in points:
            profiles[f"({x},{y})"].append(layer[y, x])

    fig, ax = plt.subplots(figsize=(10, 5))
    for label, values in profiles.items():
        ax.plot(range(*layer_range), values, label=label)

    ax.axvline(32, color='red', linestyle='--', label='Surface (L32)')
    ax.axvspan(23, 41, alpha=0.1, color='green', label='Papyrus body')
    ax.axvspan(30, 35, alpha=0.2, color='blue', label='Expected ink zone')

    ax.set_xlabel('Z-Layer Index')
    ax.set_ylabel('Pixel Intensity (0–255)')
    ax.set_title('Z-Depth Intensity Profile')
    ax.legend()
    plt.tight_layout()
    return fig
```

---

## 12. Phase VI: Technical Report

### 12.1 Report Structure (4–6 pages)

```
Title: Depth/Z Sampling for Ink Detection in Herculaneum Papyri

Abstract (0.25 page)

1. Introduction (0.5 page)
   - Herculaneum scrolls context
   - Vesuvius Challenge and ink detection
   - The Z-layer selection problem

2. Background & Related Work (0.5 page)
   - CT scanning and virtual unwrapping pipeline
   - Z-layer generation: PPM + surface normal sampling
   - Grand Prize solution overview

3. Methodology (1 page)
   - Model architecture (TimeSformer)
   - Z-layer parameterization: start, end, count, stride
   - Experiment design matrix
   - Evaluation methodology

4. Experiments & Results (1.5–2 pages)
   - Layer-count ablation curves
   - Window position sensitivity
   - Leave-one-out analysis
   - Cross-segment stability
   - Runtime analysis

5. Failure Analysis (0.5 page)
   - 10 failure case taxonomy
   - Depth pattern differences: true ink vs false positive

6. Recommended Settings (0.5 page)
   - Optimal layer count and window
   - Per-segment vs global tuning guidance
   - Runtime-quality Pareto curve

7. Limitations & Future Work (0.25 page)

References
```

---

## 13. Phase VII: Presentation

### 13.1 Structure (~20 min)

1. **Context** (3 min): Herculaneum, Vesuvius Challenge, what Z-layers are
2. **The Problem** (2 min): Why layer selection matters, what competition code does
3. **Live Code Walkthrough** (5 min): Show annotated GP code, explain key functions
4. **Ablation Results** (5 min): Show curves, heatmaps, comparisons
5. **Failure Analysis** (3 min): Gallery of failure cases + hypotheses
6. **Recommendations** (2 min): Optimal settings, Pareto frontier

### 13.2 Key Demos

- Load a segment, show all 65 layers as an animation
- Run inference live with different layer counts, show side-by-side
- Show depth profiles at ink vs non-ink points

---

## 14. Initial Assumptions

These assumptions should be stated and tested:

| # | Assumption | Basis | How to Validate |
|---|---|---|---|
| A1 | Layer 32 is the true papyrus surface | PPM-based segmentation centers at layer 32 | Check if intensity peak aligns with L32 |
| A2 | Ink signal is strongest at layers 30–35 | Physics: ink sits on surface | Depth profile analysis |
| A3 | Pre-trained weights generalize to unseen segments | GP model was trained on scroll fragments | Test on 176 segments |
| A4 | TimeSformer handles variable input lengths | Architecture uses attention, not fixed CNN kernels | Test with N=1,3,5,10,26 |
| A5 | More layers = better up to a point | Intuition: more context helps, then noise dominates | Ablation curve shape |
| A6 | The [0, 200] intensity clip is appropriate | Competition code uses this universally | Test with/without clipping |
| A7 | Layer ordering (reversal) affects predictions significantly | Code has hardcoded reversal list | Test reversed vs non-reversed |
| A8 | Scroll 1 TIF and Scroll 5 JPG are comparable | Different compression formats | Cross-scroll comparison |

---

## 15. Experiment Design Details

### 15.1 How to Design Z-Sampling Experiments

**Independent variables:**
- Number of layers (`n_layers`): 1, 3, 5, 10, 15, 20, 26, 35, 45, 65
- Window center (`center`): 25, 28, 30, 32, 35, 38, 40
- Stride (every Nth layer): 1, 2, 3
- Reversal flag: True/False

**Dependent variables (measured):**
- Prediction image (qualitative)
- Mean prediction intensity (quantitative proxy for "how much ink detected")
- Prediction entropy (quantitative proxy for "how confident")
- Runtime (seconds)
- Memory usage (GB)

**Controls:**
- Same pre-trained model weights for all experiments
- Same segment(s) for direct comparison
- Same hardware (GPU type, batch size)

### 15.2 Statistical Validity

- Run each config on ≥5 segments for variance estimation
- Report mean ± std for all metrics
- Use paired comparisons (same segment, different config) to control for segment difficulty

### 15.3 Experiment Execution via SLURM

```bash
#!/bin/bash
#SBATCH --job-name=z-ablation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --mem=32G
#SBATCH --output=logs/ablation_%A_%a.out
#SBATCH --array=0-7  # one per config

CONFIGS=("N1" "N3" "N5" "N10" "N15" "N20" "N26" "N35")
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

source /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/venv/bin/activate
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

python experiments/run_single_config.py --config $CONFIG
```

---

## 16. Pre-Processing Pipeline

### 16.1 Existing Pre-Processing (in GP code)

The competition code applies these steps:

1. **Load**: `cv2.imread(layer_path, 0)` — loads as 8-bit grayscale
2. **Pad**: Pad to nearest multiple of 256 (or `tile_size`)
3. **Clip**: `np.clip(image, 0, 200)` — suppress high-intensity outliers
4. **Stack**: `np.stack(images, axis=2)` — create (H, W, Z) array
5. **Reverse** (conditional): Flip Z-axis for specific segments
6. **Tile**: Extract 64×64 patches with stride
7. **Augment** (training only): Resize, flip, brightness, noise, temporal crop/cutout
8. **Normalize**: Zero-mean, unit-variance per channel

### 16.2 Additional Pre-Processing for This Project

| Step | What | Why | Code |
|---|---|---|---|
| Layer statistics | Compute mean/std per layer across segments | Understand intensity distribution | `np.mean(layer)`, `np.std(layer)` |
| Format check | Verify TIF vs JPG consistency | Scroll 1 = TIF (lossless), Scroll 5 = JPG (lossy) | Check file extensions |
| Mask validation | Ensure mask covers non-zero image area | Prevent processing empty regions | `np.sum(mask > 0) / mask.size` |
| Missing layer detection | Check for gaps in layer sequences | Some segments might have incomplete layers | `os.path.exists()` loop |

### 16.3 No Additional Pre-Processing Needed

The pre-existing Z-layer files are already:
- Sampled from the 3D volume along surface normals (via PPM)
- Aligned across layers (same coordinate system)
- Sized consistently per segment

**You do NOT need to**: re-segment, re-sample, or re-generate layers. Work with what's on disk.

---

## 17. Models: Selection & Justification

### 17.1 Two Models Selected

| Model | Architecture | Why Selected |
|---|---|---|
| **TimeSformer** | Vision Transformer with divided space-time attention | GP canonical model; treats Z-layers as temporal frames; handles variable layer counts natively; pre-trained weights available |
| **ResNet3D-101** | 3D ResNet with FPN decoder | GP secondary model; 3D convolutions naturally process volumetric data; pretrained on Kinetics; provides architectural diversity for comparison |

### 17.2 Why These Two

1. **TimeSformer is essential** — it's the GP winner's primary model and has the most direct connection to the Z-layer question (layers = frames)
2. **ResNet3D provides contrast** — different inductive bias (local 3D convolutions vs global attention), different default configs (`in_chans=30` vs 26), different resolution (`256×256` vs `64×64`)
3. Both have **pre-trained weights available**
4. Both are **implemented in the GP repo** — no new architecture work needed
5. Comparing two models shows whether Z-layer findings are **architecture-dependent or universal**

### 17.3 What NOT to Use

- I3D (Inception-I3D): More complex, less documented in GP code, similar to ResNet3D in behavior
- U-Net variants: 2D architectures that don't naturally handle multi-layer input
- Custom architectures: Out of scope; the goal is to study Z-layers, not invent models

---

## 18. Metrics & Evaluation

### 18.1 Without Ground Truth Labels (Primary Path)

Since ink labels may not be available:

| Metric | What It Measures | How to Compute |
|---|---|---|
| **Mean prediction intensity** | How much "ink" the model detects | `np.mean(pred_image)` |
| **Prediction coverage** | Fraction of area predicted as ink (>threshold) | `np.mean(pred > 0.5)` |
| **SSIM between configs** | Similarity of predictions across layer configs | `skimage.metrics.structural_similarity()` |
| **Prediction entropy** | Model confidence | `-p*log(p) - (1-p)*log(1-p)` |
| **Runtime** | Computational cost | Wall-clock time per segment |
| **Visual quality** | Subjective readability of text | Human evaluation |

### 18.2 With Ground Truth Labels (If Available)

| Metric | Formula |
|---|---|
| **Dice coefficient** | 2|P∩G| / (|P|+|G|) |
| **IoU** | |P∩G| / |P∪G| |
| **Precision** | TP / (TP+FP) |
| **Recall** | TP / (TP+FN) |
| **F1** | 2 × Precision × Recall / (Precision + Recall) |

### 18.3 Key Plots to Generate

1. **N_layers vs Metric** curve (the main ablation result)
2. **Runtime vs Metric** Pareto frontier
3. **Layer sensitivity heatmap** (leave-one-out)
4. **Cross-segment metric distribution** (box plots)

---

## 19. Risk Mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| No ink labels on cluster | Cannot train, cannot compute IoU | Use pre-trained weights + proxy metrics; download labels from GP repo |
| Pre-trained weights don't load | No baseline | Test weight loading early; fall back to random initialization for comparison |
| GPU quota insufficient | Cannot run experiments | Use small batch sizes; queue jobs off-peak; prioritize high-value configs |
| Model doesn't handle variable layers | Core assumption broken | Test immediately in Phase II; worst case, pad/interpolate to fixed size |
| Results don't show clear trends | Weak conclusions | Increase number of segments & configs; use statistical tests |
| Scroll 5 JPG quality too low | Cross-scroll comparison invalid | Acknowledge in report; focus on Scroll 1 TIF data |

---

## 20. Appendix: Key File Paths & Commands

### 20.1 Data Paths

```
# Segment layers (Scroll 1, TIF)
data/scroll1/segments/<SEGMENT_ID>/layers/00.tif ... 64.tif

# Segment layers (Scroll 5, JPG)
data/scroll5/segments/<SEGMENT_ID>/layers/00.jpg ... 64.jpg

# Segment masks
data/scroll1/segments/<SEGMENT_ID>/<SEGMENT_ID>_mask.png

# Segment metadata
data/scroll1/segments/<SEGMENT_ID>/meta.json
```

### 20.2 Available Segments

```bash
# List Scroll 1 segments with layers
ls data/scroll1/segments/ | head -20

# Count segments with complete layers
for d in data/scroll1/segments/*/layers/; do
    count=$(ls "$d"*.tif 2>/dev/null | wc -l)
    [[ $count -eq 65 ]] && echo "$(dirname "$d" | xargs basename): $count layers"
done | wc -l
```

### 20.3 Useful Commands

```bash
# Quick check: load and display a layer
python -c "
import cv2; import matplotlib.pyplot as plt
img = cv2.imread('data/scroll1/segments/20230503225234/layers/32.tif', 0)
print(f'Shape: {img.shape}, dtype: {img.dtype}, range: [{img.min()}, {img.max()}]')
plt.imsave('test_layer32.png', img, cmap='gray')
"

# Install vesuvius for streaming missing data
pip install vesuvius

# Run inference (GP+ repo)
python repos/gpw_plus/inference_timesformer.py \
    --segment_id <ID> \
    --segment_path data/scroll1/segments \
    --model_path <weights.ckpt> \
    --out_path outputs/ \
    --start 32 --num_layers 5
```

### 20.4 Project Directory Layout (Target)

```
herculaneum_Z_layer_ink_detection/
├── data/                          # Symlinks to scroll data (existing)
├── docs/                          # This documentation
│   └── PROJECT_IMPLEMENTATION_GUIDE.md
├── repos/                         # Cloned competition code (annotated)
│   ├── gpw/                       # Vesuvius-Grandprize-Winner
│   └── gpw_plus/                  # Vesuvius-Grandprize-Winner-Plus
├── experiments/                   # Experiment scripts
│   ├── run_ablation.py            # Layer-count ablation
│   ├── run_position_sweep.py      # Window position sweep
│   ├── run_leave_one_out.py       # Leave-one-out sensitivity
│   └── run_cross_segment.py       # Cross-segment stability
├── viz/                           # Visualization scripts
│   ├── depth_profile.py
│   ├── ablation_curves.py
│   ├── sensitivity_heatmap.py
│   └── failure_gallery.py
├── outputs/                       # Experiment results
│   ├── predictions/               # Inference outputs per config
│   ├── metrics/                   # Computed metrics (JSON/CSV)
│   ├── plots/                     # Generated figures
│   └── failure_analysis/          # Failure case documentation
├── slurm/                         # SLURM job scripts
├── report/                        # LaTeX source for technical report
├── presentation/                  # Presentation materials
├── helper/                        # Existing instruction files
├── reference/                     # Reference repo (TROGS)
└── venv/                          # Python virtual environment
```

---

*Document generated: April 7, 2026*
*For project: Herculaneum Papyri — Depth/Z Sampling for Ink Detection*
*Workspace: `/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/`*

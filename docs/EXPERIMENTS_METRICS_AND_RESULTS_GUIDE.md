# Experiments, Metrics & Results Guide
## Depth/Z Sampling for Ink Detection — Herculaneum Papyri

> **Scope**: This document covers every metric that is computed, what each means physically, what qualitative and quantitative questions each experiment answers, how to interpret results critically, and how to prepare for final training and evaluation.

---

## Table of Contents

1. [What Artifacts Are Collected Per Run](#1-what-artifacts-are-collected-per-run)
2. [Every Metric — Definition, Formula, Physical Meaning, Critical Interpretation](#2-every-metric--definition-formula-physical-meaning-critical-interpretation)
3. [Deep-Dive Questions and How They Are Answered](#3-deep-dive-questions-and-how-they-are-answered)
4. [Experiment A — Layer-Count Ablation (Quantitative + Qualitative)](#4-experiment-a--layer-count-ablation)
5. [Experiment B — Window Position Sweep](#5-experiment-b--window-position-sweep)
6. [Experiment C — Leave-One-Out / Drop-One-Layer Sensitivity](#6-experiment-c--leave-one-out--drop-one-layer-sensitivity)
7. [Experiment D — Cross-Segment Stability](#7-experiment-d--cross-segment-stability)
8. [Experiment E — 10 Failure Case Analysis](#8-experiment-e--10-failure-case-analysis)
9. [Full Training + Validation Run Preparation](#9-full-training--validation-run-preparation)
10. [Final Training Configuration and Epoch Selection](#10-final-training-configuration-and-epoch-selection)
11. [Complete Results Collection Checklist](#11-complete-results-collection-checklist)

---

## 1. What Artifacts Are Collected Per Experiment Run

Every experiment produces two categories of artifacts: **raw outputs** (saved to disk automatically) and **derived metrics** (computed during evaluation).

### 1.1 Raw Output Artifacts

| Artifact | File format | Location | Purpose |
|---|---|---|---|
| **Prediction image** | `.png`, uint8, 0–255 | `outputs/<exp_dir>/predictions/<seg_id>_s<start>_n<N>.png` | Visual inspection; grey value = ink probability × 255 |
| **Best model checkpoint** | `.pt` (PyTorch state dict) | `outputs/experiments/run_*/best_model.pt` | Reproducibility; the model that produced the best val F0.5 |
| **Full resume checkpoint** | `.pt` (full training state) | `checkpoints/resume_timesformer.pt` | Auto-resume after job kill; includes optimizer + scheduler state |
| **Training log** | `.csv` | `outputs/experiments/run_*/training_log.csv` | Epoch-by-epoch loss and metric history |
| **Metrics JSON** | `.json` | `outputs/<exp_dir>/metrics.json` | Machine-readable per-segment and summary metrics |
| **Sensitivity heatmap** | `.png` | `outputs/exp_c_*/sensitivity_heatmap.png` | Visual summary of per-layer contribution |
| **Ablation curve** | `.png` | `outputs/exp_a_*/ablation_*.png` | Quality-vs-N plot |
| **Pareto frontier** | `.png` | `outputs/exp_a_*/pareto_quality_vs_cost.png` | Quality-vs-runtime tradeoff |
| **Position sweep plot** | `.png` | `outputs/exp_b_*/position_sweep_*.png` | Ink signal peak across Z-axis |
| **Failure analysis JSON** | `.json` | `outputs/exp_e_*/failure_analysis.json` | Classified failure types and evidence |
| **Visualizations** | `.png` | `outputs/experiments/run_*/visualizations/` | Overlay of prediction on surface texture |

### 1.2 How to Collect All Artifacts After Any Run

```bash
# Gather all JSON metrics from an experiment
find ./outputs/exp_a_ablation_gpu/ -name "*.json" | xargs cat | python -m json.tool

# Gather all prediction PNGs
find ./outputs/ -name "*.png" -path "*/predictions/*" | sort

# Collect training history from all runs
find ./outputs/experiments/ -name "training_log.csv" | xargs head -1

# Check what metrics exist in a summary JSON
python -c "
import json, glob
for f in glob.glob('./outputs/**/*.json', recursive=True):
    d = json.load(open(f))
    if isinstance(d, list) and len(d) > 0:
        print(f, list(d[0].keys()))
"
```

---

## 2. Every Metric — Definition, Formula, Physical Meaning, Critical Interpretation

This section is the intellectual core. Each metric is explained not just as a formula but as a claim about what the model *understands* about the scroll.

---

### 2.1 F0.5 Score (Primary Competition Metric)

**Formula:**

$$F_{0.5} = \frac{(1 + 0.5^2) \cdot \text{Precision} \cdot \text{Recall}}{0.5^2 \cdot \text{Precision} + \text{Recall}}$$

**Range:** 0.0 (worst) → 1.0 (perfect)

**Physical meaning:** At the Vesuvius Challenge, a *false positive* (predicting ink where there is none) is considered worse than a false negative (missing ink). The β=0.5 in F-beta weights precision at 4× the weight of recall. In practice: if you flood the output with high-confidence predictions, your F0.5 score collapses because precision crashes, even if recall is high.

**Why this matters for Z-layer research:** A weak Z-layer window (wrong start, too few layers) tends to produce diffuse, uncertain predictions. The model guesses "maybe ink" everywhere slightly, which increases false positives, destroys precision, and collapses F0.5 — even if Dice looks mediocre-but-stable. This is why F0.5 is a sharper discriminator for Z-layer selection experiments than Dice.

**Critical interpretation:**
- F0.5 > 0.6: model is likely capturing real ink structure
- F0.5 0.3–0.6: model is detecting something but with significant confusion
- F0.5 < 0.2: model is essentially guessing or producing noisy blobs
- Large F0.5 variance across segments at the same N: the window is unstable — some segments have ink at a different depth

**Code location:** `utils/metrics.py → fbeta_score()`

---

### 2.2 Dice Score (Overlap Metric)

**Formula:**

$$\text{Dice} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$

**Range:** 0.0 → 1.0

**Physical meaning:** The harmonic mean of precision and recall. Symmetric — it treats false positives and false negatives equally. In contrast to F0.5, Dice does not penalize false positives more harshly.

**Critical interpretation:** Use Dice *alongside* F0.5, not instead of it. If Dice is much higher than F0.5, the model is recall-biased (over-detecting). If Dice ≈ F0.5, the model is precision-balanced. For ink detection in ancient scrolls: over-detection (high recall, low precision) is scientifically damaging because it suggests structure that isn't ink.

---

### 2.3 Precision and Recall

**Precision** = What fraction of predicted ink pixels are actually ink?

$$\text{Precision} = \frac{TP}{TP + FP}$$

**Recall** = What fraction of actual ink pixels were found?

$$\text{Recall} = \frac{TP}{TP + FN}$$

**For Z-layer research:**
- Low precision + high recall → the chosen Z-window is too wide, capturing too many CT-brightness signals from non-ink structures (cracks, voids, metal)
- High precision + low recall → the Z-window is too narrow, only catching the strongest ink signal and missing diffuse ink regions
- Both high → ideal window

The precision/recall tradeoff as a function of N (layer count) and start position is one of the primary results tables in your final report.

---

### 2.4 Mean Prediction Intensity (Proxy Metric)

**Formula:** Mean of all pixel values in the prediction image (float, 0–1).

**When used:** When no ink labels are available (self-supervised mode). Used as a proxy for "how much ink is the model detecting."

**Critical interpretation — why this is a weak proxy:** Mean intensity tells you how *active* the model is, not whether it is *correct*. A segment with large metal artifacts can give a higher mean intensity than a segment with genuine ink. Track it as a sanity check, but never report it as a quality metric without also examining the actual prediction image visually.

**Useful for:** Comparing the *same* model on the *same* segment with different Z-window settings (Exp B, position sweep). A bump in mean intensity as start position moves to layers 30–34 is consistent with the ink signal strengthening — but only if it peaks and then falls again (a plateau or monotone rise means contamination).

---

### 2.5 Prediction Coverage (Proxy Metric)

**Formula:** Fraction of pixels with value > threshold (default 0.4).

**Physical meaning:** Percentage of the papyrus surface the model claims has ink.

**Critical interpretation:** Real ink occupies perhaps 5–20% of a typical segment by area. If coverage is > 40%, the model is over-detecting massively. If coverage is < 1%, either the model is under-detecting or no ink is present. Compare coverage between Z-window settings: a coverage spike at a particular start position is evidence that the model has found a more informative depth.

**Warning:** Coverage can be misleadingly stable. A model that predicts a constant 0.41 everywhere will have 100% coverage but zero discriminative power. Always look at std_intensity alongside coverage.

---

### 2.6 Standard Deviation of Prediction Intensity

**Formula:** `np.std(prediction)`

**Physical meaning:** How *confident* is the model? A high-contrast model confidently says "ink here, no ink there" (high std). A confused model smears probability uniformly (low std).

**For Z-layer research:** As you add more layers (Exp A), std_intensity should increase up to an optimal N, then plateau or slightly decrease (if extra layers add noise). The optimal N is loosely defined as the elbow point where std_intensity stops growing. This is a sharper signal than mean_intensity for determining when more layers stop helping.

**Critical insight:** std_intensity is the *most reliable unsupervised quality signal* in this project. It does not require labels and directly measures model confidence. Plot it vs. N (Exp A) and vs. start position (Exp B). The two experiments together triangulate the optimal window.

---

### 2.7 SSIM vs. Baseline (Structural Similarity Index)

**Formula:** SSIM between prediction at config X and prediction at baseline config (N=5, start=30).

$$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

**Range:** –1.0 to 1.0 (in practice 0.0–1.0 for non-negative images).

**Physical meaning:** How structurally similar is a new prediction to the baseline? SSIM = 1.0 means identical. SSIM = 0.3 means dramatically different structure.

**For Z-layer research:** SSIM vs. baseline answers: *"How much does this configuration change the model's behavior?"* A very different N or start position should produce low SSIM. If SSIM stays high as you change N, the layers you're adding or removing carry redundant information. If SSIM drops sharply, the new layers contain genuinely different signal.

**Code location:** `utils/metrics.py → ssim_vs_baseline()`

---

### 2.8 Inference Runtime (Seconds)

**Formula:** Wall-clock time for full-segment inference.

**Scales as:** ~O(N_tiles × N_layers). Doubling N doubles forward pass cost for UNet2D (channels), and roughly doubles it for TimeSformer (frames).

**For Z-layer research:** Used in the Pareto frontier plot (Exp A). The optimal N balances F0.5 (quality) against runtime. A practical cutoff: if adding +2 layers improves F0.5 by < 0.01 but increases runtime by 20%, that N is not worth it in production.

---

### 2.9 Leave-One-Out Sensitivity Score (|ΔPrediction|)

**Formula:** Mean absolute pixel difference between full-input prediction and prediction with layer *k* zeroed out.

$$\text{Sensitivity}_k = \frac{1}{H \cdot W} \sum_{i,j} |P_{\text{full}}(i,j) - P_{\text{mask}_k}(i,j)|$$

**Physical meaning:** How much does removing layer *k* change the prediction? High sensitivity = that layer is load-bearing. Low sensitivity = that layer is redundant (carries no unique signal).

**Critical interpretation:** This is the most *mechanistically informative* metric in the entire project. It directly answers: *"Which specific depth slice does the model rely on?"* Cross-reference the sensitive layers against the scroll's physical structure:
- Sensitivity peaks at layers 30–34 → model is reading the papyrus surface (expected)
- Sensitivity peaks at layers 0-5 or 60–64 → model is relying on noise or edge effects (bad)
- Sensitivity flat across all layers → model has learned a shortcut, not depth-specific features (bad)

**Code location:** `experiments/run_leave_one_out.py → run_experiment_c()`

---

### 2.10 Coefficient of Variation (Cross-Segment Stability)

**Formula:**

$$CV = \frac{\sigma(\text{mean\_intensity})}{\mu(\text{mean\_intensity})}$$

where the mean and std are computed across all segments at a fixed Z-config.

**Physical meaning:** How stable is the model's behavior across different segments? Low CV (< 0.2) = the config is robust. High CV (> 0.5) = some segments are very different from others.

**Critical interpretation:** A high CV is the most important warning signal in this project. It means the chosen Z-window is *not universally applicable* — some segments have ink at a different depth, or have artifacts that confuse the window. High CV directly motivates the failure analysis (Exp E) and is a key finding for the paper.

---

## 3. Deep-Dive Questions and How They Are Answered

### Q1: How are layers selected and ordered in practice?

**Mechanism (from dataset.py and the PPM pipeline):**
1. The segment PPM file maps each 2D pixel to its 3D (X,Y,Z) coordinate and surface normal
2. Volume Cartographer samples along the surface normal at integer offsets: −32 to +32 voxels
3. Layer 0 = 32 voxels *below* the surface; layer 32 = at the surface; layer 64 = 32 voxels *above*
4. For a subset of segments flagged as `REVERSED_SEGMENTS` (defined in `utils/dataset.py`), the stack is flipped — a detail inherited from GP training code for segments with inverted surface normals

**For training**, the Z-window is defined by `zlayer.start` and `zlayer.num_layers` in the config. These are sliced directly from the available 65-layer stack. Example: `start=30, num_layers=5` uses layers 30, 31, 32, 33, 34 (straddling the surface).

**Self-supervised mode ordering note:** In self-supervised mode, the center layer (index `start + num_layers//2`) is removed from the input and used as the reconstruction target. The model sees N−1 layers and must predict the removed center — forcing it to learn depth context.

**Qualitative result to report:** Show a diagram of the 65-layer stack, mark the papyrus surface at layer 32, mark the ink-rich zone (est. layers 30–35), and show which subwindow each experiment configuration covers.

---

### Q2: When does adding layers stop improving predictions?

**Experiment:** A (Layer-Count Ablation)

**Quantitative signal:** Track F0.5, Dice, and std_intensity as N increases from 3 → 5 → 7 → 11 (→ 26 for GP config).

**Expected behavior (hypothesis):**
- N=3: model has only center+1 context. Predictions are noisy. Low std, low F0.5.
- N=5: first good window. Captures surface ±2 layers. Reasonable F0.5.
- N=7: meaningful gain. Captures surface ±3 layers, enough context for letter strokes.
- N=11: diminishing returns begin. Extra layers below/above the papyrus body add CT-scan noise.
- N=26 (GP setting): marginal gain over N=11 with 2.6× more computation.

**Practical rule derivation (for paper):** The elbow point in the F0.5-vs-N curve gives the recommended N. If the elbow is at N=7, report "7 layers is the recommended minimum; beyond 11 gives < 2% additional F0.5 at 2× the cost."

**Pareto plot interpretation:** Plot N on x-axis (proxy for runtime), F0.5 on y-axis. Any point not on the Pareto frontier is dominated — never recommend it.

---

### Q3: Which depth patterns correlate with false positives vs. true ink?

**Experiment:** C (Leave-One-Out) + E (Failure Analysis) combined

**How to answer it:**
1. From Exp C: identify which layers are most sensitive (load-bearing) for CORRECT predictions
2. From Exp E: identify failure cases where predictions are high but GT is empty (false positive segments)
3. Sample the depth profile (pixel intensity across all 65 layers) at: (a) a true-ink pixel, (b) a false-positive pixel, (c) a true-background pixel

**Expected depth signatures:**
| Region type | Expected depth profile |
|---|---|
| True ink | Sharp peak at layers 31–33 (surface), drops steeply on both sides |
| False positive (void/crack) | Broad valley (low intensity hole) — model misreads low-intensity structure as ink |
| False positive (metal) | Very high intensity across many layers (≥10) |
| True background (papyrus) | Moderate, plateau-like intensity across layers 25–42 |

**Qualitative deliverable:** Show side-by-side depth profile plots for each of the four categories above. This is a compelling figure for the paper — it visually explains why certain configurations produce false positives.

---

### Q4: Which settings are stable across ROIs without manual tuning?

**Experiment:** D (Cross-Segment Stability)

**Quantitative answer:** CV of mean_intensity across all 13 HPC segments. Additionally, compute F0.5 and Dice for the 3 held-out test segments that have labels.

**Expected finding:** start=30, N=5 (surface-straddling window) will be the most stable setting. Windows shifted significantly away from the surface (start=24 or start=36) will show high CV because their performance is more segment-dependent.

**Qualitative result:** A bar chart of mean_intensity per segment with error bars (or sorted from best to worst). Highlight outlier segments. These outliers are the 10 failure cases analyzed in Exp E.

---

## 4. Experiment A — Layer-Count Ablation

### What it does

Trains a fresh model for each N ∈ {3, 5, 7, 11} with the Z-window centered at layer 32 (the surface). For each N, runs inference on test segments and computes all metrics.

**Self-supervised vs supervised:**
- With `labels_dir=null`: each N trains a center-layer reconstruction model. Quality measured by std_intensity, coverage, SSIM vs. baseline.
- With `labels_dir=./data/scroll1/pseudo_labels`: trains with ink supervision. F0.5, Dice, precision, recall all available.

### Commands

```bash
# Supervised ablation (recommended — labels available)
python experiments/run_ablation.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    --segments 20230503225234 20230504094316 20230505093556 \
    --layer_counts 3 5 7 11 \
    --train_epochs 30 \
    --out_base ./outputs/exp_a_ablation_supervised

# Self-supervised ablation (no labels needed — uses all 13 segments)
python experiments/run_ablation.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    --segments 20230503225234 20230522181603 20230531121653 20230620230619 \
    --layer_counts 3 5 7 11 \
    --train_epochs 30 \
    --out_base ./outputs/exp_a_ablation_selfsup
```

### Result table to build

| N layers | Input channels | Start layer | F0.5 (mean) | Dice (mean) | std_intensity | Coverage@0.4 | Runtime (s) | SSIM vs N=5 |
|---|---|---|---|---|---|---|---|---|
| 3 | 2 (SS) / 3 (sup) | 31 | — | — | — | — | — | — |
| 5 | 4 (SS) / 5 (sup) | 30 | **baseline** | — | — | — | — | 1.00 |
| 7 | 6 (SS) / 7 (sup) | 29 | — | — | — | — | — | — |
| 11 | 10 (SS) / 11 (sup) | 27 | — | — | — | — | — | — |

Fill this after running. The **recommended N** = elbow point of F0.5 column.

### Plots generated automatically
- `ablation_mean_intensity_mean.png` — N vs mean intensity
- `ablation_coverage_04_mean.png` — N vs coverage
- `ablation_std_intensity_mean.png` — N vs std (the most important)
- `pareto_quality_vs_cost.png` — runtime vs std intensity

---

## 5. Experiment B — Window Position Sweep

### What it does

Fixes N=5 layers, sweeps start position from 24 to 38 in steps of 2. Uses a pre-trained model (does not retrain). Answers: *at which depth does the model see the most ink signal?*

### Command

```bash
python experiments/run_position_sweep.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./checkpoints/resume_timesformer.pt \
    --segments 20230503225234 20230504094316 20230505093556 \
    --start_positions 24 26 28 30 32 34 36 38 \
    --num_layers 5 \
    --out_base ./outputs/exp_b_position_sweep_supervised
```

### Result table to build

| Start pos | Layers used | F0.5 | Dice | mean_intensity | Coverage | SSIM vs s30 | Runtime (s) |
|---|---|---|---|---|---|---|---|
| 24 | 24–28 | — | — | — | — | — | — |
| 26 | 26–30 | — | — | — | — | — | — |
| 28 | 28–32 | — | — | — | — | — | — |
| **30** | **30–34** | — | — | — | — | **1.00** | — |
| 32 | 32–36 | — | — | — | — | — | — |
| 34 | 34–38 | — | — | — | — | — | — |
| 36 | 36–40 | — | — | — | — | — | — |
| 38 | 38–42 | — | — | — | — | — | — |

**Expected finding:** F0.5 and std_intensity peak around start=28–32 (window straddling the surface center). This is the quantitative justification for the default start=30 in the config.

**Critical check:** If the peak is shifted (e.g., peaks at start=34 for some segments), it means the segmentation surface estimate is consistently offset for those segments — a property of the segment, not of ink depth.

---

## 6. Experiment C — Leave-One-Out / Drop-One-Layer Sensitivity

### What it does

Takes a trained model (N=5, start=30). For each input layer (0 to 4 in the window), zeroes it out and runs inference. Measures `|ΔPrediction|` — the mean absolute change in prediction caused by removing each layer.

### Command (for 3 segments)

```bash
for SEG in 20230503225234 20230504094316 20230505093556; do
    python experiments/run_leave_one_out.py \
        configs/config.yaml configs/models/model_timesformer.yaml \
        device=cuda \
        data.scroll1_segments=./data_hpc/scroll1/segments \
        data.labels_dir=./data/scroll1/pseudo_labels \
        resume=./checkpoints/resume_timesformer.pt \
        --segment $SEG \
        --baseline_start 30 --baseline_n 5 \
        --out_base ./outputs/exp_c_supervised_${SEG}
done
```

### Result table to build

| Layer index | Absolute layer (start=30) | Mean |ΔPred| seg_A | Mean |ΔPred| seg_B | Mean |ΔPred| seg_C | Average rank |
|---|---|---|---|---|---|---|
| 0 | Layer 30 | — | — | — | — |
| 1 | Layer 31 | — | — | — | — |
| 2 | Layer 32 (surface) | — | — | — | — |
| 3 | Layer 33 | — | — | — | — |
| 4 | Layer 34 | — | — | — | — |

**Expected finding:** Layer 32 (the surface-center) should have the highest sensitivity. Layers 30 and 34 (the flanks) should have intermediate sensitivity. This is a strong qualitative result: the model has learned that the center depth contains the most ink signal, consistent with physical expectations.

**Heatmap:** The auto-generated `sensitivity_heatmap.png` shows this as a 2D map — sensitivity varies not just by layer index but also spatially. Ink-dense regions show high sensitivity to the center-surface layer; background regions show flat sensitivity.

---

## 7. Experiment D — Cross-Segment Stability

### What it does

Runs inference on all 13 HPC segments with the fixed trained model (N=5, start=30). Computes per-segment metrics and the coefficient of variation.

### Command

```bash
python experiments/run_cross_segment.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    resume=./checkpoints/resume_timesformer.pt \
    --max_segments 20 \
    --out_base ./outputs/exp_d_cross_segment_supervised
```

### Result table to build

| Segment ID | F0.5 | Dice | Precision | Recall | mean_intensity | Coverage | Labels? |
|---|---|---|---|---|---|---|---|
| 20230503225234 | — | — | — | — | — | — | ✓ |
| 20230504093154 | — | — | — | — | — | — | ✓ (val) |
| 20230504094316 | — | — | — | — | — | — | ✓ |
| ... | | | | | | | |
| **Mean** | — | — | — | — | — | — | |
| **Std** | — | — | — | — | — | — | |
| **CV** | — | — | — | — | — | — | |

**Key statistic to report in paper:** CV of F0.5 across the 6 labeled segments. CV < 0.15 = the Z-window generalizes well. CV > 0.3 = window needs per-segment tuning.

---

## 8. Experiment E — 10 Failure Case Analysis

### What it does

Ranks all segment predictions from worst to best (by mean_intensity or F0.5). Takes bottom 10. For each, applies heuristic classifiers to hypothesize failure type.

### Failure taxonomy

| Type | Heuristic trigger | Physical cause | Proposed fix |
|---|---|---|---|
| `surface_offset` | Intensity peak at layer < 28 or > 39 | Papyrus surface not at expected depth | Shift window: set start based on per-segment PPM depth |
| `metal_contamination` | mean pred > 0.7 | High-Z metal residue gives false ink signal | Apply metal mask from segment pre-processing |
| `cross_layer_bleed` | sensitivity flat across all layers in LoO | Ink signal leaks across many layers | Use narrower window; add Z-derivative channel |
| `reversed_ordering` | Prediction improves with flipped input | Z-axis inverted for this segment | Add to `REVERSED_SEGMENTS` set in dataset.py |
| `low_contrast` | std_intensity < 0.05 | Weak ink-to-background differentiation | Lower threshold; increase model confidence via label smoothing reduction |
| `edge_artifacts` | Border mean >> center mean | Tile-stitching artifacts at segment boundary | Use larger overlap (stride < tile_size/2) |
| `jpeg_compression` | Segment from Scroll 5 (JPG layers) | Lossy compression obscures faint ink signal | Pre-process: convert JPG → TIFF via upsampling; use Scroll 1 only |
| `over_detection` | Coverage > 0.5 | Model too sensitive, low threshold needed | Raise threshold to 0.5–0.6 for evaluation |
| `under_detection` | Coverage < 0.01 | Model too conservative on this segment | Lower threshold; increase training representation of this segment type |

### Command

```bash
python experiments/run_failure_analysis.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    resume=./checkpoints/resume_timesformer.pt \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    device=cuda \
    --pred_dir ./outputs/exp_d_cross_segment_supervised/predictions \
    --n_failures 10 \
    --out_dir ./outputs/exp_e_failure_analysis_supervised
```

### Qualitative analysis template (10 cases)

For each failure case, record and report:

```
Case N:  Segment ID: XXXXXXXXXXXXXXXX
         Prediction image: [attach PNG]
         Failure type: <type from taxonomy>
         Evidence: <metric values, depth profile shape>
         Hypothesis: <physical/algorithmic explanation>
         Proposed fix: <config change or pre-processing step>
         Verifiable by: [Exp A / Exp B / Exp C command to test fix]
```

---

## 9. Full Training + Validation Run Preparation

### 9.1 Which segments go where

**For final supervised training (max data):**

| Split | Segments | Count | Notes |
|---|---|---|---|
| **Train** | `20230504125349`, `20230504171956`, `20230504225948`, `20230504231922`, `20230504223647` | 5 | Have both HPC layers + pseudo labels |
| **Validation** | `20230504093154` | 1 | Largest ink area (583K ink pixels) — use for early stopping |
| **Held-out test** | `20230503225234`, `20230504094316`, `20230505093556` | 3 | Never used during training; final evaluation only |

**Why this split is correct:**
- Validation is used for checkpoint selection (`best_model.pt` = best val F0.5). It must not be in train.
- Held-out test is never seen during training OR checkpoint selection. It gives honest generalization numbers for the paper.
- Same segment at different layer configs (Exp B) does not constitute data leakage — the model weights are fixed for Exp B.

### 9.2 Data volume estimate

With stride=32, tile_size=64:
- Each typical segment produces ~10,000–20,000 tiles
- 5 train segments × 15,000 tiles ≈ **75,000 training samples per epoch**
- With stride=64 (faster): ≈ 30,000 training samples per epoch

### 9.3 Pre-training verification checklist

Before submitting a full training job, verify:

```bash
# 1. Check all train/val segments have HPC layers
for SEG in 20230504125349 20230504171956 20230504225948 20230504231922 20230504223647 20230504093154; do
  N=$(ls ./data_hpc/scroll1/segments/$SEG/layers/*.tif 2>/dev/null | wc -l)
  echo "$SEG: $N layers"
done

# 2. Check all train/val segments have pseudo labels
for SEG in 20230504125349 20230504171956 20230504225948 20230504231922 20230504223647 20230504093154; do
  L=$(ls ./data/scroll1/pseudo_labels/$SEG/inklabels.png 2>/dev/null | wc -l)
  echo "$SEG: label=$L"
done

# 3. Quick sanity run (5 epochs on CPU, 1 segment)
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    device=cpu \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    "train.train_segments=[20230504125349]" \
    "train.val_segments=[20230504093154]" \
    train.num_epochs=5 \
    train.batch_size=8 \
    train.num_workers=0
```

---

## 10. Final Training Configuration and Epoch Selection

### 10.1 How many epochs?

**Theoretical basis:** The warmup-cosine scheduler completes its cosine decay at `num_epochs`. The LR at epoch T after warmup is:

$$\text{lr}(T) = \text{lr}_{\max} \times 0.5 \times \left(1 + \cos\left(\frac{\pi(T - T_{\text{warmup}})}{N_{\text{epochs}} - T_{\text{warmup}}}\right)\right)$$

By epoch 25–30, LR has decayed to ~4% of peak. Further training with near-zero LR produces negligible improvement and risks overfitting.

**Empirical rule:** Monitor val F0.5 in `training_log.csv`. If F0.5 has not improved for 10 consecutive epochs (patience=10), stop. With 30 epochs and warmup_epochs=3, convergence is expected between epochs 20–28.

**Practical recommendation:**
- **First run:** 30 epochs. Examine training log. If still improving at epoch 28, extend to 50.
- **Ablation runs (Exp A):** 30 epochs each. Do not compromise — under-training ablation models makes the comparison unfair.
- **Final production model:** 50 epochs with the optimal N and start found by experiments.

### 10.2 Recommended final configuration

Based on the GP winner and the expected ablation findings:

```yaml
# Final production config (update after experiments complete)
zlayer:
  start: 30          # update to Exp B peak if different
  num_layers: 7      # update to Exp A elbow + 1 for safety margin
  
train:
  num_epochs: 50     # extended for final model
  lr: 3e-4
  batch_size: 32
  scheduler: warmup_cosine
  warmup_epochs: 3
  
tiling:
  tile_size: 64
  stride: 32         # smaller stride = more tiles = more coverage
```

### 10.3 Overfitting vs underfitting diagnosis

Look at the gap between train loss and val loss in `training_log.csv`:

| Pattern | Diagnosis | Action |
|---|---|---|
| Both losses decrease together | Healthy training | Continue |
| Val loss rises while train loss falls | **Overfitting** | Add dropout, reduce epochs, increase label smoothing |
| Both losses plateau early (< epoch 10) | **Underfitting / LR too low** | Increase LR or reduce warmup epochs |
| Oscillating val loss | LR too high | Reduce max LR by 2× |
| Val F0.5 = 0 for many epochs then jumps | Normal for ink detection | The model needs to learn the surface structure before it can detect ink |

---

## 11. Complete Results Collection Checklist

Use this checklist to ensure all results are collected before writing the paper.

### Experiments

- [ ] **Exp A (Ablation):** Results table for N = {3, 5, 7, 11} filled. Ablation curve + Pareto plot saved.
- [ ] **Exp B (Position):** Results table for start = {24, 26, 28, 30, 32, 34, 36, 38} filled. Peak start identified.
- [ ] **Exp C (Leave-One-Out):** Sensitivity scores for all 5 layers on ≥ 3 segments. Heatmap saved.
- [ ] **Exp D (Cross-Segment):** Per-segment metrics for all 13 HPC segments. CV computed.
- [ ] **Exp E (Failures):** 10 failure cases classified with hypothesis and evidence. Depth profiles plotted.

### Per-experiment per-segment metric tables

For each of A–D, produce a table with columns:
`segment_id | F0.5 | Dice | Precision | Recall | mean_intensity | Coverage@0.4 | std_intensity | SSIM_vs_baseline | runtime_s`

### Qualitative materials

- [ ] At least 3 prediction images showing good detection (high F0.5)
- [ ] At least 3 prediction images showing failure cases
- [ ] Side-by-side comparison: same segment, different N (from Exp A)
- [ ] Side-by-side comparison: same segment, different start position (from Exp B)
- [ ] Depth profile plot: true ink vs. false positive vs. background (3 curves on one plot)
- [ ] Sensitivity heatmap from Exp C (shows spatial variation of layer importance)

### Final model evaluation

- [ ] Train final model with optimal {N, start} for 50 epochs
- [ ] Report F0.5, Dice, Precision, Recall on the **3 held-out test segments** (never touched during training)
- [ ] Compare final model vs GP baseline (N=26, start=17) on same test segments
- [ ] Report inference runtime for final config vs GP config (efficiency gain)

### What to report in the paper as the key finding

**Primary claim:** "N=X layers centered at start=Y provides the best F0.5-to-runtime tradeoff, achieving F0.5 ≥ 0.GH on held-out segments while requiring Z% less computation than the 26-layer GP baseline."

Fill X, Y, GH, Z from your experimental results.

---

*Document created: April 2026*
*Project: Herculaneum Z-Layer Ink Detection — Depth/Z Sampling Study*
*Workspace: `/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/`*

# Project Proposal: Depth/Z Sampling for Ink Detection

**Herculaneum Papyri | 10 ECTS | April 2026**

---

## 1. Title & Aim

**Title**: Depth/Z Sampling for Ink Detection in Herculaneum Papyri

**Aim**: Build a developer-level understanding of how Z-layer selection affects ink detection. Derive recommended selection rules (which layers and how many) that balance prediction quality and computational cost.

---

## 2. Problem Statement

The 2023 Vesuvius Challenge Grand Prize (GP) winning solution successfully read carbonized Herculaneum scrolls using machine learning on CT scan data. However, the winning code hardcodes Z-layer parameters (`start=17, end=43, n=26`) without documented justification. The GP+ fork defaults to `start=32, n=5` — also without explanation. No published analysis exists on:

- **Why** these specific layers were chosen
- **Whether** fewer or more layers could achieve equivalent quality
- **Which** individual layers carry the ink signal vs. noise
- **How stable** these settings are across different scroll segments

This project performs **systematic Z-layer ablation experiments** to answer these questions and produce the "missing paper" for the Z-depth component of the ink detection pipeline.

---

## 3. Research Questions

| # | Question | Method |
|---|---|---|
| **Q1** | How are layers selected/ordered in practice? | Code forensics: annotate GP & GP+ data loading |
| **Q2** | When does adding layers stop improving predictions? | Layer-count ablation: N = 1, 3, 5, 7, 10 |
| **Q3** | Which depth patterns correlate with false positives vs. true ink? | Single-layer sweep + depth profile analysis |
| **Q4** | Which settings are stable across ROIs without manual tuning? | Cross-segment stability test on 20+ segments |

---

## 4. Available Data

| Resource | Status | Detail |
|---|---|---|
| Scroll 1 Z-layers | ✅ Ready | 176 segments × 65 TIF layers (lossless) |
| Scroll 5 Z-layers | ✅ Ready | 23 segments × 65 JPG layers (lossy) |
| Segment masks | ✅ Ready | Binary papyrus boundary masks |
| Ink labels (ground truth) | ⚠️ Not on cluster | Must download from GP repo `all_labels/` |
| Pre-trained TimeSformer weights | ⚠️ Must download | Google Drive link in GP repo README |
| Raw CT volumes | ❌ Missing | Stream via `vesuvius` Python library if needed |

**Key facts**: 65 layers per segment, 1 layer = 7.91 µm depth offset, papyrus thickness ≈ 19 layers (23–41), ink expected at layers 30–35, layer 32 = segmentation surface center.

---

## 5. Models

Two models, chosen for simplicity and direct relevance:

### Model 1: TimeSformer (Primary)
- GP canonical winner; treats Z-layers as video frames with divided space-time attention
- Pre-trained weights available; GP+ exposes `--start` and `--num_layers` CLI flags
- Inference-only ablation possible without retraining
- **Constraint**: checkpoint trained with `num_frames=5`; inference at `n≠5` is out-of-distribution but shows relative trends

### Model 2: 2D UNet (Secondary)
- `segmentation-models-pytorch` with EfficientNet-B4 encoder (~20 lines of code)
- Z-layers treated as input channels (no temporal ordering assumed)
- Requires training from scratch but is fast (~15 epochs)
- Clean comparison: confirms whether Z-layer findings are architecture-dependent

---

## 6. Experiments

### Experiment A — Layer-Count Ablation (Core)

Fix center at layer 32, vary window size symmetrically. Measure prediction quality and runtime.

| Config | Start | N Layers | Physical span |
|---|---|---|---|
| N1 | 32 | 1 | 7.9 µm |
| N3 | 31 | 3 | 23.7 µm |
| N5 | 30 | 5 | 39.6 µm |
| N7 | 29 | 7 | 55.4 µm |
| N10 | 27 | 10 | 79.1 µm |

Run on ≥5 Scroll 1 segments. Primary output: **N_layers vs. metric curve**.

### Experiment B — Window Position Sweep

Fix N=5, shift start from 24 to 38 in steps of 2. Identifies where the ink signal peaks across the Z-axis.

### Experiment C — Leave-One-Out Sensitivity

From a 5-layer baseline (30–34), exclude each layer one at a time. Compute `|Prediction_full − Prediction_drop_i|` per layer. Output: **sensitivity heatmap**.

### Experiment D — Cross-Segment Stability

Run best config from Experiment A on all 176 Scroll 1 segments. Report coefficient of variation of mean prediction intensity. Identifies segments that need special tuning vs. segments that work with defaults.

### Experiment E — 10 Failure Cases

Run baseline on all segments, rank by quality, pick bottom 10. Classify each failure by type: surface offset, metal contamination, cross-layer bleed, reversed ordering, low contrast, edge artifacts, JPEG compression.

---

## 7. Metrics

### With ground truth labels (if obtained)

| Metric | Formula | Use |
|---|---|---|
| **F0.5** | $(1.25 \times P \times R)/(0.25P + R)$ | Primary — precision-weighted, matches competition scoring |
| Dice | $2|P \cap G|/(|P|+|G|)$ | Overlap measure |
| Precision / Recall | Standard | Error type analysis |

### Without ground truth (proxy metrics)

| Metric | Use |
|---|---|
| Mean prediction intensity | Proxy for detection sensitivity |
| Prediction coverage (% > 0.4) | Proxy for ink recall |
| SSIM vs. baseline | Quantifies how much a config changes the output |
| Runtime (seconds) | Cost axis for Pareto analysis |

---

## 8. Pre-Processing

**No additional pre-processing required.** Z-layer files on disk are already sampled from 3D volume along surface normals via PPM. The GP pipeline applies:

1. Load grayscale (`cv2.imread(path, 0)`)
2. Clip intensity to [0, 200] (suppress metal/artifact outliers)
3. Pad to 256-aligned dimensions
4. Stack layers along axis 2 → `(H, W, N_layers)`
5. Conditional Z-axis reversal for specific segments
6. Per-channel normalize (mean=0, std=1)
7. Tile into 64×64 patches with stride

---

## 9. Project Plan

| Week | Phase | Deliverable |
|---|---|---|
| 1–2 | **Setup & Code Forensics** | Annotated GP/GP+ code, working environment, data verified |
| 3–4 | **Baseline & First Ablation** | Baseline predictions on 3 segments; N=1,3,5,7,10 ablation results |
| 5–7 | **Systematic Experiments** | Experiments A–D complete; 2D UNet trained for comparison |
| 8 | **Failure Analysis** | 10 failure cases classified with hypotheses |
| 9–10 | **Visualizations** | All plots: ablation curves, sensitivity heatmap, Pareto frontier, depth profiles |
| 11–12 | **Technical Report** | 4–6 page report (introduction, methodology, results, recommendations) |
| 13 | **Presentation** | 20-min presentation with live demos |

---

## 10. Deliverables

| # | Deliverable | Format |
|---|---|---|
| D1 | **Annotated code** | Commented `.py` files (conceptual comments explaining *why*, not *what*) |
| D2 | **Ablation results** | JSON/CSV tables + prediction images per config |
| D3 | **Visualizations** | 8 plot types: ablation curve, sensitivity heatmap, Pareto frontier, depth profiles, side-by-side predictions, stability box plots, FP depth profiles, failure gallery |
| D4 | **Recommended Z-layer settings** | Table: optimal `start`, `num_layers` per use case |
| D5 | **Technical report** | 4–6 pages reconstructing the Z-layer methodology |
| D6 | **Presentation** | 20-min walkthrough with live code + visualization demos |

---

## 11. Initial Assumptions

| # | Assumption | To Validate |
|---|---|---|
| A1 | Layer 32 ≈ true papyrus surface | Depth profile: intensity peak at L32? |
| A2 | Ink signal is strongest at layers 30–35 | Single-layer sweep result |
| A3 | Pre-trained TimeSformer generalizes across segments | Cross-segment stability (Exp D) |
| A4 | 5 layers ≈ diminishing returns inflection point | N_layers vs. metric curve (Exp A) |
| A5 | [0, 200] clip is appropriate for all segments | Compare clipped vs. unclipped on 3 segments |
| A6 | Layer reversal matters for specific segments only | Reverse-flag comparison |

---

## 12. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Ink labels not obtainable | No F0.5 computation; experiments rely on proxy metrics | Use proxy metrics (mean intensity, coverage, SSIM); still yields valid relative comparisons |
| Pre-trained weights fail to load | No baseline | Test weight loading in Week 1; fall back to training from scratch with 2D UNet |
| GPU quota too limited | Cannot run all experiments | Prioritize: Exp A (ablation) > Exp D (stability) > Exp B (position) > Exp C (LOO) |
| TimeSformer doesn't handle variable N | Core assumption broken | Test in Week 2; if fails, pad/interpolate to N=5 or retrain |
| No clear saturation point in ablation | Weak conclusions | Increase config density (add N=2, 4, 6, 8); add more segments |

---

## 13. Tool Bench & References

| Resource | URL | Role |
|---|---|---|
| GP Original | https://github.com/younader/Vesuvius-Grandprize-Winner | Reference code (archived) |
| GP+ Extended | https://github.com/jaredlandau/Vesuvius-Grandprize-Winner-Plus | Primary experiment platform |
| Tutorial 5 | https://scrollprize.org/tutorial5 | Conceptual background |
| Kaggle Tutorial | https://www.kaggle.com/code/jpposma/vesuvius-challenge-ink-detection-tutorial | Hands-on ink detection intro |
| Ink SEM Paper | https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0215775 | Physical basis of ink detection |
| Vesuvius Data | https://scrollprize.org/data | Data access and documentation |
| `vesuvius` library | https://pypi.org/project/vesuvius/ | Stream missing volume data |

---

## 14. Expected Outcomes

1. **Saturation curve**: A quantitative curve showing where adding more Z-layers stops improving ink detection (expected: ~5–7 layers)
2. **Layer importance ranking**: Which individual layers carry the most ink signal (expected: layers 30–35)
3. **Recommended defaults**: A robust `(start, num_layers)` pair that works across ≥90% of segments without manual tuning
4. **Pareto frontier**: Runtime-vs-quality tradeoff curve enabling informed resource allocation
5. **Failure taxonomy**: Classification of 10 failure cases linking Z-layer selection to specific failure modes
6. **Architecture comparison**: Whether Z-layer findings hold across TimeSformer (attention-based) and 2D UNet (CNN-based)

---

*Proposal created: April 7, 2026*
*Author: [Student Name]*
*Supervisor: [Supervisor Name]*
*Institution: NHR@FAU*

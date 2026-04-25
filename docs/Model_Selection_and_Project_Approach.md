# Model Selection & Project Approach — Z-Layer Ink Detection

**Location**: `/home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection/helper/`

---

## 1. Two Recommended Models

### Model 1: TimeSformer (Primary — Mandatory)

| Property | Value |
|---|---|
| **Architecture** | Vision Transformer with divided space-time attention |
| **Z-layer handling** | Treats each layer as a video frame; cross-layer attention explicitly models depth dependencies |
| **Input** | `(B, 1, N_layers, 64, 64)` → permuted to `(B, N_layers, 1, 64, 64)` |
| **Output** | `(B, 16)` → reshaped to `(B,1,4,4)` → upsampled ×16 to `(B,1,64,64)` |
| **Trained with** | `num_frames=5`, layers starting at 32, `in_chans=26` (varies by script version) |
| **Pre-trained weights** | ✅ Available (Google Drive, linked in GP repo) |
| **GP+ CLI support** | ✅ `--start`, `--num_layers` flags for Z-layer control |
| **Implementation** | `inference_timesformer.py` in GP+ repo — ready to use |
| **Why selected** | The GP canonical winner; directly designed for Z-depth ablation; GP+ allows variable layer counts without code changes |

**Key constraint**: `num_frames=5` is hardcoded in the model definition. Inference with `n≠5` layers works (attention handles variable-length input) but is technically out-of-distribution. For rigorous ablation, retrain with matching `num_frames`.

### Model 2: 2D UNet (Secondary — For Comparison)

| Property | Value |
|---|---|
| **Architecture** | Encoder-decoder CNN with skip connections (via `segmentation-models-pytorch`) |
| **Z-layer handling** | Each Z-layer becomes one input channel (like RGB channels) — no explicit depth ordering |
| **Input** | `(B, N_layers, H, W)` — direct multi-channel 2D input |
| **Output** | `(B, 1, H, W)` — full-resolution prediction |
| **Encoder backbone** | `efficientnet-b4` or `resnet34` (ImageNet-pretrained) |
| **Pre-trained weights** | Encoder pretrained on ImageNet; fine-tune on scroll data |
| **Implementation** | ~20 lines with `segmentation-models-pytorch` |
| **Why selected** | Simplest to implement; cleanest model for drop-one-layer experiments; no temporal positional encodings = layer order effects are isolated |

```python
# Complete 2D UNet definition — this is all you need:
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name='efficientnet-b4',
    encoder_weights='imagenet',
    in_channels=5,   # = num_layers (change for each ablation)
    classes=1,
    activation=None,
)
# Loss (same as GP solution):
loss_dice = smp.losses.DiceLoss(mode='binary')
loss_bce  = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=0.25)
loss_fn   = lambda p, y: 0.5 * loss_dice(p, y) + 0.5 * loss_bce(p, y)
```

### Why NOT ResNet3D or Hybrid 3D→2D

| Rejected Model | Reason |
|---|---|
| **ResNet3D-101** | Requires 256×256 tiles (4× more GPU memory than TimeSformer's 64×64); needs Kinetics pretrained weights download (1.8 GB); more complex decoder (FPN); less relevant since TimeSformer already covers the 3D case |
| **Hybrid 3D→2D** | Two-stage model is harder to ablate cleanly; requires `pytorch-3dunet` dependency + separate SegFormer; training is more complex; overkill for the research question |
| **I3D (Inception-I3D)** | Similar to ResNet3D; less documented in GP code; adds complexity without new insights |

### Two-Model Strategy Summary

```
TimeSformer (GP+)     →  Primary: All ablation experiments, baseline, cross-segment
                         runs inference with pre-trained weights + optional retraining
                         Strength: captures Z-layer ordering via temporal attention

2D UNet (SMP)         →  Secondary: Confirms whether findings are architecture-dependent
                         requires training from scratch (simpler, faster: ~15 epochs)
                         Strength: no temporal bias → isolates pure Z-channel contribution
```

**If results agree between both models** → Z-layer findings are universal (architecture-independent).
**If results diverge** → Temporal attention in TimeSformer exploits layer ordering in ways 2D UNet cannot.

---

## 2. Pre-Processing Required

### What Is Already Done (No Action Needed)

| Step | Status | Detail |
|---|---|---|
| CT scanning | ✅ Done | 7.91 µm voxel resolution |
| Segmentation (virtual unwrapping) | ✅ Done | PPM + mesh → 2D flattened surface |
| Z-layer extraction | ✅ Done | 65 layers per segment (00–64), 1 layer = 1 voxel depth offset |
| Alignment across layers | ✅ Done | All 65 layers share the same coordinate system |

### Pre-Processing You Must Apply (In-Pipeline)

| Step | Code | Why |
|---|---|---|
| **Load as grayscale** | `cv2.imread(path, 0)` | Convert 16-bit TIF → 8-bit (cv2 auto-handles) |
| **Intensity clip** | `np.clip(image, 0, 200)` | Values >200 = scan artifacts/metal; distort ink signal |
| **Pad to 256-aligned** | `np.pad(image, [(0,pad0),(0,pad1)], constant_values=0)` | Required for tiling |
| **Stack Z-layers** | `np.stack(images, axis=2)` → `(H, W, N)` | Create multi-layer volume |
| **Layer reversal** (per-segment) | `images[:,:,::-1]` for specific IDs | Some segments have inverted Z-ordering |
| **Normalize** | `A.Normalize(mean=[0]*N, std=[1]*N)` | Per-channel zero-mean/unit-std |

### What You Do NOT Need To Do

- ❌ Re-segment or re-generate layers
- ❌ Histogram equalization (clip at 200 is sufficient)
- ❌ Cross-layer normalization
- ❌ Resampling or interpolation between layers
- ❌ Manual alignment or registration

---

## 3. Project Plan (Simple & Actionable)

```
WEEK 1-2:  SETUP + CODE FORENSICS
           ├─ Clone GP & GP+ repos
           ├─ Set up venv, install dependencies
           ├─ Download pre-trained TimeSformer weights
           ├─ Annotate key functions with conceptual comments
           ├─ Verify data: pick 3 segments, inspect layers visually
           └─ Deliverable: Annotated code, environment working

WEEK 3-4:  BASELINE + FIRST EXPERIMENTS
           ├─ Run baseline inference (5 layers, start=32) on 3 segments
           ├─ Run layer-count ablation (N=1,3,5,7,10) — inference only
           ├─ Collect prediction images + runtime per config
           ├─ Plot depth profiles at known-ink vs non-ink points
           └─ Deliverable: Baseline predictions, first ablation data

WEEK 5-7:  SYSTEMATIC EXPERIMENTS
           ├─ Experiment A: Full layer-count ablation across 5+ segments
           ├─ Experiment B: Window position sweep (start=24..38)
           ├─ Experiment C: Leave-one-out sensitivity (drop each layer)
           ├─ Experiment D: Cross-segment stability test
           ├─ Train 2D UNet on 1-2 configs for comparison
           ├─ Collect metrics: F0.5 (if labels available), proxy metrics, runtime
           └─ Deliverable: All experiment results in JSON/CSV

WEEK 8:    FAILURE ANALYSIS
           ├─ Run baseline on all available segments
           ├─ Identify 10 worst predictions
           ├─ Classify each failure (surface offset, metal, cross-layer bleed, etc.)
           ├─ Propose hypothesis per case
           └─ Deliverable: Failure case table with hypotheses

WEEK 9-10: VISUALIZATIONS
           ├─ Create all plots: ablation curves, sensitivity heatmap, Pareto frontier
           ├─ Generate side-by-side prediction comparisons
           ├─ Failure case gallery with annotations
           └─ Deliverable: Publication-quality figures

WEEK 11-12: TECHNICAL REPORT (4–6 pages)
           ├─ Write: Introduction, Background, Methodology, Results, Failure Analysis
           ├─ Include recommended Z-layer settings table
           ├─ Limitations & Future Work
           └─ Deliverable: Complete report draft

WEEK 13:   PRESENTATION
           ├─ Prepare slides with key figures
           ├─ Prepare live demos (layer animation, inference side-by-side)
           └─ Deliverable: 20-min presentation
```

---

## 4. How to Start — Step-by-Step Approach

### Day 1: Verify Data Access

```bash
# Check that layers exist
ls data/scroll1/segments/20230503225234/layers/ | head -5
ls data/scroll1/segments/20230503225234/layers/ | wc -l  # should be 65

# View a single layer
python3 -c "
import cv2
img = cv2.imread('data/scroll1/segments/20230503225234/layers/32.tif', 0)
print(f'Shape: {img.shape}, dtype: {img.dtype}, range: [{img.min()}, {img.max()}]')
"
```

### Day 2: Clone Repos & Install Dependencies

```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
git clone https://github.com/younader/Vesuvius-Grandprize-Winner.git repos/gpw
git clone https://github.com/jaredlandau/Vesuvius-Grandprize-Winner-Plus.git repos/gpw_plus

source venv/bin/activate
pip install torch torchvision pytorch-lightning timesformer-pytorch \
    segmentation-models-pytorch albumentations opencv-python-headless \
    warmup-scheduler wandb vesuvius matplotlib seaborn typed-argument-parser
```

### Day 3: Get Pre-Trained Weights + Set Up Data Symlinks

```bash
# Download TimeSformer weights from GP repo Google Drive link
# Place at: repos/gpw_plus/checkpoints/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt

# Create symlinks so GP+ can find your data
cd repos/gpw_plus
mkdir -p scrolls
ln -s ../../../data/scroll1/segments/20230503225234 scrolls/20230503225234
```

### Day 4: Run First Inference

```bash
cd repos/gpw_plus
python3 inference_timesformer.py \
    --segment_id 20230503225234 \
    --segment_path ./scrolls \
    --model_path ./checkpoints/timesformer_wild15_*.ckpt \
    --out_path ./predictions \
    --start 32 --num_layers 5
```

**If this produces a non-zero prediction image → you have a working baseline. Everything else builds on this.**

### Day 5–7: Read & Annotate Code

Focus on these functions (in order):
1. `read_images()` in GP+ → understand layer loading
2. `get_img_splits()` → understand tiling  
3. `RegressionPLModel.__init__()` → understand TimeSformer config
4. `predict_fn()` → understand tile assembly with Gaussian kernel
5. `fourth_augment()` in training script → understand Z-axis augmentation

---

## 5. Z-Sampling Experiment Design

### 5.1 Core Experiment Matrix

| Experiment | Independent Variable | Values | Segments | Metric |
|---|---|---|---|---|
| **A. Layer-Count Ablation** | `num_layers` | 1, 3, 5, 7, 10 | 5 segments | F0.5 (or proxy), runtime |
| **B. Window Position Sweep** | `start` | 24, 26, 28, 30, 32, 34, 36, 38 | 3 segments | F0.5 (or proxy) |
| **C. Leave-One-Out** | Dropped layer index | Each of layers 30–36 | 1 segment | ΔPrediction vs full |
| **D. Cross-Segment Stability** | segment_id | All 176 Scroll 1 segments | Fixed config (best from A) | CV of metrics |

### 5.2 Execution Commands

```bash
# Experiment A: Layer-count ablation
for n in 1 3 5 7 10; do
  python3 inference_timesformer.py \
    --segment_id 20230503225234 \
    --start 32 --num_layers $n \
    --tag ablation_n${n} \
    --out_path ../../outputs/exp_A
done

# Experiment B: Window position sweep
for s in 24 26 28 30 32 34 36 38; do
  python3 inference_timesformer.py \
    --segment_id 20230503225234 \
    --start $s --num_layers 5 \
    --tag sweep_s${s} \
    --out_path ../../outputs/exp_B
done

# Experiment D: Cross-segment stability
for seg in $(ls ../../data/scroll1/segments/ | head -20); do
  python3 inference_timesformer.py \
    --segment_id $seg \
    --start 32 --num_layers 5 \
    --tag stability \
    --out_path ../../outputs/exp_D
done
```

### 5.3 Output Artifacts to Collect Per Experiment Run

| Artifact | Format | Purpose |
|---|---|---|
| Prediction image | `.png` (auto-named by GP+) | Visual inspection, comparison |
| Runtime | Seconds (logged to JSON) | Performance tradeoff analysis |
| Mean prediction intensity | Float | Proxy for "how much ink detected" |
| Prediction coverage | Float (% pixels > 0.4) | Proxy for sensitivity |
| F0.5 score | Float (if ink labels available) | Ground truth quality metric |
| SSIM vs baseline | Float | How much prediction changed vs N=5 baseline |

### 5.4 Metrics Collection Script

```python
# experiments/compute_metrics.py
import cv2, numpy as np, json, glob
from skimage.metrics import structural_similarity as ssim

def compute_metrics(pred_path, baseline_path=None, label_path=None, mask_path=None):
    pred = cv2.imread(pred_path, 0) / 255.0
    metrics = {
        "mean_intensity": float(np.mean(pred)),
        "coverage_04":    float(np.mean(pred > 0.4)),
        "coverage_05":    float(np.mean(pred > 0.5)),
        "std_intensity":  float(np.std(pred)),
    }
    if baseline_path:
        base = cv2.imread(baseline_path, 0) / 255.0
        metrics["ssim_vs_baseline"] = float(ssim(pred, base))
    if label_path and mask_path:
        label = cv2.imread(label_path, 0) / 255.0
        mask  = cv2.imread(mask_path, 0)
        p = (pred[mask > 0] > 0.4).astype(int)
        g = (label[mask > 0] > 0.5).astype(int)
        tp = np.sum(p & g)
        fp = np.sum(p & ~g)
        fn = np.sum(~p & g)
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        metrics["f05"] = float((1.25 * prec * rec) / (0.25 * prec + rec + 1e-8))
    return metrics
```

---

## 6. Initial Assumptions

State these in your report. Each should be validated by your experiments.

| # | Assumption | Basis | Validation |
|---|---|---|---|
| **A1** | Layer 32 ≈ papyrus surface | PPM segmentation centers at mid-layer | Depth profile: peak intensity should be near L32 |
| **A2** | Ink signal concentrates at layers 30–35 | Ink was applied to the surface; 7.91 µm/voxel → ink sits within 3–5 layers of surface | Single-layer sweep: which layer maximizes ink confidence |
| **A3** | Pre-trained TimeSformer weights generalize across segments | Model trained on multiple fragments | Cross-segment stability test (Exp D) |
| **A4** | `num_frames=5` is close to optimal | GP+ default; visual demo shows 5 ≈ diminishing returns | Layer-count ablation (Exp A) |
| **A5** | Intensity clip at 200 is appropriate | Values >200 are metal/artifacts, not ink | Test with and without clip |
| **A6** | Consecutive layers are better than strided layers | GP code uses stride=1 | Optional: test stride=2 at n=10 vs consecutive n=5 |
| **A7** | Layer reversal is needed for some segments but not others | Hardcoded reversal list in competition code | Reverse-flag test |

---

## 7. Scope — What Can Be Done Within the Problem Statement

### Must Do (Core Deliverables)

1. **Code forensics**: Annotate GP/GP+ code with conceptual comments
2. **Layer-count ablation**: N=1,3,5,7,10 on ≥3 segments
3. **10 failure cases**: Identify, classify, hypothesize
4. **Leave-one-out**: Drop each layer, measure sensitivity
5. **Recommended settings document**: Which layers, how many, robust defaults
6. **Technical report**: 4–6 pages
7. **Presentation**: 20 min with live demos

### Should Do (Strengthens the Project)

8. **Window position sweep**: Vary start layer
9. **Cross-segment stability**: Test on 20+ segments
10. **2D UNet comparison**: Train + ablate with second model
11. **Runtime-quality Pareto curve**: Plot tradeoff
12. **Depth profile visualization**: Intensity vs Z-layer at ink/non-ink points

### Nice to Have (If Time Permits)

13. **Strided layer sampling**: Test stride=2 vs stride=1
14. **Retrain TimeSformer** with matching `num_frames` per ablation point
15. **Cross-scroll test**: Compare Scroll 1 (TIF) vs Scroll 5 (JPG)
16. **Intensity clip ablation**: Test clip at 150, 200, 255

---

## 8. Report & Presentation Planning

### Report Outline (4–6 pages)

| Section | Pages | Content |
|---|---|---|
| **Abstract** | 0.25 | Problem, method, key finding (optimal layer count) |
| **1. Introduction** | 0.5 | Herculaneum context, Vesuvius Challenge, Z-layer problem statement |
| **2. Background** | 0.5 | CT → segmentation → layers pipeline; GP solution architecture |
| **3. Methodology** | 1.0 | Experiment design matrix, model configs (TimeSformer + UNet), metrics |
| **4. Results** | 1.5 | Ablation curves, sensitivity heatmap, stability analysis, Pareto frontier |
| **5. Failure Analysis** | 0.5 | 10 failure cases table, failure category breakdown |
| **6. Recommendations** | 0.5 | Optimal settings table, decision flowchart for new segments |
| **7. Limitations & Future Work** | 0.25 | OOD concerns, missing labels, next steps |

### Key Figures for Report

1. **N_layers vs F0.5 / proxy metric** (the central result)
2. **Start_layer vs metric** (position sensitivity)
3. **Layer sensitivity heatmap** (leave-one-out)
4. **Side-by-side predictions**: N=1, N=3, N=5, N=10
5. **Depth intensity profiles**: ink point vs non-ink point
6. **Pareto frontier**: F0.5 vs runtime

### Presentation Structure (20 min)

| Time | Section | Content |
|---|---|---|
| 0–3 min | Context | Herculaneum, CT scanning, virtual unwrapping, what Z-layers are |
| 3–5 min | Problem | Why layer selection matters; what competition code hardcodes |
| 5–10 min | Code Walkthrough | Live: show annotated GP+ code, trace how layers enter the model |
| 10–15 min | Results | Show ablation curves, sensitivity heatmap, side-by-side predictions |
| 15–17 min | Failure Analysis | Gallery of 3–4 worst cases + hypotheses |
| 17–20 min | Recommendations | Optimal settings table, Pareto curve, limitations |

### Key Demos for Presentation

- Animate all 65 layers of a segment (GIF or slider)
- Run inference live: change `--num_layers`, show output difference in real time
- Show depth profile plot at an ink point vs a non-ink point

---

## 9. Quick-Start Checklist

```
[ ] 1. Verify data: ls data/scroll1/segments/20230503225234/layers/ → 65 files
[ ] 2. Clone repos: repos/gpw, repos/gpw_plus
[ ] 3. Install dependencies: pip install -r repos/gpw_plus/requirements.txt
[ ] 4. Download TimeSformer weights → repos/gpw_plus/checkpoints/
[ ] 5. Create scrolls/ symlink → point to segment data
[ ] 6. Run baseline inference → verify non-zero prediction output
[ ] 7. Read + annotate: inference_timesformer.py (GP+)
[ ] 8. Read + annotate: train_timesformer_og.py (GP)
[ ] 9. Run N=1,3,5,7,10 ablation on 1 segment → first results
[ ] 10. Plot results → confirm experiment pipeline works end-to-end
```

---

## 10. Critical Warning: TimeSformer num_frames

The TimeSformer architecture in the GP+ checkpoint has `num_frames=5` baked in. This means:

- **Inference with `--num_layers 5`** → In-distribution. Results are meaningful.
- **Inference with `--num_layers ≠ 5`** → Out-of-distribution. TimeSformer's attention still works (it's flexible), but the learned positional embeddings were trained for 5 frames. Results show relative trends but are not calibrated.
- **For rigorous ablation**: Retrain with matching `num_frames` using `train_timesformer_deduped.py`. Change `num_frames = N` in the TimeSformer constructor and `CFG.in_chans = N`.

**Practical recommendation**: Start with inference-only ablation (fast, sufficient for relative comparisons and trends). Retrain 2–3 key configs (e.g., N=3, N=5, N=10) if time permits, to validate the trend.

---

*Created: April 7, 2026*
*Project: Herculaneum Papyri — Depth/Z Sampling for Ink Detection*

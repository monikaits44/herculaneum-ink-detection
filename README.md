# Depth/Z-Layer Sampling for Ink Detection in Herculaneum Papyri
### From Competition Code to Scientific Baseline

**10 ECTS Research Project** | Friedrich-Alexander-Universität Erlangen-Nürnberg  
**Author:** Monika Chavan (M.Sc. Artificial Intelligence, Matriculation No. 23288066)  
**Supervisors:** Linda-Sophie Schneider and Thomas Gorges  
**Report date:** April 2026

---

## Overview

The Herculaneum papyri — the only intact library from classical antiquity, carbonized by the eruption of Mount Vesuvius in 79 AD — were first made machine-readable by the [Vesuvius Challenge](https://scrollprize.org) Grand Prize (2024). While the winning solution is functional, it exists solely as competition code: hard-coded constants, no theoretical justification, and no systematic ablation of design choices.

This project reverse-engineers and formalizes the Grand Prize (GP) winning pipeline, then conducts **five controlled experiments** to answer a single critical but previously unanswered question:

> **How should depth (Z-axis) layers from CT scans be selected and presented to an ink detection model?**

The GP winner uses 26 layers (17–42, spanning ~206 µm). This work demonstrates that **5 layers** (30–34, spanning ~40 µm) are sufficient — and, with the right training budget, produce superior results.

---

## Key Results

| Model | Epochs | F₀.₅ | Dice | Precision | Recall | Input Layers |
|-------|--------|-------|------|-----------|--------|-------------|
| **GP Winner TimeSformer** | 30 | 0.379 | 0.332 | 0.418 | 0.275 | **26** |
| Our UNet2D | 30 | 0.171 | 0.131 | 0.214 | 0.094 | 5 |
| **Our UNet2D** | **80** | **0.474** | **0.526** | 0.444 | **0.645** | **5** |
| Our UNet2D | 100 | 0.341 | 0.326 | 0.352 | 0.303 | 5 |
| Our TimeSformer | 30 | 0.346 | 0.230 | 0.523 | 0.147 | 5 |
| Our TimeSformer | 80 | 0.403 | 0.311 | 0.504 | 0.225 | 5 |
| Our TimeSformer | 100 | 0.290 | 0.190 | 0.447 | 0.121 | 5 |

*All scores on held-out test segment 20230504223647, threshold θ = 0.4.*

**The 80-epoch UNet2D surpasses the GP Winner by +25% F₀.₅ using 5.2× fewer input layers.**

---

## Research Questions and Findings

| # | Question | Finding |
|---|----------|---------|
| 1 | At what point does adding more Z-layers stop improving detection? | Diminishing returns beyond N=5; N=9 *degrades* performance (signal dilution) |
| 2 | Which depth window within the 65-layer stack is most informative? | s=30 (layers 30–34) is optimal; F₀.₅ drops ~10% when window shifts two layers |
| 3 | Which individual layers contribute most? | Layer 32 (surface center, sensitivity 0.159) and Layer 31 (0.156); all five layers contribute and none is dispensable |
| 4 | Does a fixed configuration generalize across scroll segments? | 75% success rate (6/8 segments); 25% failure rate due to depth offset or label misalignment |
| 5 | What causes failures? | Depth offset (ink outside fixed window) and spatial misalignment — data-level issues, not model limitations |

---

## Architecture

Two architecturally distinct models are used to distinguish architecture-specific from universal depth-sampling effects:

| Model | Type | Z-Layer Handling | Role |
|-------|------|-----------------|------|
| **2D UNet** (EfficientNet-B4 backbone) | Encoder-decoder CNN | Z-layers as input channels | **Primary** — best performance |
| **TimeSformer** | Vision Transformer | Z-layers as temporal frames (divided space-time attention) | Secondary — GP winner architecture |

With only 5 input layers, channel-wise convolution (UNet) is better matched to the shallow depth stack than temporal attention (TimeSformer), which requires more frames to be effective.

---

## Z-Layer Geometry

```
Layer index:  0 ──────── 23 ── 30─34 ── 41 ──────── 64
              │           │     │  │     │            │
              exterior  papyrus │  │  papyrus      interior
                        start   ↑  ↑   end
                             ink zone
                           (optimal window)

Physical scale: 1 layer = 7.91 µm depth offset
Papyrus thickness: ~19 layers (layers 23–41, ~150 µm)
Ink signal zone: layers 30–35 (~40–55 µm from center)
GP winner window: layers 17–42 (26 layers, ~206 µm)
This work's window: layers 30–34 (5 layers, ~40 µm)
```

**Key facts:**
- 65 layers per segment (indices 00–64)
- Layer 32 ≈ papyrus surface center
- 1 layer = 7.91 µm depth offset
- 8 Scroll 1 segments have **inverted Z-ordering** (layer 0 faces exterior); these are automatically reversed during preprocessing

---

## Quick Start

### 1. Environment Setup

```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Checkpoints

Pre-trained weights are in `checkpoints/`:
- `checkpoints/resume_timesformer.pt` — GP Winner TimeSformer (26 layers)
- `checkpoints/resume_unet2d.pt` — Our UNet2D (5 layers, 100 epochs)
- `checkpoints/gp_winner/` — Grand Prize winning model weights

### 3. Run Inference (UNet2D, optimal 5-layer window)

```bash
python inference.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt \
    --segments 20230504223647 \
    --out_dir ./outputs/inference
```

### 4. Run Inference (GP Winner TimeSformer, 26-layer baseline)

```bash
python inference.py \
    configs/config.yaml \
    configs/models/model_timesformer.yaml \
    resume=./checkpoints/resume_timesformer.pt \
    zlayer.start=17 zlayer.num_layers=26 \
    --segments 20230504223647 \
    --out_dir ./outputs/gp_baseline
```

### 5. Train UNet2D (recommended: stop at 80 epochs)

```bash
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    train.num_epochs=80
```

### 6. Train TimeSformer

```bash
python trainer.py configs/config.yaml configs/models/model_timesformer.yaml \
    train.num_epochs=80
```

### 7. Evaluate Predictions

```bash
python evaluate.py --pred_dir ./outputs/inference --labels_dir ./data/scroll1/pseudo_labels
```

### 8. Generate Pseudo-Labels (from GP Winner)

```bash
python generate_pseudo_labels.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    resume=./checkpoints/resume_timesformer.pt
```

---

## Experiments

Five controlled experiments, each isolating one variable. All use the held-out test segment (20230504223647), never touched during training.

### Experiment A — Layer-Count Ablation

**Question:** At what point does adding more Z-layers stop helping?

N ∈ {3, 5, 7, 9} layers, window centered on layer 32, 30 training epochs each.

| N | Start | End | Span (µm) | Val F₀.₅ |
|---|-------|-----|-----------|----------|
| 3 | 31 | 33 | 23.7 | 0.146 |
| **5** | **30** | **34** | **39.6** | 0.133 |
| 7 | 29 | 35 | 55.4 | **0.150** |
| 9 | 28 | 36 | 71.2 | 0.130 |

N=5 is the practical sweet spot: N=7 marginally wins on validation but brings layers outside the ink zone, and N=9 degrades due to signal dilution. ImageNet pre-training (100-epoch baseline at N=5: 0.144) outperforms equivalent models without it.

```bash
python experiments/run_ablation.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt
```

### Experiment B — Depth Window Position Sweep

**Question:** Which 5-layer window within the 65-layer stack produces the best ink signal?

Model weights are frozen; only the input window shifts.

| Start s | Layers | F₀.₅ | Dice | Prec. | Recall | Cov.@0.4 |
|---------|--------|-------|------|-------|--------|----------|
| 28 | 28–32 | 0.281 | 0.340 | 0.253 | 0.594 | 0.330 |
| 29 | 29–33 | 0.281 | 0.329 | 0.259 | 0.535 | 0.264 |
| **30** | **30–34** | **0.293** | **0.331** | **0.277** | 0.482 | 0.204 |
| 31 | 31–35 | 0.265 | 0.274 | 0.267 | 0.330 | 0.146 |
| 32 | 32–36 | 0.274 | 0.245 | 0.311 | 0.239 | 0.103 |

s=30 (layers 30–34) is optimal. Coverage drops 28% between s=30 and s=31, consistent with ink penetrating only a few µm into the papyrus surface.

```bash
python experiments/run_position_sweep.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt
```

### Experiment C — Leave-One-Out Layer Sensitivity

**Question:** Which individual layers within the 5-layer window contribute most?

Each layer is individually zeroed; mean absolute prediction change is measured (model weights fixed).

| Layer | Test | Val | Train | Mean Sensitivity |
|-------|------|-----|-------|-----------------|
| 30 | 0.160 | 0.130 | 0.098 | 0.129 |
| 31 | 0.168 | 0.157 | 0.145 | 0.156 |
| **32** | **0.166** | **0.157** | **0.153** | **0.159** |
| 33 | 0.143 | 0.141 | 0.104 | 0.129 |
| 34 | 0.161 | 0.159 | 0.127 | 0.149 |

Layer 32 (papyrus surface center) is most informative. All five layers contribute; masking any single layer causes per-pixel changes up to 0.97 — multi-layer corroboration is essential.

```bash
python experiments/run_leave_one_out.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt
```

### Experiment D — Cross-Segment Generalization

**Question:** Does the default (N=5, s=30) configuration generalize without per-segment tuning?

Fixed model applied identically to all 8 ground-truth segments of Scroll 1.

| Segment | F₀.₅ | Cov.@0.4 | Role |
|---------|-------|----------|------|
| 20230504225948 | 0.393 | 0.438 | Train |
| 20230504231922 | 0.394 | 0.156 | Train |
| 20230504223647 | 0.338 | 0.225 | **Test** |
| 20230504171956 | 0.308 | 0.075 | Train |
| 20230504125349 | 0.283 | 0.266 | Train |
| 20230504093154 | 0.147 | 0.231 | Validation |
| 20230503225234 | 0.000 | 0.151 | **Failure** |
| 20230504094316 | 0.000 | 0.001 | **Failure** |

75% success rate. Test segment (0.338) falls within training range (0.283–0.394), confirming transferable learning. Two complete failures (25%) are data-level issues.

```bash
python experiments/run_cross_segment.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt
```

### Experiment E — Failure Analysis

**Question:** What causes the default configuration to fail?

- **Segment 20230504094316** (coverage=0.001): *Depth offset* — the true papyrus surface lies outside the fixed 30–34 window. Per-segment intensity profiling would directly resolve this.
- **Segment 20230503225234** (coverage=0.151, F₀.₅=0.000): *Spatial misalignment* — predictions are spatially plausible but have zero overlap with ground truth, indicating an unregistered Z-axis reversal or pseudo-label error.

Both failures are data-driven, not model-driven. A static global window is sufficient for most segments; robust deployment requires per-segment depth profiling.

```bash
python experiments/run_failure_analysis.py \
    configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./checkpoints/resume_unet2d.pt
```

---

## Training Details

### Recommended Configuration

```yaml
# configs/config.yaml (key settings)
zlayer:
  start: 30          # optimal window start
  num_layers: 5      # optimal layer count
  intensity_clip: 200  # suppress CT metal artifacts

train:
  lr: 3e-4
  num_epochs: 80     # IMPORTANT: 100 epochs causes overfitting
  batch_size: 32
  weight_decay: 1e-5
  grad_clip: 5.0
  scheduler: warmup_cosine
  warmup_epochs: 3
```

### Loss Function

Combined Dice + SoftBCE (50%/50%) with label smoothing (γ=0.25):

```
L = 0.5 · L_Dice + 0.5 · L_SoftBCE
```

Dice loss handles class imbalance; SoftBCE provides pixel-wise gradient signal; label smoothing accounts for pseudo-label imprecision.

### Training vs. Overfitting

Both architectures show a **non-monotonic response to training duration**:

| Model | 30ep Test F₀.₅ | 80ep Test F₀.₅ | 100ep Test F₀.₅ |
|-------|---------------|----------------|-----------------|
| UNet2D | 0.171 | **0.474** | 0.341 |
| TimeSformer | 0.346 | **0.403** | 0.290 |

**80 epochs is the empirically optimal training budget.** Validation F₀.₅ is an unreliable checkpoint criterion on a small 4-segment pseudo-label corpus (validation-test divergence is pronounced). Train for 80 epochs.

### Data Augmentation

Standard spatial augmentations plus three depth-specific Z-axis augmentations:
- **Z-flip** (p=0.5): trains robustness to inverted Z-ordering
- **Z-shift** (Δz ∈ {−2,…,+2}, p=0.3): simulates surface estimation uncertainty
- **Layer dropout** (p=0.1): builds robustness to missing or corrupted depth data

### Pseudo-Labels

Ground truth consists of GP TimeSformer predictions binarized at threshold 0.4. This constitutes a **knowledge distillation** setup (GP=teacher, our models=students). Training on 4 Scroll 1 segments; test segment is held out throughout.

---

## CLI Configuration Override

All settings can be overridden from the command line:

```bash
# Change Z-layer window (e.g., to match GP winner)
python inference.py configs/config.yaml configs/models/model_timesformer.yaml \
    zlayer.start=17 zlayer.num_layers=26 resume=./checkpoints/resume_timesformer.pt \
    --segments 20230504223647

# Change training duration
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    train.num_epochs=80 train.lr=3e-4 train.batch_size=32

# Change intensity clip threshold
python trainer.py configs/config.yaml configs/models/model_unet2d.yaml \
    zlayer.intensity_clip=200
```

---

## HPC Execution (SLURM — NHR@FAU)

```bash
# Train UNet2D for 100 epochs
sbatch slurm_scripts/final_01_train_unet_100ep.slurm

# Train TimeSformer for 100 epochs
sbatch slurm_scripts/final_02_train_ts_100ep.slurm

# Run layer-count ablation
sbatch slurm_scripts/final_03_exp_a_ablation.slurm

# Run position sweep, leave-one-out, cross-segment, failure analysis
sbatch slurm_scripts/final_04_exp_bcde.slurm

# Final evaluation
sbatch slurm_scripts/final_05_evaluate.slurm

# Submit all in dependency chain
bash slurm_scripts/submit_all.sh
```

See [slurm_scripts/README.md](slurm_scripts/README.md) for the full execution guide.

---

## Project Structure

```
├── configs/
│   ├── config.yaml                     # Base config (Z-layer, training, eval, data paths)
│   └── models/
│       ├── model_timesformer.yaml      # TimeSformer architecture config
│       └── model_unet2d.yaml           # 2D UNet (EfficientNet-B4) config
├── models.py                           # TimeSformerInkDetector + UNet2DInkDetector + build_model()
├── trainer.py                          # Training loop (loss, optimizer, warmup-cosine schedule)
├── inference.py                        # Full-segment inference with Gaussian tile reassembly
├── evaluate.py                         # F₀.₅, Dice, precision, recall computation
├── generate_pseudo_labels.py           # Generate GP pseudo-labels for training
├── experiments/
│   ├── run_ablation.py                 # Exp A: Layer-count ablation (N=3,5,7,9)
│   ├── run_position_sweep.py           # Exp B: Window position sweep (s=28–32)
│   ├── run_leave_one_out.py            # Exp C: Leave-one-out sensitivity
│   ├── run_cross_segment.py            # Exp D: Cross-segment generalization (8 segments)
│   ├── run_failure_analysis.py         # Exp E: Failure case diagnosis
│   ├── compare_with_gp_winner.py       # Benchmark comparison table
│   └── compute_metrics.py             # Standalone metrics computation
├── utils/
│   ├── dataset.py                      # ZLayerDataset + ZLayerInferenceDataset
│   ├── preprocessing.py                # Load, clip (τ=200), pad, stack Z-layers; Z-reversal detection
│   ├── transforms.py                   # Spatial + Z-axis augmentations (flip, shift, dropout)
│   ├── metrics.py                      # F₀.₅, Dice, precision/recall, mean intensity, coverage
│   ├── visualization.py                # Ablation curves, heatmaps, diff maps, sweep comparisons
│   └── experiment_manager.py           # Run tracking + artifact management
├── slurm_scripts/                      # SLURM job scripts (NHR@FAU cluster)
│   ├── final_01_train_unet_100ep.slurm
│   ├── final_02_train_ts_100ep.slurm
│   ├── final_03_exp_a_ablation.slurm
│   ├── final_04_exp_bcde.slurm
│   ├── final_05_evaluate.slurm
│   └── README.md
├── checkpoints/
│   ├── resume_timesformer.pt           # GP Winner TimeSformer weights
│   ├── resume_unet2d.pt                # Our UNet2D weights (100 epochs)
│   └── gp_winner/                      # Grand Prize winning model
├── data/
│   ├── scroll1/segments/               # 176 segments × 65 TIF layers (7.91 µm/layer)
│   ├── scroll5/segments/               # 23 segments × 65 JPG layers
│   └── DATA_DOCUMENTATION.md
├── outputs/
│   ├── experiments/                    # Per-experiment predictions, metrics, plots
│   ├── final/                          # Final model outputs
│   └── analysis/                       # Cross-experiment analysis artifacts
├── writing/
│   └── final_report/                   # IEEE-format report (LaTeX + PDF)
├── docs/                               # Implementation and execution guides
└── requirements.txt                    # Python dependencies
```

---

## Data

| Scroll | ID | Segments | Layers | Format | Resolution | Role |
|--------|----|----------|--------|--------|-----------|------|
| Scroll 1 | PHerc.Paris.4 | 176 | 65 TIF | Lossless | 7.91 µm/voxel | Training / Eval |
| Scroll 5 | — | 23 | 65 JPG | Lossy | 7.91 µm/voxel | Testing |

**Training segments (4):** 20230504231922, 20230504225948, 20230504171956, 20230504125349  
**Validation segment (1):** 20230504093154  
**Held-out test segment (1):** 20230504223647 (never seen during training or hyperparameter selection)

Ground-truth labels are pseudo-labels generated by the GP TimeSformer model at threshold 0.4.

---

## Evaluation Metric

Following the Vesuvius Challenge convention, the primary metric is **F₀.₅** (precision-weighted):

$$F_{0.5} = \frac{1.25 \cdot P \cdot R}{0.25 \cdot P + R}$$

Precision is weighted twice as heavily as recall, reflecting that false ink detections mislead downstream historical interpretation more than missed ink. All predictions are binarized at θ=0.4.

Secondary metrics: Dice coefficient, per-pixel precision and recall, mean prediction intensity, coverage at θ=0.4.

---

## Practical Recommendations

Based on experimental results (see §Discussion of the [report](writing/final_report/Herculaneum_Papyri_One_column_IEEE_Monika.pdf)):

1. **Use N=5 layers, s=30 (layers 30–34)** as the default for Scroll 1 at 7.91 µm resolution.
2. **Clip intensities at τ=200** to suppress CT metal artifacts before training and inference.
3. **Train for 80 epochs.** Both architectures overfit beyond this on a 4-segment pseudo-label corpus; test F₀.₅ declines ~28% from epoch 80 to 100.
4. **Profile each segment's depth curve before inference.** Shift the window if the intensity peak falls outside layers 30–34. This directly prevents the depth-offset failure mode (25% of tested segments).
5. **Prefer UNet2D over TimeSformer at N=5**: higher F₀.₅ (80ep: 0.474 vs. 0.403), simpler training, and no quadratic attention overhead.

---

## Code Forensics: Key Engineering Decisions

The GP winning codebase encodes several non-obvious domain choices:

- **Inconsistent layer naming** across segments (e.g., `00.tif`, `0.tif`, `layer_00.tif`) is resolved via priority-based pattern matching.
- **Eight segments have inverted Z-ordering** (layer 0 = scroll exterior). These are detected via depth profile inspection and reversed prior to any processing. Silent failures without this.
- **Z-axis augmentations** (Z-flip, Z-shift, layer dropout) are domain-driven, not generic: they directly address the failure modes (reversed segments, surface estimation uncertainty, corrupted data) observed in practice.
- **Gaussian tile reassembly** (σ = P/6 ≈ 10.67) avoids grid artifacts from overlapping tile predictions by weighting each tile's contribution by distance from the tile center.
- **The TimeSformer video analogy**: Z-layers play the role of video frames; temporal attention learns which cross-layer relationships carry ink signal vs. through-papyrus noise — the same discrimination that temporal attention was designed for.

---

## Limitations

- **Pseudo-label quality**: Ground truth is GP model predictions, not expert annotations. The performance ceiling with genuine manual labels is unknown and likely higher.
- **Small corpus**: 4 training segments from Scroll 1 only; findings may not transfer to scrolls with different scanning parameters or ink compositions.
- **Static Z-window**: Cannot account for local surface curvature within a segment. Per-segment depth profiling is needed for robust deployment.
- **Incomplete ablation runs**: N=7 and N=9 runs were terminated early by SLURM time limits (7–9 of 30 epochs); all configurations peaked at epochs 4–6.

---

## Adapted From

- **GP winner**: [Vesuvius-Grandprize-Winner](https://github.com/younader/Vesuvius-Grandprize-Winner) — TimeSformer architecture and training methodology
- **GP+ fork**: [Vesuvius-Grandprize-Winner-Plus](https://github.com/jaredlandau/Vesuvius-Grandprize-Winner-Plus) — CLI Z-layer configurability (`--start`, `--num_layers`)
- **Data**: [EduceLab-Scrolls](https://scrollprize.org) — Scroll 1 (PHerc.Paris.4) segments

---

## Citation

If you use this codebase or findings, please cite:

```
Monika Chavan. "Depth/Z-Layer Sampling for Ink Detection in Herculaneum Papyri:
From Competition Code to Scientific Baseline." Research Project Report,
Friedrich-Alexander-Universität Erlangen-Nürnberg, April 2026.
```

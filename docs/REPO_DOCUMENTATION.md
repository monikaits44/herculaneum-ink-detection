# Repository Documentation — Z-Layer Ink Detection

## 1. Repository Overview

This repository implements an end-to-end pipeline for investigating how Z-layer (depth) selection affects ink detection in CT-scanned Herculaneum papyri. It was modeled after the [TROGS Greek Text Recognition](../reference/trogs_greek_text_recognition/) reference repository, adapting its organizational patterns (OmegaConf configs, model factory, experiment manager, SLURM scripts) for the Z-layer ink detection domain.

### Design Decisions

| Decision | Rationale |
|----------|-----------|
| OmegaConf YAML configs | Allows CLI overrides (e.g., `zlayer.start=30`) without code changes — critical for parameter sweeps |
| `build_model()` factory | Single entry point to instantiate either TimeSformer or UNet from config — mirrors reference repo pattern |
| ExperimentManager | Automatic run numbering, config snapshots, stdout logging — prevents result overwriting across SLURM jobs |
| Gaussian tile reassembly | Blends overlapping prediction tiles at inference time — eliminates seam artifacts at tile boundaries |
| Separate experiment scripts | Each experiment (A–E) is self-contained — can be submitted as independent SLURM jobs |

---

## 2. Configuration System

### 2.1 Config Hierarchy

```
configs/config.yaml              ← Base config (data paths, Z-layer, training, eval)
configs/models/model_*.yaml      ← Model-specific config (architecture, save name)
CLI overrides                    ← key=value pairs on command line
```

Configs are merged in order: base → model → CLI. Later values override earlier ones.

### 2.2 Key Config Sections

**`zlayer`** — Controls which depth layers are loaded:
- `start`: First layer index (0-indexed). Default 27.
- `num_layers`: How many consecutive layers. Default 10.
- `center_layer`: Papyrus surface center (layer 32). Used by experiment scripts.
- `intensity_clip`: Suppress values above 200 (metal artifacts).

**`tiling`** — Controls how segments are split into tiles:
- `tile_size`: 64×64 pixels (matches TimeSformer patch size).
- `stride`: 32 pixels (50% overlap for Gaussian blending).

**`train`** — Training hyperparameters:
- `train_segments` / `val_segments`: Segment IDs for train/val splits.
- `scheduler`: `'warmup_cosine'` (default), `'multistep'`, or `'onecycle'`.

**`loss`** — Composite loss from GP solution:
- 0.5 × DiceLoss + 0.5 × SoftBCE(smooth=0.25)

### 2.3 CLI Override Examples

```bash
# Change Z-layer window to 5 layers starting at 30
python inference.py ... zlayer.start=30 zlayer.num_layers=5

# Change learning rate and batch size
python trainer.py ... train.lr=1e-3 train.batch_size=16

# Switch device
python trainer.py ... device=cpu
```

---

## 3. Module Reference

### 3.1 `models.py`

**`TimeSformerInkDetector`** — Wraps `timesformer-pytorch` library.
- Input: `(B, N_layers, H, W)` → adds channel dim → `(B, N_layers, 1, H, W)`
- TimeSformer outputs `(B, decoder_dim)` → reshape to `(B, 1, 4, 4)` → bilinear upsample to `(B, 1, 64, 64)`
- Config keys: `dim`, `image_size`, `patch_size`, `num_frames`, `depth`, `heads`

**`UNet2DInkDetector`** — Wraps `segmentation-models-pytorch`.
- Input: `(B, N_layers, H, W)` directly as multi-channel input
- UNet outputs `(B, 1, H, W)` at full resolution
- Config keys: `encoder_name`, `encoder_weights`, `in_channels` (auto-synced from `zlayer.num_layers`)

**`build_model(arch_cfg)`** — Factory function, dispatches on `arch_cfg.type`.

### 3.2 `trainer.py`

Full training loop with:
- Composite loss (DiceLoss + SoftBCE)
- AdamW optimizer with warmup_cosine / multistep / onecycle scheduler
- Gradient clipping (default 5.0)
- NaN/Inf loss detection and skip
- Periodic validation with F0.5 and Dice metrics
- Best-model saving based on F0.5
- ExperimentManager integration for full audit trail

### 3.3 `inference.py`

Runs trained model on full segments:
- Pre-loads all Z-layers into memory for efficient tiling
- Uses `ZLayerInferenceDataset` with DataLoader for batched GPU inference
- Gaussian-weighted tile reassembly eliminates seam artifacts
- Auto-names output files: `{segment_id}_s{start}_n{num_layers}.png`
- Reports mean intensity, coverage, and runtime per segment

### 3.4 `evaluate.py`

Two modes:
1. **Config-based**: Uses OmegaConf config to find labels and settings
2. **Standalone**: `python evaluate.py --pred_dir ./preds --labels_dir ./labels`

Computes:
- With ground truth: F0.5, Dice, precision, recall
- Without ground truth: mean intensity, coverage, std intensity
- SSIM vs. baseline (when `--baseline_dir` provided)

### 3.5 `utils/dataset.py`

**`ZLayerDataset`** — Training/validation dataset:
- Pre-computes all (segment, row, col) tile positions at init
- Loads Z-layers per-tile from disk (lazy loading)
- Supports Z-axis augmentation (flip + shift from GP's `fourth_augment`)
- Handles reversed segments via `REVERSED_SEGMENTS` set
- Returns `(image, label, meta)` tuples

**`ZLayerInferenceDataset`** — Full-segment inference:
- Loads entire Z-layer stack for a segment into memory at init
- Tiles the full stack with configurable stride
- Returns `(tile, row, col)` tuples for reassembly

### 3.6 `utils/metrics.py`

| Function | Purpose |
|----------|---------|
| `fbeta_score()` | F-beta (default F0.5, competition metric) |
| `dice_score()` | Dice coefficient |
| `precision_recall()` | Precision and recall |
| `mean_intensity()` | Proxy: average prediction value |
| `prediction_coverage()` | Proxy: % pixels above threshold |
| `ssim_vs_baseline()` | Impact: how much config changes the output |
| `compute_all_metrics()` | Compute all available metrics at once |

### 3.7 `utils/visualization.py`

Pre-built plotting functions:
- `plot_ablation_curve()` — N vs. metric
- `plot_position_sweep()` — Start layer vs. metric
- `plot_sensitivity_heatmap()` — Leave-one-out sensitivity
- `plot_depth_profile()` — Intensity across Z-layers at sample points
- `plot_pareto_frontier()` — Quality vs. cost tradeoff
- `plot_prediction_comparison()` — Side-by-side prediction images
- `plot_cross_segment_stability()` — Per-segment metric bars with CV

### 3.8 `utils/experiment_manager.py`

Manages experiment runs:
```
outputs/experiments/run_1_exp_a_ablation/
├── config.yaml               # Frozen config snapshot
├── results.csv                # Per-config metrics
├── predictions/               # Prediction images
├── visualizations/            # Generated plots
├── training.log               # Full stdout mirror
└── ablation_results.json      # Experiment-specific output
```
- Atomic directory creation (race-condition safe for concurrent SLURM jobs)
- TeeStream mirrors stdout to log file

---

## 4. Experiment Scripts

### Exp A — Layer-Count Ablation (`experiments/run_ablation.py`)
- **Variable**: `num_layers` = 1, 3, 5, 7, 10
- **Method**: Centers window on layer 32, varies width symmetrically
- **Output**: Ablation curve, Pareto frontier (quality vs. runtime)

### Exp B — Window Position Sweep (`experiments/run_position_sweep.py`)
- **Variable**: `start_layer` = 24, 26, 28, 30, 32, 34, 36, 38
- **Method**: Fixed N=5, shifts window across depth
- **Output**: Position vs. metric curve, peak detection

### Exp C — Leave-One-Out Sensitivity (`experiments/run_leave_one_out.py`)
- **Variable**: Which layer to drop from baseline (e.g., 30–34)
- **Method**: Compare full prediction vs. dropped-layer prediction
- **Output**: Per-layer mean |ΔPrediction|, sensitivity heatmap

### Exp D — Cross-Segment Stability (`experiments/run_cross_segment.py`)
- **Variable**: Segment ID (all 176 Scroll 1 segments)
- **Method**: Run fixed config on every segment
- **Output**: Per-segment metrics, coefficient of variation, outlier detection

### Exp E — Failure Analysis (`experiments/run_failure_analysis.py`)
- **Input**: Predictions from Exp D
- **Method**: Rank by quality, analyze bottom 10 with heuristic classifiers
- **Output**: Failure type classification with evidence

---

## 5. Data Flow

```
Scroll segments (TIF/JPG layers on disk)
    ↓ load_layer_stack() — clip to [0, 200], normalize to [0, 1]
    ↓ ZLayerDataset — tile into 64×64 patches, stack Z-layers
    ↓ DataLoader — batch for GPU
    ↓ build_model() → TimeSformer or UNet → logits
    ↓ sigmoid → probabilities [0, 1]
    ↓ Gaussian tile reassembly → full-resolution prediction
    ↓ Save as PNG + compute_all_metrics()
    ↓ ExperimentManager → results.csv + visualizations/
```

---

## 6. Mapping to Reference Repo

| Reference (TROGS) | This Repo (Z-Layer) | Notes |
|-------------------|-------------------|-------|
| `configs/config.yaml` | `configs/config.yaml` | Adapted for Z-layer settings |
| `configs/models/*.yaml` | `configs/models/*.yaml` | TimeSformer + UNet instead of CNN-RNN |
| `models.py` + `build_model()` | `models.py` + `build_model()` | Same factory pattern |
| `trainer.py` (GTRTrainer) | `trainer.py` (ZLayerTrainer) | CTC loss → Dice+BCE loss |
| `evaluate.py` (CER/WER) | `evaluate.py` (F0.5/Dice) | Domain-specific metrics |
| `demo.py` (single image) | `inference.py` (full segment) | Tile-based instead of single-image |
| `utils/gtr_dataset.py` | `utils/dataset.py` | Line images → Z-layer volumes |
| `utils/preprocessing.py` | `utils/preprocessing.py` | Text image → CT scan preprocessing |
| `utils/transforms.py` | `utils/transforms.py` | OCR augmentations → Z-axis augmentations |
| `utils/metrics.py` | `utils/metrics.py` | CER/WER → F0.5/Dice/proxy |
| `utils/experiment_manager.py` | `utils/experiment_manager.py` | Extended with JSON + prediction saving |
| `experiments_execution/slurm_scripts/` | `slurm_scripts/` | Adapted for NHR@FAU cluster + experiments |
| N/A | `experiments/*.py` | New: automated experiment runners |
| N/A | `utils/visualization.py` | New: experiment-specific plotting |

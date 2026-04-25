# End-to-End Run Guide — Herculaneum Z-Layer Ink Detection

---

## 1. Data Overview

| Item | Detail |
|---|---|
| **Source** | Scroll 1, Herculaneum CT scans |
| **Raw layers per segment** | 65 Z-layers (depth slices, `00.tif` – `64.tif`) |
| **HPC-ready layers** | 9 per segment (layers `28–36`) in `data_hpc/scroll1/segments/` |
| **Segments on HPC** | 13 segments with layers |
| **Segments with pseudo labels** | 10 segments in `data/scroll1/pseudo_labels/` (each has `inklabels.png`) |
| **Tile size** | 64×64 px, stride 32 (training) or 64 (faster, ~30K tiles/epoch) |
| **Input tensor** | `(B, N_layers, 64, 64)` float32, clipped at 200, normalized to [0, 1] |

### Segment inventory (HPC-ready, 13 total)

| Segment ID | Has HPC layers | Has Pseudo Label | Role |
|---|---|---|---|
| `20230504125349` | ✓ (9 layers) | ✓ | Train |
| `20230504171956` | ✓ (9 layers) | ✓ | Train |
| `20230504225948` | ✓ (9 layers) | ✓ | Train |
| `20230504231922` | ✓ (9 layers) | ✓ | Train |
| `20230504223647` | ✓ (9 layers) | ✓ | Train |
| `20230504093154` | ✓ (9 layers) | ✓ | **Val** (largest label, 583K ink px) |
| `20230503225234` | ✓ (9 layers) | ✓ | Held-out test |
| `20230504094316` | ✓ (9 layers) | ✓ | Held-out test |
| `20230505093556` | ✓ (9 layers) | ✓ | Held-out test |
| `20230522181603` | ✓ (9 layers) | ✗ | Inference only |
| `20230531121653` | ✓ (9 layers) | ✗ | Inference only |
| `20230620230619` | ✓ (9 layers) | ✗ | Inference only |
| `20230702185753` | ✓ (9 layers) | ✗ | Inference only |

---

## 2. Train / Val / Test Split

### Supervised mode (`data.labels_dir=./data/scroll1/pseudo_labels`)

| Split | Segment IDs | Count |
|---|---|---|
| **Train** | `20230504125349`, `20230504171956`, `20230504225948`, `20230504231922`, `20230504223647` | 5 |
| **Validation** | `20230504093154` | 1 |
| **Held-out test** | `20230503225234`, `20230504094316`, `20230505093556` | 3 (have labels → F0.5 computable) |

### Self-supervised mode (`data.labels_dir=null`)

No ink labels needed. The **center Z-layer** is removed from the input stack and used as the MSE reconstruction target. All 13 HPC segments can be used for training.

> **Note:** Pseudo labels are produced by the GP winner model (not human-annotated ground truth). All F0.5/Dice metrics are measured against these pseudo labels.

---

## 3. Two Models

| | TimeSformer | UNet2D |
|---|---|---|
| **Architecture** | Vision Transformer (divided space-time attention) | EfficientNet-B4 encoder-decoder |
| **Z-layer handling** | Treated as video frames — depth ordering matters | Treated as input channels — no ordering assumed |
| **Config** | `configs/models/model_timesformer.yaml` | `configs/models/model_unet2d.yaml` |
| **Parameters** | ~23M | ~18M |
| **Speed (stride 64, GPU)** | ~2.5 h/epoch | ~1.5 h/epoch |
| **Loss (supervised)** | 50% Dice + 50% SoftBCE (smooth=0.25) | 50% Dice + 50% SoftBCE (smooth=0.25) |
| **Loss (self-supervised)** | MSE on sigmoid output | MSE on sigmoid output |
| **Optimizer** | AdamW, lr=3e-4, wd=1e-5 | AdamW, lr=3e-4, wd=1e-5 |
| **Scheduler** | Warmup-cosine (3 warmup epochs) | Warmup-cosine (3 warmup epochs) |

---

## 4. Recommended Epochs

| Scenario | Epochs | Rationale |
|---|---|---|
| **Supervised training (main run)** | **30** | Warmup-cosine schedule converges by epoch 25–30; SLURM scripts use 30 |
| **Self-supervised ablation (Exp A)** | **30 per N** | Fresh model trained per layer-count; 30 is sufficient for reconstruction |
| **Quick pipeline check** | **5** | Enough to confirm data loading, losses, and checkpointing work |
| **Extended if F0.5 still improving** | **50–100** | Only if val metric has not plateaued at epoch 30 |

---

## 5. Step-by-Step Execution

### STEP 0 — Verify GPU access

```bash
sbatch slurm_scripts/00_test_gpu.slurm
# Monitor: tail -f slurm_scripts/logs/test/output_*.log
# Wait for success before proceeding.
```

---

### STEP 1 — Train both models (run in parallel)

Submit from `tinyx.nhr.fau.de`:

```bash
# TimeSformer (30 epochs supervised, ~24 h on RTX 3080)
sbatch slurm_scripts/07_train_timesformer.slurm

# UNet2D (30 epochs supervised, ~24 h on RTX 3080)
sbatch slurm_scripts/06_train_unet.slurm

# Monitor both:
watch squeue -u $USER
```

**What these scripts do:**
- Train on 5 segments with pseudo labels (`data_hpc/scroll1/segments/`, layers 28–36)
- Validate every 5 epochs on segment `20230504093154`
- Save best model (by F0.5) to `outputs/experiments/run_*/best_model.pt`
- Save resume checkpoint to `checkpoints/resume_timesformer.pt` / `resume_unet2d.pt` after every epoch

**On login node** (uses `train_loop.sh` for auto-restart if killed at 1 h limit):

```bash
tmux new -s train_ts './train_loop.sh configs/models/model_timesformer.yaml'
tmux new -s train_un './train_loop.sh configs/models/model_unet2d.yaml'
# Attach later: tmux attach -t train_ts
```

---

### STEP 2 — Inference on held-out test segments

Replace `run_XX` with your actual run number from Step 1.

```bash
# TimeSformer
python inference.py configs/config.yaml configs/models/model_timesformer.yaml \
    resume=./outputs/experiments/run_XX/best_model.pt \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    --segments 20230503225234 20230504094316 20230505093556 \
    --out_dir ./outputs/inf_timesformer_test

# UNet2D
python inference.py configs/config.yaml configs/models/model_unet2d.yaml \
    resume=./outputs/experiments/run_YY/best_model.pt \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    --segments 20230503225234 20230504094316 20230505093556 \
    --out_dir ./outputs/inf_unet_test
```

---

### STEP 3 — Evaluate held-out segments

```bash
# TimeSformer evaluation
python evaluate.py \
    --pred_dir ./outputs/inf_timesformer_test \
    --labels_dir ./data/scroll1/pseudo_labels

# UNet2D evaluation
python evaluate.py \
    --pred_dir ./outputs/inf_unet_test \
    --labels_dir ./data/scroll1/pseudo_labels
```

Reports **F0.5**, Dice, precision, recall per segment.

---

### STEP 4 — Run Experiments A–E (after Step 1 completes)

#### Experiment A: Layer-Count Ablation

*Question: How many Z-layers are needed for good detection?*

```bash
sbatch slurm_scripts/02_exp_a_layer_count.slurm
# Trains fresh self-supervised model per N={3,5,7,11}, ~8 h total
```

Manual equivalent:
```bash
python experiments/run_ablation.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    --segments 20230503225234 20230522181603 20230531121653 \
    --layer_counts 3 5 7 11 \
    --train_epochs 30 \
    --out_base ./outputs/exp_a_ablation_gpu
```

#### Experiment B: Window Position Sweep

*Question: At which Z-depth is the ink signal strongest?*

Requires trained checkpoint from Step 1.

```bash
sbatch slurm_scripts/03_exp_b_position_sweep.slurm
# N=5 fixed, sweeps start=24,26,28,30,32,34,36,38 — inference only, ~4 h
```

Manual equivalent:
```bash
python experiments/run_position_sweep.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/timesformer_100epoch.pt \
    --segments 20230503225234 20230522181603 20230531121653 \
    --start_positions 24 26 28 30 32 34 36 38 \
    --num_layers 5 \
    --out_base ./outputs/exp_b_position_sweep_gpu
```

#### Experiment C: Leave-One-Out Sensitivity

*Question: Which individual layers contribute most to predictions?*

Requires trained checkpoint from Step 1.

```bash
sbatch slurm_scripts/04_exp_c_leave_one_out.slurm
# Masks each layer one-at-a-time for 3 segments — inference only, ~2 h
```

Manual equivalent:
```bash
python experiments/run_leave_one_out.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/timesformer_100epoch.pt \
    --segment 20230503225234 \
    --baseline_start 30 --baseline_n 5 \
    --out_base ./outputs/exp_c_leave_one_out_gpu
```

#### Experiment D: Cross-Segment Stability

*Question: Does the trained model generalize across all 13 segments?*

Requires trained checkpoint from Step 1.

```bash
sbatch slurm_scripts/05_exp_d_cross_segment.slurm
# Runs inference on all available segments, ~4 h
```

Manual equivalent:
```bash
python experiments/run_cross_segment.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    resume=./checkpoints/resume_timesformer.pt \
    --max_segments 20 \
    --out_base ./outputs/exp_d_cross_segment_gpu
```

#### Experiment E: Failure Analysis

*Question: Why do some segments fail? What failure type is it?*

Depends on Experiment D output.

```bash
sbatch slurm_scripts/08_exp_e_failure_analysis.slurm
# Classifies bottom-10 worst predictions, ~1 h
```

Manual equivalent:
```bash
python experiments/run_failure_analysis.py \
    configs/config.yaml configs/models/model_timesformer.yaml \
    resume=./checkpoints/resume_timesformer.pt \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    device=cuda \
    --pred_dir ./outputs/exp_d_cross_segment_gpu/predictions \
    --n_failures 10 \
    --out_dir ./outputs/exp_e_failure_analysis
```

---

## 6. Execution Order Summary

```
Day 1
├── STEP 0: sbatch 00_test_gpu.slurm            (5 min — confirm GPU works)
├── STEP 1a: sbatch 07_train_timesformer.slurm  (30 epochs, ~24 h)
└── STEP 1b: sbatch 06_train_unet.slurm         (30 epochs, ~24 h) [parallel]

Day 2 (after Step 1 finishes)
├── STEP 2+3: inference + evaluate on held-out  (~30 min per model)
├── sbatch 02_exp_a_layer_count.slurm           (~8 h, trains own models)
├── sbatch 03_exp_b_position_sweep.slurm        (~4 h, inference only) [parallel]
├── sbatch 04_exp_c_leave_one_out.slurm         (~2 h, inference only) [parallel]
└── sbatch 05_exp_d_cross_segment.slurm         (~4 h, inference only) [parallel]

Day 2 evening (after Exp D finishes)
└── sbatch 08_exp_e_failure_analysis.slurm      (~1 h)
```

---

## 7. Collecting and Aggregating Results

### Output directory map

| Experiment | Output directory | Key result files |
|---|---|---|
| Training | `outputs/experiments/run_*/` | `best_model.pt`, `metrics.json`, `training_log.csv` |
| Inference | `outputs/inf_*/` | `<seg_id>_s28_n9.png` (prediction images) |
| Exp A | `outputs/exp_a_ablation_gpu/n{3,5,7,11}/` | `ablation_results.json`, Pareto plot |
| Exp B | `outputs/exp_b_position_sweep_gpu/s{24..38}/` | `position_sweep_results.json`, sweep plot |
| Exp C | `outputs/exp_c_leave_one_out_gpu*/` | `sensitivity.json`, sensitivity heatmap |
| Exp D | `outputs/exp_d_cross_segment_gpu/predictions/` | per-segment PNGs, `cross_segment_results.json` |
| Exp E | `outputs/exp_e_failure_analysis/` | `failure_analysis.json`, annotated images |

### Compute metrics for any prediction directory

```bash
python experiments/compute_metrics.py \
    --pred_dir ./outputs/<any_pred_dir> \
    --labels_dir ./data/scroll1/pseudo_labels \
    --baseline_dir ./outputs/exp_b_position_sweep_gpu/s30 \
    --out_json ./outputs/metrics_summary.json
```

### Monitor SLURM jobs

```bash
watch squeue -u $USER          # live queue status
tail -f slurm_scripts/logs/train_timesformer/output_*.log   # training log
scancel -u $USER               # cancel all your jobs
```

---

## 8. Critical Constraints and Notes

1. **HPC layers are 28–36 only (9 layers).** Experiment A with N=11 and Experiment B with `start < 28` or `start > 28` will need full layers from `data/scroll1/segments/` (login node, slower). The `data_hpc` path is compute-node only.

2. **Pseudo labels ≠ human ground truth.** They are outputs of the GP winner model. All F0.5/Dice metrics are relative to these pseudo labels.

3. **Self-supervised mode** activates automatically when `data.labels_dir=null`. The center Z-layer is removed from the input (N−1 channels go in, center layer is predicted via MSE). Architecture `num_frames`/`in_channels` adjusts automatically in experiment scripts.

4. **Supervised mode** activates when `data.labels_dir=./data/scroll1/pseudo_labels`. All N layers are used as input. Target is `inklabels.png`. Loss = 50% Dice + 50% SoftBCE with smoothing=0.25.

5. **Reversed segments.** A hardcoded list in `utils/dataset.py` specifies segments with inverted Z-ordering. The stack is flipped automatically for those segments — no action needed.

6. **Checkpoint paths.** `checkpoints/resume_timesformer.pt` is overwritten after every epoch (for auto-resume). `outputs/experiments/run_*/best_model.pt` is saved only when val F0.5 improves.

7. **Threshold.** Binarization threshold for all metrics is `0.4` (configurable via `eval.threshold`). F0.5 is the competition metric (precision-weighted, β=0.5).

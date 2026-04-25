# Research Plan: Depth/Z Sampling for Ink Detection
*Last updated: 2026-04-09*

---

## Training Status (Critical Assessment)

### Jobs currently running
| Job | Model | Node | Progress |
|-----|-------|------|----------|
| 1568613 | UNet (EfficientNet-B4) | tg080 | Epoch 1 — 15% (≈18h left) |
| 1568614 | TimeSformer | tg084 | Epoch 1 — 16% (≈19h left) |

### Issue 1 — Training mode is SELF-SUPERVISED, not supervised
**Problem**: Both SLURM scripts use `labels_dir: null`. The models learn to reconstruct  
the center Z-layer from surrounding layers — **not** to detect ink. This is why  
`F0.5 = 0.0000` in all CPU runs and why GPU runs will produce the same result.

**Consequence**: All current experiment outputs (exp_a, exp_b, exp_c, exp_d) use  
proxy metrics only — `mean_intensity`, `coverage@0.4`, `coverage@0.5` — because  
`n_with_gt = 0`. No real ink detection metrics exist yet.

### Issue 2 — GPU training is too slow for 100 epochs
**Numbers**: UNet — 3787 steps/epoch × 5.96 s/step ≈ **6.3 h per epoch**; 24h job limit  
→ completes **≈ 1 epoch** only. TimeSformer is worse (≈7.9 h/epoch).  
Root cause: NFS data loading bottleneck; 121,214 samples loaded lazily from TIF files.

### What IS solved
- Jobs submit, initialize, and train without crashing
- GPU is detected and used
- Data pipeline (tiling, augmentation, dataloader) is functionally correct
- Self-supervised reconstruction loss converges (0.33 → 0.28 over 100 epochs on CPU)

---

## What Needs to Change (Minimal, Targeted Fixes)

### Fix A — Enable supervised training with pseudo-labels

Pseudo-labels exist and are accessible on login nodes:
```
data/scroll1/pseudo_labels/
  20230503225234/  inklabels.png  ✓
  20230504093154/  inklabels.png  ✓
  20230504094316/  inklabels.png  ✓   ← 3 segments have Z-layers in data_hpc
  20230504125349/  inklabels.png  (no data_hpc layers)
  20230504171956/  inklabels.png  (no data_hpc layers)
  20230504225948/  inklabels.png  (no data_hpc layers)
  20230504231922/  inklabels.png  (no data_hpc layers)
  20230505093556/  inklabels.png  (no data_hpc layers)
  20230522181603/  inklabels.png  ✓
  20230504223647/  (soft label only)
```

**Step 1**: Copy missing labeled segments to data_hpc. From login node:
```bash
for seg in 20230504125349 20230504171956 20230504225948 20230504231922 20230505093556; do
    mkdir -p data_hpc/scroll1/segments/$seg/layers
    cp -r data/scroll1/segments/$seg/layers/layer_0[23]*.tif \
          data_hpc/scroll1/segments/$seg/layers/ 2>/dev/null || true
    # Layers 28–36 only (indices 28–36 = files layer_028.tif ... layer_036.tif)
done
```
> If symlink in data/scroll1/segments is not reachable, copy from `/home/atuin/b292dc/b292dc10/Herculaneum/scroll1/segments/`.

**Step 2**: Update SLURM script `06_train_unet.slurm` — add these two overrides:
```bash
python trainer.py \
    configs/config.yaml \
    configs/models/model_unet2d.yaml \
    device=cuda \
    data.scroll1_segments=./data_hpc/scroll1/segments \
    data.labels_dir=./data/scroll1/pseudo_labels \
    train.train_segments=[20230503225234,20230504093154,20230504094316,20230504125349,20230504171956,20230504225948,20230504231922,20230505093556,20230522181603] \
    train.val_segments=[20230504223647] \
    train.num_epochs=30 \
    train.num_workers=8 \
    arch.encoder_weights=null \
    train.batch_size=32
```
Do the same in `07_train_timesformer.slurm`.

### Fix B — Reduce epoch time (data loading bottleneck)

Option B1 — Non-overlapping tiles (fastest fix, no code change):
```bash
tiling.stride=64   # was 32 → 4× fewer samples (121K → ~30K)
```
Estimated new epoch time: ~1.5h for UNet → ~16 epochs in 24h. That is enough.

Option B2 — Pre-cache patches to /tmp/scratch on compute node (requires code change in dataset.py):
Not needed if B1 suffices.

### Recommended action right now
```bash
# 1. Let current jobs finish (they produce usable self-supervised weights)
# 2. After jobs complete (or after 20h), submit new supervised jobs:
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "
  cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
  sbatch slurm_scripts/06_train_unet.slurm    # with fixes A+B applied
  sbatch slurm_scripts/07_train_timesformer.slurm
"
```

---

## Experiments to Carry Out

All experiments already have CPU runs with proxy metrics. The priority is to  
**re-run them with supervised models and real F0.5 metrics**.  
Each experiment is cheap to run (minutes on GPU or CPU once model is trained).

### Experiment A — Layer-Count Ablation *(primary)*
**Question**: When does adding layers stop helping? Is there a diminishing-returns knee?

| Config | N layers | Center | Input channels |
|--------|----------|--------|----------------|
| n=1 | 1 | 32 | — (skip; needs ≥2) |
| n=3 | 3 | 32 | 2 |
| n=5 | 5 | 32 | 4 |
| n=7 | 7 | 32 | 6 |
| n=11 | 11 | 32 | 10 |

```bash
python experiments/run_ablation.py configs/config.yaml configs/models/model_unet2d.yaml \
    --segments 20230503225234 20230504093154 20230504094316 \
    --layer_counts 3 5 7 11 \
    --train_epochs 30 \
    --out_dir outputs/exp_a_ablation_supervised
```

**Expected output** (to show in report):  
- Curve: F0.5 vs N — expect plateau at N=5–7  
- Runtime table: seconds/inference vs N  
- PNG grid: side-by-side predictions for same ROI at N=3,5,7,11

---

### Experiment B — Position Sweep *(primary)*
**Question**: Which Z-depth window gives best ink signal? Does the optimal position vary by segment?

Sweep center layer from 24 to 38 in steps of 2, keeping N=5 fixed.

```bash
python experiments/run_position_sweep.py configs/config.yaml configs/models/model_unet2d.yaml \
    --segments 20230503225234 20230504093154 \
    --start_positions 24 26 28 30 32 34 36 38 \
    --num_layers 5 \
    --train_epochs 30 \
    --out_dir outputs/exp_b_position_supervised
```

**Expected output**:  
- Curve: F0.5 vs window center — expect peak near layer 30–34  
- Per-segment comparison: does best position generalize?

---

### Experiment C — Leave-One-Out Layer Sensitivity *(secondary)*
**Question**: Which single layer contributes most to detection? Which can be dropped safely?

With N=5 (layers 30–34), drop one layer at a time → N=4 model.

```bash
python experiments/run_leave_one_out.py configs/config.yaml configs/models/model_unet2d.yaml \
    --segments 20230503225234 20230504093154 \
    --base_start 30 --base_n 5 \
    --train_epochs 30 \
    --out_dir outputs/exp_c_leave_one_out_supervised
```

**Expected output**:  
- Bar chart: ΔMSE or ΔF0.5 when each layer is dropped  
- Identifies most and least critical layer

---

### Experiment D — Cross-Segment Generalization *(secondary)*
**Question**: Does a model trained on one segment generalize to others?

Train on segments {A, B, C}, evaluate on held-out segments {D, E}.  
Repeat leaving out each segment once.

```bash
python experiments/run_cross_segment.py configs/config.yaml configs/models/model_unet2d.yaml \
    --out_dir outputs/exp_d_cross_segment_supervised
```

**Expected output**:  
- Table: train-segment vs test-segment F0.5 matrix (5×5)  
- Highlights: which segments are hardest to generalize to?

---

### Experiment E — Failure Analysis *(supporting)*
**Question**: Where does the model fail and why?

Analyze 10 lowest-scoring predictions from Experiment A/B output.

```bash
python experiments/run_failure_analysis.py configs/config.yaml configs/models/model_unet2d.yaml \
    --pred_dir outputs/exp_a_ablation_supervised \
    --labels_dir data/scroll1/pseudo_labels \
    --top_k 10 \
    --out_dir outputs/exp_e_failure_supervised
```

**Expected output**:  
- `failure_analyses.json` with segment-level quality scores  
- Hypotheses: metal contamination, boundary effects, thin layers, off-center sampling

---

## Output Artifacts for Final Report

These are the concrete deliverables. Each maps to a research question.

### Table 1 — Model training summary
| Model | epochs | train loss | val F0.5 | Dice | params |
|-------|--------|------------|----------|------|--------|
| UNet (CPU, 100ep, self-sup) | 100 | 0.282 | 0.00 | 0.00 | 20.2M |
| TimeSformer (CPU, 100ep, self-sup) | 100 | 0.281 | 0.00 | 0.00 | 38.0M |
| UNet (GPU, supervised) | TBD | TBD | **target ≥0.4** | TBD | 20.2M |
| TimeSformer (GPU, supervised) | TBD | TBD | **target ≥0.4** | TBD | 38.0M |

> **Critical note**: F0.5 = 0 on CPU models is expected (self-supervised mode, no labels).  
> The F0.5 metric on GPU models is the key indicator — if still 0, there is a supervision bug.

---

### Figure 1 — Exp A: F0.5 vs Layer Count (ablation curve)
- X axis: N ∈ {3, 5, 7, 11}
- Y axis: F0.5 score
- Error bars across segments
- **Answers**: "When does more depth stop helping?"

---

### Figure 2 — Exp B: F0.5 vs Window Position (position sweep)
- X axis: center layer ∈ {24, 26, 28, 30, 32, 34, 36, 38}
- Y axis: F0.5
- Separate lines per segment
- **Answers**: "Which depth window contains the ink signal?"

---

### Figure 3 — Exp C: Layer sensitivity bar chart
- X axis: dropped layer index (30, 31, 32, 33, 34)
- Y axis: ΔF0.5 = baseline − dropped
- **Answers**: "Which layer is most critical?"

---

### Figure 4 — Exp D: Cross-segment generalization matrix
- 5×5 heatmap: rows = train segment, columns = test segment, values = F0.5
- **Answers**: "Are Z-layer selection rules transferable?"

---

### Figure 5 — Exp E: Failure case visual grid
- 3×4 grid of worst predictions + ground truth overlay
- Each cell annotated with hypothesis (contamination, edge, etc.)
- **Answers**: "What causes false positives and false negatives?"

---

### Figure 6 — Runtime vs layer count (Pareto plot)
- X axis: inference time (seconds)
- Y axis: F0.5
- Points: N=3,5,7,11
- **Answers**: "What is the N that balances quality and speed?"

---

## Recommended Selection Rules (Target Conclusion)

After experiments, derive these rules (fill in based on results):

| Rule | Hypothesis | Evidence from experiment |
|------|-----------|--------------------------|
| Use N=5–7 layers | Diminishing returns above N=7 | Exp A plateau |
| Center at layer 30–34 | Ink signal strongest near papyrus surface | Exp B peak |
| Layer 32 is most critical | Removing it causes largest F0.5 drop | Exp C |
| Rules generalize across segments | Cross-segment F0.5 stays within 0.05 | Exp D |
| Avoid layers <28 and >36 | High noise / artifacts outside core band | Exp B falloff |

---

## Step-by-Step Action Checklist

```
[ ] 1. Wait for current GPU jobs to finish (≈20h from now)
        - They produce 1-epoch self-supervised weights
        - Useful as feature extractor baseline; not sufficient for ink detection

[ ] 2. Copy missing labeled segments to data_hpc (5 segments)
        - Need: 20230504125349, 20230504171956, 20230504225948, 20230504231922, 20230505093556
        - Layers 28–36 only (~9 TIF files each, ~50MB per segment)

[ ] 3. Edit 06_train_unet.slurm and 07_train_timesformer.slurm
        - Add: data.labels_dir=./data/scroll1/pseudo_labels
        - Add: tiling.stride=64  (reduces epoch time to ~1.5h)
        - Reduce: train.num_epochs=30 (sufficient for supervised convergence)
        - Use: labeled 9 segments as train, 1 as val

[ ] 4. Submit supervised GPU jobs
        - Expected: ~30 epochs × 1.5h ≈ 45h; split across 2 jobs if needed
        - Cancel and resubmit mid-run to get partial checkpoints

[ ] 5. Once first checkpoint saved (epoch 5+), run experiments:
        python experiments/run_ablation.py ...
        python experiments/run_position_sweep.py ...
        python experiments/run_leave_one_out.py ...
        python experiments/run_cross_segment.py ...

[ ] 6. Run failure analysis on worst predictions

[ ] 7. Collect artifacts into report figures (see above)
```

---

## What Can Be Used From Existing Outputs (Right Now)

Even without supervised training, the existing outputs are valid for:

| Existing output | Usable as | Limitation |
|----------------|-----------|------------|
| `exp_a_ablation/` PNG predictions | Qualitative visual — show ink-like patterns | No F0.5; only intensity |
| `exp_b_position_sweep/` PNG grid | Show that different windows differ visually | No ground-truth comparison |
| `exp_c_leave_one_out/` PNGs | Show layer sensitivity qualitatively | Cannot rank by F0.5 |
| `unet_100epoch/final_model.pt` | Feature extractor; reconstruction quality ~0.28 BCE | Cannot detect ink |
| `failure_analyses.json` | Hypothesis list (metal_contamination etc.) | Rankings from proxy score |

**Do not present proxy metrics (coverage@0.4) as ink detection accuracy in the report.**  
Label them clearly as "reconstruction confidence" or "prediction activation" metrics.

---

## Critical Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Supervised GPU jobs still show F0.5 = 0 | Low if labels_dir is set | High | Check eval.threshold; ensure inklabels.png pixel range is 0/255 not 0.0/1.0 |
| data_hpc copy fails (quota) | Medium | Medium | Use only 3 existing labeled segments for training |
| Job time limit hit before convergence | Medium | Low | Checkpoint every 5 epochs; use `resume` in config |
| Pseudo-labels are noisy | Unknown | Medium | Use `inklabels_soft.png` as soft target; report as limitation |
| Cross-segment results show near-zero generalization | Possible | Low (expected) | Frame as finding: Z-layer rules are segment-specific |


Experiment	Question	Report artifact
A Layer-count ablation	When does adding layers stop helping?	Fig: F0.5 vs N={3,5,7,11}
B Position sweep	Which depth window captures ink?	Fig: F0.5 vs center layer 24–38
C Leave-one-out	Which single layer matters most?	Bar: ΔF0.5 per dropped layer
D Cross-segment	Do rules transfer across ROIs?	Heatmap: 5×5 train/test F0.5
E Failure analysis	What drives false positives?	Visual grid + hypothesis table

# Vesuvius Grand Prize Winner — Comprehensive Analysis

> Reference: [scrollprize.org/grandprize](https://scrollprize.org/grandprize) |
> [github.com/younader/Vesuvius-Grandprize-Winner](https://github.com/younader/Vesuvius-Grandprize-Winner) |
> Announced: **February 5, 2024**

---

## 1. The 5 W's

### WHO

| Person | Background | Prior Role |
|--------|-----------|------------|
| **Youssef Nader** | Egyptian PhD student in Berlin | 2nd-place First Letters Prize (Oct 2023) — read first readable columns |
| **Luke Farritor** | 21-year-old college student & SpaceX intern, Nebraska | 1st-place First Letters Prize — first to read a whole word ("ΠΟΡΦΥΡΑϹ", purple) from inside a scroll |
| **Julian Schilliger** | Swiss robotics student, ETH Zürich | Won 3× Segmentation Tooling Prizes; built Volume Cartographer enhancements |

All three had been active community contributors since the competition launched in March 2023. They formed a superteam after each independently winning milestone prizes.

Prize: **$700,000 USD** (Grand Prize) | 3 runner-up teams each received $50,000.

---

### WHAT

A first-of-its-kind machine learning solution to virtually unwrap and read a **2,000-year-old carbonized Herculaneum papyrus scroll** (PHerc.Paris. 4, Institut de France) that had not been read since 79 AD.

The submission delivered:
- **15 columns of never-before-seen text** — more than **2,000 characters** in total
- 4 passages of ≥140 characters each, with ≥85% of characters recoverable — meeting the exact grand prize criteria
- Results confirmed across **3 independent model architectures**
- New scroll surface segments from a novel auto-segmentation pipeline

The text content: A philosophical treatise on Epicurean pleasure, likely by **Philodemus of Gadara**, discussing whether scarce goods bring more pleasure than abundant ones.

---

### WHEN

| Milestone | Date |
|-----------|------|
| Vesuvius Challenge launched | March 15, 2023 |
| Luke Farritor reads first word ("purple") | ~September 2023 |
| Youssef Nader reads first columns | October 2023 |
| Grand Prize submission deadline | January 1, 2024 (midnight) |
| Review completed by papyrologists | January 2024 |
| **Winner announced** | **February 5, 2024** |
| Public celebration at Getty Villa, LA | March 16, 2024 |

---

### WHERE

- **Scrolls stored**: Biblioteca Nazionale di Napoli, Naples, Italy
- **CT scanning**: Diamond Light Source particle accelerator, Oxfordshire, UK (parallel X-ray beam, high flux, sub-voxel resolution)
- **Teams**: Nader (Berlin), Farritor (Nebraska/CA), Schilliger (Zürich) — fully distributed
- **Compute**: GPU training on multiple segments; Docker-containerized reproducible environment
- **Data server**: Custom download server for scroll segment volumes (~250 GB per scroll)

---

### WHY

The **Herculaneum Papyri** are the only surviving library from classical antiquity. ~800 scrolls exist, all carbonized, impossible to physically unroll without destruction. CT scanning provides the 3D density map; the challenge was detecting ink-on-carbon contrast (tiny, ~1 voxel signal) in high-noise volumes.

Goals achieved:
- Proved ink is detectable in CT without physical unrolling
- Unlocked path to reading potentially **tens of thousands** of buried scrolls
- Potential contents: lost works of Aristotle, Livy, Sappho, Epicurus — unknown until read

---

## 2. Models Used

### 2.1 Canonical Model — TimeSformer (Primary)

The **winning image** comes from this model. Architecture from [`timesformer-pytorch`](https://github.com/lucidrains/TimeSformer-pytorch).

```
Class:     TimeSformer (divided space-time attention)
Framework: PyTorch Lightning (RegressionPLModel)

Hyperparameters:
  dim         = 512
  image_size  = 64
  patch_size  = 16
  num_frames  = 26         # Z-layers 17..42 (0-indexed)
  num_classes = 16         # → view as (1, 4, 4) spatial output
  channels    = 1
  depth       = 8
  heads       = 6
  dim_head    = 64
  attn_dropout = 0.1
  ff_dropout   = 0.1

Input shape:   (B, 26, 64, 64)  — 26 Z-layers, 64×64 patch
Output shape:  (B, 1, 4, 4)     — low-res logit grid
Final output:  (B, 1, 64, 64)   — after ×16 bilinear upsample + sigmoid
Parameters:    ~37.96 million
```

**Input data:**
- Z-layers **17–42** (inclusive), i.e. 26 layers centered near papyrus surface
- Intensity clipped at **200** (removes extreme high-density artefacts)
- Segments from known reversed Z-ordering (`REVERSED_SEGMENTS` list) are flipped

**Inference tiling:**
- Tile size: **64×64**
- Stride: **21** pixels (= tile_size // 3 = dense 67% overlap)
- Reassembly: Gaussian kernel weighted averaging (soft stitching)
- Padding: segment padded to multiple of 256 before tiling

---

### 2.2 Supporting Model — ResNet3D-101

```
Architecture:  ResNet3D-101
Pretrained:    Kinetics-400 (video action recognition transfer)
Script:        train_resnet3d.py / inference_resnet3d.py
Purpose:       Independent verification; cross-architecture agreement
```

---

### 2.3 Supporting Model — I3D (Inflated 3D ConvNet)

```
Architecture:  I3D with non-local block + max-pooling
Checkpoint:    wild14_deduped_64_pretrained2_..._i3depoch=3.ckpt (1.4 GB)
Purpose:       Third independent architecture for hallucination prevention
```

The canonical checkpoint released is `timesformer_wild15_..._i3depoch=12.ckpt` — the I3D naming in the filename refers to a training lineage/dataset tag, not model type.

---

## 3. Training Configuration

### 3.1 Core Training Setup

| Parameter | Value |
|-----------|-------|
| Epochs | **30** (CFG.epochs) — best checkpoint around epoch 12–20 |
| Max epochs in trainer | 20 (Trainer config; training continued in subsequent runs labeled "wild14", "wild15", etc.) |
| Batch size | 196 (train & validation) |
| Tile size | 64×64 |
| Training stride | tile_size // 8 = **32** (moderate overlap for training) |
| Input Z-layers | 17–42 (26 channels) |
| Learning rate | 3×10⁻⁵ |
| Weight decay | 1×10⁻⁶ |
| Optimizer | AdamW |
| Precision | 16-mixed (AMP) |
| Gradient clipping | norm, val=1.0 |

### 3.2 Loss Function

```python
loss = 0.5 * DiceLoss(mode='binary')
     + 0.5 * SoftBCEWithLogitsLoss(smooth_factor=0.25)
```

Identical to our implementation. The `smooth_factor=0.25` prevents overconfident predictions (equivalent to label smoothing).

### 3.3 Learning Rate Schedule

1. **Warmup**: GradualWarmupSchedulerV2 — 1 epoch linear warmup to base LR
2. **Decay**: CosineAnnealingLR — 10 epochs, min LR = 1×10⁻⁶

### 3.4 Data Augmentation (Training)

| Augmentation | Parameters |
|-------------|------------|
| Resize | 64×64 |
| HorizontalFlip | p=0.5 |
| VerticalFlip | p=0.5 |
| RandomBrightnessContrast | p=0.75 |
| ShiftScaleRotate | rotate ±360°, shift 0.15, scale 0.15, p=0.75 |
| Noise/Blur (OneOf) | GaussNoise, GaussianBlur, MotionBlur, p=0.4 |
| CoarseDropout | 2 holes, max 20% of tile, p=0.5 |
| **4th augment (custom)** | Temporal Z-layer random crop + shuffle + cutout |
| Normalize | mean=0, std=1 per channel (no ImageNet normalization) |

The **4th augment** (temporal Z-layer augmentation) randomly crops 18–26 consecutive Z-layers, pastes them at a random position, and randomly zeros out up to 2 layers. This makes the model robust to Z-layer position shifts.

### 3.5 Dataset

- **Source**: Scroll 1 (PHerc.Paris. 4), scanned at Diamond Light Source
- **Training segments**: ~20 named segments (20231210121321, 20231022170901, 20231106155351, 20231005123336, 20230820203112, 20230826170124, 20230702185753, 20230522215721, 20230531193658, 20230903193206, 20230902141231, 20231007101615, 20230929220926, recto, 20231016151000, 20231012184423, 20231031143850, and others)
- **Validation strategy**: Rotating single validation fold — one segment held out at a time (e.g., `valid_id='20231210121321'`)
- **Label quality**: ~**15 rounds** of iterative label expansion and cleaning from First Letters Prize through Grand Prize submission
- **Tile sampling filter**: Only tiles where ≥1 pixel in the label mask OR validation segment; papyrus mask filters out background

---

## 4. Evaluation Criteria — How the Winner Was Determined

### 4.1 Primary Criterion (Prize Criteria)

The Grand Prize was **NOT evaluated by automated metrics like F0.5 or Dice**. It was judged by human papyrologists:

| Criterion | Threshold | Result |
|-----------|-----------|--------|
| Number of passages | ≥4 | ✅ Met |
| Characters per passage | ≥140 each | ✅ Met |
| Character recovery rate | ≥85% per passage | ✅ Met |
| Total columns | — | 15 columns (!) |
| Total characters | — | >2,000 |

> "Working independently, each member of our team of papyrologists recovered more text from this submission than any other."
> — Vesuvius Challenge judges

The organizers initially assigned **<30% probability** of anyone meeting these criteria within the competition year.

### 4.2 Anti-Hallucination Verification

Multiple layers of verification were used:

1. **Technical Reproduction**: Review team independently reproduced all code and outputs
2. **Multi-Architecture Agreement**: TimeSformer, ResNet3D-101, and I3D all produced consistent letter patterns — ruling out model-specific hallucinations
3. **Multi-Fold Validation**: Results consistent across different held-out validation folds
4. **Output Window Size Study**: Varying input/output window sizes produced same letter patterns
5. **Small Output Windows**: Model operates at tile level (64×64), not sequence level — cannot hallucinate Greek text from language model priors
6. **Cross-Team Consistency**: Runner-up teams using independent methods produced nearly identical text — strongest corroboration

### 4.3 Training Monitoring (WandB)

During training, the team monitored:
- `train/total_loss` (logged per step and per epoch)
- `val/total_loss`
- Validation segmentation maps (logged as images to WandB)
- Best model checkpointed by `monitor='train/total_loss', mode='min'`

---

## 5. Submission Artifacts

| Artifact | Description |
|---------|-------------|
| **Ink detection images** (primary) | 15 columns of readable Greek text — TimeSformer 64×64 predictions |
| **Multi-architecture predictions** | ResNet3D-101 and I3D outputs confirming the same text |
| **ThaumatoAnakalyptor** | Auto-segmentation pipeline (Julian Schilliger) that produced new scroll surfaces, including the outermost wrap |
| **New segments** | Previously unseen papyrus areas revealed by auto-segmentation |
| **Re-validating segments** | Re-segmented known areas with higher quality to confirm earlier findings |
| **Open-source code** | Full training + inference code on GitHub (MIT license), released as prize condition |
| **Model weights** | Canonical TimeSformer checkpoint (~435 MB) + I3D variant (~1.4 GB) on Google Drive |
| **Docker environment** | Fully reproducible training environment |
| **Ink labels** | Refined ink annotation files for all training segments (15 revision rounds) |

---

## 6. Qualitative Results

### What the Scroll Says

The text is from **Philodemus of Gadara** (Epicurean philosopher, ~110–40 BC), likely from his treatise *On Music* (known Book 4):

> *"as too in the case of food, we do not right away believe things that are scarce to be absolutely more pleasant than those which are abundant."*

Themes: **pleasure, music, food, senses** — a philosophical argument that scarcity does not dictate pleasure quality, centered in Epicurean thought. The final paragraph critiques Stoics for having "nothing to say about pleasure."

A person named **Xenophantus** (celebrated flute-player of antiquity) is mentioned in the opening, suggesting the text concerns music and sensory pleasure comparably.

### Visual Output Quality

The canonical TimeSformer 64×64 submission image shows:
- Clearly legible Greek uncial letters
- High spatial coherence across columns
- Consistent ink signal verified in CT voxel data
- Novel segments showing writing on the scroll's **outermost wrap** (not previously segmented)

---

## 7. Quantitative Results

### 7.1 Competition Scale

| Metric | Value |
|--------|-------|
| Scroll coverage read | ~5% of Scroll 1 |
| Characters recovered | >2,000 |
| Columns revealed | 15 |
| Characters per passage (best) | >140 per 4 passages |
| Recovery rate | ≥85% |
| Other submissions read | Second-best runner-up teams (3-way tie, $50K each) |

### 7.2 Our Direct Comparison (Segment 20230504223647)

Evaluated on the held-out test segment from this project (pseudo-labels as GT proxy). Threshold = 0.4.

| Model | F0.5 ↑ | Dice ↑ | Precision ↑ | Recall ↑ | Inf. Time |
|-------|--------|--------|-------------|----------|-----------|
| **GP Winner TimeSformer** (canonical, epoch ~12) | **0.4285** | 0.2714 | **0.6976** | 0.1685 | 12.4s |
| Ours UNet2D 30ep | 0.1724 | 0.1330 | 0.2149 | 0.0963 | 3.5s |
| Ours TimeSformer 30ep | 0.3513 | 0.2347 | 0.5254 | 0.1511 | 1.2s |
| Ours UNet2D 80ep | **0.4739** | **0.5269** | 0.4441 | **0.6478** | 3.6s |
| Ours TimeSformer 80ep | 0.4179 | 0.3257 | 0.5151 | 0.2382 | 2.2s |

**Interpretation:**
- GP Winner has the highest **Precision (0.6976)** — it is very conservative, predicting only the highest-confidence ink pixels. This favors human readability (clean letters, minimal noise).
- Our UNet2D 80ep has higher **F0.5, Dice, and Recall** — it recovers more ink pixels but with more false positives.
- GP Winner's lower Recall (0.1685) is by design — for scroll reading, sharp and legible letters matter more than detecting every trace of ink.
- The GP model uses 26 Z-layers vs. our 5 — a significant advantage in available signal.

**Key caveat**: These numbers are on pseudo-labels (not ground truth human annotations), so only relative ordering is meaningful, not absolute values.

---

## 8. Architectural Differences vs. Our Approach

| Aspect | GP Winner | Our Implementation |
|--------|-----------|-------------------|
| Primary architecture | TimeSformer (video transformer) | UNet2D + TimeSformer |
| Input Z-layers | 26 (layers 17–42) | 5 (layers 30–34) |
| Tile size | 64×64 | 64×64 |
| Inference stride | 21 (67% overlap) | 32 (50% overlap) |
| Output resolution | (1,4,4) → ×16 upsample | Full resolution (1,64,64) |
| # Parameters | 37.96M | UNet2D ~7M, TS ~14M |
| Training epochs | ~30 (best ≈ epoch 12) | 30 / 80 |
| Label rounds | 15 iterative refinements | 1 (pseudo-labels) |
| Architectures submitted | 3 (TS + ResNet3D + I3D) | 2 (UNet2D + TS) |
| Training data | ~20 scroll segments | 4 scroll segments |
| Framework | PyTorch Lightning | Custom PyTorch |
| Loss | 0.5×Dice + 0.5×SoftBCE(0.25) | 0.5×Dice + 0.5×SoftBCE(0.25) |

---

## 9. Key Innovations & Recommendations

### 9.1 What Made GP Winner Win

1. **Iterative label refinement (15 rounds)** — The biggest single differentiator. Labels started as coarse crackle-pattern annotations and were progressively refined using model outputs. Each round improved label quality and expanded coverage.

2. **Temporal Z-layer augmentation ("4th augment")** — Random crop + shuffle + cutout of Z-layers during training. Makes the model invariant to small depth offsets and partial layer availability.

3. **Multi-architecture ensemble** — TimeSformer + ResNet3D + I3D. Forces agreement across learned representations; if only one model shows a letter, it is suspicious. Used as hallucination guard, not just accuracy boost.

4. **Deep Z-stack input (26 layers)** — Using layers 17–42 captures the full papyrus thickness with context above and below the ink layer, providing richer 3D signal.

5. **Label smoothing (0.25)** — Prevents overconfident predictions on noisy boundaries. Critical given that ink boundaries are physically fuzzy at sub-voxel scale.

6. **ThaumatoAnakalyptor auto-segmentation** — Generated entirely new scroll surfaces not available before, enabling fresh predictions free from prior label bias.

7. **Dense inference overlap (stride = tile_size/3)** — 67% tile overlap at inference time ensures every pixel benefits from multiple predictions, reducing tiling artefacts.

### 9.2 Recommendations for Future Work

| Recommendation | Rationale |
|---------------|-----------|
| **Expand Z-layer input to 26+** | GP uses 26 layers; our 5-layer window misses ~80% of the available signal. This is the highest-leverage improvement. |
| **Iterate label quality (pseudo-label refinement loop)** | Pseudo-labels trained on self → predict → retrain cycle mirrors GP's 15-round process. Already partially implemented. |
| **Add ResNet3D or I3D as third architecture** | Provides independent verification and ensemble diversity. Reduces reliance on any single model. |
| **Extend training to 50–100 epochs** | Our 80ep models showed measurable gains over 30ep; longer training with cosine decay likely continues improving. |
| **Use ThaumatoAnakalyptor segments** | Julian's auto-segmentation outputs are in `data/scroll1/thaumato_outputs/` — these haven't been fully leveraged for training. |
| **Reduce inference stride to tile_size/3 (≈21)** | GP's 21-pixel stride creates cleaner predictions than our 32-pixel stride; test on held-out segment. |
| **Adopt WandB for prediction visualization** | GP logged validation maps as images per epoch — enables early detection of overfitting or texture hallucination. |
| **Increase training segments** | GP used ~20 segments; we used 4. More segments = more label diversity, better generalization. |

---

## 10. References & Resources

| Resource | Link |
|---------|------|
| Official announcement | [scrollprize.org/grandprize](https://scrollprize.org/grandprize) |
| GP Winner GitHub (archived) | [github.com/younader/Vesuvius-Grandprize-Winner](https://github.com/younader/Vesuvius-Grandprize-Winner) |
| Continued development | [github.com/ScrollPrize/villa/tree/main/ink-detection](https://github.com/ScrollPrize/villa/tree/main/ink-detection) |
| ThaumatoAnakalyptor | [github.com/schillij95/ThaumatoAnakalyptor](https://github.com/schillij95/ThaumatoAnakalyptor) |
| TimeSformer paper | [arxiv.org/abs/2102.05095](https://arxiv.org/abs/2102.05095) |
| timesformer-pytorch | [github.com/lucidrains/TimeSformer-pytorch](https://github.com/lucidrains/TimeSformer-pytorch) |
| GP Model weights (Google Drive) | [drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp](https://drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp) |
| Local canonical checkpoint | `checkpoints/gp_winner/timesformer_wild15_20230702185753_0_fr_i3depoch=12.ckpt` |
| Our comparison script | `experiments/compare_with_gp_winner.py` |
| Our comparison results (30ep) | `outputs/benchmark_comparison/comparison_results.json` |
| Our comparison results (80ep) | `outputs/benchmark_comparison_80ep/comparison_results.json` |

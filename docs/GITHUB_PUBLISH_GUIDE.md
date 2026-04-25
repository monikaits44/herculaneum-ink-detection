# GitHub Publishing Guide
## Herculaneum Z-Layer Ink Detection — Step-by-Step

**Target account:** https://github.com/monikaiks44  
**Repository name to create:** `herculaneum-ink-detection`  
**Goal:** Publish the full project to GitHub in clean, organised sections with professional commit history.

---

## Prerequisites — Do Once

### 1. Set up SSH key (if not already done)

```bash
# On the HPC cluster
ssh-keygen -t ed25519 -C "your_github_email@example.com"
# Press Enter for all prompts (accept default path, no passphrase)

# Print your public key
cat ~/.ssh/id_ed25519.pub
```

Go to **GitHub → Settings → SSH and GPG keys → New SSH key**, paste the output, title it "NHR@FAU HPC".

Test it:
```bash
ssh -T git@github.com
# Expected: "Hi monikaiks44! You've successfully authenticated..."
```

### 2. Configure git identity

```bash
git config --global user.name "Monika Chavan"
git config --global user.email "your_github_email@example.com"
git config --global init.defaultBranch main
git config --global core.editor nano    # or vim / code
```

### 3. Create the GitHub repository (via web UI)

1. Go to https://github.com/new
2. **Repository name:** `herculaneum-ink-detection`
3. **Description:** `Systematic Z-layer depth sampling for ink detection in Herculaneum papyri CT scans — 10 ECTS Research Project, FAU 2026`
4. **Visibility:** Public *(or Private if required by your supervisor)*
5. **Do NOT** tick "Add a README file", "Add .gitignore", or "Choose a license" — you will push these yourself
6. Click **Create repository**
7. Copy the SSH URL shown: `git@github.com:monikaiks44/herculaneum-ink-detection.git`

---

## Phase 1 — Initialise the Local Repository

Run all commands from the project root:

```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
```

### Step 1.1 — Initialise git

```bash
git init
git remote add origin git@github.com:monikaiks44/herculaneum-ink-detection.git
```

### Step 1.2 — Create .gitignore

This is critical. The following directories are too large or must never be committed:

```bash
cat > .gitignore << 'EOF'
# ── Python ──────────────────────────────────────────────────────────────────
__pycache__/
*.py[cod]
*.pyo
*.pyd
.Python
*.egg-info/
dist/
build/
.eggs/

# ── Virtual environment ──────────────────────────────────────────────────────
venv/
env/
.venv/

# ── Large data (CT layers — too large for GitHub, use DVC or HPC paths) ─────
data/scroll1/segments/
data/scroll5/segments/
data/Herculaneum_raw/
data_hpc/

# ── Model checkpoints (large binary files — use Git LFS or release assets) ──
checkpoints/*.pt
checkpoints/*.ckpt
checkpoints/gp_winner/
# Keep checkpoint directory structure but not the weights
!checkpoints/.gitkeep

# ── Experiment outputs (generated — not source code) ─────────────────────────
outputs/experiments/
outputs/final/
outputs/final_100ep/
outputs/backup/
outputs/analysis/
# Keep the audit log
!outputs/FREEZE_AUDIT.md

# ── SLURM logs ───────────────────────────────────────────────────────────────
slurm_scripts/logs/
*.out
*.err

# ── IDE / OS ──────────────────────────────────────────────────────────────────
.vscode/
.idea/
*.swp
*.swo
.DS_Store
Thumbs.db

# ── Jupyter ───────────────────────────────────────────────────────────────────
.ipynb_checkpoints/
*.ipynb

# ── Misc ──────────────────────────────────────────────────────────────────────
*.log
*.tmp
*.bak
EOF
```

### Step 1.3 — Create placeholder files for empty tracked directories

```bash
touch checkpoints/.gitkeep
touch outputs/.gitkeep
touch data/scroll1/.gitkeep
touch data/scroll5/.gitkeep
```

### Step 1.4 — Verify what will be committed (dry run)

```bash
git add --dry-run -A | grep -v "^$"
# Review the list. You should NOT see venv/, checkpoints/*.pt, or outputs/experiments/
```

---

## Phase 2 — Commit Section by Section

Each step below is one logical commit. Run them in order. This creates a clean, readable history.

---

### COMMIT 1 — Project scaffold and .gitignore

```bash
git add .gitignore
git add checkpoints/.gitkeep outputs/.gitkeep data/scroll1/.gitkeep data/scroll5/.gitkeep
git commit -m "chore: initialise repository with .gitignore and directory scaffold

- Ignore: venv/, checkpoints/*.pt, data/segments/, outputs/experiments/
- Track empty directory placeholders (.gitkeep)
- Project: Z-layer ink detection for Herculaneum papyri (10 ECTS, FAU 2026)"
```

---

### COMMIT 2 — README (main entry point)

```bash
git add README.md
git commit -m "docs: add comprehensive project README

- Title, author, supervisors, research context
- Full benchmark results table (all model/epoch combinations)
- Five research questions with quantified answers from experiments A-E
- Z-layer geometry diagram
- Quick start commands for inference, training, evaluation
- Experiment results tables (A: ablation, B: sweep, C: LOO, D: cross-seg, E: failure)
- Training recommendations: 80 epochs optimal, UNet2D preferred over TimeSformer at N=5
- Practical recommendations and code forensics notes
- Citation block"
```

---

### COMMIT 3 — Core Python source files

```bash
git add models.py trainer.py inference.py evaluate.py generate_pseudo_labels.py
git commit -m "feat: add core pipeline source files

models.py:
  - TimeSformerInkDetector: Z-layers as temporal frames, divided space-time attention
  - UNet2DInkDetector: EfficientNet-B4 backbone, Z-layers as input channels
  - build_model() factory function

trainer.py:
  - AdamW optimiser (lr=3e-4, wd=1e-5, grad_clip=5.0)
  - Warmup-cosine LR schedule (3-epoch warmup)
  - Composite Dice + SoftBCE loss (50/50, label smooth γ=0.25)
  - Z-axis augmentations: Z-flip, Z-shift, layer dropout

inference.py:
  - Full-segment tiling with configurable stride
  - Gaussian tile reassembly (σ=P/6) — artifact-free overlap
  - Z-reversal detection for 8 inverted Scroll 1 segments

evaluate.py:
  - F₀.₅, Dice, precision, recall at threshold θ=0.4
  - Coverage@0.4 and mean intensity proxy metrics

generate_pseudo_labels.py:
  - GP TimeSformer → pseudo-label pipeline (binarised at 0.4)"
```

---

### COMMIT 4 — Configuration files

```bash
git add configs/
git commit -m "config: add base and model-specific YAML configurations

configs/config.yaml:
  - Z-layer: start=30, num_layers=5, intensity_clip=200
  - Training: lr=3e-4, epochs=100, batch_size=32, warmup_cosine
  - Loss: dice_weight=0.5, bce_weight=0.5, bce_smooth=0.25
  - Evaluation: threshold=0.4
  - Data splits: 4 train / 1 val / 1 test segment (Scroll 1)

configs/models/model_unet2d.yaml:
  - EfficientNet-B4 encoder, ImageNet weights, in_channels=5

configs/models/model_timesformer.yaml:
  - dim=512, patch_size=16, num_frames=5, depth=8, heads=6"
```

---

### COMMIT 5 — Utility modules

```bash
git add utils/
git commit -m "feat: add utility modules (dataset, preprocessing, transforms, metrics, viz)

utils/dataset.py:
  - ZLayerDataset (training with augmentation)
  - ZLayerInferenceDataset (full-segment tiling)

utils/preprocessing.py:
  - Layer loading with naming pattern fallback (00.tif / 0.tif / layer_00.tif)
  - Intensity clipping at τ=200
  - Z-reversal detection and correction for 8 inverted segments
  - Zero-padding to multiple of 256

utils/transforms.py:
  - Spatial augmentations (rotation, flip, elastic, brightness, Gaussian noise)
  - Z-flip (p=0.5), Z-shift Δz∈[-2,+2] (p=0.3), layer dropout (p=0.1)

utils/metrics.py:
  - F₀.₅, Dice, precision, recall
  - Coverage@threshold, mean prediction intensity

utils/visualization.py:
  - Ablation curves, position sweep plots, LOO heatmaps
  - Diff maps, architecture comparison panels, training curves

utils/experiment_manager.py:
  - Run tracking, artifact management, CSV logging"
```

---

### COMMIT 6 — Experiment scripts

```bash
git add experiments/
git commit -m "feat: add five controlled experiment scripts (A-E)

experiments/run_ablation.py       — Exp A: N∈{3,5,7,9} layer-count ablation
experiments/run_position_sweep.py — Exp B: start s∈{28-32} with fixed N=5
experiments/run_leave_one_out.py  — Exp C: zero each of 5 layers, measure Δpred
experiments/run_cross_segment.py  — Exp D: fixed config on all 8 GT segments
experiments/run_failure_analysis.py — Exp E: depth-offset and misalignment diagnosis
experiments/compare_with_gp_winner.py — benchmark vs GP Winner on held-out test
experiments/compute_metrics.py   — standalone metrics computation

All scripts: CLI-overridable via OmegaConf, results written to outputs/experiments/"
```

---

### COMMIT 7 — SLURM scripts

```bash
git add slurm_scripts/
git commit -m "ops: add SLURM job scripts for NHR@FAU HPC cluster

Training jobs:
  final_01_train_unet_100ep.slurm   — UNet2D 100 epochs
  final_02_train_ts_100ep.slurm     — TimeSformer 100 epochs

Experiment jobs:
  final_03_exp_a_ablation.slurm     — layer-count ablation (N=3,5,7,9)
  final_03a/b/c_n{5,7,9}_ablation.slurm — individual N variants
  final_04_exp_bcde.slurm           — position sweep, LOO, cross-seg, failure

Evaluation:
  final_05_evaluate.slurm           — final metrics on held-out test

Orchestration:
  submit_all.sh                     — submit pipeline with afterok dependencies
  run_sequential.sh                 — sequential fallback
  final_common.sh                   — shared env-loading helper
  FINAL_RUN_TRACKING.md             — tracking log for submitted jobs"
```

---

### COMMIT 8 — Data documentation (no raw data)

```bash
git add data/DATA_DOCUMENTATION.md data/QUICK_REFERENCE.md
git commit -m "docs: add data documentation (no raw CT data committed)

DATA_DOCUMENTATION.md:
  - Scroll 1 (PHerc.Paris.4): 176 segments, 65 TIF layers, 7.91µm/voxel
  - Scroll 5: 23 segments, 65 JPG layers
  - 8 segments with inverted Z-ordering identified
  - Training/validation/test split with segment IDs
  - Pseudo-label generation procedure

QUICK_REFERENCE.md:
  - One-page cheat sheet of layer indices, physical dimensions
  - Key segment IDs and their roles

Raw CT data (data/scroll1/segments/, data/scroll5/segments/) is not
committed — too large for GitHub. Access via NHR@FAU shared storage or
the Vesuvius Challenge data portal (scrollprize.org)."
```

---

### COMMIT 9 — Documentation and guides

```bash
git add docs/
git commit -m "docs: add implementation and execution guides

HOW_TO_RUN_GPU.md         — GPU allocation and SLURM usage on NHR@FAU
END_TO_END_RUN_GUIDE.md   — complete pipeline walkthrough
EXPERIMENT_EXECUTION_GUIDE.md — per-experiment reproduction steps
EXPERIMENTS_METRICS_AND_RESULTS_GUIDE.md — how to read outputs/
GP_WINNER_ANALYSIS.md     — code forensics: reverse-engineering notes
Model_Selection_and_Project_Approach.md — architecture decision rationale
REPO_DOCUMENTATION.md     — directory map and file purposes
RESEARCH_PLAN.md          — original research design document
FINAL_100EP_GUIDE.md      — 100-epoch training guide (epoch budget analysis)
PROJECT_IMPLEMENTATION_GUIDE.md — full implementation notes"
```

---

### COMMIT 10 — Writing and final report

```bash
git add writing/final_report/sections/ writing/final_report/main.tex writing/final_report/references.bib writing/final_report/bare_jrnl.tex
git commit -m "docs: add IEEE-format final report (LaTeX source)

Report: 'Depth/Z-Layer Sampling for Ink Detection in Herculaneum Papyri:
         From Competition Code to Scientific Baseline'
Author: Monika Chavan, FAU Erlangen-Nürnberg, April 2026

Sections:
  abstract.tex     — research summary + IEEEkeywords
  introduction.tex — problem context, competition code gap, 6 research objectives
  related_work.tex — Herculaneum background, Vesuvius Challenge, 3D/2.5D learning
  methodology.tex  — Z-layer geometry, tiling, loss, optimiser, augmentations, F₀.₅
  code_forensics.tex — reverse-engineering GP codebase: naming, Z-reversal, Gaussian
  experiments.tex  — design of five controlled experiments A-E + benchmark
  results.tex      — all quantitative results with tables
  visualization.tex — model comparison figures, sweep, LOO, architecture panels
  discussion.tex   — synthesis, recommendations, limitations, future work"
```

---

### COMMIT 11 — Report figures

```bash
git add writing/final_report/figures/
git commit -m "assets: add report figures (15 PNG visualisations)

benchmark_comparison.png    — GP Winner vs UNet2D vs TimeSformer on test segment
metric_comparison_chart.png — precision-recall trade-off across all models
training_curves.png         — loss and val F₀.₅ over 100 epochs (both architectures)
diff_map.png                — UNet2D minus GP Winner prediction difference map
sweep_s28/30/32_test.png    — position sweep at 3 window positions on test segment
loo_baseline_train.png      — full-layer baseline prediction (training segment)
loo_mask_ch2_train.png      — layer 32 masked prediction (layer sensitivity)
loo_baseline_test.png       — LOO baseline on test segment
pred_gp_winner.png          — GP Winner predictions (26 layers)
pred_unet2d_100ep.png       — our UNet2D predictions (5 layers, 100ep)
pred_timesformer_100ep.png  — our TimeSformer predictions (5 layers, 100ep)
cross_seg_test.png          — cross-segment result on test segment
cross_seg_failure.png       — failure segment analysis"
```

---

### COMMIT 12 — Requirements and this guide

```bash
git add requirements.txt docs/GITHUB_PUBLISH_GUIDE.md
git commit -m "chore: add requirements.txt and GitHub publishing guide

requirements.txt — pinned Python dependencies:
  torch>=2.0, torchvision, timesformer-pytorch, segmentation-models-pytorch,
  omegaconf, opencv-python-headless, albumentations, scikit-image,
  matplotlib, seaborn, scikit-learn, tqdm

docs/GITHUB_PUBLISH_GUIDE.md — this step-by-step guide"
```

---

## Phase 3 — Push Everything to GitHub

### Push the main branch

```bash
git push -u origin main
```

If it asks about branch names:

```bash
git branch -M main
git push -u origin main
```

---

## Phase 4 — Add Checkpoint Weights as a GitHub Release

Model weights (4.9 GB) cannot be committed to git directly. Use GitHub Releases to attach them as downloadable assets.

### Step 4.1 — Create a GitHub Release via web UI

1. Go to `https://github.com/monikaiks44/herculaneum-ink-detection`
2. Click **Releases** in the right sidebar → **Create a new release**
3. **Tag version:** `v1.0-weights`
4. **Release title:** `Model Checkpoints — Trained Weights`
5. **Description:**
   ```
   Pre-trained model weights for Z-layer ink detection.

   Files:
   - resume_unet2d.pt       — UNet2D (EfficientNet-B4, 100 epochs, N=5 layers) — F₀.₅ = 0.474 at 80ep
   - resume_timesformer.pt  — TimeSformer (100 epochs, N=5 layers) — F₀.₅ = 0.403 at 80ep
   - gp_winner_timesformer.pt — Grand Prize winning checkpoint (26 layers) — F₀.₅ = 0.379

   Usage: place files in checkpoints/ before running inference.py
   ```
6. **Attach binaries:** drag and drop each `.pt` file from `checkpoints/`
7. Click **Publish release**

### Step 4.2 — Update README with download links (after release is created)

Replace the checkpoints section in README.md with the actual release asset URLs, then:

```bash
git add README.md
git commit -m "docs: add checkpoint download links (GitHub Release v1.0-weights)"
git push
```

---

## Phase 5 — GitHub Repository Polish

### Step 5.1 — Add repository topics

On the GitHub repo page → gear icon next to "About":

**Topics to add:**
```
herculaneum-papyri  vesuvius-challenge  ink-detection  computed-tomography
deep-learning  timesformer  unet  z-layer-sampling  papyrology  pytorch
```

**Website:** leave blank or add your university page.

**Description:** (already set from creation step)

### Step 5.2 — Pin the repository on your profile

1. Go to https://github.com/monikaiks44
2. Click **Customize your pins**
3. Tick `herculaneum-ink-detection`
4. Save

### Step 5.3 — Add a social preview image (optional)

Settings → Social preview → Upload an image (e.g., one of the benchmark comparison figures from `writing/final_report/figures/benchmark_comparison.png`).

---

## Phase 6 — Keeping the Repository Updated

### When you edit code or configs

```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
git add <changed_files>
git commit -m "fix|feat|docs: short description of what changed"
git push
```

### Commit message convention

```
feat:     new feature or experiment
fix:      bug fix
docs:     documentation update
config:   configuration change
ops:      SLURM or infrastructure change
chore:    housekeeping (gitignore, deps, etc.)
refactor: code restructure with no behaviour change
```

### When you run a new experiment and have new results

```bash
# Only commit CSVs/summaries, not raw prediction TIFFs
git add outputs/experiments/exp_*/metrics.csv
git add outputs/experiments/exp_*/summary.json
git commit -m "results: add Exp B position sweep metrics (test F0.5=0.293 at s=30)"
git push
```

### When you update the report

```bash
git add writing/final_report/sections/
git add writing/final_report/Herculaneum_Papyri_One_column_IEEE_Monika.pdf
git commit -m "docs: update report — revised discussion section, corrected Exp C table"
git push
```

---

## Troubleshooting

### "Permission denied (publickey)"
```bash
eval "$(ssh-agent -s)"
ssh-add ~/.ssh/id_ed25519
ssh -T git@github.com
```

### "remote: Repository not found"
```bash
git remote -v
# If wrong URL:
git remote set-url origin git@github.com:monikaiks44/herculaneum-ink-detection.git
```

### "error: src refspec main does not match any"
```bash
# You have no commits yet — go back to Phase 2 and make at least Commit 1
git log --oneline
```

### Large file accidentally added
```bash
# Before push — remove it
git rm --cached checkpoints/resume_unet2d.pt
git commit -m "chore: remove large file from tracking"
# Then add its pattern to .gitignore
```

### "remote: error: File X is X MB; this exceeds GitHub's file size limit of 100 MB"
```bash
# The file is already in history — remove it cleanly
git filter-branch --force --index-filter \
  'git rm --cached --ignore-unmatch checkpoints/resume_unet2d.pt' \
  --prune-empty --tag-name-filter cat -- --all
git push --force
```

---

## Final Checklist

- [ ] SSH key added to GitHub account
- [ ] `git config` identity set
- [ ] GitHub repo created at `github.com/monikaiks44/herculaneum-ink-detection`
- [ ] `.gitignore` created and covers venv/, checkpoints/*.pt, data/segments/, outputs/
- [ ] All 12 commits made in order
- [ ] `git push -u origin main` successful
- [ ] Checkpoints uploaded as GitHub Release v1.0-weights
- [ ] Repository topics added
- [ ] Repo pinned on profile

---

## What Is NOT on GitHub (and Why)

| Item | Size | Where to get it |
|------|------|-----------------|
| `data/scroll1/segments/` | ~several GB | [scrollprize.org](https://scrollprize.org) data portal |
| `data/scroll5/segments/` | ~several GB | [scrollprize.org](https://scrollprize.org) data portal |
| `checkpoints/*.pt` | 4.9 GB | GitHub Release `v1.0-weights` on this repo |
| `venv/` | 12 GB | `pip install -r requirements.txt` |
| `outputs/experiments/` | 19 GB | Re-run experiments with SLURM scripts |

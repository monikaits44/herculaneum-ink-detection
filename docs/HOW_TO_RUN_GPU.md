# GPU Training on TinyGPU (tinyx.nhr.fau.de)

## Why this setup

- `b292dc14` has no SLURM account → cannot submit jobs directly
- `iwi5369h` has SLURM access on `tinygpu` cluster (rtx3080 + a100 partitions)
- Both accounts share `/home/hpc` NFS → project files visible from tinyx
- All SLURM scripts are pre-configured to use `iwi5369h`'s account/venv

---

## One-time setup (already done — do not repeat)

```bash
# SSH key from b292dc14 added to iwi5369h's authorized_keys
# iwi5369h's HTR-Pipeline venv has all deps installed
# EfficientNet-B4 weights cached at: ~/.cache/torch/hub/checkpoints/
# Training data copied to: data_hpc/scroll1/segments/ (layers 28-36 only)
```

---

## How to submit a job

**From `b292dc14@woody4` (your main session):**
```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "cd $(pwd) && sbatch slurm_scripts/06_train_unet.slurm"
```

**From `iwi5369h@tinyx` (if you have that terminal open):**
```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
sbatch slurm_scripts/06_train_unet.slurm
```

---

## Monitoring jobs

```bash
# Check running jobs
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de 'squeue -u iwi5369h'

# Watch training log (updates every epoch)
tail -f outputs/experiments/run_34/training.log

# Check SLURM output log (stdout from job)
tail -f slurm_scripts/logs/train_unet/output_<JOBID>.log

# Check for errors
tail slurm_scripts/logs/train_unet/error_<JOBID>.log

# Cancel a job
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de 'scancel <JOBID>'
```

---

## Available scripts

| Script | Purpose | Time |
|--------|---------|------|
| `06_train_unet.slurm` | Train UNet 100 epochs | ~4h |
| `07_train_timesformer.slurm` | Train TimeSformer 100 epochs | ~8h |
| `02_exp_a_layer_count.slurm` | Ablation N=3,5,7,11 | ~2h |
| `03_exp_b_position_sweep.slurm` | Sweep window start position | ~1h |
| `04_exp_c_leave_one_out.slurm` | Layer masking sensitivity | ~1h |
| `05_exp_d_cross_segment.slurm` | All 176 segments | ~8h |
| `08_exp_e_failure_analysis.slurm` | 10 failure cases | ~30min |

Submit multiple jobs simultaneously — they run on separate nodes:
```bash
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "
  cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection
  sbatch slurm_scripts/06_train_unet.slurm
  sbatch slurm_scripts/07_train_timesformer.slurm
"
```

---

## If a job fails / needs to be re-run

Training auto-resumes from `checkpoints/resume_<arch>.pt` (saved every epoch):
```bash
# Just resubmit — it will auto-detect and resume
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "cd $(pwd) && sbatch slurm_scripts/06_train_unet.slurm"
```

To start fresh (discard checkpoint):
```bash
rm checkpoints/resume_unet2d.pt      # for UNet
rm checkpoints/resume_timesformer.pt # for TimeSformer
```

---

## Where outputs go

```
outputs/experiments/run_N/
    training.log      ← full epoch-by-epoch log
    results.csv       ← metrics per epoch
    best_model.pt     ← best F0.5 checkpoint
    config.yaml       ← exact config used

checkpoints/
    resume_unet2d.pt         ← auto-resume checkpoint (overwritten each epoch)
    resume_timesformer.pt    ← same for TimeSformer
```

---

## Key constraints

- **Partition**: `rtx3080` (RTX 3080, 10GB VRAM) — a100 requires waiting
- **Max time limit**: 24h per job (`--time=1-00:00:00`)
- **No internet on compute nodes** — model weights must be pre-downloaded
- **Do not run training on woody login node** — it will be killed after 30 min


Simplest way:

Option A — from your b292dc14@woody4 session:

```
cd ~/herculaneum_Z_layer_ink_detection
ssh -i ~/.ssh/id_ed25519 iwi5369h@tinyx.nhr.fau.de "cd $(pwd) && sbatch slurm_scripts/06_train_unet.slurm"

```
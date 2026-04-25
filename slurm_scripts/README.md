# SLURM Scripts — Execution Guide

## Execution Order

Run scripts in this order for a complete experiment pipeline:

```
1. 01_baseline_inference.slurm    → Baseline TimeSformer predictions (prerequisite for all)
2. 02_exp_a_layer_count.slurm     → Layer-count ablation (N=1,3,5,7,10)
3. 03_exp_b_position_sweep.slurm  → Window position sweep (start=24..38)
4. 04_exp_c_leave_one_out.slurm   → Leave-one-out sensitivity
5. 05_exp_d_cross_segment.slurm   → Cross-segment stability (all 176 segments)
6. 06_train_unet.slurm            → Train 2D UNet (can run in parallel with 2-5)
7. 07_train_timesformer.slurm     → Fine-tune TimeSformer (optional)
8. 08_exp_e_failure_analysis.slurm → Failure analysis (after step 5)
```

## Submitting Jobs

```bash
cd /home/hpc/b292dc/b292dc14/herculaneum_Z_layer_ink_detection

# Submit single job
sbatch slurm_scripts/01_baseline_inference.slurm

# Submit with dependency (wait for baseline to finish)
JOB1=$(sbatch --parsable slurm_scripts/01_baseline_inference.slurm)
sbatch --dependency=afterok:$JOB1 slurm_scripts/02_exp_a_layer_count.slurm

# Submit independent experiments in parallel
sbatch slurm_scripts/02_exp_a_layer_count.slurm
sbatch slurm_scripts/03_exp_b_position_sweep.slurm
sbatch slurm_scripts/06_train_unet.slurm
```

## Monitoring

```bash
# Check job status
squeue -u $USER

# View live output
tail -f slurm_scripts/logs/exp_a/output_*.log

# Check GPU usage
srun --jobid=JOBID nvidia-smi
```

## Cluster Partitions (NHR@FAU)

| Partition  | GPUs           | Time Limit | Use For              |
|------------|----------------|------------|----------------------|
| a100       | A100 (40/80GB) | 24h        | Training, large runs |
| rtx3080    | RTX 3080 (10GB)| 4h         | Quick inference      |
| work       | Varies         | 24h        | CPU-only evaluation  |

## Notes

- All scripts activate venv from workspace root
- Logs are saved under `slurm_scripts/logs/<experiment>/`
- Outputs are saved under `outputs/<experiment>/`
- Adjust `--partition` and `--time` based on available resources

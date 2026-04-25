# Data Documentation

*Verified: 2026-04-09*

---

## Availability Summary

| Resource | Status | Detail |
|---|---|---|
| Scroll 1 Z-layers | ✅ Ready | 178 segments × 65 TIF layers (lossless) |
| Scroll 5 Z-layers | ✅ Ready | 24 segments × 65 JPG layers (lossy) |
| Segment masks | ✅ Ready | 177 `*_mask.png` files (one per segment) |
| Ink labels (ground truth) | ✅ Available locally | 8 `inklabels.png` in `data/scroll1/pseudo_labels/`; all 10 pseudo-label segments have 65 Z-layers |
| Pre-trained GP TimeSformer weights | ⚠️ Not on cluster | Needs download from Google Drive link in GP repo README |
| Raw CT volumes | ✅ Partial | 2 volume directories in `data/scroll1/volume_grids/` (grid tiles as `.tif`) |
| Trained models (CPU baseline) | ✅ Ready | UNet + TimeSformer × 5 / 30 / 100 epochs in `outputs/experiments/` |
| GPU training job (run_34) | ✅ Active | Output at `outputs/experiments/run_34/` — `training.log`, `predictions/`, `visualizations/` |

---

## Paths

### Scroll 1

```
data/scroll1/
├── segments/             # 178 segment directories (symlink → /home/atuin/...)
│   └── <segment_id>/
│       ├── layers/       # 65 × .tif Z-layers (lossless, 16-bit)
│       ├── <id>_mask.png # Binary papyrus boundary mask
│       ├── <id>.ppm      # 3-D surface mesh UV map
│       └── meta.json
├── pseudo_labels/        # 10 segments with ground-truth ink labels
│   └── <segment_id>/
│       ├── inklabels.png      # Binary ink ground truth
│       └── inklabels_soft.png # Soft (probability) version
├── volume_grids/
│   ├── 20230205180739/   # Grid tiles (cell_yxz_*.tif)
│   └── 20230206171837/
├── instance_labels/
├── thaumato_outputs/
├── umbilici/
└── volpkg/
```

### Scroll 5

```
data/scroll5/
├── segments/             # 24 segment directories
│   └── <segment_id>/
│       └── layers/       # 65 × .jpg Z-layers (lossy, 8-bit)
├── normal_grids/
├── representations/
├── thaumato_outputs/
└── volpkg/
```

### Ink-label segments (Scroll 1)

The following 10 segment IDs have `inklabels.png` and 65 Z-layers — these are the only segments usable for supervised evaluation:

```
20230503225234   20230504093154   20230504094316   20230504125349
20230504171956   20230504223647   20230504225948   20230504231922
20230505093556   20230522181603
```

---

## Trained Models

### CPU baseline (self-supervised reconstruction)

Stored in `outputs/experiments/`:

| Run name | Architecture | Epochs | Key checkpoints |
|---|---|---|---|
| `unet_5epoch` | UNet (EfficientNet-B4) | 5 | `checkpoint_epoch5.pt`, `final_model.pt` |
| `unet_30epoch` | UNet | 30 | `checkpoint_epoch10/20/30.pt`, `final_model.pt` |
| `unet_100epoch` | UNet | 100 | every 25 epochs + `final_model.pt` |
| `timesformer_5epoch` | TimeSformer | 5 | `checkpoint_epoch5.pt`, `final_model.pt` |
| `timesformer_30epoch` | TimeSformer | 30 | `checkpoint_epoch10/20/30.pt`, `final_model.pt` |
| `timesformer_100epoch` | TimeSformer | 100 | every 25 epochs + `final_model.pt` |

### GPU training (run_34)

- **Path:** `outputs/experiments/run_34/`
- **Device:** rtx3080 (tg080) via SLURM job 1568613
- **Status:** Running (submitted 2026-04-09 12:00:28)
- **Contents:** `config.yaml`, `training.log`, `predictions/`, `visualizations/`

---

## Notes

- Scroll 1 `segments/` is a symlink to `/home/atuin/b292dc/b292dc10/Herculaneum/...`; accessible from login nodes but **not** from tinyx compute nodes — use `data_hpc/scroll1/segments/` on compute nodes.
- Scroll 5 uses JPG encoding (lossy); suitable for cross-scroll generalisation experiments but not lossless analysis.
- The 178 segment count includes a `_superseded` directory; effective usable count is ~176.
- Segment masks were verified with `find -L` (symlink-following); plain `find` returns 0.
- No pre-trained GP TimeSformer encoder weights are present on the cluster. The TimeSformer in run_34 trains from scratch. Download from the Google Drive link in the [GP repo README](https://github.com/younader/Vesuvius-Grandprize-Winner) when available.
- EfficientNet-B4 ImageNet weights are cached at `/home/hpc/b292dc/b292dc14/.cache/torch/hub/checkpoints/efficientnet-b4-6ed6700e.pth`.
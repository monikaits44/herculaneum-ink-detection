"""
Benchmark comparison: Our models vs Vesuvius Grand Prize Winner TimeSformer.

Covers both QUALITATIVE (visualizations, per-segment images) and QUANTITATIVE
aspects across two domains:

  TRAINING metrics (from results.csv per run):
    epoch, train_loss, lr, epoch_time_s, val_loss, f05, dice,
    precision, recall, val_coverage_04, val_mean_intensity, best_f05_so_far

  INFERENCE / PREDICTION metrics (computed on test/val segments):
    mean_intensity, coverage_04, coverage_05, std_intensity,
    f05, dice, precision, recall,
    segment_id, prediction_file, has_ground_truth, inference_time_s

GP Winner architecture reference:
  https://github.com/younader/Vesuvius-Grandprize-Winner
  Weights: https://drive.google.com/drive/folders/1rn3GMOvtJRMBHOxVhWFVSY6IVI6xUnYp

Usage:
    # Run from project root
    python experiments/compare_with_gp_winner.py \\
        --gp_checkpoint checkpoints/gp_winner/timesformer_weights.ckpt \\
        --our_unet_ckpt outputs/experiments/run_41/best_model.pt \\
        --our_ts_ckpt outputs/experiments/run_44/best_model.pt \\
        --segments 20230504223647 \\
        --segments_dir data/scroll1/segments \\
        --labels_dir data/scroll1/pseudo_labels \\
        --out_dir outputs/benchmark_comparison

    # With 80-epoch models:
    python experiments/compare_with_gp_winner.py \\
        --gp_checkpoint checkpoints/gp_winner/timesformer_weights.ckpt \\
        --our_unet_ckpt outputs/experiments/run_42/best_model.pt \\
        --our_ts_ckpt outputs/experiments/run_46/best_model.pt \\
        --segments 20230504223647 \\
        --segments_dir data/scroll1/segments \\
        --labels_dir data/scroll1/pseudo_labels \\
        --out_dir outputs/benchmark_comparison_80ep

Notes:
  - GP model uses layers 17-43 (26 layers). Requires full 65-layer stacks.
    Run from the login node (data/scroll1/segments/) or ensure full layers
    are available.
  - Our models use layers 30-34 (5 layers). Compatible with data_hpc/ paths.
  - Comparison is run on CPU by default. Set --device cuda for GPU.
  - Training metrics are loaded from results.csv in each run directory.
    GP has no training CSV (external checkpoint), so those fields are N/A.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import scipy.stats as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import csv
from utils.metrics import compute_all_metrics
from utils.preprocessing import load_label, make_gaussian_kernel


# =============================================================================
# Training metrics loader
# =============================================================================

# Full superset of columns that may appear in results.csv
_TRAIN_CSV_COLS = [
    'epoch', 'train_loss', 'lr', 'epoch_time_s',
    'val_loss', 'f05', 'dice', 'precision', 'recall',
    'val_coverage_04', 'val_mean_intensity', 'best_f05_so_far',
]


def load_training_metrics(run_dir: str) -> dict:
    """Load training CSV from a run directory and return a summary dict.

    Returns a dict with keys:
      - 'rows':            list of per-epoch dicts (all columns)
      - 'best_epoch':      epoch with highest val f05
      - 'best_f05':        best val F0.5 achieved
      - 'final_epoch':     last epoch number
      - 'final_train_loss': train loss at final epoch
      - 'best_val_loss':   lowest val_loss seen
      - 'best_precision':  precision at best-f05 epoch
      - 'best_recall':     recall at best-f05 epoch
      - 'best_dice':       dice at best-f05 epoch
      - 'best_val_coverage_04': val_coverage_04 at best epoch (if present)
      - 'best_val_mean_intensity': val_mean_intensity at best epoch (if present)
      - 'total_train_time_s': sum of epoch_time_s
      - 'avg_epoch_time_s': mean epoch_time_s
    """
    csv_path = os.path.join(run_dir, 'results.csv')
    if not os.path.isfile(csv_path):
        return {}

    rows = []
    with open(csv_path, newline='') as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            parsed = {}
            for col in _TRAIN_CSV_COLS:
                raw = r.get(col, '')
                if raw == '' or raw is None:
                    parsed[col] = None
                else:
                    try:
                        parsed[col] = float(raw)
                    except ValueError:
                        parsed[col] = raw
            rows.append(parsed)

    if not rows:
        return {}

    # --- epoch times (all rows, not just val rows) ---
    times = [r['epoch_time_s'] for r in rows if r.get('epoch_time_s') is not None]
    total_time = sum(times) if times else None
    avg_time = total_time / len(times) if times else None

    # --- val rows (where f05 is populated) ---
    val_rows = [r for r in rows if r.get('f05') is not None]

    best_epoch_row = None
    if val_rows:
        best_epoch_row = max(val_rows, key=lambda r: r['f05'])

    final_row = rows[-1] if rows else None

    return {
        'rows': rows,
        'best_epoch': int(best_epoch_row['epoch']) if best_epoch_row else None,
        'best_f05': best_epoch_row['f05'] if best_epoch_row else None,
        'best_dice': best_epoch_row.get('dice') if best_epoch_row else None,
        'best_precision': best_epoch_row.get('precision') if best_epoch_row else None,
        'best_recall': best_epoch_row.get('recall') if best_epoch_row else None,
        'best_val_loss': min((r['val_loss'] for r in val_rows if r.get('val_loss') is not None), default=None),
        'best_val_coverage_04': best_epoch_row.get('val_coverage_04') if best_epoch_row else None,
        'best_val_mean_intensity': best_epoch_row.get('val_mean_intensity') if best_epoch_row else None,
        'best_f05_so_far': best_epoch_row.get('best_f05_so_far') if best_epoch_row else None,
        'final_epoch': int(final_row['epoch']) if final_row else None,
        'final_train_loss': final_row.get('train_loss') if final_row else None,
        'total_train_time_s': total_time,
        'avg_epoch_time_s': avg_time,
    }


# =============================================================================
# GP Winner Model — exact reproduction of RegressionPLModel from
# https://github.com/younader/Vesuvius-Grandprize-Winner/blob/main/inference_timesformer.py
# =============================================================================

class GPTimeSformerModel(nn.Module):
    """Standalone reproduction of the GP Winner TimeSformer.

    Matches the exact architecture from RegressionPLModel in the GP repo:
      - TimeSformer: dim=512, patch_size=16, num_frames=30, num_classes=16
      - Output: sigmoid of (B,1,4,4) → upsample ×16 → (B,1,64,64)
    """

    # Exact hyperparams from GP inference_timesformer.py CFG class
    IN_CHANS = 26          # number of Z-layers used as input
    START_LAYER = 17       # start of Z-layer window (0-indexed)
    END_LAYER = 43         # end exclusive  (17..42)
    TILE_SIZE = 64
    STRIDE = 21            # tile_size // 3
    INTENSITY_CLIP = 200

    def __init__(self):
        super().__init__()
        from timesformer_pytorch import TimeSformer
        self.backbone = TimeSformer(
            dim=512,
            image_size=64,
            patch_size=16,
            num_frames=30,
            num_classes=16,
            channels=1,
            depth=8,
            heads=6,
            dim_head=64,
            attn_dropout=0.1,
            ff_dropout=0.1,
        )

    def forward(self, x):
        """
        Args:
            x: (B, 26, 64, 64) — GP's 26-layer input
        Returns:
            (B, 1, 64, 64) — ink logits
        """
        if x.ndim == 4:
            x = x.unsqueeze(2)          # (B, 26, 1, 64, 64)
        # GP code permutes to (B, frames, channels, H, W) for TimeSformer
        # TimeSformer-pytorch expects (B, N_frames, channels, H, W)
        out = self.backbone(x)          # (B, 16)
        out = out.view(-1, 1, 4, 4)
        return out


def load_gp_checkpoint(ckpt_path: str, device: str) -> GPTimeSformerModel:
    """Load GP winner weights from a PyTorch Lightning .ckpt file.

    The .ckpt contains 'state_dict' with keys prefixed by 'backbone.'.
    """
    print(f'Loading GP Winner checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # PyTorch Lightning checkpoint format
    if 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    elif 'model' in ckpt:
        state_dict = ckpt['model']
    else:
        state_dict = ckpt

    model = GPTimeSformerModel()

    # Strip Lightning module prefix if present (e.g. 'backbone.backbone.' → 'backbone.')
    cleaned = {}
    for k, v in state_dict.items():
        # Keys from PL model are like 'backbone.layers.0.attn.weight'
        # Our GPTimeSformerModel wraps backbone directly
        if k.startswith('backbone.'):
            cleaned[k] = v
        else:
            # Skip non-backbone keys (optimizers, loss, etc.)
            pass

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    n_loaded = len(cleaned) - len(unexpected)
    print(f'  Loaded {n_loaded}/{len(model.state_dict())} parameters')
    if missing:
        print(f'  Missing keys ({len(missing)}): {missing[:3]}{"..." if len(missing) > 3 else ""}')
    if unexpected:
        print(f'  Unexpected keys ({len(unexpected)}): {unexpected[:3]}{"..." if len(unexpected) > 3 else ""}')

    model.to(device)
    model.eval()
    return model


# =============================================================================
# GP inference pipeline (exact reproduction)
# =============================================================================

def _gk(size=64, nsig=3):
    """GP's Gaussian kernel for tile reassembly."""
    x = np.linspace(-nsig, nsig, size + 1)
    kern1d = np.diff(st.norm.cdf(x))
    kern2d = np.outer(kern1d, kern1d)
    k = kern2d / kern2d.max()
    return k.astype(np.float32)


def gp_run_inference(model: GPTimeSformerModel, segment_id: str,
                     segments_dir: str, device: str,
                     batch_size: int = 32) -> np.ndarray:
    """Run GP winner inference on a single segment.

    Uses the exact data loading and reassembly logic from GP's inference_timesformer.py.
    Returns a (H, W) float32 probability map in [0, 1].
    """
    seg_path = os.path.join(segments_dir, segment_id)
    if not os.path.isdir(seg_path):
        raise FileNotFoundError(f'Segment not found: {seg_path}')

    # --- Load Z-layer stack (GP: layers 17..42) ---
    layers = []
    for i in range(GPTimeSformerModel.START_LAYER, GPTimeSformerModel.END_LAYER):
        for ext in ['tif', 'jpg', 'png']:
            p = os.path.join(seg_path, 'layers', f'{i:02d}.{ext}')
            if os.path.exists(p):
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = np.clip(img.astype(np.float32), 0, GPTimeSformerModel.INTENSITY_CLIP)
                    layers.append(img)
                    break
        else:
            # Layer file not found — use zeros (pad)
            if layers:
                layers.append(np.zeros_like(layers[0], dtype=np.float32))
            else:
                # First layer not found — try to get dimensions from any layer
                for ll in range(65):
                    for ext in ['tif', 'jpg']:
                        p2 = os.path.join(seg_path, 'layers', f'{ll:02d}.{ext}')
                        if os.path.exists(p2):
                            ref = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
                            if ref is not None:
                                layers.append(np.zeros(ref.shape, dtype=np.float32))
                                break
                    if layers:
                        break

    if not layers:
        raise RuntimeError(f'No layers found for segment {segment_id}')

    n_available = len(layers)
    n_needed = GPTimeSformerModel.IN_CHANS
    if n_available < n_needed:
        # Pad with zeros
        pad = [np.zeros_like(layers[0])] * (n_needed - n_available)
        layers = layers + pad
        print(f'  WARNING: Only {n_available}/{n_needed} layers available for GP model — zero-padded')

    layers = layers[:n_needed]  # ensure exactly IN_CHANS

    # Stack: (H, W, N_layers) — GP format
    volume = np.stack(layers, axis=2)  # (H, W, N)

    # Pad to multiple of 256 (GP convention)
    H, W = volume.shape[:2]
    pad0 = (256 - H % 256) % 256
    pad1 = (256 - W % 256) % 256
    if pad0 > 0 or pad1 > 0:
        volume = np.pad(volume, [(0, pad0), (0, pad1), (0, 0)], constant_values=0)

    pH, pW = volume.shape[:2]

    # Check reversed segments (from GP REVERSED_SEGMENTS list)
    REVERSED = {
        '20231005123336', '20231007101619', '20231012184423',
        '20231016151002', '20231022170901', '20231106155351',
        '20231210121321', '20231221180251',
    }
    if segment_id in REVERSED:
        volume = volume[:, :, ::-1].copy()
        print(f'  Applied Z-reversal for segment {segment_id}')

    # Normalize to [0, 1]
    volume = volume / GPTimeSformerModel.INTENSITY_CLIP

    ts = GPTimeSformerModel.TILE_SIZE
    stride = GPTimeSformerModel.STRIDE
    kernel = _gk(ts)

    # Build tile list
    tiles = []
    xyxys = []
    for y1 in range(0, pH - ts + 1, stride):
        for x1 in range(0, pW - ts + 1, stride):
            y2, x2 = y1 + ts, x1 + ts
            tile = volume[y1:y2, x1:x2, :]  # (ts, ts, N)
            tile = tile.transpose(2, 0, 1)    # (N, ts, ts)
            tiles.append(tile.astype(np.float32))
            xyxys.append((x1, y1, x2, y2))

    if not tiles:
        return np.zeros((H, W), dtype=np.float32)

    # --- Batch inference ---
    mask_pred = np.zeros((pH, pW), dtype=np.float64)
    mask_count = np.zeros((pH, pW), dtype=np.float64)
    kernel_flat = kernel  # (ts, ts)

    for i in range(0, len(tiles), batch_size):
        batch = torch.from_numpy(np.stack(tiles[i:i + batch_size])).float().to(device)
        with torch.no_grad():
            logits = model(batch)                                   # (B, 1, 4, 4)
            probs = torch.sigmoid(logits)
            probs = F.interpolate(probs.float(), scale_factor=16,
                                  mode='bilinear', align_corners=False)  # (B, 1, 64, 64)
            probs = probs.squeeze(1).cpu().numpy()                  # (B, 64, 64)

        for j, (x1, y1, x2, y2) in enumerate(xyxys[i:i + batch_size]):
            mask_pred[y1:y2, x1:x2] += probs[j] * kernel_flat
            mask_count[y1:y2, x1:x2] += kernel_flat

    mask_pred = np.where(mask_count > 0, mask_pred / mask_count, 0)
    mask_pred = np.clip(mask_pred, 0, 1).astype(np.float32)

    # Crop padding back to original size
    return mask_pred[:H, :W]


# =============================================================================
# Our model inference (simplified, uses existing inference.py logic)
# =============================================================================

def our_run_inference(ckpt_path: str, arch_type: str, config_path: str,
                      segment_id: str, segments_dir: str,
                      device: str) -> np.ndarray:
    """Run our trained model inference on a single segment."""
    from omegaconf import OmegaConf
    from models import build_model
    from utils.dataset import ZLayerInferenceDataset

    config = OmegaConf.load(config_path)
    OmegaConf.set_struct(config, False)
    config.device = device
    config.data.scroll1_segments = segments_dir

    # Find model config
    model_config_path = f'configs/models/model_{arch_type}.yaml'
    if os.path.exists(model_config_path):
        model_cfg = OmegaConf.load(model_config_path)
        config = OmegaConf.merge(config, model_cfg)

    # Load checkpoint
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']

    net = build_model(config.arch)
    net.load_state_dict(state, strict=True)
    net.to(device)
    net.eval()

    tile_size = config.tiling.tile_size
    stride = 32  # Dense inference
    kernel = make_gaussian_kernel(tile_size)
    is_self_supervised = (config.data.labels_dir is None)

    dataset = ZLayerInferenceDataset(
        segment_path=os.path.join(segments_dir, segment_id),
        segment_id=segment_id,
        start_layer=config.zlayer.start,
        num_layers=config.zlayer.num_layers,
        tile_size=tile_size,
        stride=stride,
        intensity_clip=config.zlayer.intensity_clip,
        remove_center=is_self_supervised,
    )
    if len(dataset) == 0:
        h, w = 1, 1
        return np.zeros((h, w), dtype=np.float32)

    h, w = dataset.get_dimensions()
    pred = np.zeros((h, w), dtype=np.float64)
    weight_map = np.zeros((h, w), dtype=np.float64)

    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    with torch.no_grad():
        for tiles, rows, cols in loader:
            tiles = tiles.to(device)
            logits = net(tiles)
            probs = torch.sigmoid(logits).cpu().numpy().squeeze(1)
            for prob, r, c in zip(probs, rows.numpy(), cols.numpy()):
                pred[r:r + tile_size, c:c + tile_size] += prob * kernel
                weight_map[r:r + tile_size, c:c + tile_size] += kernel

    pred = np.where(weight_map > 0, pred / weight_map, 0)
    return np.clip(pred, 0, 1).astype(np.float32)


# =============================================================================
# Comparison visualisation
# =============================================================================

def save_comparison_image(segment_id: str, predictions: dict,
                          labels_dir: str, out_path: str,
                          threshold: float = 0.4):
    """Save side-by-side comparison image for all models + GT."""
    gt = load_label(labels_dir, segment_id)

    models = list(predictions.keys())
    n_cols = len(models) + (1 if gt is not None else 0)
    fig = plt.figure(figsize=(n_cols * 5, 6))
    gs = gridspec.GridSpec(1, n_cols, figure=fig, wspace=0.05)

    col = 0
    for name, pred in predictions.items():
        ax = fig.add_subplot(gs[col])
        ax.imshow(pred, cmap='magma', vmin=0, vmax=1)
        ax.set_title(name, fontsize=10, fontweight='bold')
        ax.axis('off')
        col += 1

    if gt is not None:
        ax = fig.add_subplot(gs[col])
        ax.imshow(gt, cmap='Greens', vmin=0, vmax=1)
        ax.set_title('Ground Truth', fontsize=10, fontweight='bold')
        ax.axis('off')

    fig.suptitle(f'Segment: {segment_id}', fontsize=12, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved comparison image: {out_path}')


def save_diff_image(segment_id: str, pred_ours: np.ndarray,
                    pred_gp: np.ndarray, out_path: str):
    """Save difference map: ours vs GP."""
    diff = pred_ours.astype(np.float32) - pred_gp.astype(np.float32)

    # Crop to common shape
    h = min(pred_ours.shape[0], pred_gp.shape[0])
    w = min(pred_ours.shape[1], pred_gp.shape[1])
    diff = diff[:h, :w]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(pred_ours[:h, :w], cmap='magma', vmin=0, vmax=1)
    axes[0].set_title('Ours (best)', fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(pred_gp[:h, :w], cmap='magma', vmin=0, vmax=1)
    axes[1].set_title('GP Winner', fontweight='bold')
    axes[1].axis('off')

    im = axes[2].imshow(diff, cmap='RdBu', vmin=-0.5, vmax=0.5)
    axes[2].set_title('Difference (Ours − GP)\nRed=ours higher / Blue=GP higher', fontsize=9)
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], fraction=0.046)

    fig.suptitle(f'Difference Map — {segment_id}', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved diff image: {out_path}')


def save_metric_bar_chart(comparison_rows: list, out_path: str):
    """Bar chart comparing all metrics across all models."""
    metrics = ['f05', 'dice', 'precision', 'recall']
    metric_labels = ['F0.5 (Primary)', 'Dice', 'Precision', 'Recall']

    # Aggregate across segments (mean)
    from collections import defaultdict
    agg = defaultdict(lambda: defaultdict(list))
    for r in comparison_rows:
        for m in metrics:
            v = r.get(m)
            if v is not None and v != 'N/A':
                try:
                    agg[r['model']][m].append(float(v))
                except (TypeError, ValueError):
                    pass

    means = {name: {m: np.mean(vals) for m, vals in mdict.items()}
             for name, mdict in agg.items()}

    x = np.arange(len(metric_labels))
    width = 0.8 / len(means)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, len(means)))

    for i, (name, mdict) in enumerate(means.items()):
        vals = [mdict.get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width - (len(means) - 1) * width / 2,
                      vals, width * 0.9, label=name, color=colors[i])
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=7)

    ax.set_xlabel('Metric')
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — Our Models vs GP Winner\n(Mean across test segments)')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, min(1.15, max(0.3, max(v for m in means.values() for v in m.values()) + 0.15)))
    ax.legend(loc='upper right', fontsize=9)
    ax.axhline(0.4, color='gray', linestyle='--', alpha=0.4, label='0.4 ref')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved metric chart: {out_path}')


def save_training_curves(training_data: dict, out_path: str):
    """Plot training loss + val F0.5 curves for all our models side-by-side."""
    our_models = {k: v for k, v in training_data.items() if v.get('rows')}
    if not our_models:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.Set1(np.linspace(0, 1, len(our_models)))

    for (name, tm), color in zip(our_models.items(), colors):
        rows = tm['rows']
        epochs = [r['epoch'] for r in rows if r['epoch'] is not None]
        train_losses = [r['train_loss'] for r in rows if r['train_loss'] is not None]
        val_rows = [(r['epoch'], r['f05']) for r in rows
                    if r.get('f05') is not None and r['epoch'] is not None]

        if epochs and train_losses:
            axes[0].plot(epochs, train_losses, label=name, color=color, linewidth=1.5)
        if val_rows:
            ve, vf = zip(*val_rows)
            axes[1].plot(ve, vf, 'o-', label=name, color=color, linewidth=1.5, markersize=5)

    axes[0].set_title('Training Loss per Epoch', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Train Loss')
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title('Validation F0.5 per Epoch', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Val F0.5')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[1].axhline(0.4, color='gray', linestyle='--', alpha=0.5, label='GP ref (0.4285)')

    fig.suptitle('Training Dynamics — Our Models', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved training curves: {out_path}')


# =============================================================================
# Main comparison runner
# =============================================================================

def run_comparison(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    threshold = 0.4
    base_config = 'configs/config.yaml'

    # ---- Resolve model checkpoints and gather training metrics ----
    # Entry: model_name -> (mtype, ckpt_path, run_dir_or_None)
    models_to_run = {}
    training_data = {}   # model_name -> dict from load_training_metrics()

    if args.gp_checkpoint and os.path.exists(args.gp_checkpoint):
        models_to_run['GP_Winner_TimeSformer'] = ('gp', args.gp_checkpoint, None)
        training_data['GP_Winner_TimeSformer'] = {}   # no training CSV for external model
        print(f'GP Checkpoint: {args.gp_checkpoint}')
    else:
        if args.gp_checkpoint:
            print(f'WARNING: GP checkpoint not found at {args.gp_checkpoint}')
            print('Run: bash experiments/download_gp_checkpoint.sh')
        else:
            print('No GP checkpoint provided — skipping GP model.')

    def _register_ckpt(ckpt_path, mtype):
        if not (ckpt_path and os.path.exists(ckpt_path)):
            return
        run_dir = os.path.dirname(ckpt_path)
        ep = 'unknown'
        cfg_path = os.path.join(run_dir, 'config.yaml')
        if os.path.exists(cfg_path):
            try:
                from omegaconf import OmegaConf
                c = OmegaConf.load(cfg_path)
                ep = c.train.num_epochs
            except Exception:
                pass
        arch = 'UNet2D' if mtype == 'unet2d' else 'TimeSformer'
        name = f'Ours_{arch}_{ep}ep'
        models_to_run[name] = (mtype, ckpt_path, run_dir)
        tm = load_training_metrics(run_dir)
        training_data[name] = tm
        best = tm.get('best_f05')
        print(f'Our {arch} checkpoint: {ckpt_path} ({ep} epochs) '
              f'| best val F0.5={best:.4f}' if best else
              f'Our {arch} checkpoint: {ckpt_path} ({ep} epochs)')

    _register_ckpt(args.our_unet_ckpt, 'unet2d')
    _register_ckpt(args.our_ts_ckpt, 'timesformer')

    if not models_to_run:
        print('ERROR: No models to run. Provide at least one checkpoint.')
        return

    print(f'\nModels: {list(models_to_run.keys())}')
    print(f'Segments: {args.segments}')
    print(f'Output: {args.out_dir}')
    print()

    # ---- Pre-load GP model (expensive) ----
    gp_model = None
    for name, (mtype, ckpt, _) in models_to_run.items():
        if mtype == 'gp' and gp_model is None:
            gp_model = load_gp_checkpoint(ckpt, device)

    inference_rows = []   # per-segment inference metrics

    for seg_id in args.segments:
        print(f'\n{"="*60}')
        print(f'Segment: {seg_id}')
        print(f'{"="*60}')

        gt = load_label(args.labels_dir, seg_id)
        has_gt = gt is not None
        if has_gt:
            print(f'  Ground truth: {int(np.sum(gt > 0))} ink pixels')
        else:
            print('  No ground truth available — proxy metrics only')

        seg_predictions = {}

        for model_name, (mtype, ckpt, run_dir) in models_to_run.items():
            print(f'\n  Running {model_name}...')
            t0 = time.time()

            try:
                if mtype == 'gp':
                    pred = gp_run_inference(
                        gp_model, seg_id, args.segments_dir, device,
                        batch_size=args.batch_size
                    )
                else:
                    pred = our_run_inference(
                        ckpt, mtype, base_config, seg_id,
                        args.segments_dir, device
                    )

                elapsed = time.time() - t0
                print(f'  Done in {elapsed:.1f}s | pred shape: {pred.shape}')

                # Save raw prediction grey image
                pred_filename = f'{seg_id}_{model_name.replace(" ", "_")}.png'
                pred_img_path = os.path.join(args.out_dir, pred_filename)
                cv2.imwrite(pred_img_path, (pred * 255).astype(np.uint8))

                # Crop to GT size for metric computation
                if has_gt:
                    min_h = min(pred.shape[0], gt.shape[0])
                    min_w = min(pred.shape[1], gt.shape[1])
                    pred_c = pred[:min_h, :min_w]
                    gt_c = gt[:min_h, :min_w]
                else:
                    pred_c = pred
                    gt_c = None

                inf_metrics = compute_all_metrics(pred_c, gt_c, threshold=threshold)

                # ---- Build unified inference row (all requested columns) ----
                tm = training_data.get(model_name, {})
                row = {
                    # Identifiers
                    'model':              model_name,
                    'segment_id':         seg_id,
                    'prediction_file':    pred_filename,
                    'has_ground_truth':   has_gt,
                    'pred_shape':         f'{pred.shape[0]}x{pred.shape[1]}',
                    'inference_time_s':   round(elapsed, 1),
                    # ── Training-side metrics (from results.csv) ──────────────
                    'train_epochs':       tm.get('final_epoch'),
                    'best_epoch':         tm.get('best_epoch'),
                    'final_train_loss':   _fmt(tm.get('final_train_loss')),
                    'best_val_loss':      _fmt(tm.get('best_val_loss')),
                    'train_val_f05':      _fmt(tm.get('best_f05')),
                    'train_val_dice':     _fmt(tm.get('best_dice')),
                    'train_val_precision':_fmt(tm.get('best_precision')),
                    'train_val_recall':   _fmt(tm.get('best_recall')),
                    'val_coverage_04':    _fmt(tm.get('best_val_coverage_04')),
                    'val_mean_intensity': _fmt(tm.get('best_val_mean_intensity')),
                    'best_f05_so_far':    _fmt(tm.get('best_f05_so_far')),
                    'avg_epoch_time_s':   _fmt(tm.get('avg_epoch_time_s')),
                    'total_train_time_s': _fmt(tm.get('total_train_time_s')),
                    # ── Inference / Prediction metrics ────────────────────────
                    'mean_intensity':     _fmt(inf_metrics.get('mean_intensity')),
                    'coverage_04':        _fmt(inf_metrics.get('coverage_04')),
                    'coverage_05':        _fmt(inf_metrics.get('coverage_05')),
                    'std_intensity':      _fmt(inf_metrics.get('std_intensity')),
                    'f05':                _fmt(inf_metrics.get('f05')),
                    'dice':               _fmt(inf_metrics.get('dice')),
                    'precision':          _fmt(inf_metrics.get('precision')),
                    'recall':             _fmt(inf_metrics.get('recall')),
                }
                inference_rows.append(row)
                seg_predictions[model_name] = pred

                if has_gt:
                    score_str = (f'F0.5={inf_metrics["f05"]:.4f}  '
                                 f'Dice={inf_metrics["dice"]:.4f}  '
                                 f'P={inf_metrics["precision"]:.4f}  '
                                 f'R={inf_metrics["recall"]:.4f}  '
                                 f'cov={inf_metrics["coverage_04"]:.4f}  '
                                 f'mean_int={inf_metrics["mean_intensity"]:.4f}')
                else:
                    score_str = (f'mean_int={inf_metrics["mean_intensity"]:.4f}  '
                                 f'cov04={inf_metrics["coverage_04"]:.4f}  '
                                 f'cov05={inf_metrics["coverage_05"]:.4f}  '
                                 f'std={inf_metrics["std_intensity"]:.4f}')
                print(f'  {model_name}: {score_str}')

            except Exception as e:
                import traceback
                print(f'  ERROR running {model_name} on {seg_id}: {e}')
                traceback.print_exc()
                inference_rows.append({
                    'model': model_name, 'segment_id': seg_id,
                    'has_ground_truth': has_gt, 'error': str(e)
                })

        # Side-by-side qualitative comparison image
        if len(seg_predictions) >= 1:
            comp_img_path = os.path.join(args.out_dir, f'comparison_{seg_id}.png')
            save_comparison_image(seg_id, seg_predictions,
                                  args.labels_dir, comp_img_path, threshold)

        # Diff image (best of ours vs GP)
        gp_pred = next((p for n, p in seg_predictions.items()
                        if 'GP_Winner' in n), None)
        our_best = next((p for n, p in seg_predictions.items()
                         if ('UNet' in n or 'TimeSformer' in n) and 'GP' not in n), None)
        if gp_pred is not None and our_best is not None:
            diff_path = os.path.join(args.out_dir, f'diff_{seg_id}.png')
            save_diff_image(seg_id, our_best, gp_pred, diff_path)

    # ---- Save inference results (JSON) ----
    results_path = os.path.join(args.out_dir, 'comparison_results.json')
    with open(results_path, 'w') as f:
        json.dump(inference_rows, f, indent=2, default=str)
    print(f'\nResults saved: {results_path}')

    # ---- Save full comparison CSV (all columns) ----
    _write_comparison_csv(inference_rows, args.out_dir)

    # ---- Print console summary table ----
    _print_summary_table(inference_rows)

    # ---- Metric bar chart ----
    if any('f05' in r for r in inference_rows):
        chart_path = os.path.join(args.out_dir, 'metric_comparison_chart.png')
        save_metric_bar_chart(inference_rows, chart_path)

    # ---- Training curves (our models only) ----
    curves_path = os.path.join(args.out_dir, 'training_curves.png')
    save_training_curves(training_data, curves_path)

    # ---- Write full comparison report ----
    _write_report(inference_rows, training_data, args, threshold)
    return inference_rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _fmt(v, decimals=4):
    """Round floats; pass None/str through."""
    if v is None:
        return None
    try:
        return round(float(v), decimals)
    except (TypeError, ValueError):
        return v


# Column order for the output CSV
_CSV_COLS = [
    'model', 'segment_id', 'prediction_file', 'has_ground_truth',
    'pred_shape', 'inference_time_s',
    # Training
    'train_epochs', 'best_epoch', 'final_train_loss', 'best_val_loss',
    'train_val_f05', 'train_val_dice', 'train_val_precision', 'train_val_recall',
    'val_coverage_04', 'val_mean_intensity', 'best_f05_so_far',
    'avg_epoch_time_s', 'total_train_time_s',
    # Inference
    'f05', 'dice', 'precision', 'recall',
    'mean_intensity', 'coverage_04', 'coverage_05', 'std_intensity',
]


def _write_comparison_csv(rows: list, out_dir: str):
    csv_path = os.path.join(out_dir, 'comparison_full.csv')
    with open(csv_path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=_CSV_COLS, extrasaction='ignore',
                                restval='N/A')
        writer.writeheader()
        writer.writerows(rows)
    print(f'  Full CSV saved: {csv_path}')


def _print_summary_table(rows: list):
    """Print a two-part console table: training metrics + inference metrics."""
    valid = [r for r in rows if 'error' not in r]
    if not valid:
        return

    print('\n' + '=' * 110)
    print('BENCHMARK COMPARISON SUMMARY')
    print('=' * 110)

    # Part 1 — training metrics
    print('\n── TRAINING (from results.csv) ──')
    hdr = (f'{"Model":<35} {"Ep":>4} {"BestEp":>6} {"TrainLoss":>10} '
           f'{"ValLoss":>8} {"ValF0.5":>7} {"ValDice":>7} '
           f'{"ValPrec":>7} {"ValRec":>7} {"BestF05":>7}')
    print(hdr)
    print('-' * 110)
    for r in valid:
        print(f'{r["model"]:<35} '
              f'{str(r.get("train_epochs", "N/A")):>4} '
              f'{str(r.get("best_epoch", "N/A")):>6} '
              f'{str(r.get("final_train_loss", "N/A")):>10} '
              f'{str(r.get("best_val_loss", "N/A")):>8} '
              f'{str(r.get("train_val_f05", "N/A")):>7} '
              f'{str(r.get("train_val_dice", "N/A")):>7} '
              f'{str(r.get("train_val_precision", "N/A")):>7} '
              f'{str(r.get("train_val_recall", "N/A")):>7} '
              f'{str(r.get("best_f05_so_far", "N/A")):>7}')

    # Part 2 — inference metrics
    print('\n── INFERENCE ON TEST SEGMENT ──')
    hdr2 = (f'{"Model":<35} {"Segment":<16} {"F0.5":>6} {"Dice":>6} '
            f'{"Prec":>6} {"Rec":>6} {"MeanInt":>8} {"Cov04":>7} '
            f'{"Cov05":>7} {"Std":>6} {"GT":>4} {"Time":>6}')
    print(hdr2)
    print('-' * 110)
    for r in valid:
        gt_flag = 'Yes' if r.get('has_ground_truth') else 'No'
        print(f'{r["model"]:<35} '
              f'{r.get("segment_id", "N/A"):<16} '
              f'{str(r.get("f05", "N/A")):>6} '
              f'{str(r.get("dice", "N/A")):>6} '
              f'{str(r.get("precision", "N/A")):>6} '
              f'{str(r.get("recall", "N/A")):>6} '
              f'{str(r.get("mean_intensity", "N/A")):>8} '
              f'{str(r.get("coverage_04", "N/A")):>7} '
              f'{str(r.get("coverage_05", "N/A")):>7} '
              f'{str(r.get("std_intensity", "N/A")):>6} '
              f'{gt_flag:>4} '
              f'{str(r.get("inference_time_s", "N/A")):>6}s')
    print()


def _write_report(rows: list, training_data: dict, args, threshold: float):
    """Write a detailed human-readable comparison_report.txt."""
    report_path = os.path.join(args.out_dir, 'comparison_report.txt')
    valid = [r for r in rows if 'error' not in r]

    def w(fh, line=''):
        fh.write(line + '\n')

    with open(report_path, 'w') as f:
        w(f, 'Vesuvius GP Winner vs Our Models — Benchmark Comparison Report')
        w(f, '=' * 70)
        w(f, f'Date:             {time.strftime("%Y-%m-%d %H:%M:%S")}')
        w(f, f'Segments tested:  {args.segments}')
        w(f, f'Threshold:        {threshold}')
        w(f, f'Output directory: {args.out_dir}')
        w(f)

        # ── Model Configurations ──────────────────────────────────────────
        w(f, '── MODEL CONFIGURATIONS ──────────────────────────────────────')
        w(f)
        configs = {
            'GP_Winner_TimeSformer': {
                'Architecture': 'TimeSformer (divided space-time attention)',
                'Parameters':   '~37.96M',
                'Z-window':     'layers 17–42 (26 channels)',
                'Tile size':    '64×64',
                'Stride (inf)': '21 px  (tile_size // 3, 67% overlap)',
                'Output':       '(B,1,4,4) → ×16 bilinear upsample',
                'Training data':'~20 Scroll 1 segments, ~15 label refinement rounds',
                'Epochs':       '30 (best checkpoint ~epoch 12)',
                'Loss':         '0.5×DiceLoss + 0.5×SoftBCE(smooth=0.25)',
                'Optimizer':    'AdamW  lr=3e-5  wd=1e-6',
                'Scheduler':    '1-epoch warmup → CosineAnnealingLR (10 ep)',
                'Augmentation': 'HFlip, VFlip, BrightnessContrast, Rotate±360, '
                                'CoarseDropout, 4th-augment (Z-layer shuffle)',
                'Framework':    'PyTorch Lightning  AMP fp16',
            },
            'Ours_UNet2D': {
                'Architecture': 'UNet2D (EfficientNet-B4 encoder, 5 channels)',
                'Z-window':     'layers 30–34 (5 channels)',
                'Tile size':    '64×64',
                'Stride (inf)': '32 px  (50% overlap)',
                'Loss':         '0.5×DiceLoss + 0.5×SoftBCE(smooth=0.25)',
                'Optimizer':    'AdamW  lr=3e-4  wd=1e-4',
                'Scheduler':    '3-epoch warmup → CosineAnnealingLR',
                'Training data':'4 Scroll 1 segments, pseudo-labels',
                'Framework':    'Custom PyTorch',
            },
            'Ours_TimeSformer': {
                'Architecture': 'TimeSformer (same as GP but num_frames=5)',
                'Z-window':     'layers 30–34 (5 channels)',
                'Tile size':    '64×64',
                'Stride (inf)': '32 px  (50% overlap)',
                'Loss':         'same as UNet2D above',
                'Training data':'4 Scroll 1 segments, pseudo-labels',
                'Framework':    'Custom PyTorch',
            },
        }
        for name, cfg in configs.items():
            w(f, f'  {name}')
            for k, v in cfg.items():
                w(f, f'    {k:<18}: {v}')
            w(f)

        # ── Training Metrics Summary ──────────────────────────────────────
        w(f, '── TRAINING METRICS (from results.csv at best val F0.5 epoch) ──')
        w(f)
        train_cols = ['model', 'train_epochs', 'best_epoch',
                      'final_train_loss', 'best_val_loss',
                      'train_val_f05', 'train_val_dice',
                      'train_val_precision', 'train_val_recall',
                      'val_coverage_04', 'val_mean_intensity', 'best_f05_so_far',
                      'avg_epoch_time_s', 'total_train_time_s']
        col_w = [35, 7, 7, 12, 10, 9, 9, 9, 9, 12, 18, 12, 14, 16]
        header_parts = ['Model', 'Epochs', 'BestEp', 'FinalTrLoss', 'BestValLoss',
                        'ValF0.5', 'ValDice', 'ValPrec', 'ValRec',
                        'ValCov04', 'ValMeanInt', 'BestF05', 'AvgEpTime', 'TotalTime']
        hdr_line = '  ' + '  '.join(f'{h:<{w}}' for h, w in zip(header_parts, col_w))
        w(f, hdr_line)
        w(f, '  ' + '-' * (sum(col_w) + 2 * len(col_w)))
        seen = set()
        for r in valid:
            key = r['model']
            if key in seen:
                continue
            seen.add(key)
            vals = [str(r.get(c, 'N/A')) for c in train_cols]
            w(f, '  ' + '  '.join(f'{v:<{w}}' for v, w in zip(vals, col_w)))
        w(f)

        # ── Inference Metrics per Segment ─────────────────────────────────
        w(f, '── INFERENCE / PREDICTION METRICS (test segment, threshold=0.4) ──')
        w(f)
        inf_cols = ['model', 'segment_id', 'has_ground_truth', 'f05', 'dice',
                    'precision', 'recall', 'mean_intensity',
                    'coverage_04', 'coverage_05', 'std_intensity',
                    'prediction_file', 'inference_time_s']
        col_w2 = [35, 17, 8, 7, 7, 8, 7, 12, 10, 10, 10, 30, 10]
        header_parts2 = ['Model', 'Segment', 'HasGT', 'F0.5', 'Dice',
                         'Precision', 'Recall', 'MeanInt',
                         'Cov04', 'Cov05', 'Std', 'PredFile', 'InfTime']
        hdr_line2 = '  ' + '  '.join(f'{h:<{w}}' for h, w in zip(header_parts2, col_w2))
        w(f, hdr_line2)
        w(f, '  ' + '-' * (sum(col_w2) + 2 * len(col_w2)))
        for r in valid:
            vals = [str(r.get(c, 'N/A')) for c in inf_cols]
            w(f, '  ' + '  '.join(f'{v:<{w}}' for v, w in zip(vals, col_w2)))
        w(f)

        # ── Head-to-head gap analysis ──────────────────────────────────────
        gp_rows   = [r for r in valid if 'GP_Winner' in r['model']]
        unet_rows = [r for r in valid if 'UNet2D'    in r['model']]
        ts_rows   = [r for r in valid if 'TimeSformer' in r['model'] and 'GP' not in r['model']]

        if gp_rows and (unet_rows or ts_rows):
            w(f, '── GAP ANALYSIS vs GP Winner (inference metrics, test segment) ──')
            w(f)
            gp_r = gp_rows[0]
            for our_r in unet_rows + ts_rows:
                w(f, f'  {our_r["model"]} vs {gp_r["model"]}:')
                for m in ['f05', 'dice', 'precision', 'recall',
                          'mean_intensity', 'coverage_04']:
                    gv = gp_r.get(m)
                    ov = our_r.get(m)
                    if gv is not None and ov is not None and gv != 'N/A' and ov != 'N/A':
                        delta = float(ov) - float(gv)
                        sign = '+' if delta >= 0 else ''
                        w(f, f'    {m:<16}: ours={ov}  gp={gv}  delta={sign}{delta:.4f}')
                w(f)

        # ── Key observations ───────────────────────────────────────────────
        w(f, '── KEY OBSERVATIONS ──────────────────────────────────────────')
        w(f)
        w(f, '  Metric interpretation (threshold=0.4):')
        w(f, '    F0.5          — Primary competition metric; precision-weighted.')
        w(f, '                    Higher = better ink detection quality.')
        w(f, '    Dice          — Balanced overlap between prediction and GT.')
        w(f, '    Precision     — Of predicted ink pixels, fraction truly ink.')
        w(f, '                    GP Winner is tuned for high precision (clean letters).')
        w(f, '    Recall        — Of true ink pixels, fraction detected.')
        w(f, '    mean_intensity— Average prediction confidence (proxy signal).')
        w(f, '    coverage_04   — Fraction of pixels predicted as ink (>0.4).')
        w(f, '    coverage_05   — Same at stricter 0.5 threshold.')
        w(f, '    std_intensity — Spread of prediction; higher = more contrast.')
        w(f)
        w(f, '  Training metric notes:')
        w(f, '    train_val_f05      — Val F0.5 at best checkpoint (val F0.5-maximizing epoch).')
        w(f, '    val_coverage_04    — Val segment coverage at best epoch (if logged).')
        w(f, '    val_mean_intensity — Val segment mean intensity at best epoch (if logged).')
        w(f, '    best_f05_so_far    — Running best val F0.5 (from trainer log, if present).')
        w(f, '    N/A                — Column not logged by this run (e.g. GP has no CSV).')
        w(f)
        w(f, '  GP Winner note:')
        w(f, '    No results.csv available — all training metric columns are N/A.')
        w(f, '    GP uses 26 Z-layers (17–42) vs our 5 (30–34): 5× deeper Z-input.')
        w(f, '    GP stride at inference = 21 px (67% overlap) vs our 32 px (50%).')
        w(f)
        w(f, '  Output files (this directory):')
        w(f, f'    comparison_full.csv          — All columns in one CSV')
        w(f, f'    comparison_results.json      — Inference metrics (JSON)')
        w(f, f'    comparison_report.txt        — This report')
        w(f, f'    metric_comparison_chart.png  — Bar chart F0.5/Dice/P/R')
        w(f, f'    training_curves.png          — Loss + val-F0.5 curves')
        w(f, f'    comparison_<seg>.png         — Side-by-side predictions + GT')
        w(f, f'    diff_<seg>.png               — RdBu difference map (ours − GP)')
        w(f, f'    <seg>_<model>.png            — Individual raw prediction images')

    print(f'Report saved: {report_path}')
    return report_path


def parse_args():
    p = argparse.ArgumentParser(description='Compare our models vs GP Winner')
    p.add_argument('--gp_checkpoint', type=str,
                   default='checkpoints/gp_winner/timesformer_weights.ckpt',
                   help='Path to GP winner .ckpt checkpoint')
    p.add_argument('--our_unet_ckpt', type=str,
                   default='outputs/experiments/run_41/best_model.pt',
                   help='Path to our best UNet2D checkpoint')
    p.add_argument('--our_ts_ckpt', type=str,
                   default='outputs/experiments/run_44/best_model.pt',
                   help='Path to our best TimeSformer checkpoint')
    p.add_argument('--segments', nargs='+',
                   default=['20230504223647'],
                   help='Segment IDs to compare on')
    p.add_argument('--segments_dir', type=str,
                   default='data/scroll1/segments',
                   help='Path to segments directory (must have full 65 layers for GP model)')
    p.add_argument('--labels_dir', type=str,
                   default='data/scroll1/pseudo_labels',
                   help='Path to pseudo-labels directory')
    p.add_argument('--out_dir', type=str,
                   default='outputs/final/benchmark_comparison',
                   help='Output directory for comparison results')
    p.add_argument('--device', type=str, default='cpu',
                   help='Device: cpu or cuda')
    p.add_argument('--batch_size', type=int, default=32,
                   help='Batch size for GP model inference')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    run_comparison(args)

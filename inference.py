"""
Inference script for Z-layer ink detection.

Runs a trained model on one or more scroll segments and produces
full-resolution prediction images using Gaussian-weighted tile
reassembly.

Usage:
    python inference.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./outputs/experiments/run_1/best_model.pt \
        --segments 20230503225234 20230522181603 \
        --out_dir ./outputs/predictions

    # Override Z-layer settings for ablation:
    python inference.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./checkpoints/timesformer.pt \
        zlayer.start=30 zlayer.num_layers=5 \
        --segments 20230503225234
"""

import sys
import os
import time
import argparse
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import tqdm

from models import build_model
from utils.dataset import ZLayerInferenceDataset
from utils.preprocessing import make_gaussian_kernel


def run_inference(config, segment_ids, out_dir):
    """Run inference on specified segments.

    Args:
        config: OmegaConf config with model + Z-layer settings.
        segment_ids: list of segment IDs to process.
        out_dir: directory to save prediction images.

    Returns:
        dict mapping segment_id → prediction_path.
    """
    device = config.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_dir, exist_ok=True)

    # Determine if model was trained in self-supervised mode
    is_self_supervised = (config.data.labels_dir is None)

    # Build and load model
    net = build_model(config.arch)
    if config.resume:
        print(f'Loading model from: {config.resume}')
        state = torch.load(config.resume, map_location=device, weights_only=False)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        net.load_state_dict(state, strict=True)
    net.to(device)
    net.eval()

    n_params = sum(p.numel() for p in net.parameters())
    print(f'Model: {config.arch.type} | Parameters: {n_params:,}')

    # Gaussian kernel for tile blending
    tile_size = config.tiling.tile_size
    stride = config.tiling.stride
    kernel = make_gaussian_kernel(tile_size)

    results = {}

    for seg_id in segment_ids:
        seg_path = os.path.join(config.data.scroll1_segments, seg_id)
        if not os.path.isdir(seg_path):
            seg_path = os.path.join(config.data.scroll5_segments, seg_id)
        if not os.path.isdir(seg_path):
            print(f'WARNING: Segment {seg_id} not found, skipping')
            continue

        print(f'\nProcessing segment: {seg_id}')
        print(f'  Z-layers: start={config.zlayer.start}, n={config.zlayer.num_layers}')

        t0 = time.time()

        dataset = ZLayerInferenceDataset(
            segment_path=seg_path,
            segment_id=seg_id,
            start_layer=config.zlayer.start,
            num_layers=config.zlayer.num_layers,
            tile_size=tile_size,
            stride=stride,
            intensity_clip=config.zlayer.intensity_clip,
            remove_center=is_self_supervised,
        )

        if len(dataset) == 0:
            print(f'  WARNING: No tiles generated for {seg_id}')
            continue

        h, w = dataset.get_dimensions()
        prediction = np.zeros((h, w), dtype=np.float64)
        weight_map = np.zeros((h, w), dtype=np.float64)

        loader = DataLoader(dataset, batch_size=config.eval.batch_size,
                            shuffle=False, num_workers=config.eval.num_workers)

        with torch.no_grad():
            for tiles, rows, cols in tqdm.tqdm(loader, desc=f'  Inferring {seg_id}'):
                tiles = tiles.to(device)
                logits = net(tiles)
                probs = torch.sigmoid(logits).cpu().numpy().squeeze(1)  # (B, H, W)

                for prob, r, c in zip(probs, rows.numpy(), cols.numpy()):
                    prediction[r:r + tile_size, c:c + tile_size] += prob * kernel
                    weight_map[r:r + tile_size, c:c + tile_size] += kernel

        # Normalize by weights
        mask = weight_map > 0
        prediction[mask] /= weight_map[mask]
        prediction = np.clip(prediction, 0, 1)

        elapsed = time.time() - t0

        # Build output filename
        tag = f's{config.zlayer.start}_n{config.zlayer.num_layers}'
        out_name = f'{seg_id}_{tag}.png'
        out_path = os.path.join(out_dir, out_name)

        pred_uint8 = (prediction * 255).astype(np.uint8)
        cv2.imwrite(out_path, pred_uint8)

        print(f'  Saved: {out_path}')
        print(f'  Shape: {prediction.shape} | Time: {elapsed:.1f}s')
        print(f'  Mean intensity: {prediction.mean():.4f} | '
              f'Coverage (>0.4): {(prediction > 0.4).mean():.4f}')

        results[seg_id] = {
            'path': out_path,
            'runtime_s': round(elapsed, 2),
            'mean_intensity': round(float(prediction.mean()), 4),
            'coverage_04': round(float((prediction > 0.4).mean()), 4),
            'shape': list(prediction.shape),
        }

    return results


def parse_args():
    """Parse config + CLI flags."""
    yaml_files = []
    omega_args = []
    other_args = []

    for arg in sys.argv[1:]:
        if arg.endswith('.yaml') or arg.endswith('.yml'):
            yaml_files.append(arg)
        elif '=' in arg and not arg.startswith('--'):
            omega_args.append(arg)
        else:
            other_args.append(arg)

    if len(yaml_files) == 0:
        raise ValueError(
            'At least one YAML config file is required.\n'
            'Usage: python inference.py configs/config.yaml configs/models/model_xxx.yaml '
            'resume=xxx --segments SEG_ID [SEG_ID ...]'
        )

    conf = OmegaConf.load(yaml_files[0])
    for yf in yaml_files[1:]:
        conf = OmegaConf.merge(conf, OmegaConf.load(yf))

    OmegaConf.set_struct(conf, True)
    sys.argv = [sys.argv[0]] + omega_args
    conf.merge_with_cli()

    # Parse --segments and --out_dir
    parser = argparse.ArgumentParser()
    parser.add_argument('--segments', nargs='+', required=True,
                        help='Segment IDs to process')
    parser.add_argument('--out_dir', type=str, default='./outputs/predictions',
                        help='Output directory for predictions')
    args, _ = parser.parse_known_args(other_args)

    # Auto-sync channels for self-supervised/supervised mode
    is_self_supervised = (conf.data.labels_dir is None)
    n_input = conf.zlayer.num_layers - 1 if is_self_supervised else conf.zlayer.num_layers

    if conf.arch.get('type') == 'unet2d':
        conf.arch.in_channels = n_input
    if conf.arch.get('type') == 'timesformer':
        OmegaConf.set_struct(conf, False)
        conf.arch.num_frames = n_input
        OmegaConf.set_struct(conf, True)

    return conf, args.segments, args.out_dir


if __name__ == '__main__':
    config, segment_ids, out_dir = parse_args()

    results = run_inference(config, segment_ids, out_dir)

    # Save results summary
    import json
    summary_path = os.path.join(out_dir, 'inference_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nSummary saved: {summary_path}')

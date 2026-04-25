"""
Generate pseudo ink labels using the GP winner model.

Runs the pre-trained GP TimeSformer (26-layer, dim=512, depth=8) on
all segments and saves predictions as inklabels.png per segment.
These serve as ground truth for Z-layer ablation experiments.

Usage:
    python generate_pseudo_labels.py configs/config_gp.yaml configs/models/model_timesformer_gp.yaml \
        --max_segments 20
"""

import sys
import os
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import argparse
import tqdm

from models import build_model, load_gp_checkpoint
from utils.dataset import ZLayerInferenceDataset
from utils.preprocessing import make_gaussian_kernel


def generate_labels(config, segments_dir, out_dir, max_segments=0):
    """Run GP model on segments and save predictions as pseudo labels."""
    device = config.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_dir, exist_ok=True)

    # Build and load GP model
    net = build_model(config.arch)
    net = load_gp_checkpoint(net, config.data.gp_checkpoint)
    net.to(device)
    net.eval()
    print(f'GP model loaded: {sum(p.numel() for p in net.parameters()):,} params')

    tile_size = config.tiling.tile_size
    stride = config.tiling.stride
    kernel = make_gaussian_kernel(tile_size)

    # Find all segments
    all_segments = sorted([
        d for d in os.listdir(segments_dir)
        if os.path.isdir(os.path.join(segments_dir, d, 'layers'))
    ])
    if max_segments > 0:
        all_segments = all_segments[:max_segments]

    print(f'Processing {len(all_segments)} segments from {segments_dir}')
    results = {}

    for seg_id in all_segments:
        seg_path = os.path.join(segments_dir, seg_id)
        seg_out = os.path.join(out_dir, seg_id)
        os.makedirs(seg_out, exist_ok=True)
        out_path = os.path.join(seg_out, 'inklabels.png')

        if os.path.exists(out_path):
            print(f'  {seg_id}: already exists, skipping')
            results[seg_id] = out_path
            continue

        dataset = ZLayerInferenceDataset(
            segment_path=seg_path,
            segment_id=seg_id,
            start_layer=config.zlayer.start,
            num_layers=config.zlayer.num_layers,
            tile_size=tile_size,
            stride=stride,
            intensity_clip=config.zlayer.intensity_clip,
        )

        if len(dataset) == 0:
            print(f'  {seg_id}: no tiles, skipping')
            continue

        h, w = dataset.get_dimensions()
        prediction = np.zeros((h, w), dtype=np.float64)
        weight_map = np.zeros((h, w), dtype=np.float64)

        loader = DataLoader(dataset, batch_size=config.eval.batch_size,
                            shuffle=False, num_workers=0)

        with torch.no_grad():
            for tiles, rows, cols in tqdm.tqdm(loader, desc=f'  {seg_id}'):
                tiles = tiles.to(device)
                logits = net(tiles)
                probs = torch.sigmoid(logits).cpu().numpy().squeeze(1)

                for prob, r, c in zip(probs, rows.numpy(), cols.numpy()):
                    prediction[r:r + tile_size, c:c + tile_size] += prob * kernel
                    weight_map[r:r + tile_size, c:c + tile_size] += kernel

        mask = weight_map > 0
        prediction[mask] /= weight_map[mask]
        prediction = np.clip(prediction, 0, 1)

        # Binarize at threshold for clean labels
        binary = (prediction > config.eval.threshold).astype(np.uint8) * 255
        cv2.imwrite(out_path, binary)

        # Also save soft prediction
        soft_path = os.path.join(seg_out, 'inklabels_soft.png')
        cv2.imwrite(soft_path, (prediction * 255).astype(np.uint8))

        coverage = float(np.mean(prediction > config.eval.threshold))
        print(f'  {seg_id}: {h}x{w}, mean={prediction.mean():.3f}, '
              f'cov>{config.eval.threshold}={coverage:.3f}')
        results[seg_id] = out_path

    print(f'\nGenerated {len(results)} pseudo labels in {out_dir}')
    return results


def main():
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

    conf = OmegaConf.load(yaml_files[0])
    for yf in yaml_files[1:]:
        conf = OmegaConf.merge(conf, OmegaConf.load(yf))
    OmegaConf.set_struct(conf, True)
    sys.argv = [sys.argv[0]] + omega_args
    conf.merge_with_cli()

    parser = argparse.ArgumentParser()
    parser.add_argument('--max_segments', type=int, default=0)
    parser.add_argument('--out_dir', default=None)
    args, _ = parser.parse_known_args(other_args)

    out_dir = args.out_dir or conf.data.labels_dir
    generate_labels(conf, conf.data.scroll1_segments, out_dir, args.max_segments)


if __name__ == '__main__':
    main()

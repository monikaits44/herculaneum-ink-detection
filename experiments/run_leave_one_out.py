"""
Experiment C — Leave-One-Out Sensitivity.

From a baseline N-layer window (e.g., layers 30-34), mask each layer
one at a time (zero it out) and measure |Prediction_full - Prediction_masked|.
Output: per-layer sensitivity scores and heatmap.

Uses layer masking (zeroing) instead of window shifting, so the model
architecture stays the same and we measure true per-layer contribution.

Usage:
    python experiments/run_leave_one_out.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./checkpoints/timesformer.pt \
        --segment 20230503225234 \
        --baseline_start 30 --baseline_n 5
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

from models import build_model
from utils.dataset import ZLayerInferenceDataset
from utils.preprocessing import make_gaussian_kernel
from utils.visualization import plot_sensitivity_heatmap
from utils.experiment_manager import ExperimentManager


def _run_inference_with_mask(config, segment_id, out_dir, mask_layer_idx=None):
    """Run inference, optionally zeroing one layer in the input stack.

    Args:
        mask_layer_idx: if not None, zero out this layer index (0-based
            within the N-layer window, after center removal).
    Returns:
        prediction: 2D numpy array of probabilities.
    """
    device = config.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(out_dir, exist_ok=True)
    is_self_supervised = (config.data.labels_dir is None)

    net = build_model(config.arch)
    if config.resume:
        state = torch.load(config.resume, map_location=device, weights_only=False)
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        net.load_state_dict(state, strict=True)
    net.to(device)
    net.eval()

    tile_size = config.tiling.tile_size
    stride = config.tiling.stride
    kernel = make_gaussian_kernel(tile_size)

    seg_path = os.path.join(config.data.scroll1_segments, segment_id)
    if not os.path.isdir(seg_path):
        seg_path = os.path.join(config.data.scroll5_segments, segment_id)

    dataset = ZLayerInferenceDataset(
        segment_path=seg_path, segment_id=segment_id,
        start_layer=config.zlayer.start,
        num_layers=config.zlayer.num_layers,
        tile_size=tile_size, stride=stride,
        intensity_clip=config.zlayer.intensity_clip,
        remove_center=is_self_supervised,
    )
    if len(dataset) == 0:
        return None

    h, w = dataset.get_dimensions()
    prediction = np.zeros((h, w), dtype=np.float64)
    weight_map = np.zeros((h, w), dtype=np.float64)

    loader = DataLoader(dataset, batch_size=config.eval.batch_size,
                        shuffle=False, num_workers=0)

    with torch.no_grad():
        for tiles, rows, cols in loader:
            if mask_layer_idx is not None:
                tiles[:, mask_layer_idx, :, :] = 0.0
            tiles = tiles.to(device)
            logits = net(tiles)
            probs = torch.sigmoid(logits).cpu().numpy().squeeze(1)

            for prob, r, c in zip(probs, rows.numpy(), cols.numpy()):
                prediction[r:r + tile_size, c:c + tile_size] += prob * kernel
                weight_map[r:r + tile_size, c:c + tile_size] += kernel

    mask = weight_map > 0
    prediction[mask] /= weight_map[mask]
    prediction = np.clip(prediction, 0, 1)

    # Save
    tag = f's{config.zlayer.start}_n{config.zlayer.num_layers}'
    if mask_layer_idx is not None:
        tag += f'_mask{mask_layer_idx}'
    out_path = os.path.join(out_dir, f'{segment_id}_{tag}.png')
    cv2.imwrite(out_path, (prediction * 255).astype(np.uint8))

    return prediction


def run_experiment_c(config, segment_id, baseline_start, baseline_n, out_base):
    """Run leave-one-out sensitivity experiment using layer masking."""
    exp = ExperimentManager(
        base_dir=config.experiment.base_dir,
        config=config,
        tag='exp_c_leave_one_out',
    )

    # Configure for the baseline window
    config_run = OmegaConf.create(OmegaConf.to_yaml(config))
    OmegaConf.set_struct(config_run, False)
    config_run.zlayer.start = baseline_start
    config_run.zlayer.num_layers = baseline_n
    is_self_supervised = (config_run.data.labels_dir is None)
    n_input = baseline_n - 1 if is_self_supervised else baseline_n
    if config_run.arch.get('type') == 'unet2d':
        config_run.arch.in_channels = n_input
    if config_run.arch.get('type') == 'timesformer':
        config_run.arch.num_frames = n_input

    # 1. Baseline (no masking)
    print(f'\n{"="*60}')
    print(f'BASELINE: start={baseline_start}, N={baseline_n}, input_channels={n_input}')
    print(f'{"="*60}')

    baseline_dir = os.path.join(out_base, 'baseline')
    baseline_pred = _run_inference_with_mask(config_run, segment_id, baseline_dir)
    if baseline_pred is None:
        print('ERROR: Could not generate baseline prediction')
        exp.close()
        return None

    # 2. Mask each input layer and measure change
    layer_indices = list(range(baseline_start, baseline_start + baseline_n))
    # In self-supervised mode, center layer is removed, so input channels
    # correspond to layers with center excluded
    if is_self_supervised:
        center_layer = baseline_start + baseline_n // 2
        input_layers = [l for l in layer_indices if l != center_layer]
    else:
        input_layers = layer_indices

    sensitivity_scores = []
    all_results = []

    for ch_idx, layer_id in enumerate(input_layers):
        print(f'\n{"="*60}')
        print(f'MASK input channel {ch_idx} (layer {layer_id})')
        print(f'{"="*60}')

        mask_dir = os.path.join(out_base, f'mask_ch{ch_idx}_layer{layer_id}')
        masked_pred = _run_inference_with_mask(
            config_run, segment_id, mask_dir, mask_layer_idx=ch_idx
        )
        if masked_pred is None:
            continue

        # Compute absolute difference
        min_h = min(baseline_pred.shape[0], masked_pred.shape[0])
        min_w = min(baseline_pred.shape[1], masked_pred.shape[1])
        diff = np.abs(baseline_pred[:min_h, :min_w] - masked_pred[:min_h, :min_w])

        sensitivity = float(np.mean(diff))
        max_diff = float(np.max(diff))

        result = {
            'input_channel': ch_idx,
            'layer_id': layer_id,
            'mean_abs_diff': round(sensitivity, 6),
            'max_abs_diff': round(max_diff, 6),
            'std_abs_diff': round(float(np.std(diff)), 6),
        }
        sensitivity_scores.append(sensitivity)
        all_results.append(result)
        exp.log_result(result)

        # Save amplified difference image
        diff_uint8 = (np.clip(diff * 10, 0, 1) * 255).astype(np.uint8)
        exp.save_prediction(diff_uint8, f'sensitivity_mask_ch{ch_idx}_layer{layer_id}.png')

        print(f'  Mean |Δ| = {sensitivity:.6f}, Max |Δ| = {max_diff:.6f}')

    # 3. Generate sensitivity heatmap
    if sensitivity_scores:
        sensitivity_matrix = np.array(sensitivity_scores).reshape(1, -1)
        plot_sensitivity_heatmap(
            sensitivity_matrix,
            layer_labels=[l for l in input_layers],
            output_path=exp.get_vis_path('sensitivity_heatmap.png')
        )

    exp.save_json(all_results, 'leave_one_out_results.json')
    exp.close()

    print(f'\n=== Experiment C Complete ===')
    for r in all_results:
        print(f"  Mask layer {r['layer_id']} (ch{r['input_channel']}): "
              f"mean|Δ|={r['mean_abs_diff']:.6f}")

    return all_results


def parse_args():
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
    parser.add_argument('--segment', default='20230503225234')
    parser.add_argument('--baseline_start', type=int, default=30)
    parser.add_argument('--baseline_n', type=int, default=5)
    parser.add_argument('--out_base', default='./outputs/exp_c_leave_one_out')
    args, _ = parser.parse_known_args(other_args)

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()
    run_experiment_c(
        config, args.segment, args.baseline_start, args.baseline_n, args.out_base
    )

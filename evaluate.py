"""
Evaluation script for Z-layer ink detection.

Computes metrics (F0.5, Dice, precision, recall, proxy metrics) for
prediction images against ground truth labels.

Usage:
    python evaluate.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./outputs/experiments/run_1/best_model.pt

    # Evaluate pre-computed prediction images:
    python evaluate.py --pred_dir ./outputs/predictions --labels_dir ./data/scroll1/instance_labels
"""

import sys
import os
import json
import numpy as np
import cv2
from omegaconf import OmegaConf

from utils.metrics import compute_all_metrics
from utils.preprocessing import load_label


def evaluate_predictions(pred_dir, labels_dir, threshold=0.4, baseline_dir=None):
    """Evaluate all prediction images in a directory.

    Args:
        pred_dir: Directory containing prediction PNG files.
        labels_dir: Directory containing ground truth ink labels.
        threshold: Binarization threshold.
        baseline_dir: Directory with baseline predictions for SSIM comparison.

    Returns:
        list of per-segment result dicts, overall summary dict.
    """
    results = []
    pred_files = sorted([f for f in os.listdir(pred_dir)
                         if f.endswith('.png') and not f.startswith('.')])

    if not pred_files:
        print(f'No prediction files found in {pred_dir}')
        return [], {}

    print(f'Evaluating {len(pred_files)} predictions from {pred_dir}')

    for pred_file in pred_files:
        pred_path = os.path.join(pred_dir, pred_file)
        pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
        if pred is None:
            print(f'  WARNING: Could not load {pred_file}')
            continue
        pred = pred.astype(np.float32) / 255.0

        # Extract segment ID from filename (format: SEGID_sNN_nNN.png)
        seg_id = pred_file.split('_s')[0]

        # Load ground truth
        target = load_label(labels_dir, seg_id)

        # Load baseline if available
        baseline = None
        if baseline_dir:
            baseline_path = os.path.join(baseline_dir, pred_file)
            if os.path.exists(baseline_path):
                baseline = cv2.imread(baseline_path, cv2.IMREAD_GRAYSCALE)
                if baseline is not None:
                    baseline = baseline.astype(np.float32) / 255.0

        # Crop to common dimensions if needed
        if target is not None:
            min_h = min(pred.shape[0], target.shape[0])
            min_w = min(pred.shape[1], target.shape[1])
            pred_cropped = pred[:min_h, :min_w]
            target_cropped = target[:min_h, :min_w]
        else:
            pred_cropped = pred
            target_cropped = None

        if baseline is not None:
            min_h = min(pred.shape[0], baseline.shape[0])
            min_w = min(pred.shape[1], baseline.shape[1])
            baseline = baseline[:min_h, :min_w]
            pred_for_ssim = pred[:min_h, :min_w]
        else:
            pred_for_ssim = pred

        metrics = compute_all_metrics(
            pred_cropped, target_cropped,
            baseline=baseline, threshold=threshold
        )
        metrics['segment_id'] = seg_id
        metrics['prediction_file'] = pred_file
        metrics['has_ground_truth'] = target is not None

        results.append(metrics)

        gt_tag = 'GT' if target is not None else 'proxy'
        print(f'  {seg_id}: mean={metrics["mean_intensity"]:.4f} '
              f'cov={metrics["coverage_04"]:.4f} '
              f'{"f05=" + str(round(metrics.get("f05", 0), 4)) if target is not None else ""}  '
              f'[{gt_tag}]')

    # Summary statistics
    summary = {}
    if results:
        for key in ['mean_intensity', 'coverage_04', 'coverage_05', 'std_intensity']:
            vals = [r[key] for r in results]
            summary[f'{key}_mean'] = round(float(np.mean(vals)), 4)
            summary[f'{key}_std'] = round(float(np.std(vals)), 4)

        gt_results = [r for r in results if r['has_ground_truth']]
        if gt_results:
            for key in ['f05', 'dice', 'precision', 'recall']:
                vals = [r[key] for r in gt_results]
                summary[f'{key}_mean'] = round(float(np.mean(vals)), 4)

        summary['n_segments'] = len(results)
        summary['n_with_gt'] = len(gt_results)

    print(f'\n--- Summary ({len(results)} segments) ---')
    for k, v in summary.items():
        print(f'  {k}: {v}')

    return results, summary


def parse_args():
    """Parse evaluation arguments."""
    # Check for standalone mode (--pred_dir)
    if '--pred_dir' in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument('--pred_dir', required=True)
        parser.add_argument('--labels_dir', required=True)
        parser.add_argument('--baseline_dir', default=None)
        parser.add_argument('--threshold', type=float, default=0.4)
        parser.add_argument('--out_json', default=None)
        args = parser.parse_args()
        return None, args

    # Config-based mode
    yaml_files = []
    cli_args = []
    for arg in sys.argv[1:]:
        if arg.endswith('.yaml') or arg.endswith('.yml'):
            yaml_files.append(arg)
        else:
            cli_args.append(arg)

    conf = OmegaConf.load(yaml_files[0])
    for yf in yaml_files[1:]:
        conf = OmegaConf.merge(conf, OmegaConf.load(yf))

    OmegaConf.set_struct(conf, True)
    sys.argv = [sys.argv[0]] + cli_args
    conf.merge_with_cli()

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred_dir', default='./outputs/predictions')
    parser.add_argument('--baseline_dir', default=None)
    parser.add_argument('--out_json', default=None)
    args, _ = parser.parse_known_args(
        [a for a in cli_args if a.startswith('--')]
    )

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()

    if config is not None:
        labels_dir = config.data.labels_dir
        threshold = config.eval.threshold
    else:
        labels_dir = args.labels_dir
        threshold = args.threshold

    results, summary = evaluate_predictions(
        pred_dir=args.pred_dir,
        labels_dir=labels_dir,
        threshold=threshold,
        baseline_dir=args.baseline_dir,
    )

    # Save results
    out_json = args.out_json or os.path.join(args.pred_dir, 'evaluation_results.json')
    with open(out_json, 'w') as f:
        json.dump({'results': results, 'summary': summary}, f, indent=2)
    print(f'\nResults saved: {out_json}')

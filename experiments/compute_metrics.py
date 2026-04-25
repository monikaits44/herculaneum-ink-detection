"""
Standalone metrics computation for prediction images.

Usage:
    python experiments/compute_metrics.py \
        --pred_dir ./outputs/predictions \
        --labels_dir ./data/scroll1/instance_labels \
        --baseline_dir ./outputs/baseline_predictions \
        --out_json ./outputs/metrics.json
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import cv2

from utils.metrics import compute_all_metrics
from utils.preprocessing import load_label


def main():
    parser = argparse.ArgumentParser(description='Compute metrics for prediction images')
    parser.add_argument('--pred_dir', required=True,
                        help='Directory containing prediction PNG files')
    parser.add_argument('--labels_dir', default=None,
                        help='Directory containing ground truth ink labels')
    parser.add_argument('--baseline_dir', default=None,
                        help='Directory with baseline predictions for SSIM')
    parser.add_argument('--threshold', type=float, default=0.4,
                        help='Binarization threshold')
    parser.add_argument('--out_json', default=None,
                        help='Output JSON path')
    args = parser.parse_args()

    pred_files = sorted([f for f in os.listdir(args.pred_dir) if f.endswith('.png')])
    print(f'Found {len(pred_files)} prediction files in {args.pred_dir}')

    results = []
    for pf in pred_files:
        pred = cv2.imread(os.path.join(args.pred_dir, pf), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue
        pred = pred.astype(np.float32) / 255.0

        seg_id = pf.split('_s')[0]

        target = None
        if args.labels_dir:
            target = load_label(args.labels_dir, seg_id)

        baseline = None
        if args.baseline_dir:
            bp = os.path.join(args.baseline_dir, pf)
            if os.path.exists(bp):
                baseline = cv2.imread(bp, cv2.IMREAD_GRAYSCALE)
                if baseline is not None:
                    baseline = baseline.astype(np.float32) / 255.0

        if target is not None:
            min_h = min(pred.shape[0], target.shape[0])
            min_w = min(pred.shape[1], target.shape[1])
            pred_eval = pred[:min_h, :min_w]
            target_eval = target[:min_h, :min_w]
        else:
            pred_eval = pred
            target_eval = None

        metrics = compute_all_metrics(
            pred_eval, target_eval,
            baseline=baseline, threshold=args.threshold
        )
        metrics['segment_id'] = seg_id
        metrics['file'] = pf
        results.append(metrics)

        print(f'  {seg_id}: mean={metrics["mean_intensity"]:.4f} '
              f'cov04={metrics["coverage_04"]:.4f}')

    out_path = args.out_json or os.path.join(args.pred_dir, 'metrics.json')
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nMetrics saved: {out_path}')


if __name__ == '__main__':
    main()

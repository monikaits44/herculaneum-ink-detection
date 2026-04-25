"""
Experiment D — Cross-Segment Stability.

Run a fixed Z-layer config on all available segments.
Report per-segment metrics and coefficient of variation.
Identifies segments that need special tuning vs. segments that work with defaults.

Usage:
    python experiments/run_cross_segment.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./checkpoints/timesformer.pt \
        --max_segments 20
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
from omegaconf import OmegaConf

from inference import run_inference
from evaluate import evaluate_predictions
from utils.visualization import plot_cross_segment_stability
from utils.experiment_manager import ExperimentManager


def run_experiment_d(config, segments_dir, max_segments, out_base):
    """Run cross-segment stability test."""
    exp = ExperimentManager(
        base_dir=config.experiment.base_dir,
        config=config,
        tag='exp_d_cross_segment',
    )

    # Discover all available segments
    all_segments = sorted([
        d for d in os.listdir(segments_dir)
        if os.path.isdir(os.path.join(segments_dir, d))
        and os.path.isdir(os.path.join(segments_dir, d, 'layers'))
    ])

    if max_segments > 0:
        all_segments = all_segments[:max_segments]

    print(f'Found {len(all_segments)} segments in {segments_dir}')
    print(f'Z-layer config: start={config.zlayer.start}, n={config.zlayer.num_layers}')

    # Run inference on all segments
    out_dir = os.path.join(out_base, 'predictions')
    results = run_inference(config, all_segments, out_dir)

    # Evaluate
    eval_results, eval_summary = evaluate_predictions(
        pred_dir=out_dir,
        labels_dir=config.data.labels_dir,
        threshold=config.eval.threshold,
    )

    # Per-segment stability analysis
    segment_ids = []
    metric_values = []

    for r in eval_results:
        segment_ids.append(r['segment_id'])
        metric_values.append(r['mean_intensity'])
        exp.log_result(r)

    # Coefficient of variation
    if metric_values:
        cv = float(np.std(metric_values) / (np.mean(metric_values) + 1e-8))
        print(f'\nCoefficient of Variation (mean_intensity): {cv:.4f}')

        # Plot
        plot_cross_segment_stability(
            segment_ids, metric_values,
            metric_name='mean_intensity',
            output_path=exp.get_vis_path('cross_segment_stability.png')
        )

        # Identify outliers (> 2 std from mean)
        mean_val = np.mean(metric_values)
        std_val = np.std(metric_values)
        outliers = [
            (sid, val) for sid, val in zip(segment_ids, metric_values)
            if abs(val - mean_val) > 2 * std_val
        ]

        if outliers:
            print(f'\nOutlier segments (>2σ from mean):')
            for sid, val in outliers:
                print(f'  {sid}: {val:.4f} (mean={mean_val:.4f}, σ={std_val:.4f})')

        stability_summary = {
            'n_segments': len(segment_ids),
            'mean': round(float(mean_val), 4),
            'std': round(float(std_val), 4),
            'cv': round(cv, 4),
            'min': round(float(np.min(metric_values)), 4),
            'max': round(float(np.max(metric_values)), 4),
            'outliers': [{'segment_id': s, 'value': round(v, 4)} for s, v in outliers],
        }
        exp.save_json(stability_summary, 'stability_summary.json')

    exp.save_json(eval_results, 'cross_segment_results.json')
    exp.close()

    return eval_results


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
    parser.add_argument('--segments_dir', default=None,
                        help='Override segments directory')
    parser.add_argument('--max_segments', type=int, default=0,
                        help='Max segments to process (0=all)')
    parser.add_argument('--out_base', default='./outputs/exp_d_cross_segment')
    args, _ = parser.parse_known_args(other_args)

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()
    segments_dir = args.segments_dir or config.data.scroll1_segments
    run_experiment_d(config, segments_dir, args.max_segments, args.out_base)

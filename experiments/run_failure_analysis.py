"""
Experiment E — Failure Analysis.

Run baseline on all available segments, rank by quality, pick
bottom 10 worst predictions. Classify each failure by type.

Usage:
    python experiments/run_failure_analysis.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./checkpoints/timesformer.pt \
        --pred_dir ./outputs/exp_d_cross_segment/predictions \
        --n_failures 10
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import cv2
from omegaconf import OmegaConf

from utils.metrics import compute_all_metrics
from utils.preprocessing import load_label, load_layer_stack
from utils.experiment_manager import ExperimentManager


# Failure type categories
FAILURE_TYPES = [
    'surface_offset',       # Papyrus surface not at expected depth
    'metal_contamination',  # High-intensity metal artifacts
    'cross_layer_bleed',    # Ink signal leaking across many layers
    'reversed_ordering',    # Z-axis ordering inverted (should flip)
    'low_contrast',         # Weak ink-vs-background contrast
    'edge_artifacts',       # Prediction errors at segment boundaries
    'jpeg_compression',     # Lossy compression artifacts (Scroll 5)
    'over_detection',       # False positives (detecting non-ink)
    'under_detection',      # False negatives (missing real ink)
    'other',
]


def analyze_failure(segment_id, pred, segments_dir, config):
    """Heuristic analysis to classify failure type.

    Returns:
        dict with failure type hypotheses and supporting evidence.
    """
    analysis = {'segment_id': segment_id, 'hypotheses': []}

    # Check for metal contamination (very high mean intensity)
    if np.mean(pred) > 0.7:
        analysis['hypotheses'].append({
            'type': 'metal_contamination',
            'evidence': f'Mean intensity {np.mean(pred):.3f} > 0.7 (possible metal artifacts)',
        })

    # Check for over-detection (high coverage with low contrast)
    coverage = float(np.mean(pred > 0.4))
    if coverage > 0.5:
        analysis['hypotheses'].append({
            'type': 'over_detection',
            'evidence': f'Coverage {coverage:.3f} > 0.5 (possible false positives)',
        })

    # Check for under-detection (very low coverage)
    if coverage < 0.01:
        analysis['hypotheses'].append({
            'type': 'under_detection',
            'evidence': f'Coverage {coverage:.6f} < 0.01 (possible false negatives)',
        })

    # Check for low contrast
    if np.std(pred) < 0.05:
        analysis['hypotheses'].append({
            'type': 'low_contrast',
            'evidence': f'Std {np.std(pred):.4f} < 0.05 (weak ink-vs-background contrast)',
        })

    # Check for edge artifacts (high intensity at borders)
    border = 10
    border_mean = np.mean([
        np.mean(pred[:border, :]),
        np.mean(pred[-border:, :]),
        np.mean(pred[:, :border]),
        np.mean(pred[:, -border:]),
    ])
    center_mean = np.mean(pred[border:-border, border:-border]) if pred.shape[0] > 2*border and pred.shape[1] > 2*border else np.mean(pred)
    if border_mean > center_mean * 1.5 and border_mean > 0.3:
        analysis['hypotheses'].append({
            'type': 'edge_artifacts',
            'evidence': f'Border mean {border_mean:.3f} >> center mean {center_mean:.3f}',
        })

    # Check for depth profile anomalies
    seg_path = os.path.join(segments_dir, segment_id)
    if os.path.isdir(seg_path):
        try:
            # Sample center pixel intensity across all layers
            stack = load_layer_stack(seg_path, 0, min(65, config.zlayer.total_layers),
                                    intensity_clip=config.zlayer.intensity_clip)
            h, w = stack.shape[1], stack.shape[2]
            center_h, center_w = h // 2, w // 2
            depth_profile = stack[:, center_h, center_w]

            # Check if peak is at unexpected depth
            peak_layer = int(np.argmax(depth_profile))
            expected_range = range(28, 40)
            if peak_layer not in expected_range:
                analysis['hypotheses'].append({
                    'type': 'surface_offset',
                    'evidence': f'Intensity peak at layer {peak_layer}, expected 28-39',
                })
        except Exception:
            pass

    if not analysis['hypotheses']:
        analysis['hypotheses'].append({
            'type': 'other',
            'evidence': 'No clear failure pattern detected',
        })

    return analysis


def run_experiment_e(config, pred_dir, segments_dir, labels_dir, n_failures, out_base):
    """Run failure analysis experiment."""
    exp = ExperimentManager(
        base_dir=config.experiment.base_dir,
        config=config,
        tag='exp_e_failure_analysis',
    )

    # Load all predictions and rank by quality
    pred_files = sorted([f for f in os.listdir(pred_dir) if f.endswith('.png')])
    if not pred_files:
        print(f'No prediction files found in {pred_dir}')
        exp.close()
        return []

    scored_predictions = []
    for pf in pred_files:
        pred = cv2.imread(os.path.join(pred_dir, pf), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            continue
        pred = pred.astype(np.float32) / 255.0

        seg_id = pf.split('_s')[0]
        target = load_label(labels_dir, seg_id) if labels_dir else None

        if target is not None:
            min_h = min(pred.shape[0], target.shape[0])
            min_w = min(pred.shape[1], target.shape[1])
            metrics = compute_all_metrics(pred[:min_h, :min_w], target[:min_h, :min_w])
            quality_score = metrics.get('f05', metrics['mean_intensity'])
        else:
            metrics = compute_all_metrics(pred)
            # Use a heuristic quality score when no ground truth
            quality_score = 1.0 - abs(metrics['mean_intensity'] - 0.15)

        scored_predictions.append({
            'file': pf,
            'segment_id': seg_id,
            'quality_score': quality_score,
            'metrics': metrics,
            'prediction': pred,
        })

    # Sort by quality (worst first)
    scored_predictions.sort(key=lambda x: x['quality_score'])

    # Analyze bottom N
    failures = scored_predictions[:n_failures]
    failure_analyses = []

    print(f'\n=== Analyzing {len(failures)} worst predictions ===')
    for i, failure in enumerate(failures):
        print(f'\n--- Failure {i+1}: {failure["segment_id"]} '
              f'(quality={failure["quality_score"]:.4f}) ---')

        analysis = analyze_failure(
            failure['segment_id'], failure['prediction'],
            segments_dir, config
        )
        analysis['quality_score'] = failure['quality_score']
        analysis['metrics'] = failure['metrics']
        analysis['rank'] = i + 1

        failure_analyses.append(analysis)
        exp.log_result({
            'rank': i + 1,
            'segment_id': failure['segment_id'],
            'quality_score': round(failure['quality_score'], 4),
            'primary_hypothesis': analysis['hypotheses'][0]['type'],
        })

        for h in analysis['hypotheses']:
            print(f"  [{h['type']}] {h['evidence']}")

    exp.save_json(failure_analyses, 'failure_analyses.json')
    exp.close()

    return failure_analyses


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
    parser.add_argument('--pred_dir', default='./outputs/exp_d_cross_segment/predictions')
    parser.add_argument('--n_failures', type=int, default=10)
    parser.add_argument('--out_base', default='./outputs/exp_e_failure_analysis')
    args, _ = parser.parse_known_args(other_args)

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()
    run_experiment_e(
        config, args.pred_dir,
        segments_dir=config.data.scroll1_segments,
        labels_dir=config.data.labels_dir,
        n_failures=args.n_failures,
        out_base=args.out_base,
    )

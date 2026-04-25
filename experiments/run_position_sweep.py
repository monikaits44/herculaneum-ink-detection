"""
Experiment B — Window Position Sweep.

Fix N=5 layers, sweep start position from layer 24 to 38.
Identifies where the ink signal peaks across the Z-axis.

Usage:
    python experiments/run_position_sweep.py configs/config.yaml configs/models/model_timesformer.yaml \
        resume=./checkpoints/timesformer.pt \
        --segments 20230503225234 20230522181603 20230531121653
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
from utils.visualization import plot_position_sweep
from utils.experiment_manager import ExperimentManager


def run_experiment_b(config, segment_ids, start_positions, num_layers, out_base):
    """Run window position sweep experiment."""
    all_results = []

    exp = ExperimentManager(
        base_dir=config.experiment.base_dir,
        config=config,
        tag='exp_b_position_sweep',
    )

    for start in start_positions:
        if start + num_layers > config.zlayer.total_layers:
            print(f'Skipping start={start}: exceeds total layers ({config.zlayer.total_layers})')
            continue

        print(f'\n{"="*60}')
        print(f'POSITION SWEEP: start={start}, N={num_layers}, end={start + num_layers - 1}')
        print(f'{"="*60}')

        config_copy = OmegaConf.create(OmegaConf.to_yaml(config))
        OmegaConf.set_struct(config_copy, False)
        config_copy.zlayer.start = start
        config_copy.zlayer.num_layers = num_layers
        is_self_supervised = (config_copy.data.labels_dir is None)
        n_input = num_layers - 1 if is_self_supervised else num_layers
        if config_copy.arch.get('type') == 'unet2d':
            config_copy.arch.in_channels = n_input
        if config_copy.arch.get('type') == 'timesformer':
            config_copy.arch.num_frames = n_input

        out_dir = os.path.join(out_base, f's{start}')
        seg_results = run_inference(config_copy, segment_ids, out_dir)

        eval_results, eval_summary = evaluate_predictions(
            pred_dir=out_dir,
            labels_dir=config.data.labels_dir,
            threshold=config.eval.threshold,
        )

        runtimes = [v['runtime_s'] for v in seg_results.values()]
        result = {
            'start_layer': start,
            'num_layers': num_layers,
            'end_layer': start + num_layers - 1,
            'mean_runtime_s': round(float(np.mean(runtimes)), 2) if runtimes else 0,
            **eval_summary,
        }
        all_results.append(result)
        exp.log_result(result)

    # Plot
    if all_results:
        for metric in ['mean_intensity_mean', 'coverage_04_mean', 'f05_mean']:
            valid = [r for r in all_results if metric in r]
            if valid:
                plot_data = [{'start_layer': r['start_layer'], metric: r[metric]} for r in valid]
                plot_position_sweep(
                    plot_data, metric_key=metric,
                    output_path=exp.get_vis_path(f'position_sweep_{metric}.png')
                )

    exp.save_json(all_results, 'position_sweep_results.json')
    exp.close()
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
    parser.add_argument('--segments', nargs='+',
                        default=['20230503225234', '20230522181603', '20230531121653'])
    parser.add_argument('--start_positions', nargs='+', type=int,
                        default=[24, 26, 28, 30, 32, 34, 36, 38])
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--out_base', default='./outputs/exp_b_position_sweep')
    args, _ = parser.parse_known_args(other_args)

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()
    results = run_experiment_b(
        config, args.segments, args.start_positions, args.num_layers, args.out_base
    )
    print(f'\n=== Experiment B Complete ===')
    for r in results:
        print(f"  start={r['start_layer']}: "
              f"mean_int={r.get('mean_intensity_mean', 'N/A')}")

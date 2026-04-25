"""
Experiment A — Layer-Count Ablation.

Fix center at layer 32, vary the number of layers symmetrically.
For each N, trains a fresh self-supervised model (center-layer reconstruction)
then runs inference, so the architecture matches the layer count.

Usage:
    python experiments/run_ablation.py configs/config.yaml configs/models/model_timesformer.yaml \
        --segments 20230503225234 \
        --layer_counts 3 5 7 10 \
        --train_epochs 30
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import time
import json
import numpy as np
import torch
from omegaconf import OmegaConf

from trainer import ZLayerTrainer
from inference import run_inference
from evaluate import evaluate_predictions
from utils.visualization import plot_ablation_curve, plot_pareto_frontier


def run_experiment_a(config, segment_ids, layer_counts, out_base,
                     train_epochs=30, train_segments=None):
    """Run layer-count ablation experiment.

    For each N in layer_counts:
        1. Set zlayer.start = center - N//2, zlayer.num_layers = N
        2. Train a fresh model with N layers (self-supervised)
        3. Run inference on test segments
        4. Collect reconstruction quality and runtime
    """
    center = config.zlayer.center_layer
    all_results = []
    os.makedirs(out_base, exist_ok=True)
    vis_dir = os.path.join(out_base, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    if train_segments is None:
        train_segments = list(config.train.train_segments)

    for n_layers in layer_counts:
        if n_layers < 3:
            print(f'Skipping N={n_layers}: need ≥3 layers for center-layer reconstruction')
            continue

        start = center - n_layers // 2
        start = max(0, min(start, config.zlayer.total_layers - n_layers))

        print(f'\n{"="*60}')
        print(f'ABLATION: N={n_layers}, start={start}, end={start + n_layers - 1}')
        print(f'{"="*60}')

        # Build config for this N
        config_copy = OmegaConf.create(OmegaConf.to_yaml(config))
        OmegaConf.set_struct(config_copy, False)
        config_copy.zlayer.start = start
        config_copy.zlayer.num_layers = n_layers
        config_copy.train.num_epochs = train_epochs

        is_self_supervised = (config_copy.data.labels_dir is None)
        n_input = n_layers - 1 if is_self_supervised else n_layers
        if config_copy.arch.get('type') == 'unet2d':
            config_copy.arch.in_channels = n_input
        if config_copy.arch.get('type') == 'timesformer':
            config_copy.arch.num_frames = n_input

        # Train a model for this N
        print(f'Training {config_copy.arch.type} with N={n_layers} for {train_epochs} epochs...')
        t_train = time.time()
        trainer = ZLayerTrainer(config_copy, tag=f'n{n_layers}_ablation')
        trainer.train()
        train_time = time.time() - t_train

        # Use best model for inference
        best_path = trainer.exp.get_path('best_model.pt')
        config_copy.resume = best_path

        # Run inference
        out_dir = os.path.join(out_base, f'n{n_layers}')
        seg_results = run_inference(config_copy, segment_ids, out_dir)

        # Evaluate
        eval_results, eval_summary = evaluate_predictions(
            pred_dir=out_dir,
            labels_dir=config.data.labels_dir,
            threshold=config.eval.threshold,
        )

        # Get final training metrics
        train_loss = trainer.exp._last_train_loss if hasattr(trainer.exp, '_last_train_loss') else None

        # Aggregate results
        runtimes = [v['runtime_s'] for v in seg_results.values()]
        result = {
            'num_layers': n_layers,
            'n_input_channels': n_input,
            'start_layer': start,
            'end_layer': start + n_layers - 1,
            'train_time_s': round(train_time, 1),
            'mean_runtime_s': round(float(np.mean(runtimes)), 2) if runtimes else 0,
            **eval_summary,
        }
        all_results.append(result)

        print(f'  N={n_layers}: mean_intensity={eval_summary.get("mean_intensity_mean", "N/A")}')

    # Generate plots
    if all_results:
        for metric in ['mean_intensity_mean', 'coverage_04_mean', 'std_intensity_mean']:
            valid = [r for r in all_results if metric in r]
            if valid:
                plot_data = [{'num_layers': r['num_layers'], metric: r[metric]} for r in valid]
                plot_ablation_curve(
                    plot_data, metric_key=metric,
                    output_path=os.path.join(vis_dir, f'ablation_{metric}.png')
                )

        # Pareto frontier (quality vs cost)
        pareto_metric = 'std_intensity_mean'
        pareto_data = [{
            'runtime_s': r['mean_runtime_s'],
            pareto_metric: r.get(pareto_metric, 0),
            'label': f'N={r["num_layers"]}',
        } for r in all_results]
        plot_pareto_frontier(
            pareto_data, x_key='runtime_s', y_key=pareto_metric,
            output_path=os.path.join(vis_dir, 'pareto_quality_vs_cost.png')
        )

    results_path = os.path.join(out_base, 'ablation_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'Ablation results saved → {results_path}')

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
    parser.add_argument('--layer_counts', nargs='+', type=int,
                        default=[3, 5, 7, 10])
    parser.add_argument('--train_epochs', type=int, default=30)
    parser.add_argument('--out_base', default='./outputs/exp_a_ablation')
    args, _ = parser.parse_known_args(other_args)

    return conf, args


if __name__ == '__main__':
    config, args = parse_args()
    results = run_experiment_a(
        config, args.segments, args.layer_counts, args.out_base,
        train_epochs=args.train_epochs,
    )
    print(f'\n=== Experiment A Complete ===')
    for r in results:
        print(f"  N={r['num_layers']:2d}: runtime={r['mean_runtime_s']:.1f}s  "
              f"mean_int={r.get('mean_intensity_mean', 'N/A')}  "
              f"std_int={r.get('std_intensity_mean', 'N/A')}")

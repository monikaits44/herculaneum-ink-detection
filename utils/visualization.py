"""
Visualization utilities for Z-layer ink detection experiments.

Generates plots for ablation curves, sensitivity heatmaps,
depth profiles, Pareto frontiers, and prediction comparisons.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


def plot_ablation_curve(results, metric_key='f05', output_path=None):
    """Plot N_layers vs. metric curve from ablation experiment.

    Args:
        results: list of dicts with 'num_layers' and metric_key.
        metric_key: Which metric to plot on y-axis.
        output_path: Save path (if None, displays).
    """
    n_layers = [r['num_layers'] for r in results]
    values = [r[metric_key] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(n_layers, values, 'o-', linewidth=2, markersize=8)
    ax.set_xlabel('Number of Z-Layers', fontsize=12)
    ax.set_ylabel(metric_key.upper(), fontsize=12)
    ax.set_title('Layer-Count Ablation', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n_layers)

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_position_sweep(results, metric_key='mean_intensity', output_path=None):
    """Plot start_layer vs. metric for window position sweep.

    Args:
        results: list of dicts with 'start_layer' and metric_key.
    """
    starts = [r['start_layer'] for r in results]
    values = [r[metric_key] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(starts, values, 's-', linewidth=2, markersize=8, color='tab:orange')
    ax.set_xlabel('Start Layer Index', fontsize=12)
    ax.set_ylabel(metric_key.upper(), fontsize=12)
    ax.set_title('Window Position Sweep (N=5 fixed)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.axvline(x=32, color='red', linestyle='--', alpha=0.5, label='Layer 32 (surface)')
    ax.legend()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_sensitivity_heatmap(sensitivity_matrix, layer_labels, output_path=None):
    """Plot leave-one-out sensitivity heatmap.

    Args:
        sensitivity_matrix: 2D array (dropped_layers × spatial_regions).
        layer_labels: list of layer index labels.
        output_path: Save path.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(sensitivity_matrix, aspect='auto', cmap='RdYlBu_r')
    ax.set_yticks(range(len(layer_labels)))
    ax.set_yticklabels([f'Drop layer {l}' for l in layer_labels])
    ax.set_xlabel('Spatial Region', fontsize=12)
    ax.set_title('Leave-One-Out Sensitivity', fontsize=14)
    fig.colorbar(im, ax=ax, label='|ΔPrediction|')

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_depth_profile(layer_values, layer_indices, points_labels=None, output_path=None):
    """Plot intensity depth profiles at specific (x, y) locations.

    Args:
        layer_values: dict mapping point_label → list of intensities per layer.
        layer_indices: list of layer indices.
        points_labels: list of labels for legend.
        output_path: Save path.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    for label, values in layer_values.items():
        ax.plot(layer_indices, values, '-o', label=label, markersize=4)

    ax.set_xlabel('Z-Layer Index', fontsize=12)
    ax.set_ylabel('Intensity', fontsize=12)
    ax.set_title('Depth Profile at Sample Points', fontsize=14)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.axvspan(30, 35, alpha=0.1, color='red', label='Expected ink zone')

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_pareto_frontier(results, x_key='runtime_s', y_key='f05', output_path=None):
    """Plot Pareto frontier of quality vs. computational cost.

    Args:
        results: list of dicts with x_key, y_key, and 'label'.
    """
    x = [r[x_key] for r in results]
    y = [r[y_key] for r in results]
    labels = [r.get('label', '') for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, s=80, zorder=5)

    for xi, yi, label in zip(x, y, labels):
        ax.annotate(label, (xi, yi), textcoords='offset points',
                    xytext=(5, 5), fontsize=9)

    ax.set_xlabel(x_key.replace('_', ' ').title(), fontsize=12)
    ax.set_ylabel(y_key.upper(), fontsize=12)
    ax.set_title('Quality vs. Cost Pareto Frontier', fontsize=14)
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_prediction_comparison(predictions, titles, output_path=None):
    """Side-by-side comparison of multiple prediction images.

    Args:
        predictions: list of 2D np.ndarray prediction images.
        titles: list of titles for each panel.
        output_path: Save path.
    """
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, pred, title in zip(axes, predictions, titles):
        ax.imshow(pred, cmap='gray', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10)
        ax.axis('off')

    fig.suptitle('Prediction Comparison', fontsize=14)
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()


def plot_cross_segment_stability(segment_ids, metric_values, metric_name='mean_intensity',
                                 output_path=None):
    """Bar chart of per-segment metric values with CV annotation.

    Args:
        segment_ids: list of segment IDs (shortened for display).
        metric_values: list of metric values per segment.
        metric_name: Name of the metric.
    """
    cv = float(np.std(metric_values) / (np.mean(metric_values) + 1e-8))

    fig, ax = plt.subplots(figsize=(max(12, len(segment_ids) * 0.4), 5))
    short_ids = [s[-6:] for s in segment_ids]
    ax.bar(range(len(short_ids)), metric_values, color='steelblue', alpha=0.8)
    ax.set_xticks(range(len(short_ids)))
    ax.set_xticklabels(short_ids, rotation=90, fontsize=7)
    ax.set_ylabel(metric_name, fontsize=12)
    ax.set_title(f'Cross-Segment Stability (CV = {cv:.3f})', fontsize=14)
    ax.axhline(y=np.mean(metric_values), color='red', linestyle='--', alpha=0.5, label='Mean')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

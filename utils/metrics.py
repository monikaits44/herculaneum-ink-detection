"""
Evaluation metrics for ink detection.

Includes F0.5 (competition metric), Dice, precision, recall,
and proxy metrics for use without ground truth.
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim


def fbeta_score(prediction, target, beta=0.5, threshold=0.4):
    """Compute F-beta score (default F0.5, precision-weighted).

    Args:
        prediction: np.ndarray, float in [0, 1].
        target: np.ndarray, binary ground truth.
        beta: F-beta parameter (0.5 = precision-weighted).
        threshold: Binarization threshold for prediction.

    Returns:
        float: F-beta score.
    """
    pred_binary = (prediction > threshold).astype(np.float32)
    target = (target > 0).astype(np.float32)

    tp = np.sum(pred_binary * target)
    fp = np.sum(pred_binary * (1 - target))
    fn = np.sum((1 - pred_binary) * target)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    beta_sq = beta ** 2
    f_beta = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall + 1e-8)
    return float(f_beta)


def dice_score(prediction, target, threshold=0.4):
    """Compute Dice coefficient.

    Args:
        prediction: np.ndarray, float in [0, 1].
        target: np.ndarray, binary ground truth.
        threshold: Binarization threshold.

    Returns:
        float: Dice score.
    """
    pred_binary = (prediction > threshold).astype(np.float32)
    target = (target > 0).astype(np.float32)

    intersection = np.sum(pred_binary * target)
    return float(2 * intersection / (np.sum(pred_binary) + np.sum(target) + 1e-8))


def precision_recall(prediction, target, threshold=0.4):
    """Compute precision and recall.

    Returns:
        (precision, recall) tuple.
    """
    pred_binary = (prediction > threshold).astype(np.float32)
    target = (target > 0).astype(np.float32)

    tp = np.sum(pred_binary * target)
    fp = np.sum(pred_binary * (1 - target))
    fn = np.sum((1 - pred_binary) * target)

    precision = float(tp / (tp + fp + 1e-8))
    recall = float(tp / (tp + fn + 1e-8))
    return precision, recall


# ---- Proxy metrics (no ground truth required) ----

def mean_intensity(prediction):
    """Mean prediction intensity (proxy for detection sensitivity)."""
    return float(np.mean(prediction))


def prediction_coverage(prediction, threshold=0.4):
    """Fraction of pixels above threshold (proxy for ink recall)."""
    return float(np.mean(prediction > threshold))


def ssim_vs_baseline(prediction, baseline):
    """SSIM between prediction and baseline (quantifies config impact).

    Lower SSIM = larger difference from baseline.
    """
    # Ensure both are 2D
    if prediction.ndim > 2:
        prediction = prediction.squeeze()
    if baseline.ndim > 2:
        baseline = baseline.squeeze()

    # Match shapes
    min_h = min(prediction.shape[0], baseline.shape[0])
    min_w = min(prediction.shape[1], baseline.shape[1])
    prediction = prediction[:min_h, :min_w]
    baseline = baseline[:min_h, :min_w]

    return float(ssim(prediction, baseline, data_range=1.0))


def compute_all_metrics(prediction, target=None, baseline=None, threshold=0.4):
    """Compute all available metrics for a single prediction.

    Args:
        prediction: np.ndarray, float in [0, 1].
        target: np.ndarray, binary ground truth (optional).
        baseline: np.ndarray, baseline prediction for SSIM (optional).
        threshold: Binarization threshold.

    Returns:
        dict of metric_name: value.
    """
    metrics = {
        'mean_intensity': mean_intensity(prediction),
        'coverage_04': prediction_coverage(prediction, 0.4),
        'coverage_05': prediction_coverage(prediction, 0.5),
        'std_intensity': float(np.std(prediction)),
    }

    if target is not None:
        metrics['f05'] = fbeta_score(prediction, target, beta=0.5, threshold=threshold)
        metrics['dice'] = dice_score(prediction, target, threshold=threshold)
        p, r = precision_recall(prediction, target, threshold=threshold)
        metrics['precision'] = p
        metrics['recall'] = r

    if baseline is not None:
        metrics['ssim_vs_baseline'] = ssim_vs_baseline(prediction, baseline)

    return metrics

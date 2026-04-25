"""
Preprocessing utilities for Z-layer ink detection.

Handles loading, clipping, padding, and stacking of Z-layer images
from Herculaneum scroll segments.
"""

import os
import numpy as np
import cv2


def load_layer(path, intensity_clip=200):
    """Load a single Z-layer image as float32.

    Args:
        path: Path to TIF/JPG layer file.
        intensity_clip: Clip values above this (suppress metal/artifacts).

    Returns:
        np.ndarray of shape (H, W), float32 in [0, 1].
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Could not load image: {path}')
    img = np.clip(img.astype(np.float32), 0, intensity_clip)
    img = img / intensity_clip
    return img


def load_layer_stack(segment_path, start_layer, num_layers, intensity_clip=200):
    """Load a stack of Z-layers for a segment.

    Args:
        segment_path: Path to the segment directory (containing layers/).
        start_layer: First layer index (0-indexed).
        num_layers: Number of consecutive layers to load.
        intensity_clip: Clip values above this.

    Returns:
        np.ndarray of shape (num_layers, H, W), float32 in [0, 1].
    """
    layers_dir = os.path.join(segment_path, 'layers')
    images = []

    for idx in range(start_layer, start_layer + num_layers):
        path = find_layer_path(layers_dir, idx)
        if path is None:
            raise FileNotFoundError(
                f'Layer {idx} not found in {layers_dir}'
            )
        img = load_layer(path, intensity_clip)
        images.append(img)

    return np.stack(images, axis=0)


def find_layer_path(layers_dir, layer_idx):
    """Find layer file supporting multiple naming/extension conventions."""
    for ext in ['tif', 'jpg', 'png']:
        path = os.path.join(layers_dir, f'{layer_idx:02d}.{ext}')
        if os.path.exists(path):
            return path
        path = os.path.join(layers_dir, f'{layer_idx}.{ext}')
        if os.path.exists(path):
            return path
    return None


def pad_to_multiple(image, multiple=256, constant_value=0):
    """Pad image so both dimensions are multiples of `multiple`.

    Args:
        image: np.ndarray of shape (..., H, W).
        multiple: Target multiple.
        constant_value: Padding value.

    Returns:
        Padded image, (pad_h, pad_w) tuple.
    """
    h, w = image.shape[-2], image.shape[-1]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    if image.ndim == 2:
        padded = np.pad(image, ((0, pad_h), (0, pad_w)),
                        mode='constant', constant_values=constant_value)
    elif image.ndim == 3:
        padded = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)),
                        mode='constant', constant_values=constant_value)
    else:
        raise ValueError(f'Unsupported ndim={image.ndim}')

    return padded, (pad_h, pad_w)


def make_gaussian_kernel(tile_size, sigma=None):
    """Create a 2D Gaussian weighting kernel for tile reassembly.

    Used to blend overlapping tiles during inference. Center-weighted
    so tile edges contribute less (reduces seam artifacts).

    Args:
        tile_size: Spatial size of each tile.
        sigma: Gaussian sigma (default: tile_size / 6).

    Returns:
        np.ndarray of shape (tile_size, tile_size), float32.
    """
    if sigma is None:
        sigma = tile_size / 6.0
    ax = np.arange(tile_size, dtype=np.float32) - tile_size / 2.0 + 0.5
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel


def load_mask(segment_path, segment_id=None):
    """Load the segment mask if available.

    Looks for mask.png in the segment directory.

    Returns:
        np.ndarray (H, W) uint8 or None.
    """
    mask_path = os.path.join(segment_path, 'mask.png')
    if os.path.exists(mask_path):
        return cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    return None


def load_label(labels_dir, segment_id):
    """Load ink ground truth label for a segment.

    Returns:
        np.ndarray (H, W) float32 binary, or None.
    """
    if labels_dir is None:
        return None
    for ext in ['png', 'tif', 'jpg']:
        path = os.path.join(labels_dir, segment_id, f'inklabels.{ext}')
        if os.path.exists(path):
            label = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            return (label > 0).astype(np.float32)
        path = os.path.join(labels_dir, f'{segment_id}.{ext}')
        if os.path.exists(path):
            label = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            return (label > 0).astype(np.float32)
    return None

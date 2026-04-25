"""
Data augmentation transforms for Z-layer ink detection.

Includes both spatial augmentations (applied per-tile) and
Z-axis augmentations (layer flipping, shifting).
"""

import numpy as np
import albumentations as A


def get_spatial_transforms():
    """Albumentations spatial augmentations for training tiles.

    Designed for CT scan data — different from natural images.
    Focus on geometric distortions that simulate segmentation
    surface variations and scan artifacts.
    """
    return A.Compose([
        # Mild rotation (Z-layers are already aligned)
        A.Rotate(limit=15, p=0.3, border_mode=0, value=0),

        # Horizontal/vertical flip
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),

        # Slight scale variation
        A.RandomScale(scale_limit=0.1, p=0.3),

        # Elastic deformation (simulates surface irregularities)
        A.ElasticTransform(alpha=20, sigma=10, p=0.2),

        # Brightness/contrast variation
        A.RandomBrightnessContrast(
            brightness_limit=0.1, contrast_limit=0.1, p=0.3
        ),

        # Gaussian noise (simulates scan noise)
        A.GaussNoise(p=0.2),
    ])


def fourth_augment(image):
    """Z-axis augmentation from GP training code.

    Args:
        image: np.ndarray of shape (N_layers, H, W).

    Returns:
        Augmented image (same shape).
    """
    image = image.copy()

    # Random Z-flip (reverse layer ordering)
    if np.random.random() < 0.5:
        image = image[::-1].copy()

    # Random Z-shift (shift layers along depth axis)
    if np.random.random() < 0.3:
        shift = np.random.randint(-2, 3)
        if shift != 0:
            image = np.roll(image, shift, axis=0)
            if shift > 0:
                image[:shift] = image[shift:shift + 1]
            else:
                image[shift:] = image[shift - 1:shift]

    # Random layer dropout (zero out 1 random layer)
    if np.random.random() < 0.1:
        drop_idx = np.random.randint(0, image.shape[0])
        image[drop_idx] = 0.0

    return image

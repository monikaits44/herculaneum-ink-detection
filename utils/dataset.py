"""
Z-layer dataset for Herculaneum papyri ink detection.

Loads stacked Z-layer tiles from CT-scanned scroll segments.
Each sample is a (N_layers, tile_size, tile_size) tensor with
an optional (1, tile_size, tile_size) binary ink label.
"""

import os
import glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


# Segments with known inverted Z-ordering (must flip layer stack).
# From GP training code — these segments have reversed surface normals.
REVERSED_SEGMENTS = {
    '20231005123336', '20231007101619', '20231012184423',
    '20231016151002', '20231022170901', '20231106155351',
    '20231210121321', '20231221180251',
}


class ZLayerDataset(Dataset):
    """PyTorch dataset for Z-layer tiles.

    Each sample yields:
        image:  (N_layers, tile_size, tile_size) float32 tensor
        label:  (1, tile_size, tile_size) float32 tensor (or zeros if no label)
        meta:   dict with segment_id, row, col, has_label
    """

    def __init__(
        self,
        segments_dir,
        segment_ids,
        start_layer=27,
        num_layers=10,
        tile_size=64,
        stride=32,
        intensity_clip=200,
        labels_dir=None,
        transforms=None,
        augment=False,
    ):
        self.segments_dir = segments_dir
        self.start_layer = start_layer
        self.num_layers = num_layers
        self.tile_size = tile_size
        self.stride = stride
        self.intensity_clip = intensity_clip
        self.labels_dir = labels_dir
        self.transforms = transforms
        self.augment = augment

        self.samples = []
        self._build_index(segment_ids)

    def _build_index(self, segment_ids):
        """Pre-compute all (segment, row, col) tile positions."""
        for seg_id in segment_ids:
            seg_path = os.path.join(self.segments_dir, seg_id, 'layers')
            if not os.path.isdir(seg_path):
                print(f'[ZLayerDataset] WARNING: {seg_path} not found — skipping')
                continue

            # Determine image dimensions from the first available layer
            first_layer = self._find_layer_path(seg_path, self.start_layer)
            if first_layer is None:
                print(f'[ZLayerDataset] WARNING: layer {self.start_layer} not found in {seg_id}')
                continue

            img = cv2.imread(first_layer, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            h, w = img.shape

            # Check if label exists
            has_label = False
            label_path = None
            if self.labels_dir:
                label_path = self._find_label_path(seg_id)
                has_label = label_path is not None

            # Generate tile grid
            for r in range(0, h - self.tile_size + 1, self.stride):
                for c in range(0, w - self.tile_size + 1, self.stride):
                    self.samples.append({
                        'segment_id': seg_id,
                        'seg_path': seg_path,
                        'row': r,
                        'col': c,
                        'h': h,
                        'w': w,
                        'has_label': has_label,
                        'label_path': label_path,
                        'reversed': seg_id in REVERSED_SEGMENTS,
                    })

    def _find_layer_path(self, seg_path, layer_idx):
        """Find the layer file (supports .tif and .jpg naming conventions)."""
        for ext in ['tif', 'jpg', 'png']:
            # Try zero-padded two-digit format (e.g., 32.tif)
            path = os.path.join(seg_path, f'{layer_idx:02d}.{ext}')
            if os.path.exists(path):
                return path
            # Try unpadded format
            path = os.path.join(seg_path, f'{layer_idx}.{ext}')
            if os.path.exists(path):
                return path
        return None

    def _find_label_path(self, segment_id):
        """Find ink label image for a segment."""
        if self.labels_dir is None:
            return None
        for ext in ['png', 'tif', 'jpg']:
            path = os.path.join(self.labels_dir, segment_id, f'inklabels.{ext}')
            if os.path.exists(path):
                return path
            path = os.path.join(self.labels_dir, f'{segment_id}.{ext}')
            if os.path.exists(path):
                return path
        return None

    def _load_single_layer(self, seg_path, layer_idx, r, c, ts):
        """Load and crop a single layer tile."""
        path = self._find_layer_path(seg_path, layer_idx)
        if path is None:
            return np.zeros((ts, ts), dtype=np.float32)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return np.zeros((ts, ts), dtype=np.float32)
        img = np.clip(img.astype(np.float32), 0, self.intensity_clip)
        return img[r:r + ts, c:c + ts]

    def _load_layers(self, sample):
        """Load and stack Z-layers for a tile region."""
        seg_path = sample['seg_path']
        r, c = sample['row'], sample['col']
        ts = self.tile_size

        layers = []
        layer_indices = list(range(self.start_layer, self.start_layer + self.num_layers))

        for idx in layer_indices:
            layers.append(self._load_single_layer(seg_path, idx, r, c, ts))

        stack = np.stack(layers, axis=0)  # (N_layers, tile_size, tile_size)

        # Reverse Z-ordering for specific segments
        if sample['reversed']:
            stack = stack[::-1].copy()

        # Normalize per-channel to [0, 1]
        if self.intensity_clip > 0:
            stack = stack / self.intensity_clip

        return stack

    def _load_label(self, sample):
        """Load ink label tile, or generate self-supervised target.

        When labels_dir is set: loads ink ground truth (inklabels.png).
        When labels_dir is None (self-supervised mode): uses the center layer
        of the Z-window as the reconstruction target. The center layer is
        removed from the input stack in __getitem__.
        """
        if sample['has_label'] and sample['label_path'] is not None:
            label = cv2.imread(sample['label_path'], cv2.IMREAD_GRAYSCALE)
            if label is not None:
                r, c = sample['row'], sample['col']
                ts = self.tile_size
                tile = label[r:r + ts, c:c + ts]
                tile = (tile > 0).astype(np.float32)
                return tile[np.newaxis, ...]

        # Self-supervised: use center layer as reconstruction target
        seg_path = sample['seg_path']
        r, c = sample['row'], sample['col']
        ts = self.tile_size
        center_idx = self.start_layer + self.num_layers // 2
        center = self._load_single_layer(seg_path, center_idx, r, c, ts)
        if self.intensity_clip > 0:
            center = center / self.intensity_clip
        return center[np.newaxis, ...]  # (1, tile_size, tile_size)

    def __getitem__(self, index):
        sample = self.samples[index]

        image = self._load_layers(sample)
        label = self._load_label(sample)

        # In self-supervised mode, remove center layer from input
        # so the model must reconstruct it from surrounding layers
        is_self_supervised = (not sample['has_label'])
        if is_self_supervised and image.shape[0] >= 3:
            center = image.shape[0] // 2
            image = np.concatenate(
                [image[:center], image[center + 1:]], axis=0
            ).copy()

        # Z-axis augmentation (fourth_augment from GP training code)
        if self.augment and np.random.random() < 0.5:
            image = self._z_augment(image)

        image = torch.from_numpy(image).float()
        label = torch.from_numpy(label).float()

        meta = {
            'segment_id': sample['segment_id'],
            'row': sample['row'],
            'col': sample['col'],
            'has_label': sample['has_label'],
        }

        return image, label, meta

    def _z_augment(self, image):
        """Z-axis augmentation inspired by GP's fourth_augment().

        Randomly applies:
        - Z-flip (reverse layer order)
        - Z-shift (shift layers up/down by 1-2 positions, fill with edge values)
        """
        # Random Z-flip
        if np.random.random() < 0.5:
            image = image[::-1].copy()

        # Random Z-shift
        if np.random.random() < 0.3:
            max_shift = max(1, image.shape[0] // 2 - 1)  # limit shift to avoid empty slices
            shift = np.random.randint(-max_shift, max_shift + 1)
            if shift != 0:
                image = np.roll(image, shift, axis=0)
                # Fill rolled-in positions with edge values
                if shift > 0:
                    image[:shift] = image[shift:shift + 1]
                else:
                    image[shift:] = image[shift - 1:shift]

        return image

    def __len__(self):
        return len(self.samples)


class ZLayerInferenceDataset(Dataset):
    """Dataset for full-segment inference (no labels needed).

    Tiles a single segment into overlapping patches for prediction.
    Used with a Gaussian-weighted reassembly strategy.
    """

    def __init__(
        self,
        segment_path,
        segment_id,
        start_layer=27,
        num_layers=10,
        tile_size=64,
        stride=32,
        intensity_clip=200,
        remove_center=False,
    ):
        self.segment_path = segment_path
        self.segment_id = segment_id
        self.start_layer = start_layer
        self.num_layers = num_layers
        self.tile_size = tile_size
        self.stride = stride
        self.intensity_clip = intensity_clip
        self.reversed = segment_id in REVERSED_SEGMENTS
        self.remove_center = remove_center

        # Load full layers into memory for efficient tiling
        self.layers = self._load_full_layers()
        if self.layers is not None:
            self.h, self.w = self.layers.shape[1], self.layers.shape[2]
        else:
            self.h, self.w = 0, 0

        self.tiles = self._build_tile_grid()

    def _find_layer_path(self, layer_idx):
        layers_dir = os.path.join(self.segment_path, 'layers')
        for ext in ['tif', 'jpg', 'png']:
            path = os.path.join(layers_dir, f'{layer_idx:02d}.{ext}')
            if os.path.exists(path):
                return path
            path = os.path.join(layers_dir, f'{layer_idx}.{ext}')
            if os.path.exists(path):
                return path
        return None

    def _load_full_layers(self):
        """Load all required Z-layers for this segment."""
        all_layers = []
        for idx in range(self.start_layer, self.start_layer + self.num_layers):
            path = self._find_layer_path(idx)
            if path is None:
                return None
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            img = np.clip(img.astype(np.float32), 0, self.intensity_clip)
            img = img / self.intensity_clip
            all_layers.append(img)

        stack = np.stack(all_layers, axis=0)  # (N, H, W)
        if self.reversed:
            stack = stack[::-1].copy()
        return stack

    def _build_tile_grid(self):
        if self.layers is None:
            return []
        tiles = []
        ts = self.tile_size
        for r in range(0, self.h - ts + 1, self.stride):
            for c in range(0, self.w - ts + 1, self.stride):
                tiles.append((r, c))
        return tiles

    def __getitem__(self, index):
        r, c = self.tiles[index]
        ts = self.tile_size
        tile = self.layers[:, r:r + ts, c:c + ts].copy()
        if self.remove_center and tile.shape[0] >= 3:
            center = tile.shape[0] // 2
            tile = np.concatenate([tile[:center], tile[center + 1:]], axis=0)
        return torch.from_numpy(tile).float(), r, c

    def __len__(self):
        return len(self.tiles)

    def get_dimensions(self):
        return self.h, self.w

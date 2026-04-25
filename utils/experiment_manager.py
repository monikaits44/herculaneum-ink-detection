"""
Experiment Manager — sequential run numbering and artifact collection.

Adapted from reference TROGS repo for Z-layer ink detection experiments.

Creates outputs/experiments/run_<N>/ with:
    config.yaml              merged configuration snapshot
    results.csv              per-epoch metrics (training) or per-config metrics (experiments)
    predictions/             prediction images
    visualizations/          generated plots
    model.pt                 trained model weights
    training.log             full stdout mirror
"""

import os
import re
import csv
import sys
import json
import numpy as np
import torch
from datetime import datetime
from omegaconf import OmegaConf


class TeeStream:
    """Duplicates writes to multiple streams (stdout + log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


class ExperimentManager:
    """Manages a single experiment run with sequential numbering.

    Usage::
        exp = ExperimentManager(config=config)
        exp.log_result({...})
        exp.save_model(net)
        exp.save_prediction(pred_image, 'segment_N5.png')
        exp.close()
    """

    def __init__(self, base_dir='./outputs/experiments', config=None, tag=None, resume_run_dir=None):
        os.makedirs(base_dir, exist_ok=True)

        if resume_run_dir and os.path.isdir(resume_run_dir):
            # Resume into the same run directory (don't create a new one)
            self.run_dir = resume_run_dir
            m = re.search(r'run_(\d+)', os.path.basename(resume_run_dir))
            self.run_number = int(m.group(1)) if m else 0
        else:
            # Determine next run number (atomic mkdir to prevent race conditions)
            existing = [
                d for d in os.listdir(base_dir)
                if os.path.isdir(os.path.join(base_dir, d)) and d.startswith('run_')
            ]
            nums = []
            for d in existing:
                m = re.search(r'run_(\d+)', d)
                if m:
                    nums.append(int(m.group(1)))
            next_num = max(nums) + 1 if nums else 1

            while True:
                suffix = f'run_{next_num}'
                if tag:
                    suffix += f'_{tag}'
                candidate = os.path.join(base_dir, suffix)
                try:
                    os.mkdir(candidate)
                    break
                except FileExistsError:
                    next_num += 1

            self.run_number = next_num
            self.run_dir = candidate

        # Create subdirectories
        os.makedirs(os.path.join(self.run_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(self.run_dir, 'visualizations'), exist_ok=True)

        # Mirror stdout (append mode on resume)
        log_mode = 'a' if (resume_run_dir and os.path.isdir(resume_run_dir)) else 'w'
        self._log_file = open(
            os.path.join(self.run_dir, 'training.log'), log_mode, encoding='utf-8'
        )
        self._original_stdout = sys.stdout
        sys.stdout = TeeStream(self._original_stdout, self._log_file)

        print(f'=== Experiment run_{self.run_number} | {datetime.now().isoformat()} ===')
        print(f'Run directory: {self.run_dir}')

        if config is not None:
            self.save_config(config)

        self._results_header_written = False
        self._results_fieldnames = None
        # Check if results.csv already exists with a header (resume case)
        csv_path = os.path.join(self.run_dir, 'results.csv')
        if os.path.exists(csv_path):
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if header:
                    self._results_header_written = True
                    self._results_fieldnames = header

    def save_config(self, config):
        """Save merged OmegaConf config to YAML."""
        path = os.path.join(self.run_dir, 'config.yaml')
        OmegaConf.save(config, path)
        print(f'Config saved → {path}')

    # All possible columns in order (train-only + val metrics)
    _ALL_FIELDNAMES = [
        'epoch', 'train_loss', 'lr', 'epoch_time_s',
        'val_loss', 'f05', 'dice', 'precision', 'recall',
        'val_coverage_04', 'val_mean_intensity', 'best_f05_so_far',
    ]

    def log_result(self, metrics: dict):
        """Append one row to results.csv with consistent columns."""
        csv_path = os.path.join(self.run_dir, 'results.csv')
        # Always use full superset of known columns so header includes val cols
        # even when the first row is train-only
        if self._results_fieldnames is None:
            extra = [k for k in metrics if k not in self._ALL_FIELDNAMES]
            self._results_fieldnames = list(self._ALL_FIELDNAMES) + extra
        with open(csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=self._results_fieldnames,
                                    extrasaction='ignore')
            if not self._results_header_written:
                writer.writeheader()
                self._results_header_written = True
            writer.writerow(metrics)

    def save_model(self, net, filename='model.pt'):
        """Save model state dict."""
        model_path = os.path.join(self.run_dir, filename)
        torch.save(net.cpu().state_dict(), model_path)
        print(f'Model saved → {model_path}')

    def save_prediction(self, image, filename):
        """Save a prediction image (numpy array → PNG)."""
        import cv2
        path = os.path.join(self.run_dir, 'predictions', filename)
        if image.dtype == np.float32 or image.dtype == np.float64:
            image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(path, image)

    def save_json(self, data, filename):
        """Save arbitrary data as JSON."""
        path = os.path.join(self.run_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

    def get_vis_path(self, filename):
        """Get full path in visualizations/ subdirectory."""
        return os.path.join(self.run_dir, 'visualizations', filename)

    def get_path(self, filename):
        """Get full path in run directory."""
        return os.path.join(self.run_dir, filename)

    def close(self):
        """Restore stdout and close log file."""
        print(f'=== Experiment run_{self.run_number} finished | {datetime.now().isoformat()} ===')
        sys.stdout = self._original_stdout
        self._log_file.close()

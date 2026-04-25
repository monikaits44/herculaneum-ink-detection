"""
Training script for Z-layer ink detection models.

Supports TimeSformer and 2D UNet architectures with configurable
Z-layer settings, loss functions, and schedulers.

Usage:
    python trainer.py configs/config.yaml configs/models/model_timesformer.yaml
    python trainer.py configs/config.yaml configs/models/model_unet2d.yaml
    python trainer.py configs/config.yaml configs/models/model_timesformer.yaml train.lr=1e-3 train.num_epochs=50
"""

import sys
import os
import time
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
import tqdm

from models import build_model
from utils.dataset import ZLayerDataset
from utils.metrics import fbeta_score, dice_score, precision_recall, prediction_coverage, mean_intensity
from utils.experiment_manager import ExperimentManager


class ZLayerTrainer:
    """Full training loop for Z-layer ink detection."""

    def __init__(self, config, tag=None):
        self.config = config
        self.device = config.device
        self._tag = tag

        self._build_dataloaders()
        self._build_model()
        self._build_loss()
        self._build_optimizer()
        self.exp = ExperimentManager(
            base_dir=config.experiment.base_dir,
            config=config,
            tag=self._tag,
            resume_run_dir=getattr(self, '_resume_run_dir', None),
        )

    def _build_dataloaders(self):
        cfg = self.config

        train_dataset = ZLayerDataset(
            segments_dir=cfg.data.scroll1_segments,
            segment_ids=[str(s) for s in cfg.train.train_segments],
            start_layer=cfg.zlayer.start,
            num_layers=cfg.zlayer.num_layers,
            tile_size=cfg.tiling.tile_size,
            stride=cfg.tiling.stride,
            intensity_clip=cfg.zlayer.intensity_clip,
            labels_dir=cfg.data.labels_dir,
            augment=True,
        )

        val_dataset = ZLayerDataset(
            segments_dir=cfg.data.scroll1_segments,
            segment_ids=[str(s) for s in cfg.train.val_segments],
            start_layer=cfg.zlayer.start,
            num_layers=cfg.zlayer.num_layers,
            tile_size=cfg.tiling.tile_size,
            stride=cfg.tiling.stride,
            intensity_clip=cfg.zlayer.intensity_clip,
            labels_dir=cfg.data.labels_dir,
            augment=False,
        )

        print(f'Training samples: {len(train_dataset)}')
        print(f'Validation samples: {len(val_dataset)}')

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=cfg.train.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.eval.batch_size,
            shuffle=False,
            num_workers=cfg.eval.num_workers,
            pin_memory=True,
        )

    def _build_model(self):
        cfg = self.config
        self.net = build_model(cfg.arch)

        self._start_epoch = 1
        self._best_f05_init = 0.0
        self._resume_opt_state = None
        self._resume_sch_state = None
        self._resume_run_dir = None

        if cfg.resume:
            print(f'Resuming from checkpoint: {cfg.resume}')
            state = torch.load(cfg.resume, map_location=self.device, weights_only=False)
            if isinstance(state, dict) and 'model' in state:
                # Full checkpoint: restores epoch, optimizer, scheduler, run_dir
                self.net.load_state_dict(state['model'])
                self._start_epoch = state.get('epoch', 0) + 1
                self._best_f05_init = state.get('best_f05', 0.0)
                self._resume_opt_state = state.get('optimizer')
                self._resume_sch_state = state.get('scheduler')
                self._resume_run_dir = state.get('run_dir')  # resume into same run dir
                print(f'  Resumed: epoch {self._start_epoch - 1} done | best F0.5: {self._best_f05_init:.4f}')
            else:
                # Legacy: plain model weights only
                self.net.load_state_dict(state, strict=True)

        self.net.to(self.device)

        n_params = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        print(f'Model: {cfg.arch.type} | Parameters: {n_params:,}')

    def _build_loss(self):
        """Build loss function.

        Supervised mode: DiceLoss + SoftBCE (binary targets).
        Self-supervised mode: MSE on sigmoid outputs (continuous [0,1] targets).
        """
        self._is_self_supervised = (self.config.data.labels_dir is None)

        if self._is_self_supervised:
            self._mse_loss = nn.MSELoss()
        else:
            import segmentation_models_pytorch as smp
            dice_w = self.config.loss.dice_weight
            bce_w = self.config.loss.bce_weight
            smooth = self.config.loss.bce_smooth_factor
            self._dice_loss = smp.losses.DiceLoss(mode='binary')
            self._bce_loss = smp.losses.SoftBCEWithLogitsLoss(smooth_factor=smooth)
            self._dice_w = dice_w
            self._bce_w = bce_w

    def _compute_loss(self, logits, targets):
        if self._is_self_supervised:
            return self._mse_loss(torch.sigmoid(logits), targets)
        return (self._dice_w * self._dice_loss(logits, targets) +
                self._bce_w * self._bce_loss(logits, targets))

    def _build_optimizer(self):
        cfg = self.config.train

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

        if cfg.scheduler == 'warmup_cosine':
            # Linear warmup + cosine decay
            warmup_epochs = cfg.warmup_epochs
            total_epochs = cfg.num_epochs

            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                return 0.5 * (1 + np.cos(np.pi * progress))

            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda
            )
        elif cfg.scheduler == 'multistep':
            milestones = [int(cfg.num_epochs * 0.6), int(cfg.num_epochs * 0.8)]
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=milestones, gamma=0.1
            )
        elif cfg.scheduler == 'onecycle':
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer, max_lr=cfg.lr,
                epochs=cfg.num_epochs,
                steps_per_epoch=len(self.train_loader),
            )
        else:
            self.scheduler = None

        # Restore optimizer/scheduler states from full checkpoint if available
        if self._resume_opt_state is not None:
            self.optimizer.load_state_dict(self._resume_opt_state)
            self._resume_opt_state = None
        if self._resume_sch_state is not None and self.scheduler is not None:
            self.scheduler.load_state_dict(self._resume_sch_state)
            self._resume_sch_state = None

    def train_one_epoch(self, epoch):
        self.net.train()
        total_loss = 0.0
        n_batches = 0

        pbar = tqdm.tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for images, labels, meta in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.net(images)
            loss = self._compute_loss(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f'WARNING: NaN/Inf loss at epoch {epoch}, skipping batch')
                continue

            loss.backward()

            # Gradient clipping
            if self.config.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), self.config.train.grad_clip
                )

            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_loss = total_loss / max(n_batches, 1)
        return avg_loss

    @torch.no_grad()
    def validate(self, epoch):
        self.net.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        n_batches = 0

        for images, labels, meta in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            logits = self.net(images)
            loss = self._compute_loss(logits, labels)

            total_loss += loss.item()
            n_batches += 1

            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.cpu().numpy())

        avg_loss = total_loss / max(n_batches, 1)

        # Compute metrics
        all_preds = np.concatenate(all_preds, axis=0).squeeze()
        all_labels = np.concatenate(all_labels, axis=0).squeeze()

        threshold = self.config.eval.threshold
        f05 = fbeta_score(all_preds, all_labels, beta=0.5, threshold=threshold)
        dice = dice_score(all_preds, all_labels, threshold=threshold)
        precision, recall = precision_recall(all_preds, all_labels, threshold=threshold)
        coverage = prediction_coverage(all_preds, threshold=threshold)
        mean_int = mean_intensity(all_preds)

        print(f'  Val Loss: {avg_loss:.4f} | F0.5: {f05:.4f} | Dice: {dice:.4f} | P: {precision:.4f} | R: {recall:.4f}')
        return avg_loss, f05, dice, precision, recall, coverage, mean_int

    def train(self):
        cfg = self.config.train
        best_f05 = getattr(self, '_best_f05_init', 0.0)
        start_epoch = getattr(self, '_start_epoch', 1)

        # Fixed-path full checkpoint for auto-resume (overwritten each epoch)
        arch_type = self.config.arch.type.replace('/', '_').replace(' ', '_')
        resume_ckpt_path = Path('checkpoints') / f'resume_{arch_type}.pt'
        resume_ckpt_path.parent.mkdir(exist_ok=True)

        for epoch in range(start_epoch, cfg.num_epochs + 1):
            t0 = time.time()
            train_loss = self.train_one_epoch(epoch)
            epoch_time = time.time() - t0

            # Step scheduler (except OneCycleLR which steps per batch)
            if self.scheduler and cfg.scheduler != 'onecycle':
                self.scheduler.step()

            lr = self.optimizer.param_groups[0]['lr']

            metrics = {
                'epoch': epoch,
                'train_loss': round(train_loss, 6),
                'lr': lr,
                'epoch_time_s': round(epoch_time, 1),
            }

            # Validation
            if epoch % cfg.eval_every_k_epochs == 0 or epoch == cfg.num_epochs:
                val_loss, f05, dice, precision, recall, coverage, mean_int = self.validate(epoch)
                metrics.update({
                    'val_loss': round(val_loss, 6),
                    'f05': round(f05, 4),
                    'dice': round(dice, 4),
                    'precision': round(precision, 4),
                    'recall': round(recall, 4),
                    'val_coverage_04': round(coverage, 4),
                    'val_mean_intensity': round(mean_int, 4),
                    'best_f05_so_far': round(max(best_f05, f05), 4),
                })

                if f05 > best_f05:
                    best_f05 = f05
                    self.exp.save_model(self.net, 'best_model.pt')
                    self.net.to(self.device)
                    print(f'  New best F0.5: {best_f05:.4f}')

            self.exp.log_result(metrics)
            print(f'Epoch {epoch}/{cfg.num_epochs} | '
                  f'Loss: {train_loss:.4f} | LR: {lr:.2e} | '
                  f'Time: {epoch_time:.1f}s')

            # Periodic checkpoint
            if epoch % cfg.save_every_k_epochs == 0:
                self.exp.save_model(self.net, f'checkpoint_epoch{epoch}.pt')
                self.net.to(self.device)

            # Full checkpoint for auto-resume (overwrites every epoch)
            self.net.cpu()
            torch.save({
                'epoch': epoch,
                'model': self.net.state_dict(),
                'optimizer': self.optimizer.state_dict(),
                'scheduler': self.scheduler.state_dict() if self.scheduler else None,
                'best_f05': best_f05,
                'run_dir': self.exp.run_dir,
            }, resume_ckpt_path)
            self.net.to(self.device)

        # Final save
        self.exp.save_model(self.net, 'final_model.pt')
        self.net.to(self.device)
        self.exp.close()
        print(f'Training complete. Best F0.5: {best_f05:.4f}')


def parse_args():
    """Parse config: base config + model config + CLI overrides.

    Usage:
        python trainer.py configs/config.yaml configs/models/model_timesformer.yaml
        python trainer.py configs/config.yaml configs/models/model_unet2d.yaml train.lr=1e-3
    """
    yaml_files = []
    cli_args = []
    for arg in sys.argv[1:]:
        if arg.endswith('.yaml') or arg.endswith('.yml'):
            yaml_files.append(arg)
        else:
            cli_args.append(arg)

    if len(yaml_files) == 0:
        raise ValueError(
            'At least one YAML config file is required.\n'
            'Usage: python trainer.py configs/config.yaml configs/models/model_xxx.yaml'
        )

    conf = OmegaConf.load(yaml_files[0])
    for yf in yaml_files[1:]:
        model_conf = OmegaConf.load(yf)
        conf = OmegaConf.merge(conf, model_conf)

    OmegaConf.set_struct(conf, True)

    sys.argv = [sys.argv[0]] + cli_args
    conf.merge_with_cli()

    # Auto-sync in_channels: when self-supervised (no labels), input has
    # num_layers-1 channels (center layer removed for reconstruction target)
    is_self_supervised = (conf.data.labels_dir is None)
    n_input_layers = conf.zlayer.num_layers - 1 if is_self_supervised else conf.zlayer.num_layers

    if conf.arch.get('type') == 'unet2d':
        conf.arch.in_channels = n_input_layers
    if conf.arch.get('type') == 'timesformer':
        OmegaConf.set_struct(conf, False)
        conf.arch.num_frames = n_input_layers
        OmegaConf.set_struct(conf, True)

    return conf


if __name__ == '__main__':
    config = parse_args()

    # Set seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    trainer = ZLayerTrainer(config)
    trainer.train()

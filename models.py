"""
Model definitions for Z-layer ink detection.

Supported architectures:
    'timesformer'  — TimeSformer (GP canonical winner): divided space-time attention
    'unet2d'       — 2D UNet (segmentation-models-pytorch): Z-layers as channels

Factory function: build_model(arch_cfg) → nn.Module
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Model 1: TimeSformer Wrapper (GP canonical winner)
# =============================================================================

class TimeSformerInkDetector(nn.Module):
    """TimeSformer-based ink detector.

    Wraps the timesformer-pytorch library. Treats Z-layers as video frames
    with divided space-time attention to model depth dependencies.

    Architecture (from GP winner):
        Input:  (B, N_layers, 1, 64, 64)
        TimeSformer → (B, decoder_dim)
        Reshape → (B, 1, 4, 4)
        Upsample ×16 → (B, 1, 64, 64)

    Args:
        arch_cfg: OmegaConf dict with TimeSformer parameters.
    """

    def __init__(self, arch_cfg):
        super().__init__()

        from timesformer_pytorch import TimeSformer

        self.backbone = TimeSformer(
            dim=arch_cfg.get('dim', 512),
            image_size=arch_cfg.get('image_size', 64),
            patch_size=arch_cfg.get('patch_size', 16),
            num_frames=arch_cfg.get('num_frames', 5),
            num_classes=arch_cfg.get('decoder_dim', 16),
            channels=arch_cfg.get('channels', 1),
            depth=arch_cfg.get('depth', 8),
            heads=arch_cfg.get('heads', 6),
            dim_head=arch_cfg.get('dim_head', 64),
            attn_dropout=arch_cfg.get('attn_dropout', 0.1),
            ff_dropout=arch_cfg.get('ff_dropout', 0.1),
        )

        decoder_dim = arch_cfg.get('decoder_dim', 16)
        # decoder_dim should be a perfect square for reshape
        self._spatial = int(decoder_dim ** 0.5)
        assert self._spatial * self._spatial == decoder_dim, \
            f'decoder_dim must be a perfect square, got {decoder_dim}'

        self._image_size = arch_cfg.get('image_size', 64)

    def forward(self, x):
        """
        Args:
            x: (B, N_layers, H, W) — Z-layer stack (grayscale).

        Returns:
            (B, 1, H, W) — ink probability logits.
        """
        # TimeSformer expects (B, N_frames, C, H, W)
        # Input is (B, N_layers, H, W), add channel dim
        x = x.unsqueeze(2)  # (B, N_layers, 1, H, W)

        # Forward through TimeSformer
        out = self.backbone(x)  # (B, decoder_dim)

        # Reshape to spatial grid and upsample
        B = out.shape[0]
        out = out.view(B, 1, self._spatial, self._spatial)
        out = F.interpolate(out, size=(self._image_size, self._image_size),
                            mode='bilinear', align_corners=False)
        return out  # (B, 1, H, W)


# =============================================================================
# Model 2: 2D UNet (segmentation-models-pytorch)
# =============================================================================

class UNet2DInkDetector(nn.Module):
    """2D UNet ink detector via segmentation-models-pytorch.

    Treats each Z-layer as an input channel (like multi-band satellite imagery).
    No temporal/depth ordering is assumed — clean comparison with TimeSformer.

    Args:
        arch_cfg: OmegaConf dict with UNet parameters.
    """

    def __init__(self, arch_cfg):
        super().__init__()

        import segmentation_models_pytorch as smp

        self.model = smp.Unet(
            encoder_name=arch_cfg.get('encoder_name', 'efficientnet-b4'),
            encoder_weights=arch_cfg.get('encoder_weights', 'imagenet'),
            in_channels=arch_cfg.get('in_channels', 5),
            classes=arch_cfg.get('classes', 1),
            activation=None,  # raw logits
        )

    def forward(self, x):
        """
        Args:
            x: (B, N_layers, H, W) — Z-layer stack used as channels.

        Returns:
            (B, 1, H, W) — ink probability logits.
        """
        return self.model(x)


# =============================================================================
# Model Factory
# =============================================================================

def build_model(arch_cfg):
    """Factory function to build a model from config.

    Args:
        arch_cfg: OmegaConf dict with at least 'type' key.

    Returns:
        nn.Module instance.

    Supported types:
        'timesformer'  → TimeSformerInkDetector
        'unet2d'       → UNet2DInkDetector
    """
    arch_type = arch_cfg.get('type', 'timesformer')

    if arch_type == 'timesformer':
        return TimeSformerInkDetector(arch_cfg)
    elif arch_type == 'unet2d':
        return UNet2DInkDetector(arch_cfg)
    else:
        raise ValueError(
            f"Unknown arch.type='{arch_type}'. Supported: 'timesformer', 'unet2d'"
        )


def load_gp_checkpoint(model, ckpt_path):
    """Load a Grand Prize winner PyTorch Lightning checkpoint.

    Strips the 'backbone.' prefix used by the PL module and loads
    into the TimeSformerInkDetector's backbone.
    """
    import torch
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['state_dict']
    clean_sd = {k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')}
    model.backbone.load_state_dict(clean_sd)
    return model

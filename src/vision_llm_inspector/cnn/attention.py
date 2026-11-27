"""Channel and spatial attention modules (SE, CBAM)."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from vision_llm_inspector.cnn.blocks import init_weights


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: ``x * sigmoid(W2 ReLU(W1 GAP(x)))``.

    Args:
        channels: Number of channels ``C``.
        reduction: Reduction ratio ``r`` (hidden width ``C / r``, at least 4).
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )
        self.last_weights: Tensor | None = None

    def forward(self, x: Tensor) -> Tensor:
        """Recalibrate channels."""
        b, c, _, _ = x.shape
        w = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        self.last_weights = w.detach()
        return x * w


class ChannelAttention(nn.Module):
    """CBAM channel attention: shared MLP over both GAP and GMP descriptors."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)

    def forward(self, x: Tensor) -> Tensor:
        """Return channel weights in ``[0, 1]`` of shape ``(B, C, 1, 1)``."""
        return torch.sigmoid(self.mlp(self.avg(x)) + self.mlp(self.max(x)))


class SpatialAttention(nn.Module):
    """CBAM spatial attention: ``sigmoid(conv7x7([AvgPool_c(x); MaxPool_c(x)]))``."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Return a spatial map in ``[0, 1]`` of shape ``(B, 1, H, W)``."""
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAMBlock(nn.Module):
    """Convolutional Block Attention Module (channel attention, then spatial attention).

    The last spatial attention map is stored in :attr:`last_spatial_attention` for
    visual explainability.
    """

    def __init__(self, channels: int, reduction: int = 8, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)
        self.last_spatial_attention: Tensor | None = None
        self.apply(init_weights)

    def forward(self, x: Tensor) -> Tensor:
        """Apply sequential channel and spatial attention."""
        x = x * self.channel(x)
        attn = self.spatial(x)
        self.last_spatial_attention = attn.detach()
        return x * attn

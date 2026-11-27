"""Textbook CNN building blocks (VGG, Inception, ResNet, MobileNet)."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def receptive_field_stacked(n_layers: int, kernel_size: int = 3) -> int:
    """Receptive field of ``n`` stacked stride-1 ``k x k`` convs: ``1 + n (k - 1)``.

    Two 3x3 layers see 5x5, three see 7x7 - with fewer parameters
    (``2 * 9 C^2 = 18 C^2`` vs ``25 C^2``) and an extra non-linearity per layer.
    """
    return 1 + n_layers * (kernel_size - 1)


def init_weights(module: nn.Module) -> None:
    """He/Kaiming initialisation for convs (fan_out, ReLU), unit BN, small linear init."""
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, 0.0, 0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class ConvBNAct(nn.Sequential):
    """``Conv2d -> BatchNorm2d -> ReLU`` with "same" padding by default.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Square kernel size.
        stride: Convolution stride.
        padding: Explicit padding (defaults to ``kernel_size // 2``).
        groups: Convolution groups (``in_channels`` for depthwise).
        act: Append ReLU.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        pad = kernel_size // 2 if padding is None else padding
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels, out_channels, kernel_size, stride, pad, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)
        self.apply(init_weights)


class VGGBlock(nn.Module):
    """``n`` stacked 3x3 ConvBNAct layers followed by optional 2x2 max pooling."""

    def __init__(
        self, in_channels: int, out_channels: int, n_convs: int = 2, pool: bool = True
    ) -> None:
        super().__init__()
        layers = [
            ConvBNAct(in_channels if i == 0 else out_channels, out_channels, 3)
            for i in range(n_convs)
        ]
        self.convs = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
        self.receptive_field = receptive_field_stacked(n_convs, 3)

    def forward(self, x: Tensor) -> Tensor:
        """Apply convolutions then pooling."""
        return self.pool(self.convs(x))


class InceptionBlock(nn.Module):
    """GoogLeNet-style Inception module with 1x1 bottlenecks.

    Branches: ``1x1``; ``1x1 -> 3x3``; ``1x1 -> 5x5``; ``3x3 maxpool -> 1x1``.
    The 1x1 reductions shrink depth *before* the expensive spatial convolutions.
    """

    def __init__(
        self,
        in_channels: int,
        c1: int,
        c3_reduce: int,
        c3: int,
        c5_reduce: int,
        c5: int,
        pool_proj: int,
    ) -> None:
        super().__init__()
        self.branch1 = ConvBNAct(in_channels, c1, 1)
        self.branch3 = nn.Sequential(
            ConvBNAct(in_channels, c3_reduce, 1), ConvBNAct(c3_reduce, c3, 3)
        )
        self.branch5 = nn.Sequential(
            ConvBNAct(in_channels, c5_reduce, 1), ConvBNAct(c5_reduce, c5, 5)
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1), ConvBNAct(in_channels, pool_proj, 1)
        )
        self.out_channels = c1 + c3 + c5 + pool_proj

    def forward(self, x: Tensor) -> Tensor:
        """Concatenate all branches along channels."""
        return torch.cat(
            [self.branch1(x), self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1
        )


class ResidualBlock(nn.Module):
    """Basic ResNet block ``y = ReLU(F(x) + shortcut(x))`` with two 3x3 convs.

    The identity shortcut gives gradients a direct path, mitigating vanishing
    gradients and the degradation problem of deep plain nets. A 1x1 projection is used
    when shape changes.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(in_channels, out_channels, 3, stride)
        self.conv2 = ConvBNAct(out_channels, out_channels, 3, act=False)
        self.shortcut: nn.Module = (
            ConvBNAct(in_channels, out_channels, 1, stride, act=False)
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Residual forward pass."""
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class BottleneckResidualBlock(nn.Module):
    """ResNet bottleneck ``1x1 (reduce) -> 3x3 -> 1x1 (expand)`` with shortcut."""

    def __init__(
        self, in_channels: int, mid_channels: int, out_channels: int, stride: int = 1
    ) -> None:
        super().__init__()
        self.reduce = ConvBNAct(in_channels, mid_channels, 1)
        self.conv = ConvBNAct(mid_channels, mid_channels, 3, stride)
        self.expand = ConvBNAct(mid_channels, out_channels, 1, act=False)
        self.shortcut: nn.Module = (
            ConvBNAct(in_channels, out_channels, 1, stride, act=False)
            if stride != 1 or in_channels != out_channels
            else nn.Identity()
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Bottleneck residual forward pass."""
        return self.act(self.expand(self.conv(self.reduce(x))) + self.shortcut(x))


class DepthwiseSeparableConv(nn.Module):
    """MobileNet block: 3x3 depthwise conv (``groups=in``) + 1x1 pointwise conv.

    Cost ratio vs. a standard ``D_K x D_K`` conv: ``1/N + 1/D_K^2``.
    """

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, kernel_size: int = 3
    ) -> None:
        super().__init__()
        self.depthwise = ConvBNAct(
            in_channels, in_channels, kernel_size, stride, groups=in_channels
        )
        self.pointwise = ConvBNAct(in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        """Depthwise then pointwise convolution."""
        return self.pointwise(self.depthwise(x))

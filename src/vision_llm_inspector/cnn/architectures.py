"""Four lightweight, trainable defect classifiers with Global Average Pooling heads.

Every model exposes:

* ``features(x)`` -> last convolutional feature map (Grad-CAM target),
* ``extract_embedding(x)`` -> GAP embedding used by the visual RAG store,
* ``forward(x)`` -> class logits (``Dropout -> Linear`` on the GAP vector).
"""

from __future__ import annotations

from torch import Tensor, nn

from vision_llm_inspector.cnn.attention import CBAMBlock, SEBlock
from vision_llm_inspector.cnn.blocks import (
    BottleneckResidualBlock,
    ConvBNAct,
    DepthwiseSeparableConv,
    InceptionBlock,
    ResidualBlock,
    VGGBlock,
    init_weights,
)


class GAPClassifier(nn.Module):
    """Base class: ``backbone -> GAP -> BatchNorm1d (BNNeck) -> dropout -> linear``.

    Defects often cover ~1 % of the frame, so their GAP feature responses have tiny
    variance. The BNNeck standardises every GAP channel, which lets the linear head
    pick up small-area evidence quickly and yields well-conditioned embeddings for
    cosine retrieval.
    """

    embedding_dim: int

    def __init__(
        self, backbone: nn.Module, embedding_dim: int, num_classes: int, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.embedding_dim = embedding_dim
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.neck = nn.BatchNorm1d(embedding_dim)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding_dim, num_classes))
        self.head.apply(init_weights)

    def features(self, x: Tensor) -> Tensor:
        """Return the final convolutional feature map ``(B, D, h, w)``."""
        return self.backbone(x)

    def extract_embedding(self, x: Tensor) -> Tensor:
        """Return the BN-standardised GAP embedding ``(B, D)`` (not L2-normalised)."""
        return self.neck(self.gap(self.features(x)).flatten(1))

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits."""
        return self.head(self.extract_embedding(x))

    @property
    def gradcam_layer(self) -> nn.Module:
        """Module whose output is used for Grad-CAM."""
        return self.backbone


class MiniVGGNet(GAPClassifier):
    """Four VGG blocks (2 x 3x3 convs each) with max pooling: 128 -> 8 px."""

    def __init__(
        self, num_classes: int = 4, in_channels: int = 3, widths: tuple[int, ...] = (16, 32, 64, 96)
    ) -> None:
        layers: list[nn.Module] = []
        c = in_channels
        for w in widths:
            layers.append(VGGBlock(c, w, n_convs=2, pool=True))
            c = w
        super().__init__(nn.Sequential(*layers), c, num_classes)


class MiniInceptionNet(GAPClassifier):
    """Strided stem followed by three Inception modules."""

    def __init__(self, num_classes: int = 4, in_channels: int = 3) -> None:
        inc1 = InceptionBlock(32, 16, 16, 24, 8, 12, 12)  # -> 64
        inc2 = InceptionBlock(64, 24, 24, 40, 8, 16, 16)  # -> 96
        inc3 = InceptionBlock(96, 32, 32, 56, 12, 20, 20)  # -> 128
        backbone = nn.Sequential(
            ConvBNAct(in_channels, 32, 3, stride=2),  # 64
            nn.MaxPool2d(2),  # 32
            inc1,
            inc2,
            nn.MaxPool2d(2),  # 16
            inc3,
            nn.MaxPool2d(2),  # 8
        )
        super().__init__(backbone, inc3.out_channels, num_classes)


class ResNetCBAM(GAPClassifier):
    """Residual backbone with CBAM attention after each stage.

    The CBAM in the last stage (``16 x 16`` at 128 px input) provides the spatial
    attention overlay used for explainability.
    """

    def __init__(self, num_classes: int = 4, in_channels: int = 3) -> None:
        cbam_final = CBAMBlock(128)
        backbone = nn.Sequential(
            ConvBNAct(in_channels, 32, 3, stride=2),  # 64
            ResidualBlock(32, 32),
            CBAMBlock(32),
            ResidualBlock(32, 64, stride=2),  # 32
            CBAMBlock(64),
            ResidualBlock(64, 128, stride=2),  # 16
            BottleneckResidualBlock(128, 32, 128),
            cbam_final,
        )
        super().__init__(backbone, 128, num_classes)

    @property
    def cbam_final(self) -> CBAMBlock:
        """The final-stage CBAM module."""
        return self.backbone[-1]

    @property
    def last_spatial_attention(self) -> Tensor | None:
        """Spatial attention map from the final CBAM (``(B, 1, h, w)``)."""
        return self.cbam_final.last_spatial_attention


class MobileNetSE(GAPClassifier):
    """Depthwise-separable edge backbone with Squeeze-and-Excitation."""

    def __init__(self, num_classes: int = 4, in_channels: int = 3) -> None:
        backbone = nn.Sequential(
            ConvBNAct(in_channels, 16, 3, stride=2),  # 64
            DepthwiseSeparableConv(16, 32),
            DepthwiseSeparableConv(32, 64, stride=2),  # 32
            SEBlock(64),
            DepthwiseSeparableConv(64, 64),
            DepthwiseSeparableConv(64, 128, stride=2),  # 16
            SEBlock(128),
            DepthwiseSeparableConv(128, 128),
            SEBlock(128),
        )
        super().__init__(backbone, 128, num_classes)


MODEL_REGISTRY: dict[str, type[GAPClassifier]] = {
    "mini_vgg": MiniVGGNet,
    "mini_inception": MiniInceptionNet,
    "resnet_cbam": ResNetCBAM,
    "mobilenet_se": MobileNetSE,
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mini_vgg": "MiniVGGNet",
    "mini_inception": "MiniInceptionNet",
    "resnet_cbam": "ResNetCBAM",
    "mobilenet_se": "MobileNetSE",
}


def build_model(name: str, num_classes: int = 4, in_channels: int = 3) -> GAPClassifier:
    """Instantiate a registered architecture by name."""
    try:
        cls = MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}") from exc
    return cls(num_classes=num_classes, in_channels=in_channels)

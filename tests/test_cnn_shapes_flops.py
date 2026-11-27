"""Tests for CNN blocks, attention modules, complexity accounting and explainability."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from vision_llm_inspector.cnn.architectures import MODEL_REGISTRY, build_model
from vision_llm_inspector.cnn.attention import CBAMBlock, SEBlock
from vision_llm_inspector.cnn.blocks import (
    BottleneckResidualBlock,
    DepthwiseSeparableConv,
    InceptionBlock,
    ResidualBlock,
    VGGBlock,
    receptive_field_stacked,
)
from vision_llm_inspector.cnn.complexity import (
    conv2d_macs,
    conv2d_params,
    conv_output_size,
    count_parameters,
    depthwise_separable_cost_ratio,
    depthwise_separable_macs,
    pool_output_size,
    profile_macs,
)
from vision_llm_inspector.cnn.explainability import (
    GradCAM,
    attention_peak,
    cbam_attention_map,
    overlay_heatmap,
)


@pytest.mark.parametrize(
    ("size", "k", "p", "s", "expected"),
    [
        (128, 3, 1, 1, 128),
        (128, 3, 1, 2, 64),
        (32, 5, 0, 1, 28),
        (227, 11, 0, 4, 55),
        (7, 3, 0, 2, 3),
    ],
)
def test_conv_output_size_formula(size: int, k: int, p: int, s: int, expected: int) -> None:
    assert conv_output_size(size, k, p, s) == expected
    out = nn.Conv2d(1, 1, k, s, p)(torch.zeros(1, 1, size, size))
    assert out.shape[-1] == expected


def test_maxpool_output_size() -> None:
    assert pool_output_size(64, 2) == 32
    assert pool_output_size(15, 3, stride=2) == 7
    assert nn.MaxPool2d(3, 2)(torch.zeros(1, 1, 15, 15)).shape[-1] == 7


def test_conv_parameter_count() -> None:
    conv = nn.Conv2d(16, 32, 3, bias=True)
    assert count_parameters(conv) == conv2d_params(16, 32, 3) == 32 * 16 * 9 + 32
    dw = nn.Conv2d(32, 32, 3, groups=32, bias=False)
    assert count_parameters(dw) == conv2d_params(32, 32, 3, groups=32, bias=False) == 288


def test_receptive_field_and_vgg_parameter_savings() -> None:
    assert receptive_field_stacked(2) == 5 and receptive_field_stacked(3) == 7
    c = 64
    two_3x3 = 2 * conv2d_params(c, c, 3, bias=False)
    one_5x5 = conv2d_params(c, c, 5, bias=False)
    assert two_3x3 < one_5x5  # 18 C^2 < 25 C^2
    block = VGGBlock(3, 16, n_convs=2)
    assert block(torch.zeros(2, 3, 32, 32)).shape == (2, 16, 16, 16)
    assert block.receptive_field == 5


def test_depthwise_separable_flops_reduction() -> None:
    m, n, k, hw = 64, 128, 3, 32
    std = conv2d_macs(m, n, k, hw, hw)
    sep = depthwise_separable_macs(m, n, k, hw, hw)
    assert sep / std == pytest.approx(depthwise_separable_cost_ratio(n, k))
    assert sep / std == pytest.approx(1 / n + 1 / k**2)
    block = DepthwiseSeparableConv(m, n)
    assert profile_macs(block, (m, hw, hw)) == sep
    assert profile_macs(nn.Conv2d(m, n, k, padding=1), (m, hw, hw)) == std


def test_inception_bottleneck_saves_flops() -> None:
    cin, hw = 192, 16
    block = InceptionBlock(cin, 64, 96, 128, 16, 32, 32)
    out = block(torch.zeros(1, cin, hw, hw))
    assert out.shape == (1, 64 + 128 + 32 + 32, hw, hw)
    bottleneck_macs = profile_macs(block, (cin, hw, hw))
    naive = (
        conv2d_macs(cin, 64, 1, hw, hw)
        + conv2d_macs(cin, 128, 3, hw, hw)
        + conv2d_macs(cin, 32, 5, hw, hw)
        + conv2d_macs(cin, 32, 1, hw, hw)
    )
    assert bottleneck_macs < 0.6 * naive


def test_residual_blocks_shapes() -> None:
    x = torch.randn(2, 32, 16, 16)
    assert ResidualBlock(32, 32)(x).shape == (2, 32, 16, 16)
    assert ResidualBlock(32, 64, stride=2)(x).shape == (2, 64, 8, 8)
    assert BottleneckResidualBlock(32, 8, 32)(x).shape == (2, 32, 16, 16)


def test_se_and_cbam_preserve_shape_and_bound_attention() -> None:
    x = torch.randn(2, 32, 12, 12)
    se = SEBlock(32)
    assert se(x).shape == x.shape
    assert se.last_weights is not None
    assert float(se.last_weights.min()) >= 0.0 and float(se.last_weights.max()) <= 1.0
    cbam = CBAMBlock(32)
    assert cbam(x).shape == x.shape
    attn = cbam.last_spatial_attention
    assert attn is not None and attn.shape == (2, 1, 12, 12)
    assert float(attn.min()) >= 0.0 and float(attn.max()) <= 1.0


@pytest.mark.parametrize("name", sorted(MODEL_REGISTRY))
def test_architectures_forward_embedding_and_flops(name: str) -> None:
    model = build_model(name).eval()
    x = torch.randn(2, 3, 128, 128)
    assert model(x).shape == (2, 4)
    emb = model.extract_embedding(x)
    assert emb.shape == (2, model.embedding_dim)
    assert profile_macs(model, (3, 128, 128)) > 1_000_000
    assert count_parameters(model) < 1_000_000  # lightweight


def test_mobilenet_cheaper_than_vgg() -> None:
    vgg = profile_macs(build_model("mini_vgg"), (3, 128, 128))
    mob = profile_macs(build_model("mobilenet_se"), (3, 128, 128))
    assert mob < vgg / 4


def test_gradcam_and_cbam_maps() -> None:
    torch.manual_seed(0)
    model = build_model("resnet_cbam").eval()
    x = torch.randn(1, 3, 128, 128)
    cam, idx = GradCAM(model, model.gradcam_layer)(x)
    assert cam.shape == (128, 128) and 0 <= idx < 4
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    attn = cbam_attention_map(model, x)
    assert attn is not None and attn.shape == (128, 128)
    assert cbam_attention_map(build_model("mobilenet_se"), x) is None
    img = (torch.rand(128, 128, 3) * 255).to(torch.uint8).numpy()
    over = overlay_heatmap(img, attn)
    assert over.shape == img.shape and over.dtype.name == "uint8"
    (px, py), (x0, y0, x1, y1) = attention_peak(attn)
    assert x0 <= px < x1 and y0 <= py < y1

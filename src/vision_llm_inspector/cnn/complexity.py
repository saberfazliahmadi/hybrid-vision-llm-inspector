"""Deterministic model complexity analysis: shapes, parameters, MACs/FLOPs, latency."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from torch import Tensor, nn


def conv_output_size(
    size: int, kernel: int, padding: int = 0, stride: int = 1, dilation: int = 1
) -> int:
    """Output size ``W_o = floor((W_i - F_eff + 2P) / S) + 1`` with ``F_eff = d (F - 1) + 1``."""
    f_eff = dilation * (kernel - 1) + 1
    out = (size - f_eff + 2 * padding) // stride + 1
    if out < 1:
        raise ValueError("non-positive output size")
    return int(out)


def pool_output_size(size: int, kernel: int, stride: int | None = None, padding: int = 0) -> int:
    """Pooling output size (same formula; stride defaults to the kernel size)."""
    return conv_output_size(size, kernel, padding, stride if stride is not None else kernel)


def conv2d_params(in_ch: int, out_ch: int, kernel: int, groups: int = 1, bias: bool = True) -> int:
    """Parameters of a Conv2d: ``C_out * (C_in / g) * K^2 (+ C_out bias)``."""
    return out_ch * (in_ch // groups) * kernel * kernel + (out_ch if bias else 0)


def conv2d_macs(
    in_ch: int, out_ch: int, kernel: int, out_h: int, out_w: int, groups: int = 1
) -> int:
    """Multiply-accumulates of a Conv2d: ``C_out H_o W_o (C_in / g) K^2``."""
    return out_ch * out_h * out_w * (in_ch // groups) * kernel * kernel


def depthwise_separable_macs(in_ch: int, out_ch: int, kernel: int, out_h: int, out_w: int) -> int:
    """MACs of depthwise (``M H W K^2``) plus pointwise (``M N H W``) convolutions."""
    return conv2d_macs(in_ch, in_ch, kernel, out_h, out_w, groups=in_ch) + conv2d_macs(
        in_ch, out_ch, 1, out_h, out_w
    )


def depthwise_separable_cost_ratio(out_channels: int, kernel: int) -> float:
    """Theoretical cost ratio vs. standard conv: ``1/N + 1/D_K^2``."""
    return 1.0 / out_channels + 1.0 / kernel**2


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Total number of (trainable) parameters."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only))


def profile_macs(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    """Exact MACs of all Conv2d and Linear layers for one forward pass (via hooks)."""
    total = 0

    def conv_hook(module: nn.Conv2d, _inp: tuple[Tensor, ...], out: Tensor) -> None:
        nonlocal total
        k = module.kernel_size[0] * module.kernel_size[1]
        total += int(
            out.shape[1] * out.shape[2] * out.shape[3] * (module.in_channels // module.groups) * k
        )

    def linear_hook(module: nn.Linear, _inp: tuple[Tensor, ...], _out: Tensor) -> None:
        nonlocal total
        total += module.in_features * module.out_features

    handles = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    model.train(was_training)
    for h in handles:
        h.remove()
    return total


@torch.no_grad()
def measure_latency_ms(
    model: nn.Module,
    input_shape: tuple[int, ...],
    n_warmup: int = 5,
    n_runs: int = 30,
    batch_size: int = 1,
) -> float:
    """Median CPU inference latency per image in milliseconds."""
    model.eval()
    x = torch.randn(batch_size, *input_shape)
    for _ in range(n_warmup):
        model(x)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1e3 / batch_size)
    times.sort()
    return float(times[len(times) // 2])


@dataclass(frozen=True)
class SeparableSpeedup:
    """Depthwise-separable vs. standard conv comparison."""

    standard_macs: int
    separable_macs: int
    theoretical_ratio: float
    measured_mac_ratio: float
    standard_latency_ms: float
    separable_latency_ms: float
    measured_speedup: float


def compare_depthwise_separable(
    in_ch: int = 64, out_ch: int = 128, kernel: int = 3, size: int = 32, n_runs: int = 30
) -> SeparableSpeedup:
    """Compare a standard conv with its depthwise-separable factorisation."""
    from vision_llm_inspector.cnn.blocks import DepthwiseSeparableConv

    std = nn.Conv2d(in_ch, out_ch, kernel, padding=kernel // 2, bias=False)
    sep = DepthwiseSeparableConv(in_ch, out_ch, kernel_size=kernel)
    shape = (in_ch, size, size)
    std_macs = profile_macs(std, shape)
    sep_macs = profile_macs(sep, shape)
    t_std = measure_latency_ms(std, shape, n_runs=n_runs)
    t_sep = measure_latency_ms(sep, shape, n_runs=n_runs)
    return SeparableSpeedup(
        standard_macs=std_macs,
        separable_macs=sep_macs,
        theoretical_ratio=depthwise_separable_cost_ratio(out_ch, kernel),
        measured_mac_ratio=sep_macs / std_macs,
        standard_latency_ms=t_std,
        separable_latency_ms=t_sep,
        measured_speedup=t_std / max(t_sep, 1e-9),
    )


@dataclass(frozen=True)
class ModelComplexity:
    """Summary of a model's cost."""

    name: str
    params: int
    macs: int
    flops_m: float
    latency_ms: float


def model_complexity(
    name: str, model: nn.Module, input_shape: tuple[int, ...] = (3, 128, 128), n_runs: int = 30
) -> ModelComplexity:
    """Parameters, MACs, FLOPs (``2 x MACs``, in millions) and CPU latency."""
    macs = profile_macs(model, input_shape)
    return ModelComplexity(
        name=name,
        params=count_parameters(model),
        macs=macs,
        flops_m=2.0 * macs / 1e6,
        latency_ms=measure_latency_ms(model, input_shape, n_runs=n_runs),
    )

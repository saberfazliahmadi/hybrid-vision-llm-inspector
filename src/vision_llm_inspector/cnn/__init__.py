"""Modular PyTorch CNN architecture lab."""

from __future__ import annotations

from vision_llm_inspector.cnn.architectures import (
    MODEL_DISPLAY_NAMES,
    MODEL_REGISTRY,
    GAPClassifier,
    MiniInceptionNet,
    MiniVGGNet,
    MobileNetSE,
    ResNetCBAM,
    build_model,
)

__all__ = [
    "MODEL_DISPLAY_NAMES",
    "MODEL_REGISTRY",
    "GAPClassifier",
    "MiniInceptionNet",
    "MiniVGGNet",
    "MobileNetSE",
    "ResNetCBAM",
    "build_model",
]

"""Deterministic procedural industrial inspection data."""

from __future__ import annotations

from vision_llm_inspector.data.industrial_generator import (
    CLASS_NAMES,
    IndustrialPartGenerator,
    PartSample,
    add_salt_pepper,
    apply_illumination_drift,
    apply_misalignment,
)

__all__ = [
    "CLASS_NAMES",
    "IndustrialPartGenerator",
    "PartSample",
    "add_salt_pepper",
    "apply_illumination_drift",
    "apply_misalignment",
]

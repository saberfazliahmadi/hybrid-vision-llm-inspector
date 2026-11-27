"""Deterministic classical computer vision gate."""

from __future__ import annotations

from vision_llm_inspector.classical_cv.features_sift import (
    SiftFeatureExtractor,
    detect_dog_keypoints,
    evaluate_detector,
    match_descriptors_ratio,
)
from vision_llm_inspector.classical_cv.filters_edges import (
    canny,
    denoise_rgb_median,
    difference_of_gaussians,
    median_filter_3x3,
)
from vision_llm_inspector.classical_cv.histograms_saliency import (
    integral_image,
    l1_distance,
    l2_distance,
    normalized_histogram,
    surround_center_saliency,
    to_grayscale,
)
from vision_llm_inspector.classical_cv.model_fitting import (
    ReferenceAligner,
    align_part_to_reference,
    fit_line_ransac,
    ransac_min_iterations,
    verify_mounting_holes,
    verify_plate_border,
)

__all__ = [
    "ReferenceAligner",
    "SiftFeatureExtractor",
    "align_part_to_reference",
    "canny",
    "denoise_rgb_median",
    "detect_dog_keypoints",
    "difference_of_gaussians",
    "evaluate_detector",
    "fit_line_ransac",
    "integral_image",
    "l1_distance",
    "l2_distance",
    "match_descriptors_ratio",
    "median_filter_3x3",
    "normalized_histogram",
    "ransac_min_iterations",
    "surround_center_saliency",
    "to_grayscale",
    "verify_mounting_holes",
    "verify_plate_border",
]

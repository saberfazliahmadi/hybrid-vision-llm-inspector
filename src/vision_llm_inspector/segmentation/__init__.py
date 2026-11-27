"""Classical and graph-based ROI segmentation."""

from __future__ import annotations

from vision_llm_inspector.segmentation.roi_extractor import (
    ROIBox,
    ROIExtractionResult,
    estimate_image_tokens,
    extract_rois,
)
from vision_llm_inspector.segmentation.superpixels_graph import (
    felzenszwalb_fast,
    felzenszwalb_graph,
    felzenszwalb_segmentation,
    kmeans_segmentation,
    marker_watershed,
    raw_watershed,
    slic_superpixels,
)
from vision_llm_inspector.segmentation.thresholding_region import (
    iterative_global_threshold,
    otsu_threshold,
    region_growing,
)

__all__ = [
    "ROIBox",
    "ROIExtractionResult",
    "estimate_image_tokens",
    "extract_rois",
    "felzenszwalb_fast",
    "felzenszwalb_graph",
    "felzenszwalb_segmentation",
    "iterative_global_threshold",
    "kmeans_segmentation",
    "marker_watershed",
    "otsu_threshold",
    "raw_watershed",
    "region_growing",
    "slic_superpixels",
]

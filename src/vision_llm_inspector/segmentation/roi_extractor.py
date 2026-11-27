"""Anomaly ROI extraction to minimise what is sent to a downstream Vision-LLM.

Pipeline (reference-guided, used after SIFT/RANSAC registration):

1. Photometric normalisation: least-squares fit ``I ~ R (a + b x + c y) + d`` on
   observed plate pixels compensates exposure drift and lighting gradients.
2. Tolerance-band residual: a pixel is anomalous only if it lies *outside* the
   ``[min, max]`` of the reference in a small window, which absorbs 1-2 px of
   residual misregistration around designed edges (holes, fiducials).
3. Robust z-score (MAD) -> threshold (``max(Otsu, z_min)``) -> morphological clean-up.
4. Instances via marker-controlled watershed (or plain connected components for
   ``method="otsu"``), grouped into padded crops.

Without a reference the surround-centre saliency map is used, with CAD features
(holes, fiducials, plate edge) suppressed by a design mask.

``token_savings_estimate`` compares VLM image tokens for the full frame against the
ROI crops under a generic ``28 x 28`` px patch tokeniser (an explicit assumption;
real providers differ, but the ratio is what matters).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from vision_llm_inspector.classical_cv.histograms_saliency import (
    surround_center_saliency,
    to_grayscale,
)
from vision_llm_inspector.segmentation.superpixels_graph import marker_watershed
from vision_llm_inspector.segmentation.thresholding_region import otsu_threshold

VLM_PATCH_PX = 28


def estimate_image_tokens(height: int, width: int, patch: int = VLM_PATCH_PX) -> int:
    """Generic ViT-style token estimate ``ceil(H / p) * ceil(W / p)``."""
    return int(math.ceil(height / patch) * math.ceil(width / patch))


@dataclass(frozen=True)
class ROIBox:
    """Axis-aligned anomaly box (``x1``/``y1`` exclusive)."""

    x0: int
    y0: int
    x1: int
    y1: int
    area_px: int
    mean_score: float
    centroid: tuple[float, float]

    @property
    def width(self) -> int:
        """Box width in pixels."""
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        """Box height in pixels."""
        return self.y1 - self.y0


@dataclass
class ROIExtractionResult:
    """Output of :func:`extract_rois`."""

    anomaly_map: NDArray[np.float64]
    mask: NDArray[np.bool_]
    labels: NDArray[np.int64]
    instances: list[ROIBox] = field(default_factory=list)
    crops_boxes: list[ROIBox] = field(default_factory=list)
    crops: list[NDArray[np.uint8]] = field(default_factory=list)
    full_frame_tokens: int = 0
    roi_tokens: int = 0
    token_savings_estimate: float = 100.0
    area_savings_pct: float = 100.0
    threshold: float = 0.0
    method: str = "watershed"


def fit_photometric_model(
    gray: NDArray[np.float64], ref: NDArray[np.float64], fit_mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Map the *reference* into the image's photometric frame: ``R' = R (a + bx + cy) + d``.

    Fitted by least squares on flat (low-gradient) observed pixels spanning dark bores,
    background and bright plate, so gain and offset are well conditioned. One
    trimming pass discards the worst 10 % residuals (defects) before refitting.
    The forward mapping avoids dividing by a possibly near-zero gain.
    """
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xx, yy = xx / (w - 1) - 0.5, yy / (h - 1) - 0.5
    if fit_mask.sum() < 50:
        return ref
    r, x, y, target = ref[fit_mask], xx[fit_mask], yy[fit_mask], gray[fit_mask]
    design = np.column_stack([r, r * x, r * y, np.ones_like(r)])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = np.abs(design @ coef - target)
    keep = resid <= np.quantile(resid, 0.9)
    coef, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
    a, b, c, d = coef
    return ref * (a + b * xx + c * yy) + d


def tolerance_band_residual(
    gray: NDArray[np.float64], ref: NDArray[np.float64], window: int
) -> NDArray[np.float64]:
    """Distance of each pixel to the reference's local ``[min, max]`` band."""
    ref_max = ndimage.maximum_filter(ref, size=window, mode="nearest")
    ref_min = ndimage.minimum_filter(ref, size=window, mode="nearest")
    return np.maximum(gray - ref_max, 0.0) + np.maximum(ref_min - gray, 0.0)


def compute_anomaly_map(
    image: NDArray,
    reference: NDArray | None = None,
    design_mask: NDArray[np.bool_] | None = None,
    valid_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Robust z-score anomaly map (``>= 0``).

    Args:
        image: Aligned inspected image.
        reference: Golden reference (enables the residual path).
        design_mask: CAD feature mask (used to exclude designed contrast from the
            photometric fit and, in saliency mode, from the anomaly map).
        valid_mask: Pixels observed by the camera after registration.

    Returns:
        Map of robust z-scores.
    """
    gray = to_grayscale(image)
    h, w = gray.shape
    valid = (
        np.ones((h, w), bool)
        if valid_mask is None
        else ndimage.binary_erosion(valid_mask, iterations=3)
    )
    design = np.zeros((h, w), bool) if design_mask is None else design_mask
    if reference is not None:
        ref = to_grayscale(reference)
        grad = ndimage.gaussian_gradient_magnitude(ref, 1.0)
        flat = ndimage.binary_erosion(grad < 4.0, iterations=2)
        mapped = fit_photometric_model(gray, ref, valid & flat)
        window = 2 * max(1, int(math.ceil(0.012 * h))) + 1
        score = tolerance_band_residual(ndimage.median_filter(gray, size=3), mapped, window)
        score[~valid] = 0.0
        stats_sel = valid & ~design
    else:
        score = surround_center_saliency(gray, ((3, 9), (7, 21)))
        score[design | ~valid] = 0.0
        stats_sel = valid & ~design
    vals = score[stats_sel] if stats_sel.any() else score.ravel()
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    scale = max(mad, 1e-3 if reference is None else 2.0)
    return np.maximum(score - med, 0.0) / scale


def _boxes_from_labels(
    labels: NDArray[np.int64], score: NDArray[np.float64], pad: int, shape: tuple[int, int]
) -> list[ROIBox]:
    h, w = shape
    boxes: list[ROIBox] = []
    for idx, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        region = labels[sl] == idx
        area = int(region.sum())
        if area == 0:
            continue
        ys, xs = np.nonzero(region)
        y0, y1 = max(0, sl[0].start - pad), min(h, sl[0].stop + pad)
        x0, x1 = max(0, sl[1].start - pad), min(w, sl[1].stop + pad)
        boxes.append(
            ROIBox(
                x0=int(x0),
                y0=int(y0),
                x1=int(x1),
                y1=int(y1),
                area_px=area,
                mean_score=float(score[sl][region].mean()),
                centroid=(float(xs.mean() + sl[1].start), float(ys.mean() + sl[0].start)),
            )
        )
    return boxes


def extract_rois(
    image: NDArray[np.uint8],
    reference: NDArray[np.uint8] | None = None,
    design_mask: NDArray[np.bool_] | None = None,
    valid_mask: NDArray[np.bool_] | None = None,
    method: str = "watershed",
    z_threshold: float = 8.0,
    min_area: int | None = None,
    pad: int | None = None,
    group_gap: int | None = None,
) -> ROIExtractionResult:
    """Extract anomaly instances, grouped crops and the token-savings estimate.

    Args:
        image: Aligned inspected RGB image.
        reference: Golden reference (recommended).
        design_mask: CAD feature mask.
        valid_mask: Observed-pixel mask from registration.
        method: ``"watershed"`` (marker-controlled instances) or ``"otsu"``
            (connected components of the thresholded map).
        z_threshold: Minimum robust z-score. ``otsu`` uses ``max(Otsu(score), z)``;
            ``watershed`` uses hysteresis (seeds ``>= z`` grown through ``>= z / 2``).
        min_area: Minimum component area (default ``0.04 %`` of the frame, >= 6 px).
        pad: Crop padding (default ``3 %`` of the side).
        group_gap: Gap (px) under which instances are grouped into one crop.

    Returns:
        :class:`ROIExtractionResult`.
    """
    img = np.asarray(image)
    h, w = img.shape[:2]
    min_area = min_area if min_area is not None else max(6, int(0.0004 * h * w))
    pad = pad if pad is not None else max(2, int(0.03 * h))
    group_gap = group_gap if group_gap is not None else max(3, int(0.04 * h))
    score = compute_anomaly_map(img, reference, design_mask, valid_mask)
    if method == "otsu":
        positive = score[score > 0]
        otsu = otsu_threshold(positive) if positive.size > 10 and np.ptp(positive) > 0 else 0.0
        thr = max(float(otsu), z_threshold)
        mask = score >= thr
    elif method == "watershed":
        # Hysteresis: strong seeds >= z, grown through connected pixels >= z / 2.
        thr = z_threshold
        weak_labels, n_weak = ndimage.label(score >= 0.5 * z_threshold)
        strong_ids = np.unique(weak_labels[score >= z_threshold])
        mask = np.isin(weak_labels, strong_ids[strong_ids > 0]) if n_weak else score > np.inf
    else:
        raise ValueError(f"unknown method {method!r}")
    mask = ndimage.binary_opening(mask, structure=np.ones((2, 2), bool))
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), bool))
    comp, n = ndimage.label(mask)
    if n:
        sizes = ndimage.sum(mask, comp, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, bool)
        keep[1:] = sizes >= min_area
        mask = keep[comp]

    if method == "watershed" and mask.any():
        labels = marker_watershed(img, foreground=mask, min_distance=max(3, h // 64))
    else:
        labels = ndimage.label(mask)[0].astype(np.int64)

    instances = _boxes_from_labels(labels, score, 0, (h, w))
    grouped = ndimage.label(ndimage.binary_dilation(mask, iterations=group_gap))[0]
    grouped = np.where(mask, grouped, 0).astype(np.int64)
    crops_boxes = _boxes_from_labels(grouped, score, pad, (h, w))
    crops = [img[b.y0 : b.y1, b.x0 : b.x1].copy() for b in crops_boxes]

    full_tokens = estimate_image_tokens(h, w)
    roi_tokens = sum(estimate_image_tokens(b.height, b.width) for b in crops_boxes)
    union = np.zeros((h, w), bool)
    for b in crops_boxes:
        union[b.y0 : b.y1, b.x0 : b.x1] = True
    return ROIExtractionResult(
        anomaly_map=score,
        mask=mask,
        labels=labels,
        instances=instances,
        crops_boxes=crops_boxes,
        crops=crops,
        full_frame_tokens=full_tokens,
        roi_tokens=roi_tokens,
        token_savings_estimate=float(100.0 * max(0.0, 1.0 - roi_tokens / full_tokens)),
        area_savings_pct=float(100.0 * (1.0 - union.mean())),
        threshold=thr,
        method=method,
    )

"""Tests for thresholding, region growing, watershed, FH graph segmentation and ROIs."""

from __future__ import annotations

import numpy as np
import pytest
from skimage.filters import threshold_otsu

from vision_llm_inspector.classical_cv.model_fitting import ReferenceAligner
from vision_llm_inspector.data.industrial_generator import IndustrialPartGenerator
from vision_llm_inspector.segmentation.roi_extractor import estimate_image_tokens, extract_rois
from vision_llm_inspector.segmentation.superpixels_graph import (
    count_segments,
    felzenszwalb_fast,
    felzenszwalb_graph,
    felzenszwalb_segmentation,
    kmeans_segmentation,
    marker_watershed,
    raw_watershed,
    slic_superpixels,
    threshold_tau,
)
from vision_llm_inspector.segmentation.thresholding_region import (
    between_class_variance,
    iterative_global_threshold,
    otsu_threshold,
    region_growing,
)


def _bimodal(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.concatenate([rng.normal(60, 12, 600), rng.normal(180, 20, 900)])
    return np.clip(a, 0, 255).reshape(30, 50)


@pytest.mark.parametrize("seed", range(5))
def test_otsu_matches_skimage(seed: int) -> None:
    img = _bimodal(seed)
    assert otsu_threshold(img.astype(np.uint8)) == threshold_otsu(img.astype(np.uint8))
    assert otsu_threshold(img / 255.0) == pytest.approx(threshold_otsu(img / 255.0))


def test_otsu_maximises_between_class_variance() -> None:
    img = _bimodal(9).astype(np.uint8)
    t = otsu_threshold(img)
    best = between_class_variance(img, t)
    for other in (t - 15, t - 5, t + 5, t + 15):
        assert between_class_variance(img, other) <= best + 1e-9


def test_iterative_threshold_lies_between_modes() -> None:
    t = iterative_global_threshold(_bimodal(1))
    assert 80 < t < 160


def test_region_growing_stops_at_boundary() -> None:
    img = np.full((30, 30), 50.0)
    img[10:20, 10:20] = 200.0
    mask = region_growing(img, [(15, 15)], tolerance=20)
    assert mask.sum() == 100 and mask[10:20, 10:20].all()
    capped = region_growing(img, [(15, 15)], tolerance=20, max_pixels=30)
    assert capped.sum() == 30


def test_marker_watershed_has_fewer_spurious_segments_than_raw() -> None:
    gen = IndustrialPartGenerator(128, seed=1)
    img = gen.generate("pit_corrosion", 0).image
    raw = raw_watershed(img)
    marker = marker_watershed(img)
    assert count_segments(marker, ignore_background=True) < count_segments(raw)
    assert count_segments(raw) > 50  # classic over-segmentation


def test_marker_watershed_splits_touching_blobs() -> None:
    yy, xx = np.mgrid[0:60, 0:80]
    fg = ((xx - 25) ** 2 + (yy - 30) ** 2 < 15**2) | ((xx - 52) ** 2 + (yy - 30) ** 2 < 15**2)
    labels = marker_watershed(np.zeros((60, 80)), foreground=fg, min_distance=8)
    assert count_segments(labels, ignore_background=True) == 2


def test_felzenszwalb_2x3_graph_k5() -> None:
    # Intensity grid:  10 11 50
    #                  10 12 51
    grid = np.array([[10.0, 11.0, 50.0], [10.0, 12.0, 51.0]])
    idx = np.arange(6).reshape(2, 3)
    edges = []
    for r in range(2):
        for c in range(3):
            if c + 1 < 3:
                edges.append((idx[r, c], idx[r, c + 1], abs(grid[r, c] - grid[r, c + 1])))
            if r + 1 < 2:
                edges.append((idx[r, c], idx[r + 1, c], abs(grid[r, c] - grid[r + 1, c])))
    labels = felzenszwalb_graph(6, edges, k=5.0).reshape(2, 3)
    # Low-dissimilarity pixels merge ...
    assert labels[0, 0] == labels[1, 0] == labels[0, 1] == labels[1, 1]
    assert labels[0, 2] == labels[1, 2]
    # ... while the strong boundary (|11 - 50| = 39 >> MInt) is preserved.
    assert labels[0, 1] != labels[0, 2]
    assert len(np.unique(labels)) == 2
    assert threshold_tau(5, 5.0) == 1.0


def test_felzenszwalb_scratch_and_fast_on_step_image() -> None:
    img = np.zeros((24, 24, 3), dtype=np.uint8)
    img[:, 12:] = 220
    # sigma = 0: a blurred step would create legitimate thin "ramp" components.
    scratch = felzenszwalb_segmentation(img, k=100, sigma=0.0, min_size=5)
    fast = felzenszwalb_fast(img, scale=100, sigma=0.0, min_size=5)
    assert count_segments(scratch) == 2
    assert count_segments(fast) == 2


def test_kmeans_and_slic_shapes() -> None:
    img = IndustrialPartGenerator(64 * 2, seed=0).generate("pass_ok", 0).image[::2, ::2]
    km = kmeans_segmentation(img, k=3)
    km_xy = kmeans_segmentation(img, k=3, spatial=True)
    assert km.shape == img.shape[:2] and km_xy.shape == img.shape[:2]
    assert count_segments(km) == 3
    sp = slic_superpixels(img, n_segments=50)
    assert sp.shape == img.shape[:2] and 10 < count_segments(sp) <= 80


def test_roi_extractor_on_defect_and_clean_part() -> None:
    gen = IndustrialPartGenerator(256, seed=7)
    ref = gen.golden_reference()
    aligner = ReferenceAligner(ref)
    design = gen.design_feature_mask()
    defect = gen.generate("pit_corrosion", 2, misalign=True)
    al = aligner.align(defect.image)
    res = extract_rois(al.aligned, ref, design, al.valid_mask)
    assert res.crops_boxes, "corrosion must yield at least one ROI"
    assert 50.0 < res.token_savings_estimate < 100.0
    assert len(res.crops) == len(res.crops_boxes)
    clean = gen.golden_reference()
    res_clean = extract_rois(clean, ref, design)
    assert not res_clean.crops_boxes and res_clean.token_savings_estimate == 100.0
    assert estimate_image_tokens(256, 256) == 100

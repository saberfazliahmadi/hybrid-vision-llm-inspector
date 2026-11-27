"""Unit tests for the mathematical foundations of the classical CV gate."""

from __future__ import annotations

import math

import numpy as np
import pytest
from skimage.transform import integral_image as sk_integral_image

from vision_llm_inspector.classical_cv.features_sift import (
    detect_dog_keypoints,
    edge_response_ratio,
    evaluate_detector,
    hessian_2x2,
    is_edge_like,
    is_extremum_26,
)
from vision_llm_inspector.classical_cv.filters_edges import (
    PREWITT_X,
    SOBEL_X,
    benchmark_separable,
    canny,
    convolve2d,
    decompose_separable,
    effective_sigma,
    gaussian_kernel_1d,
    gaussian_kernel_2d,
    is_separable,
    matrix_rank,
    median_filter_3x3,
    non_maximum_suppression,
    quantize_orientation,
    separable_convolve,
    successive_smoothing_error,
)
from vision_llm_inspector.classical_cv.histograms_saliency import (
    DEFAULT_BIN_EDGES,
    box_sum,
    cumulative_histogram,
    expected_value,
    integral_image,
    l1_distance,
    l2_distance,
    normalized_histogram,
    region_sum,
    surround_center_saliency,
    to_grayscale,
)
from vision_llm_inspector.classical_cv.model_fitting import (
    fit_line_ransac,
    hough_line_peaks,
    hough_lines_accumulator,
    ransac_failure_probability,
    ransac_homography,
    ransac_min_iterations,
)
from vision_llm_inspector.data.industrial_generator import (
    IndustrialPartGenerator,
    apply_misalignment,
)


# ----------------------------------------------------------------------------- histograms
def test_default_bin_edges_are_fixed() -> None:
    assert DEFAULT_BIN_EDGES[0] == 0 and DEFAULT_BIN_EDGES[-1] == 255
    assert len(DEFAULT_BIN_EDGES) == 52  # 51 bins of width 5
    assert np.allclose(np.diff(DEFAULT_BIN_EDGES), 5.0)


def test_histogram_pdf_sums_to_one_and_expected_value() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(40, 50, 3), dtype=np.uint8)
    pdf = normalized_histogram(img)
    assert pdf.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.all(pdf >= 0)


def test_textbook_distribution_moments_cdf_and_l1() -> None:
    # Fair die: E[X] = 3.5, CDF = k/6.
    pdf = np.full(6, 1 / 6)
    values = np.arange(1, 7, dtype=np.float64)
    assert expected_value(pdf, values) == pytest.approx(3.5)
    assert np.allclose(cumulative_histogram(pdf), np.arange(1, 7) / 6)
    # L1 between two disjoint point masses is 2, L2 is sqrt(2).
    a, b = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    assert l1_distance(a, b) == pytest.approx(2.0)
    assert l2_distance(a, b) == pytest.approx(math.sqrt(2.0))
    assert l1_distance(np.array([0.5, 0.5]), np.array([0.25, 0.75])) == pytest.approx(0.5)


def test_histogram_bins_are_comparable_across_images() -> None:
    a = np.full((10, 10), 7, dtype=np.uint8)  # bin [5, 10)
    b = np.full((10, 10), 9, dtype=np.uint8)  # same bin
    assert l1_distance(normalized_histogram(a), normalized_histogram(b)) == 0.0
    c = np.full((10, 10), 255, dtype=np.uint8)
    assert normalized_histogram(c)[-1] == 1.0  # right edge is inclusive


def test_grayscale_average_prevents_uint8_overflow() -> None:
    img = np.full((2, 2, 3), 200, dtype=np.uint8)
    naive = (img[..., 0] + img[..., 1] + img[..., 2]) // 3  # wraps around in uint8
    assert naive[0, 0] != 200
    gray = to_grayscale(img)
    assert gray.dtype == np.float64
    assert np.all(gray == 200.0)


# ----------------------------------------------------------------------------- integral image
def test_integral_image_matches_skimage_and_bruteforce() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(23, 31)).astype(np.uint8)
    ii = integral_image(img)
    assert np.allclose(ii, sk_integral_image(img.astype(np.float64)))
    for _ in range(50):
        r0, r1 = sorted(rng.integers(0, 23, size=2))
        c0, c1 = sorted(rng.integers(0, 31, size=2))
        assert region_sum(ii, r0, c0, r1, c1) == pytest.approx(
            img[r0 : r1 + 1, c0 : c1 + 1].astype(np.float64).sum()
        )


def test_box_sum_and_saliency_detect_dark_pit() -> None:
    img = np.full((60, 60), 200.0)
    img[28:33, 28:33] = 40.0
    bs = box_sum(img, 3)
    assert bs[10, 10] == pytest.approx(9 * 200.0)
    sal = surround_center_saliency(img, ((3, 9), (5, 15)))
    assert sal.max() == pytest.approx(1.0)
    peak = np.unravel_index(np.argmax(sal), sal.shape)
    assert abs(peak[0] - 30) <= 2 and abs(peak[1] - 30) <= 2
    signed = surround_center_saliency(img, ((3, 9),), signed=True)
    assert signed[30, 30] > 0  # surround brighter than centre -> s - c > 0


# ----------------------------------------------------------------------------- separable filters
@pytest.mark.parametrize("kernel", [gaussian_kernel_2d(1.5), SOBEL_X, PREWITT_X])
def test_separable_outer_product_equivalence(kernel: np.ndarray) -> None:
    assert matrix_rank(kernel) == 1 and is_separable(kernel)
    v, h = decompose_separable(kernel)
    assert np.allclose(np.outer(v, h), kernel)
    rng = np.random.default_rng(2)
    img = rng.random((40, 45)) * 255
    assert np.allclose(convolve2d(img, kernel), separable_convolve(img, v, h), atol=1e-9)


def test_sobel_prewitt_explicit_factors() -> None:
    assert np.array_equal(SOBEL_X, np.outer([1, 2, 1], [-1, 0, 1]))
    assert np.array_equal(PREWITT_X, np.outer([1, 1, 1], [-1, 0, 1]))
    assert not is_separable(np.array([[1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(ValueError):
        decompose_separable(np.eye(3))


def test_separable_benchmark_reports_equivalence() -> None:
    img = np.random.default_rng(3).random((96, 96)) * 255
    res = benchmark_separable(img, gaussian_kernel_2d(3.0), repeats=2)
    assert res.max_abs_error < 1e-8
    assert res.theoretical_speedup == pytest.approx(res.kernel_size / 2)


def test_successive_gaussian_effective_sigma() -> None:
    assert effective_sigma(3.0, 4.0) == pytest.approx(5.0)
    img = np.random.default_rng(4).random((64, 64)) * 255
    assert successive_smoothing_error(img, 1.5, 2.0) < 1e-3
    g = gaussian_kernel_1d(2.0)
    assert g.sum() == pytest.approx(1.0)


def test_median_removes_salt_pepper_and_preserves_edge() -> None:
    img = np.zeros((20, 20))
    img[:, 10:] = 200.0
    noisy = img.copy()
    noisy[5, 3] = 255.0
    noisy[12, 15] = 0.0
    den = median_filter_3x3(noisy)
    assert den[5, 3] == 0.0 and den[12, 15] == 200.0
    assert np.array_equal(den[1:-1, 1:-1], img[1:-1, 1:-1])  # step edge kept exactly


# ----------------------------------------------------------------------------- Canny
def test_orientation_quantization_bins() -> None:
    angles = np.array([0.0, 10.0, 44.0, 46.0, 90.0, 135.0, 170.0, 180.0, -45.0, -90.0])
    assert quantize_orientation(angles).tolist() == [0, 0, 1, 1, 2, 3, 0, 0, 3, 2]


def test_nms_on_known_3x3_patch() -> None:
    mag = np.array([[1.0, 2.0, 1.0], [3.0, 5.0, 4.0], [1.0, 2.0, 1.0]])
    # Gradient along x (0 deg): compare with left (3) and right (4) -> centre kept.
    q0 = np.zeros((3, 3), dtype=int)
    assert non_maximum_suppression(mag, q0)[1, 1] == 5.0
    # Gradient along y (90 deg): centre 5 vs up/down 2 -> kept; left cell 3 vs 1/1 kept.
    q2 = np.full((3, 3), 2)
    assert non_maximum_suppression(mag, q2)[1, 1] == 5.0
    # Centre suppressed when a neighbour along the gradient is larger.
    mag2 = mag.copy()
    mag2[1, 2] = 9.0
    assert non_maximum_suppression(mag2, q0)[1, 1] == 0.0
    # ...but not when the larger neighbour lies *along the edge* (perpendicular to gradient).
    assert non_maximum_suppression(mag2, q2)[1, 1] == 5.0


def test_canny_detects_square_outline() -> None:
    img = np.zeros((40, 40))
    img[10:30, 10:30] = 255.0
    res = canny(img, sigma=1.0)
    assert res.edges[10:30, 8:12].any() and not res.edges[18:22, 18:22].any()
    assert res.edges.sum() < 4 * 20 * 3  # thin edges after NMS


# ----------------------------------------------------------------------------- SIFT
def test_26_neighbour_extremum() -> None:
    cube = np.zeros((3, 3, 3))
    cube[1, 1, 1] = 1.0
    assert is_extremum_26(cube)
    cube[0, 0, 0] = 1.0  # tie -> not a strict extremum
    assert not is_extremum_26(cube)
    cube = -np.ones((3, 3, 3))
    cube[1, 1, 1] = -5.0
    assert is_extremum_26(cube)
    cube[2, 1, 1] = -6.0  # neighbour in the next scale is lower
    assert not is_extremum_26(cube)


def test_hessian_edge_vs_corner_classification() -> None:
    # Blob-like: equal curvatures -> Tr^2/Det = 4 (minimum), accepted.
    corner = np.array([[-2.0, 0.0], [0.0, -2.0]])
    assert edge_response_ratio(corner) == pytest.approx(4.0)
    assert not is_edge_like(corner, r=10)
    # Edge-like: curvature ratio 50 > r = 10 -> rejected.
    edge = np.array([[-50.0, 0.0], [0.0, -1.0]])
    assert edge_response_ratio(edge) == pytest.approx(51.0**2 / 50.0)
    assert is_edge_like(edge, r=10)
    # Saddle (negative determinant) is always rejected.
    assert is_edge_like(np.array([[1.0, 0.0], [0.0, -1.0]]))
    # Finite-difference Hessian of a quadratic bowl.
    yy, xx = np.mgrid[-2:3, -2:3].astype(float)
    bowl = xx**2 + 3 * yy**2
    h = hessian_2x2(bowl, 2, 2)
    assert np.allclose(h, [[2.0, 0.0], [0.0, 6.0]])


def test_dog_detector_finds_blob_and_rejects_edges() -> None:
    img = np.full((64, 64), 128.0)
    yy, xx = np.mgrid[0:64, 0:64]
    img += 100 * np.exp(-((xx - 32) ** 2 + (yy - 32) ** 2) / (2 * 3.0**2))
    img[:, 50:] = 255.0  # a straight edge
    # Sensor noise breaks exact ties along the edge so candidates reach the Hessian test.
    img += np.random.default_rng(0).normal(0.0, 0.5, img.shape)
    det = detect_dog_keypoints(img, n_octaves=2, contrast_threshold=0.01)
    assert any(abs(k.x - 32) <= 3 and abs(k.y - 32) <= 3 for k in det.keypoints)
    assert det.n_rejected_edge > 0
    assert not any(48 <= k.x <= 52 and 10 < k.y < 54 for k in det.keypoints)


def test_detector_evaluation_with_known_homography() -> None:
    gen = IndustrialPartGenerator(256, seed=3)
    ref = gen.golden_reference()
    moved, h = apply_misalignment(ref, 8.0, (6.0, -4.0))
    ev = evaluate_detector(ref, moved, h)
    assert ev.n_correspondences > 0 and ev.n_matches > 0
    assert 0.0 <= ev.recall <= 1.0 and 0.0 <= ev.precision <= 1.0
    assert ev.one_minus_precision == pytest.approx(1.0 - ev.precision)
    assert ev.precision > 0.5


# ----------------------------------------------------------------------------- RANSAC
def test_ransac_min_iterations_formula() -> None:
    # eps = 0.5, m = 2, alpha = 0.01 -> ceil(ln 0.01 / ln 0.75) = 17
    assert ransac_min_iterations(0.5, 2, 0.01) == 17
    # eps = 0.5, m = 4 -> ceil(ln 0.01 / ln(15/16)) = 72
    assert ransac_min_iterations(0.5, 4, 0.01) == 72
    assert ransac_min_iterations(1.0, 4, 0.01) == 1
    for eps, m in [(0.3, 2), (0.6, 4), (0.8, 8)]:
        k = ransac_min_iterations(eps, m, 0.05)
        assert ransac_failure_probability(eps, m, k) <= 0.05
        assert ransac_failure_probability(eps, m, k - 1) > 0.05 or k == 1
    with pytest.raises(ValueError):
        ransac_min_iterations(0.0, 2)


def test_ransac_line_ignores_outliers() -> None:
    rng = np.random.default_rng(5)
    x = np.linspace(0, 100, 60)
    inliers = np.column_stack([x, 0.5 * x + 10 + rng.normal(0, 0.3, x.size)])
    outliers = rng.uniform(0, 100, size=(40, 2))
    res = fit_line_ransac(np.vstack([inliers, outliers]), threshold=1.5, rng=rng)
    assert res.inliers[:60].mean() > 0.9
    assert res.model.angle_deg == pytest.approx(math.degrees(math.atan(0.5)), abs=1.0)


def test_ransac_homography_recovers_transform() -> None:
    rng = np.random.default_rng(6)
    h_true = np.array([[0.98, -0.17, 12.0], [0.17, 0.98, -5.0], [1e-4, -5e-5, 1.0]])
    src = rng.uniform(0, 200, size=(80, 2))
    dst_h = np.hstack([src, np.ones((80, 1))]) @ h_true.T
    dst = dst_h[:, :2] / dst_h[:, 2:]
    dst[:20] = rng.uniform(0, 200, size=(20, 2))  # 25 % outliers
    h, mask = ransac_homography(src, dst, threshold=1.0, rng=rng)
    assert h is not None
    assert mask[20:].all() and mask[:20].sum() <= 2
    assert np.allclose(h / h[2, 2], h_true, atol=1e-3)


# ----------------------------------------------------------------------------- Hough
def test_hough_space_dimensions_and_hesse_normal_form() -> None:
    edges = np.zeros((50, 80), dtype=bool)
    edges[20, 5:75] = True  # horizontal line y = 20
    edges[5:45, 60] = True  # vertical line x = 60
    acc, thetas, rhos = hough_lines_accumulator(edges, theta_step_deg=1.0)
    diag = math.ceil(math.hypot(50, 80))
    assert acc.shape == (2 * diag + 1, 180)
    assert len(thetas) == 180 and thetas[0] == -90.0
    peaks = hough_line_peaks(acc, thetas, rhos, n_peaks=2, min_votes=20)
    found = {(round(p.theta_deg), round(p.rho)) for p in peaks}
    # Horizontal line: theta = -90 deg, rho = x cos + y sin = -20.
    assert (-90, -20) in found
    # Vertical line: theta = 0 deg, rho = x = 60.
    assert (0, 60) in found
    for p in peaks:
        t = math.radians(p.theta_deg)
        if p.theta_deg == 0:
            assert 60 * math.cos(t) + 10 * math.sin(t) == pytest.approx(p.rho)

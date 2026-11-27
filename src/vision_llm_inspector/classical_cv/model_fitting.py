"""Robust model fitting: RANSAC (lines, homographies) and Hough transforms.

* RANSAC iteration bound: ``k = ceil(ln(alpha) / ln(1 - eps^m))`` - the number of
  random minimal samples needed so the probability of never drawing an all-inlier
  sample is at most ``alpha``.
* Homography: normalised DLT + from-scratch RANSAC, used to register inspected parts
  to the golden reference from SIFT matches.
* Hough lines in Hesse normal form ``rho = x cos(theta) + y sin(theta)``.
* Hough circles with gradient-direction-guided voting (one vote per edge pixel and
  radius instead of a full circle of votes), plus an OpenCV wrapper.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from vision_llm_inspector.classical_cv.features_sift import (
    SiftFeatureExtractor,
    match_descriptors_ratio,
    project_points,
    to_uint8_gray,
)
from vision_llm_inspector.classical_cv.filters_edges import canny
from vision_llm_inspector.classical_cv.histograms_saliency import to_grayscale


# ----------------------------------------------------------------------------- RANSAC math
def ransac_min_iterations(inlier_ratio: float, sample_size: int, failure_prob: float = 0.01) -> int:
    """Minimum RANSAC iterations ``k = ceil(ln(alpha) / ln(1 - eps^m))``.

    Args:
        inlier_ratio: Inlier fraction ``eps`` in ``(0, 1]``.
        sample_size: Minimal sample size ``m`` (2 for lines, 4 for homographies).
        failure_prob: Target probability ``alpha`` of never sampling all inliers.

    Returns:
        Required number of iterations (>= 1).
    """
    if not 0.0 < inlier_ratio <= 1.0:
        raise ValueError("inlier_ratio must be in (0, 1]")
    if not 0.0 < failure_prob < 1.0:
        raise ValueError("failure_prob must be in (0, 1)")
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    p_good = inlier_ratio**sample_size
    if p_good >= 1.0:
        return 1
    return max(1, math.ceil(math.log(failure_prob) / math.log(1.0 - p_good)))


def ransac_failure_probability(inlier_ratio: float, sample_size: int, iterations: int) -> float:
    """Probability ``(1 - eps^m)^k`` that ``k`` samples all contain an outlier."""
    return float((1.0 - inlier_ratio**sample_size) ** iterations)


# ----------------------------------------------------------------------------- RANSAC line
@dataclass
class LineModel:
    """Line ``a x + b y + c = 0`` with ``a^2 + b^2 = 1``."""

    a: float
    b: float
    c: float

    def distance(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Perpendicular distance of ``(N, 2)`` points to the line."""
        pts = np.asarray(points, dtype=np.float64)
        return np.abs(self.a * pts[:, 0] + self.b * pts[:, 1] + self.c)

    @property
    def angle_deg(self) -> float:
        """Direction angle of the line in degrees, in ``[0, 180)``."""
        return float(np.mod(np.degrees(np.arctan2(self.a, -self.b)), 180.0))


@dataclass
class RansacLineResult:
    """Result of :func:`fit_line_ransac`."""

    model: LineModel
    inliers: NDArray[np.bool_]
    iterations: int


def _line_through(p: NDArray[np.float64], q: NDArray[np.float64]) -> LineModel | None:
    d = q - p
    norm = float(np.hypot(*d))
    if norm < 1e-12:
        return None
    a, b = -d[1] / norm, d[0] / norm
    return LineModel(a, b, -(a * p[0] + b * p[1]))


def _total_least_squares_line(points: NDArray[np.float64]) -> LineModel:
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid)
    a, b = vt[-1]
    return LineModel(float(a), float(b), float(-(a * centroid[0] + b * centroid[1])))


def fit_line_ransac(
    points: NDArray[np.float64],
    threshold: float = 1.0,
    max_iterations: int | None = None,
    expected_inlier_ratio: float = 0.5,
    failure_prob: float = 0.01,
    rng: np.random.Generator | None = None,
) -> RansacLineResult:
    """Fit a 2-D line with RANSAC, then refine on inliers by total least squares.

    Args:
        points: ``(N, 2)`` points, N >= 2.
        threshold: Inlier distance threshold in pixels.
        max_iterations: Fixed iteration count; defaults to :func:`ransac_min_iterations`.
        expected_inlier_ratio: ``eps`` used to derive the iteration count.
        failure_prob: ``alpha`` used to derive the iteration count.
        rng: Random generator.

    Returns:
        :class:`RansacLineResult`.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("need at least 2 points")
    gen = rng or np.random.default_rng(0)
    k = max_iterations or ransac_min_iterations(expected_inlier_ratio, 2, failure_prob)
    best_inliers = np.zeros(len(pts), dtype=bool)
    best_model: LineModel | None = None
    for _ in range(k):
        i, j = gen.choice(len(pts), size=2, replace=False)
        model = _line_through(pts[i], pts[j])
        if model is None:
            continue
        inliers = model.distance(pts) <= threshold
        if inliers.sum() > best_inliers.sum():
            best_inliers, best_model = inliers, model
    if best_model is None:
        raise RuntimeError("RANSAC failed: all sampled point pairs were degenerate")
    if best_inliers.sum() >= 2:
        best_model = _total_least_squares_line(pts[best_inliers])
        best_inliers = best_model.distance(pts) <= threshold
    return RansacLineResult(best_model, best_inliers, k)


# ----------------------------------------------------------------------------- homography
def _normalize_points(pts: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Hartley normalisation: zero mean, mean distance sqrt(2)."""
    centroid = pts.mean(axis=0)
    mean_dist = np.mean(np.linalg.norm(pts - centroid, axis=1))
    s = math.sqrt(2.0) / max(mean_dist, 1e-12)
    t = np.array([[s, 0, -s * centroid[0]], [0, s, -s * centroid[1]], [0, 0, 1]], dtype=np.float64)
    homog = np.hstack([pts, np.ones((len(pts), 1))]) @ t.T
    return homog[:, :2], t


def estimate_homography_dlt(
    src: NDArray[np.float64], dst: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Normalised Direct Linear Transform for ``dst ~ H src`` (N >= 4 correspondences)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4 or src.shape != dst.shape:
        raise ValueError("need >= 4 matching point pairs")
    s_n, t_s = _normalize_points(src)
    d_n, t_d = _normalize_points(dst)
    rows = []
    for (x, y), (u, v) in zip(s_n, d_n, strict=True):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h_n = vt[-1].reshape(3, 3)
    h = np.linalg.inv(t_d) @ h_n @ t_s
    return h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h


def is_plausible_rigid_homography(
    h: NDArray[np.float64], max_scale_dev: float = 0.2, max_perspective: float = 2e-3
) -> bool:
    """Geometric prior: a part on a fixture moves (nearly) rigidly.

    Rejects homographies whose linear part has singular values outside
    ``1 +- max_scale_dev``, that mirror the image, or that contain strong perspective.
    """
    if not np.all(np.isfinite(h)) or abs(h[2, 2]) < 1e-12:
        return False
    hn = h / h[2, 2]
    if np.abs(hn[2, :2]).max() > max_perspective:
        return False
    lin = hn[:2, :2]
    if np.linalg.det(lin) <= 0:
        return False
    sv = np.linalg.svd(lin, compute_uv=False)
    return bool(np.all(np.abs(sv - 1.0) <= max_scale_dev))


def ransac_homography(
    src: NDArray[np.float64],
    dst: NDArray[np.float64],
    threshold: float = 3.0,
    confidence: float = 0.995,
    max_iterations: int = 2000,
    rng: np.random.Generator | None = None,
    validator: Callable[[NDArray[np.float64]], bool] | None = None,
) -> tuple[NDArray[np.float64] | None, NDArray[np.bool_]]:
    """From-scratch RANSAC homography with adaptive iteration count.

    After every improvement, the remaining budget is updated with
    :func:`ransac_min_iterations` using the current inlier ratio.

    Args:
        src: ``(N, 2)`` source points.
        dst: ``(N, 2)`` destination points.
        threshold: Inlier reprojection threshold in pixels.
        confidence: ``1 - alpha`` used for the adaptive iteration bound.
        max_iterations: Hard iteration cap.
        rng: Random generator.
        validator: Optional prior rejecting implausible minimal-sample models.

    Returns:
        ``(H, inlier_mask)``; ``H`` is ``None`` when fewer than 4 inliers are found.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n = len(src)
    best = np.zeros(n, dtype=bool)
    if n < 4:
        return None, best
    gen = rng or np.random.default_rng(0)
    budget, it = max_iterations, 0
    while it < budget:
        it += 1
        idx = gen.choice(n, size=4, replace=False)
        try:
            h = estimate_homography_dlt(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(h)) or (validator is not None and not validator(h)):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            err = np.linalg.norm(project_points(src, h) - dst, axis=1)
        err = np.where(np.isfinite(err), err, np.inf)
        inliers = err <= threshold
        if inliers.sum() > best.sum():
            best = inliers
            eps = best.sum() / n
            budget = min(max_iterations, ransac_min_iterations(eps, 4, 1.0 - confidence))
    if best.sum() < 4:
        return None, best
    h = estimate_homography_dlt(src[best], dst[best])
    refined = np.linalg.norm(project_points(src, h) - dst, axis=1) <= threshold
    if validator is not None and not validator(h):
        return None, best
    return h, refined


@dataclass
class AlignmentResult:
    """Outcome of registering an inspected part to the golden reference."""

    aligned: NDArray[np.uint8]
    homography: NDArray[np.float64]
    n_matches: int
    n_inliers: int
    inlier_ratio: float
    rotation_deg: float
    translation_px: tuple[float, float]
    mean_reprojection_error: float
    success: bool
    valid_mask: NDArray[np.bool_] | None = None


class ReferenceAligner:
    """SIFT + RANSAC registration of parts to a fixed golden reference.

    The reference descriptors are computed once and cached.

    Args:
        reference: Golden reference image.
        ratio: Lowe ratio-test threshold.
        ransac_threshold: Inlier reprojection threshold in pixels.
        min_inliers: Minimum inliers to accept the alignment.
        backend: ``"custom"`` (from-scratch RANSAC) or ``"opencv"``.
    """

    def __init__(
        self,
        reference: NDArray[np.uint8],
        ratio: float = 0.8,
        ransac_threshold: float = 3.0,
        min_inliers: int = 8,
        backend: str = "custom",
    ) -> None:
        self.reference = reference
        self.ratio = ratio
        self.ransac_threshold = ransac_threshold
        self.min_inliers = min_inliers
        self.backend = backend
        self.extractor = SiftFeatureExtractor()
        self._ref_kp, self._ref_desc = self.extractor.detect_and_compute(reference)

    def align(self, image: NDArray[np.uint8], seed: int = 0) -> AlignmentResult:
        """Estimate the image->reference homography and warp the image."""
        h_img, w_img = self.reference.shape[:2]
        kp, desc = self.extractor.detect_and_compute(image)
        matches = match_descriptors_ratio(desc, self._ref_desc, self.ratio)
        identity = np.eye(3)
        if len(matches) < 4:
            return AlignmentResult(
                image.copy(), identity, len(matches), 0, 0.0, 0.0, (0.0, 0.0), float("inf"), False
            )
        src = np.array([kp[q].pt for q, _, _ in matches], dtype=np.float64)
        dst = np.array([self._ref_kp[t].pt for _, t, _ in matches], dtype=np.float64)
        if self.backend == "opencv":
            h, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_threshold)
            inliers = mask.ravel().astype(bool) if mask is not None else np.zeros(len(src), bool)
        else:
            h, inliers = ransac_homography(
                src,
                dst,
                self.ransac_threshold,
                rng=np.random.default_rng(seed),
                validator=is_plausible_rigid_homography,
            )
        n_in = int(inliers.sum())
        if h is None or n_in < self.min_inliers or not is_plausible_rigid_homography(h):
            return AlignmentResult(
                image.copy(),
                identity,
                len(matches),
                n_in,
                n_in / len(matches),
                0.0,
                (0.0, 0.0),
                float("inf"),
                False,
            )
        border = tuple(
            float(v)
            for v in np.median(
                image[:3, :3].reshape(-1, image.shape[-1] if image.ndim == 3 else 1), axis=0
            )
        )
        aligned = cv2.warpPerspective(
            image,
            h,
            (w_img, h_img),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border if image.ndim == 3 else border[0],
        )
        valid = cv2.warpPerspective(
            np.ones(image.shape[:2], dtype=np.uint8), h, (w_img, h_img), flags=cv2.INTER_NEAREST
        ).astype(bool)
        err = float(np.mean(np.linalg.norm(project_points(src[inliers], h) - dst[inliers], axis=1)))
        rotation = float(np.degrees(np.arctan2(h[1, 0], h[0, 0])))
        return AlignmentResult(
            aligned=aligned,
            homography=h,
            n_matches=len(matches),
            n_inliers=n_in,
            inlier_ratio=n_in / len(matches),
            rotation_deg=rotation,
            translation_px=(float(h[0, 2]), float(h[1, 2])),
            mean_reprojection_error=err,
            success=True,
            valid_mask=valid,
        )


def align_part_to_reference(
    image: NDArray[np.uint8], reference: NDArray[np.uint8], backend: str = "custom"
) -> AlignmentResult:
    """Convenience one-shot SIFT + RANSAC registration (see :class:`ReferenceAligner`)."""
    return ReferenceAligner(reference, backend=backend).align(image)


# ----------------------------------------------------------------------------- Hough lines
@dataclass(frozen=True)
class HoughLine:
    """A detected line in Hesse normal form."""

    rho: float
    theta_deg: float
    votes: int


def hough_lines_accumulator(
    edges: NDArray[np.bool_], theta_step_deg: float = 1.0, rho_step: float = 1.0
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Vote every edge pixel into ``(rho, theta)`` space: ``rho = x cos t + y sin t``.

    Returns:
        ``(accumulator, thetas_deg, rhos)``; accumulator has shape
        ``(n_rho, n_theta)`` with ``n_rho = 2 * ceil(diag / rho_step) + 1`` and
        ``theta in [-90, 90)``.
    """
    h, w = edges.shape
    diag = math.hypot(h, w)
    n_half = math.ceil(diag / rho_step)
    rhos = np.arange(-n_half, n_half + 1, dtype=np.float64) * rho_step
    thetas = np.arange(-90.0, 90.0, theta_step_deg)
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.int64)
    ys, xs = np.nonzero(edges)
    if len(xs) == 0:
        return acc, thetas, rhos
    t = np.deg2rad(thetas)
    rho = xs[:, None] * np.cos(t)[None, :] + ys[:, None] * np.sin(t)[None, :]
    r_idx = np.rint(rho / rho_step).astype(np.int64) + n_half
    t_idx = np.broadcast_to(np.arange(len(thetas)), r_idx.shape)
    np.add.at(acc, (r_idx.ravel(), t_idx.ravel()), 1)
    return acc, thetas, rhos


def hough_line_peaks(
    acc: NDArray[np.int64],
    thetas: NDArray[np.float64],
    rhos: NDArray[np.float64],
    n_peaks: int = 8,
    min_votes: int = 10,
    nms_rho: int = 6,
    nms_theta: int = 6,
) -> list[HoughLine]:
    """Greedy accumulator peak picking with rectangular non-maximum suppression."""
    work = acc.copy()
    peaks: list[HoughLine] = []
    n_t = len(thetas)
    for _ in range(n_peaks):
        r, t = np.unravel_index(int(np.argmax(work)), work.shape)
        votes = int(work[r, t])
        if votes < min_votes:
            break
        peaks.append(HoughLine(float(rhos[r]), float(thetas[t]), votes))
        r0, r1 = max(0, r - nms_rho), min(work.shape[0], r + nms_rho + 1)
        for dt in range(-nms_theta, nms_theta + 1):
            tt = (t + dt) % n_t
            work[r0:r1, tt] = 0
            # theta wraps with rho sign flip: (rho, -90) == (-rho, 90).
            if t + dt < 0 or t + dt >= n_t:
                rr = len(rhos) - 1 - r
                work[max(0, rr - nms_rho) : rr + nms_rho + 1, tt] = 0
    return peaks


# ----------------------------------------------------------------------------- Hough circles
@dataclass(frozen=True)
class HoughCircle:
    """A detected circle."""

    x: float
    y: float
    radius: float
    votes: float


def hough_circles_gradient(
    edges: NDArray[np.bool_],
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    radii: NDArray[np.float64],
    both_directions: bool = True,
) -> NDArray[np.float64]:
    """Gradient-guided circle voting.

    The gradient at a circle edge points along the radius, so each edge pixel votes
    only for centres ``p -/+ r * g/|g|`` (1-2 votes per radius instead of a full
    circle of ``~2 pi r`` votes).

    Returns:
        Accumulator of shape ``(len(radii), H, W)``.
    """
    h, w = edges.shape
    acc = np.zeros((len(radii), h, w), dtype=np.float64)
    ys, xs = np.nonzero(edges)
    if len(xs) == 0:
        return acc
    mag = np.hypot(gx[ys, xs], gy[ys, xs]) + 1e-12
    ux, uy = gx[ys, xs] / mag, gy[ys, xs] / mag
    signs = (-1.0, 1.0) if both_directions else (-1.0,)
    for ri, r in enumerate(radii):
        for sgn in signs:
            cx = np.rint(xs + sgn * r * ux).astype(np.int64)
            cy = np.rint(ys + sgn * r * uy).astype(np.int64)
            ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
            np.add.at(acc[ri], (cy[ok], cx[ok]), 1.0)
    return acc


def hough_circles_full(
    edges: NDArray[np.bool_], radii: NDArray[np.float64], n_angles: int = 90
) -> NDArray[np.float64]:
    """Classic (unguided) circle voting: every edge pixel votes on a full circle."""
    h, w = edges.shape
    acc = np.zeros((len(radii), h, w), dtype=np.float64)
    ys, xs = np.nonzero(edges)
    if len(xs) == 0:
        return acc
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    for ri, r in enumerate(radii):
        cx = np.rint(xs[:, None] + r * np.cos(angles)[None, :]).astype(np.int64).ravel()
        cy = np.rint(ys[:, None] + r * np.sin(angles)[None, :]).astype(np.int64).ravel()
        ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
        np.add.at(acc[ri], (cy[ok], cx[ok]), 1.0)
    return acc


def detect_circles_opencv(
    image: NDArray,
    min_radius: int,
    max_radius: int,
    min_dist: float = 20.0,
    param1: float = 120.0,
    param2: float = 14.0,
) -> list[HoughCircle]:
    """Wrapper around ``cv2.HoughCircles`` (HOUGH_GRADIENT)."""
    gray = cv2.GaussianBlur(to_uint8_gray(image), (5, 5), 1.2)
    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []
    return [HoughCircle(float(x), float(y), float(r), 0.0) for x, y, r in circles[0]]


# ----------------------------------------------------------------------------- verification
@dataclass
class HoleCheck:
    """Verification of a single expected mounting hole."""

    index: int
    expected_xy: tuple[float, float]
    detected_xy: tuple[float, float] | None
    detected_radius: float | None
    vote_ratio: float
    bore_contrast: float
    present: bool


@dataclass
class HoleVerification:
    """Result of verifying all expected mounting holes."""

    checks: list[HoleCheck] = field(default_factory=list)

    @property
    def n_found(self) -> int:
        """Number of holes verified present."""
        return sum(c.present for c in self.checks)

    @property
    def missing_indices(self) -> list[int]:
        """Indices of holes that failed verification."""
        return [c.index for c in self.checks if not c.present]

    @property
    def all_present(self) -> bool:
        """``True`` iff every expected hole was verified."""
        return bool(self.checks) and all(c.present for c in self.checks)


def verify_mounting_holes(
    image: NDArray,
    expected_centers: NDArray[np.float64],
    expected_radius: float,
    position_tolerance: float | None = None,
    radius_tolerance: float = 0.25,
    min_vote_ratio: float = 0.3,
    min_bore_contrast: float = 0.35,
) -> HoleVerification:
    """Verify the presence, centre and radius of each mounting hole on an aligned part.

    A hole passes if (a) the gradient-guided Hough accumulator has a peak within
    ``position_tolerance`` of the CAD centre for a radius within
    ``+-radius_tolerance`` of nominal with at least ``min_vote_ratio * 2 pi r``
    votes, and (b) the bore is darker than the surrounding plate (photometric check).

    Args:
        image: Aligned grayscale/RGB image.
        expected_centers: ``(4, 2)`` CAD hole centres.
        expected_radius: Nominal radius in pixels.
        position_tolerance: Max centre offset; defaults to ``0.5 * radius + 2``.
        radius_tolerance: Relative radius tolerance.
        min_vote_ratio: Minimum normalised Hough support.
        min_bore_contrast: Minimum ``(plate - bore) / plate`` intensity contrast.

    Returns:
        :class:`HoleVerification`.
    """
    gray = to_grayscale(image)
    tol = position_tolerance if position_tolerance is not None else 0.5 * expected_radius + 2.0
    result = canny(gray, sigma=1.0, low=0.1, high=0.25)
    radii = np.linspace(
        expected_radius * (1 - radius_tolerance), expected_radius * (1 + radius_tolerance), 9
    )
    acc = hough_circles_gradient(result.edges, result.gx, result.gy, radii)
    acc = ndimage.uniform_filter(acc, size=(1, 3, 3)) * 9.0  # tolerate 1-px quantisation
    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out = HoleVerification()
    for i, (cx, cy) in enumerate(np.asarray(expected_centers, dtype=np.float64)):
        window = (xx - cx) ** 2 + (yy - cy) ** 2 <= tol**2
        local = np.where(window[None], acc, -1.0)
        ri, py, px = np.unravel_index(int(np.argmax(local)), local.shape)
        votes = float(local[ri, py, px])
        r = float(radii[ri])
        ratio = votes / (2.0 * np.pi * r)
        bore = (xx - cx) ** 2 + (yy - cy) ** 2 <= (0.6 * expected_radius) ** 2
        ring = ((xx - cx) ** 2 + (yy - cy) ** 2 >= (1.6 * expected_radius) ** 2) & (
            (xx - cx) ** 2 + (yy - cy) ** 2 <= (2.3 * expected_radius) ** 2
        )
        plate = float(np.median(gray[ring]))
        contrast = (plate - float(np.mean(gray[bore]))) / max(plate, 1e-6)
        present = ratio >= min_vote_ratio and contrast >= min_bore_contrast
        out.checks.append(
            HoleCheck(
                index=i,
                expected_xy=(float(cx), float(cy)),
                detected_xy=(float(px), float(py)) if ratio >= min_vote_ratio else None,
                detected_radius=r if ratio >= min_vote_ratio else None,
                vote_ratio=float(ratio),
                bore_contrast=float(contrast),
                present=bool(present),
            )
        )
    return out


@dataclass
class BorderVerification:
    """Support of the four expected plate border lines."""

    lines: list[HoughLine]
    side_support: list[float]
    n_lines_matched: int
    intact: bool


def verify_plate_border(
    image: NDArray,
    plate_bounds: tuple[int, int],
    min_support: float = 0.88,
    band_px: int = 2,
    valid_mask: NDArray[np.bool_] | None = None,
) -> BorderVerification:
    """Verify the four milled plate edges with Hough lines and per-side edge support.

    Hough peaks are matched to the expected axis-aligned border lines
    (``theta ~ 0`` for vertical, ``theta ~ +-90`` for horizontal). Support is the
    fraction of the expected edge length that has a Canny edge within ``band_px``.
    When ``valid_mask`` is given (pixels actually observed by the camera after
    registration), support is measured only over the observed part of each side.
    """
    gray = to_grayscale(image)
    edges = canny(gray, sigma=1.0, low=0.1, high=0.25).edges
    acc, thetas, rhos = hough_lines_accumulator(edges)
    lines = hough_line_peaks(acc, thetas, rhos, n_peaks=12, min_votes=int(0.3 * gray.shape[0]))
    lo, hi = plate_bounds
    expected = [(0.0, lo), (0.0, hi), (-90.0, -lo), (-90.0, -hi)]
    matched = 0
    for theta_e, rho_e in expected:
        for ln in lines:
            t, r = ln.theta_deg, ln.rho
            if abs(t - theta_e) <= 3 and abs(r - rho_e) <= 3:
                matched += 1
                break
            if theta_e == -90.0 and abs(t - 90.0) <= 3 and abs(r + rho_e) <= 3:
                matched += 1
                break
    observed = (
        np.ones_like(edges)
        if valid_mask is None
        else ndimage.binary_erosion(valid_mask, iterations=band_px + 6)
    )
    band = max(4, int(round(0.025 * gray.shape[0])))
    margin = int(0.08 * (hi - lo))
    t_lo, t_hi = lo + margin, hi - margin
    ys, xs = np.nonzero(edges & observed)
    supports: list[float] = []
    # (expected position, True if the side is horizontal)
    for u_expected, horizontal in ((lo, True), (hi, True), (lo, False), (hi, False)):
        u, t = (ys, xs) if horizontal else (xs, ys)
        sel = (np.abs(u - u_expected) <= band) & (t >= t_lo) & (t <= t_hi)
        seen_line = (
            observed[u_expected, t_lo : t_hi + 1]
            if horizontal
            else observed[t_lo : t_hi + 1, u_expected]
        )
        n_seen = int(seen_line.sum())
        if n_seen < 0.25 * len(seen_line):
            supports.append(1.0)  # side mostly outside the field of view: cannot be judged
            continue
        pts = np.column_stack([t[sel], u[sel]]).astype(np.float64)
        if len(pts) < 10:
            supports.append(0.0)
            continue
        fit = fit_line_ransac(pts, threshold=1.0, max_iterations=200, rng=np.random.default_rng(0))
        if abs(np.sin(np.deg2rad(fit.model.angle_deg))) > np.sin(np.deg2rad(4.0)):
            supports.append(0.0)  # dominant structure is not parallel to the CAD edge
            continue
        covered = np.zeros(t_hi - t_lo + 1, dtype=bool)
        covered[np.rint(pts[fit.inliers, 0]).astype(int) - t_lo] = True
        covered = ndimage.binary_closing(covered, iterations=1)
        supports.append(float(covered[seen_line].mean()))
    return BorderVerification(lines, supports, matched, bool(min(supports) >= min_support))

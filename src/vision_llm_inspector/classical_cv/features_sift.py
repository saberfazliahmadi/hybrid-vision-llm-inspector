"""Scale-space DoG keypoint detection, OpenCV SIFT wrapper and detector evaluation.

The from-scratch detector reproduces the stability filtering stages of Lowe's SIFT:

1. Gaussian scale space per octave and Difference-of-Gaussians ``D = L(k sigma) - L(sigma)``.
2. 26-neighbour extremum test in the ``3 x 3 x 3`` (x, y, scale) neighbourhood.
3. Low-contrast rejection ``|D| < contrast_threshold``.
4. Edge-response rejection using the 2x2 Hessian of ``D``:
   reject if ``Det(H) <= 0`` or ``Trace(H)^2 / Det(H) > (r + 1)^2 / r``.

Descriptor extraction and matching use OpenCV's production SIFT implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from vision_llm_inspector.classical_cv.histograms_saliency import to_grayscale


# ----------------------------------------------------------------------------- math
def is_extremum_26(cube: NDArray[np.float64]) -> bool:
    """Return ``True`` if the centre of a ``3x3x3`` cube is a strict extremum.

    The centre must be strictly greater (or strictly smaller) than all 26 neighbours
    across the current, previous and next scale.
    """
    c = np.asarray(cube, dtype=np.float64)
    if c.shape != (3, 3, 3):
        raise ValueError("cube must have shape (3, 3, 3)")
    center = c[1, 1, 1]
    neighbours = np.delete(c.ravel(), 13)
    return bool(np.all(center > neighbours) or np.all(center < neighbours))


def hessian_2x2(dog: NDArray[np.float64], r: int, c: int) -> NDArray[np.float64]:
    """Finite-difference 2x2 spatial Hessian of a DoG slice at ``(r, c)``."""
    d = dog
    dxx = d[r, c + 1] + d[r, c - 1] - 2.0 * d[r, c]
    dyy = d[r + 1, c] + d[r - 1, c] - 2.0 * d[r, c]
    dxy = (d[r + 1, c + 1] - d[r + 1, c - 1] - d[r - 1, c + 1] + d[r - 1, c - 1]) / 4.0
    return np.array([[dxx, dxy], [dxy, dyy]], dtype=np.float64)


def edge_response_ratio(hessian: NDArray[np.float64]) -> float:
    """Return ``Trace(H)^2 / Det(H)`` (``inf`` when ``Det(H) <= 0``)."""
    h = np.asarray(hessian, dtype=np.float64)
    tr = h[0, 0] + h[1, 1]
    det = h[0, 0] * h[1, 1] - h[0, 1] * h[1, 0]
    if det <= 0:
        return float("inf")
    return float(tr * tr / det)


def is_edge_like(hessian: NDArray[np.float64], r: float = 10.0) -> bool:
    """Lowe's edge test: ``Trace^2/Det > (r+1)^2/r`` means one principal curvature dominates.

    Args:
        hessian: 2x2 Hessian.
        r: Maximum allowed ratio of principal curvatures (eigenvalue ratio).

    Returns:
        ``True`` for edge-like (unstable) points that must be rejected.
    """
    return edge_response_ratio(hessian) > (r + 1.0) ** 2 / r


# ----------------------------------------------------------------------------- detector
@dataclass(frozen=True)
class DoGKeypoint:
    """A stable scale-space extremum in original image coordinates."""

    x: float
    y: float
    octave: int
    scale_index: int
    sigma: float
    response: float


@dataclass
class DoGDetection:
    """Detector output plus per-stage rejection statistics."""

    keypoints: list[DoGKeypoint] = field(default_factory=list)
    n_candidates: int = 0
    n_rejected_contrast: int = 0
    n_rejected_edge: int = 0


def build_dog_pyramid(
    image: NDArray, n_octaves: int = 3, n_intervals: int = 3, sigma0: float = 1.6
) -> list[NDArray[np.float64]]:
    """Build DoG stacks, one ``(n_intervals + 2, H_o, W_o)`` array per octave.

    The image is normalised to ``[0, 1]``. Each octave uses ``n_intervals + 3``
    Gaussian levels with ``sigma_i = sigma0 * k^i``, ``k = 2^(1/n_intervals)``.
    """
    gray = to_grayscale(image) / 255.0
    k = 2.0 ** (1.0 / n_intervals)
    pyramid: list[NDArray[np.float64]] = []
    base = gray
    for _ in range(n_octaves):
        if min(base.shape) < 16:
            break
        levels = [ndimage.gaussian_filter(base, sigma0 * k**i) for i in range(n_intervals + 3)]
        pyramid.append(np.stack([levels[i + 1] - levels[i] for i in range(n_intervals + 2)]))
        base = levels[n_intervals][::2, ::2]
    return pyramid


def detect_dog_keypoints(
    image: NDArray,
    n_octaves: int = 3,
    n_intervals: int = 3,
    sigma0: float = 1.6,
    contrast_threshold: float = 0.02,
    edge_ratio: float = 10.0,
) -> DoGDetection:
    """Detect stable DoG keypoints with contrast and Hessian edge rejection.

    Args:
        image: Grayscale or RGB image (``uint8`` range).
        n_octaves: Number of octaves.
        n_intervals: Scales per octave ``s``.
        sigma0: Base blur.
        contrast_threshold: Minimum ``|D|`` (image normalised to ``[0, 1]``).
        edge_ratio: Curvature ratio ``r`` of the edge test.

    Returns:
        :class:`DoGDetection` with surviving keypoints and rejection counts.
    """
    result = DoGDetection()
    k = 2.0 ** (1.0 / n_intervals)
    for octave, dog in enumerate(build_dog_pyramid(image, n_octaves, n_intervals, sigma0)):
        maxf = ndimage.maximum_filter(dog, size=3, mode="nearest")
        minf = ndimage.minimum_filter(dog, size=3, mode="nearest")
        cand = (dog == maxf) | (dog == minf)
        cand[0] = cand[-1] = False
        cand[:, :1] = cand[:, -1:] = False
        cand[:, :, :1] = cand[:, :, -1:] = False
        for s, r, c in zip(*np.nonzero(cand), strict=True):
            cube = dog[s - 1 : s + 2, r - 1 : r + 2, c - 1 : c + 2]
            if not is_extremum_26(cube):
                continue
            result.n_candidates += 1
            value = dog[s, r, c]
            if abs(value) < contrast_threshold:
                result.n_rejected_contrast += 1
                continue
            if is_edge_like(hessian_2x2(dog[s], r, c), edge_ratio):
                result.n_rejected_edge += 1
                continue
            factor = 2.0**octave
            result.keypoints.append(
                DoGKeypoint(
                    x=float(c * factor),
                    y=float(r * factor),
                    octave=octave,
                    scale_index=int(s),
                    sigma=float(sigma0 * k**s * factor),
                    response=float(value),
                )
            )
    return result


# ----------------------------------------------------------------------------- OpenCV SIFT
def to_uint8_gray(image: NDArray) -> NDArray[np.uint8]:
    """Convert any image to ``uint8`` grayscale (``(R+G+B)/3`` in float64)."""
    return np.clip(np.rint(to_grayscale(image)), 0, 255).astype(np.uint8)


class SiftFeatureExtractor:
    """Thin wrapper around ``cv2.SIFT_create`` for 128-d descriptors.

    Args:
        n_features: Maximum keypoints (0 = unlimited).
        contrast_threshold: OpenCV contrast threshold.
        edge_threshold: OpenCV edge threshold ``r``.
    """

    def __init__(
        self, n_features: int = 0, contrast_threshold: float = 0.03, edge_threshold: float = 10.0
    ) -> None:
        self._sift = cv2.SIFT_create(
            nfeatures=n_features,
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
        )

    def detect_and_compute(
        self, image: NDArray, mask: NDArray[np.uint8] | None = None
    ) -> tuple[list[cv2.KeyPoint], NDArray[np.float32]]:
        """Return keypoints and an ``(N, 128)`` float32 descriptor matrix."""
        kps, desc = self._sift.detectAndCompute(to_uint8_gray(image), mask)
        if desc is None:
            return [], np.zeros((0, 128), dtype=np.float32)
        return list(kps), desc.astype(np.float32)

    def compute_dense(
        self, image: NDArray, step: int = 8, size: float = 12.0
    ) -> NDArray[np.float32]:
        """Compute SIFT descriptors on a dense grid (dense SIFT for BoVW)."""
        gray = to_uint8_gray(image)
        h, w = gray.shape
        half = int(size // 2)
        kps = [
            cv2.KeyPoint(float(x), float(y), size)
            for y in range(half, h - half, step)
            for x in range(half, w - half, step)
        ]
        _, desc = self._sift.compute(gray, kps)
        if desc is None:
            return np.zeros((0, 128), dtype=np.float32)
        return desc.astype(np.float32)


def match_descriptors_ratio(
    desc1: NDArray[np.float32], desc2: NDArray[np.float32], ratio: float = 0.75
) -> list[tuple[int, int, float]]:
    """Brute-force L2 matching with Lowe's ratio test ``d1 < ratio * d2``.

    Returns:
        List of ``(query_idx, train_idx, distance)`` tuples.
    """
    if len(desc1) == 0 or len(desc2) < 2:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches: list[tuple[int, int, float]] = []
    for pair in matcher.knnMatch(desc1, desc2, k=2):
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < ratio * second.distance:
            matches.append((best.queryIdx, best.trainIdx, float(best.distance)))
    return matches


def project_points(
    points: NDArray[np.float64], homography: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Apply a ``3x3`` homography to ``(N, 2)`` points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homog = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(homography, dtype=np.float64).T
    return homog[:, :2] / homog[:, 2:3]


@dataclass(frozen=True)
class DetectorEvaluation:
    """Matching quality against a known ground-truth homography."""

    n_keypoints_1: int
    n_keypoints_2: int
    n_correspondences: int
    n_matches: int
    n_correct_matches: int
    recall: float
    precision: float
    one_minus_precision: float


def evaluate_detector(
    image1: NDArray,
    image2: NDArray,
    homography_1_to_2: NDArray[np.float64],
    extractor: SiftFeatureExtractor | None = None,
    pixel_tolerance: float = 3.0,
    ratio: float = 0.75,
) -> DetectorEvaluation:
    """Evaluate detector + descriptor on an image pair with known geometry.

    * ``#correspondences``: keypoints in image 1 whose GT projection lands within
      ``pixel_tolerance`` of some keypoint in image 2 (matches that *could* be found).
    * ``recall = #correct_matches / #correspondences``
    * ``precision = #correct_matches / #matches``

    Args:
        image1: Reference image.
        image2: Transformed image.
        homography_1_to_2: Ground-truth mapping from image 1 to image 2 coordinates.
        extractor: SIFT extractor (default settings if ``None``).
        pixel_tolerance: Max reprojection error for a match to count as correct.
        ratio: Lowe ratio threshold.

    Returns:
        :class:`DetectorEvaluation`.
    """
    ext = extractor or SiftFeatureExtractor()
    kp1, d1 = ext.detect_and_compute(image1)
    kp2, d2 = ext.detect_and_compute(image2)
    if not kp1 or not kp2:
        return DetectorEvaluation(len(kp1), len(kp2), 0, 0, 0, 0.0, 0.0, 1.0)
    p1 = np.array([k.pt for k in kp1], dtype=np.float64)
    p2 = np.array([k.pt for k in kp2], dtype=np.float64)
    proj = project_points(p1, homography_1_to_2)
    dists = np.linalg.norm(proj[:, None, :] - p2[None, :, :], axis=2)
    n_corr = int(np.sum(dists.min(axis=1) <= pixel_tolerance))
    matches = match_descriptors_ratio(d1, d2, ratio)
    n_correct = sum(1 for qi, ti, _ in matches if dists[qi, ti] <= pixel_tolerance)
    recall = n_correct / n_corr if n_corr else 0.0
    precision = n_correct / len(matches) if matches else 0.0
    return DetectorEvaluation(
        n_keypoints_1=len(kp1),
        n_keypoints_2=len(kp2),
        n_correspondences=n_corr,
        n_matches=len(matches),
        n_correct_matches=n_correct,
        recall=float(recall),
        precision=float(precision),
        one_minus_precision=float(1.0 - precision),
    )

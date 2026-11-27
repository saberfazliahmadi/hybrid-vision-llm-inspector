"""Linear and non-linear filtering plus a from-scratch Canny edge detector.

Highlights:

* Rank-1 kernels (Gaussian, Sobel, Prewitt) are decomposed into a vertical and a
  horizontal 1-D filter via SVD; separable filtering costs ``2K`` instead of ``K^2``
  multiplications per pixel.
* Successive Gaussian smoothing composes as ``sigma_3 = sqrt(sigma_1^2 + sigma_2^2)``.
* Difference-of-Gaussians ``(I * G1) - (I * G2)`` for multi-scale pit/blob detection.
* A textbook Canny detector: smoothing -> Sobel gradients -> 4-bin orientation
  quantisation -> non-maximum suppression -> hysteresis.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from vision_llm_inspector.classical_cv.histograms_saliency import to_grayscale

SOBEL_SMOOTH: NDArray[np.float64] = np.array([1.0, 2.0, 1.0])
PREWITT_SMOOTH: NDArray[np.float64] = np.array([1.0, 1.0, 1.0])
CENTRAL_DIFF: NDArray[np.float64] = np.array([-1.0, 0.0, 1.0])
#: Sobel x-derivative kernel = outer([1, 2, 1], [-1, 0, 1]).
SOBEL_X: NDArray[np.float64] = np.outer(SOBEL_SMOOTH, CENTRAL_DIFF)
SOBEL_Y: NDArray[np.float64] = SOBEL_X.T.copy()
#: Prewitt x-derivative kernel = outer([1, 1, 1], [-1, 0, 1]).
PREWITT_X: NDArray[np.float64] = np.outer(PREWITT_SMOOTH, CENTRAL_DIFF)
PREWITT_Y: NDArray[np.float64] = PREWITT_X.T.copy()


# ----------------------------------------------------------------------------- kernels
def gaussian_kernel_1d(sigma: float, radius: int | None = None) -> NDArray[np.float64]:
    """Sampled, normalised 1-D Gaussian ``g(x) ~ exp(-x^2 / (2 sigma^2))``.

    Args:
        sigma: Standard deviation in pixels (> 0).
        radius: Half width; defaults to ``ceil(4 sigma)``.

    Returns:
        Kernel of length ``2 * radius + 1`` summing to 1.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    r = int(np.ceil(4.0 * sigma)) if radius is None else int(radius)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x**2) / (2.0 * sigma**2))
    return k / k.sum()


def gaussian_kernel_2d(sigma: float, radius: int | None = None) -> NDArray[np.float64]:
    """2-D Gaussian as the outer product of two 1-D Gaussians (rank 1 by construction)."""
    g = gaussian_kernel_1d(sigma, radius)
    return np.outer(g, g)


def matrix_rank(kernel: NDArray[np.float64], tol: float = 1e-10) -> int:
    """Numerical rank of a 2-D kernel via singular values."""
    s = np.linalg.svd(np.asarray(kernel, dtype=np.float64), compute_uv=False)
    return int(np.sum(s > tol * max(s[0], 1e-300)))


def is_separable(kernel: NDArray[np.float64], tol: float = 1e-10) -> bool:
    """A 2-D kernel is separable iff it has rank 1."""
    return matrix_rank(kernel, tol) == 1


def decompose_separable(
    kernel: NDArray[np.float64], tol: float = 1e-10
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Factor a rank-1 kernel ``K = v h^T`` into vertical ``v`` and horizontal ``h``.

    Uses the dominant singular triplet: ``K = s0 u0 v0^T`` -> ``v = sqrt(s0) u0``,
    ``h = sqrt(s0) v0``.

    Raises:
        ValueError: If the kernel is not rank 1.
    """
    k = np.asarray(kernel, dtype=np.float64)
    if not is_separable(k, tol):
        raise ValueError("kernel is not rank-1 and cannot be separated")
    u, s, vt = np.linalg.svd(k)
    scale = np.sqrt(s[0])
    vertical, horizontal = u[:, 0] * scale, vt[0] * scale
    # Make the sign convention deterministic (largest-magnitude vertical tap positive).
    if vertical[np.argmax(np.abs(vertical))] < 0:
        vertical, horizontal = -vertical, -horizontal
    return vertical, horizontal


# ----------------------------------------------------------------------------- filtering
def convolve2d(
    image: NDArray, kernel: NDArray[np.float64], mode: str = "reflect"
) -> NDArray[np.float64]:
    """Full 2-D convolution (true convolution, kernel flipped) in ``float64``."""
    return ndimage.convolve(to_grayscale(image), np.asarray(kernel, dtype=np.float64), mode=mode)


def separable_convolve(
    image: NDArray,
    vertical: NDArray[np.float64],
    horizontal: NDArray[np.float64],
    mode: str = "reflect",
) -> NDArray[np.float64]:
    """Convolve with ``outer(vertical, horizontal)`` as two 1-D passes (rows then cols)."""
    img = to_grayscale(image)
    tmp = ndimage.convolve1d(img, np.asarray(horizontal, dtype=np.float64), axis=1, mode=mode)
    return ndimage.convolve1d(tmp, np.asarray(vertical, dtype=np.float64), axis=0, mode=mode)


@dataclass(frozen=True)
class SeparableBenchmark:
    """Timing comparison of 2-D versus separable convolution."""

    kernel_size: int
    time_2d_ms: float
    time_separable_ms: float
    speedup: float
    theoretical_speedup: float
    max_abs_error: float


def benchmark_separable(
    image: NDArray, kernel: NDArray[np.float64], repeats: int = 5
) -> SeparableBenchmark:
    """Verify equivalence and measure speedup of separable vs. direct 2-D filtering.

    Args:
        image: Input image.
        kernel: Rank-1 square kernel of size ``K``.
        repeats: Timing repetitions (best-of).

    Returns:
        :class:`SeparableBenchmark` with measured times and ``K^2 / 2K`` theory.
    """
    vertical, horizontal = decompose_separable(kernel)
    gray = to_grayscale(image)
    best_2d, best_sep = np.inf, np.inf
    out_2d = out_sep = gray
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        out_2d = convolve2d(gray, kernel)
        best_2d = min(best_2d, time.perf_counter() - t0)
        t0 = time.perf_counter()
        out_sep = separable_convolve(gray, vertical, horizontal)
        best_sep = min(best_sep, time.perf_counter() - t0)
    k = kernel.shape[0]
    return SeparableBenchmark(
        kernel_size=k,
        time_2d_ms=best_2d * 1e3,
        time_separable_ms=best_sep * 1e3,
        speedup=best_2d / max(best_sep, 1e-12),
        theoretical_speedup=(k * k) / (2.0 * k),
        max_abs_error=float(np.max(np.abs(out_2d - out_sep))),
    )


def gaussian_smooth(image: NDArray, sigma: float) -> NDArray[np.float64]:
    """Separable Gaussian smoothing with the from-scratch 1-D kernel."""
    g = gaussian_kernel_1d(sigma)
    return separable_convolve(image, g, g)


def effective_sigma(sigma1: float, sigma2: float) -> float:
    """Effective width of two successive Gaussian blurs: ``sqrt(sigma1^2 + sigma2^2)``."""
    return float(np.hypot(sigma1, sigma2))


def successive_smoothing_error(image: NDArray, sigma1: float, sigma2: float) -> float:
    """Max abs difference between ``G(s2) * (G(s1) * I)`` and ``G(sqrt(s1^2+s2^2)) * I``.

    Uses wide kernels (radius ``6 sigma``) and periodic boundaries so truncation and
    border effects do not mask the analytic identity.
    """
    img = to_grayscale(image)

    def blur(x: NDArray[np.float64], s: float) -> NDArray[np.float64]:
        g = gaussian_kernel_1d(s, radius=int(np.ceil(6 * s)))
        return separable_convolve(x, g, g, mode="wrap")

    twice = blur(blur(img, sigma1), sigma2)
    once = blur(img, effective_sigma(sigma1, sigma2))
    return float(np.max(np.abs(twice - once)))


def difference_of_gaussians(image: NDArray, sigma1: float, sigma2: float) -> NDArray[np.float64]:
    """Band-pass DoG response ``(I * G_sigma1) - (I * G_sigma2)`` with ``sigma1 < sigma2``.

    Dark pits on bright metal produce strong *negative* responses.
    """
    if sigma1 >= sigma2:
        raise ValueError("sigma1 must be smaller than sigma2")
    return gaussian_smooth(image, sigma1) - gaussian_smooth(image, sigma2)


def _shifted_stack(
    image: NDArray[np.float64], size: int, pad_mode: str, pad_value: float
) -> NDArray[np.float64]:
    """Stack all ``size x size`` neighbourhood shifts into shape ``(size^2, H, W)``."""
    half = size // 2
    if pad_mode == "constant":
        padded = np.pad(image, half, mode="constant", constant_values=pad_value)
    else:
        padded = np.pad(image, half, mode=pad_mode)
    h, w = image.shape
    return np.stack(
        [padded[dy : dy + h, dx : dx + w] for dy in range(size) for dx in range(size)], axis=0
    )


def median_filter_3x3(image: NDArray) -> NDArray[np.float64]:
    """Custom zero-padded 3x3 median filter.

    Removes isolated salt-and-pepper outliers while preserving step edges (the median
    of a neighbourhood straddling an edge is always one of the two plateau values).
    """
    gray = to_grayscale(image)
    return np.median(_shifted_stack(gray, 3, "constant", 0.0), axis=0)


def max_filter(image: NDArray, size: int = 3, pad_mode: str = "edge") -> NDArray[np.float64]:
    """Rank filter returning the neighbourhood maximum (grey dilation)."""
    return np.max(_shifted_stack(to_grayscale(image), size, pad_mode, 0.0), axis=0)


def min_filter(image: NDArray, size: int = 3, pad_mode: str = "edge") -> NDArray[np.float64]:
    """Rank filter returning the neighbourhood minimum (grey erosion)."""
    return np.min(_shifted_stack(to_grayscale(image), size, pad_mode, 0.0), axis=0)


def denoise_rgb_median(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Apply the custom 3x3 median per channel and return ``uint8`` (edge-padded border)."""
    img = np.asarray(image)
    channels = [img] if img.ndim == 2 else [img[..., c] for c in range(img.shape[2])]
    out = []
    for ch in channels:
        stack = _shifted_stack(ch.astype(np.float64), 3, "edge", 0.0)
        out.append(np.median(stack, axis=0))
    res = out[0] if img.ndim == 2 else np.stack(out, axis=-1)
    return np.clip(np.rint(res), 0, 255).astype(np.uint8)


def estimate_salt_pepper_fraction(image: NDArray) -> float:
    """Estimate the fraction of impulse-noise pixels (saturated outliers vs. 3x3 median)."""
    gray = to_grayscale(image)
    med = median_filter_3x3(gray)
    impulses = ((gray <= 2) | (gray >= 253)) & (np.abs(gray - med) > 60)
    return float(impulses.mean())


# ----------------------------------------------------------------------------- Canny
@dataclass
class CannyResult:
    """All intermediate stages of the custom Canny detector."""

    smoothed: NDArray[np.float64]
    gx: NDArray[np.float64]
    gy: NDArray[np.float64]
    magnitude: NDArray[np.float64]
    orientation_deg: NDArray[np.float64]
    quantized: NDArray[np.int_]
    suppressed: NDArray[np.float64]
    edges: NDArray[np.bool_]
    low_threshold: float
    high_threshold: float


def sobel_gradients(image: NDArray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Horizontal and vertical Sobel derivatives ``(G_x, G_y)`` (y axis points down).

    ``scipy.ndimage.correlate`` is used so the kernel is *not* flipped and ``G_x > 0``
    for intensity increasing to the right.
    """
    gray = to_grayscale(image)
    gx = ndimage.correlate(gray, SOBEL_X, mode="nearest")
    gy = ndimage.correlate(gray, SOBEL_Y, mode="nearest")
    return gx, gy


def quantize_orientation(angle_deg: NDArray[np.float64]) -> NDArray[np.int_]:
    """Quantise gradient orientations into 4 bins: 0 -> 0, 1 -> 45, 2 -> 90, 3 -> 135 deg.

    Orientation is taken modulo 180 deg (a gradient and its opposite share an edge).
    """
    a = np.mod(np.asarray(angle_deg, dtype=np.float64), 180.0)
    return (np.floor((a + 22.5) / 45.0).astype(np.int_)) % 4


# Neighbour offsets (dy, dx) *along the gradient direction* for each orientation bin.
_NMS_OFFSETS: dict[int, tuple[int, int]] = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}


def non_maximum_suppression(
    magnitude: NDArray[np.float64], quantized: NDArray[np.int_]
) -> NDArray[np.float64]:
    """Thin edges by keeping only local maxima *along the gradient direction*.

    The gradient is normal (perpendicular) to the edge, so each pixel is compared to
    its two neighbours across the edge. Ties keep the pixel (``>=``).

    Args:
        magnitude: Gradient magnitude.
        quantized: Orientation bins from :func:`quantize_orientation`.

    Returns:
        Magnitude with non-maxima set to zero.
    """
    mag = np.asarray(magnitude, dtype=np.float64)
    padded = np.pad(mag, 1, mode="constant")
    h, w = mag.shape
    out = np.zeros_like(mag)
    for b, (dy, dx) in _NMS_OFFSETS.items():
        sel = quantized == b
        fwd = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        bwd = padded[1 - dy : 1 - dy + h, 1 - dx : 1 - dx + w]
        keep = sel & (mag >= fwd) & (mag >= bwd)
        out[keep] = mag[keep]
    return out


def hysteresis_threshold(
    suppressed: NDArray[np.float64], low: float, high: float
) -> NDArray[np.bool_]:
    """Keep strong edges (``>= high``) and weak edges (``>= low``) 8-connected to them."""
    if low > high:
        raise ValueError("low threshold must not exceed high threshold")
    weak = suppressed >= low
    strong = suppressed >= high
    labels, n = ndimage.label(weak, structure=np.ones((3, 3), dtype=bool))
    if n == 0:
        return np.zeros_like(weak)
    keep = np.zeros(n + 1, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels]


def canny(
    image: NDArray,
    sigma: float = 1.4,
    low: float = 0.08,
    high: float = 0.2,
    relative: bool = True,
) -> CannyResult:
    """From-scratch Canny edge detector.

    Args:
        image: Grayscale or RGB image.
        sigma: Gaussian pre-smoothing sigma.
        low: Weak threshold (fraction of max magnitude if ``relative``).
        high: Strong threshold (fraction of max magnitude if ``relative``).
        relative: Interpret thresholds relative to the maximum suppressed magnitude.

    Returns:
        :class:`CannyResult` with every intermediate stage.
    """
    smoothed = gaussian_smooth(image, sigma) if sigma > 0 else to_grayscale(image)
    gx, gy = sobel_gradients(smoothed)
    magnitude = np.hypot(gx, gy)
    orientation = np.degrees(np.arctan2(gy, gx))
    quantized = quantize_orientation(orientation)
    suppressed = non_maximum_suppression(magnitude, quantized)
    peak = float(suppressed.max()) if suppressed.size else 0.0
    lo_t, hi_t = (low * peak, high * peak) if relative else (low, high)
    edges = (
        hysteresis_threshold(suppressed, lo_t, hi_t)
        if peak > 0
        else np.zeros_like(suppressed, bool)
    )
    return CannyResult(
        smoothed=smoothed,
        gx=gx,
        gy=gy,
        magnitude=magnitude,
        orientation_deg=orientation,
        quantized=quantized,
        suppressed=suppressed,
        edges=edges,
        low_threshold=lo_t,
        high_threshold=hi_t,
    )

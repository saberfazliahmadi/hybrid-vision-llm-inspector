"""Fixed-bin histograms, drift distances, integral images and surround-centre saliency.

Histograms always use *explicit, fixed* bin edges so that two histograms computed on
different images are strictly comparable bin-by-bin. The default edges are
``[0, 5, 10, ..., 255]`` (51 bins, the last bin closed on the right).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

DEFAULT_BIN_EDGES: NDArray[np.float64] = np.arange(0.0, 256.0, 5.0)
DEFAULT_SALIENCY_PAIRS: tuple[tuple[int, int], ...] = ((3, 7), (11, 21), (31, 51))


def to_grayscale(image: NDArray) -> NDArray[np.float64]:
    """Convert to a ``float64`` grayscale image using ``(R + G + B) / 3``.

    The cast to ``float64`` happens *before* the sum: summing three ``uint8`` channels
    directly would overflow (e.g. ``200 + 200 + 200 = 600 -> 88`` in ``uint8``).

    Args:
        image: ``(H, W)`` or ``(H, W, 3)`` array of any numeric dtype.

    Returns:
        ``(H, W)`` ``float64`` image in the input's intensity units.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float64)
        return (rgb[..., 0] + rgb[..., 1] + rgb[..., 2]) / 3.0
    raise ValueError(f"expected (H, W) or (H, W, 3) image, got shape {arr.shape}")


def fixed_bin_edges(n_bins: int, lo: float = 0.0, hi: float = 255.0) -> NDArray[np.float64]:
    """Return ``n_bins + 1`` equally spaced, fixed bin edges spanning ``[lo, hi]``."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    return np.linspace(lo, hi, n_bins + 1, dtype=np.float64)


def normalized_histogram(
    image: NDArray, bin_edges: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Compute the normalised grayscale histogram, i.e. the empirical PDF ``p(x)``.

    Args:
        image: Grayscale or RGB image.
        bin_edges: Fixed bin edges; defaults to :data:`DEFAULT_BIN_EDGES`.

    Returns:
        PDF over bins that sums to exactly 1 (for non-empty input).
    """
    edges = DEFAULT_BIN_EDGES if bin_edges is None else np.asarray(bin_edges, dtype=np.float64)
    gray = to_grayscale(image)
    counts, _ = np.histogram(gray.ravel(), bins=edges)
    total = counts.sum()
    if total == 0:
        return np.zeros(len(edges) - 1, dtype=np.float64)
    return counts.astype(np.float64) / float(total)


def bin_centers(bin_edges: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the midpoints of consecutive bin edges."""
    edges = np.asarray(bin_edges, dtype=np.float64)
    return 0.5 * (edges[:-1] + edges[1:])


def expected_value(pdf: NDArray[np.float64], values: NDArray[np.float64]) -> float:
    """Compute ``E[X] = sum_x x * p(x)`` for a discrete distribution.

    Args:
        pdf: Probabilities ``p(x)`` (should sum to 1).
        values: Value ``x`` associated with each bin (e.g. bin centres).

    Returns:
        Expected value.
    """
    p = np.asarray(pdf, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if p.shape != v.shape:
        raise ValueError("pdf and values must have the same shape")
    return float(np.sum(v * p))


def cumulative_histogram(pdf: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the cumulative distribution ``P(x) = sum_{x' <= x} p(x')``."""
    return np.cumsum(np.asarray(pdf, dtype=np.float64))


def l1_distance(h1: NDArray[np.float64], h2: NDArray[np.float64]) -> float:
    """Manhattan distance ``sum |h1 - h2|`` (in ``[0, 2]`` for two PDFs)."""
    a, b = np.asarray(h1, dtype=np.float64), np.asarray(h2, dtype=np.float64)
    return float(np.sum(np.abs(a - b)))


def l2_distance(h1: NDArray[np.float64], h2: NDArray[np.float64]) -> float:
    """Euclidean distance ``sqrt(sum (h1 - h2)^2)``."""
    a, b = np.asarray(h1, dtype=np.float64), np.asarray(h2, dtype=np.float64)
    return float(np.sqrt(np.sum((a - b) ** 2)))


def integral_image(image: NDArray) -> NDArray[np.float64]:
    """Compute the summed-area table from scratch with two cumulative sums.

    ``ii[r, c] = sum_{r' <= r, c' <= c} I[r', c']`` - identical to
    :func:`skimage.transform.integral_image`.

    Args:
        image: 2-D array (cast to ``float64`` first to avoid overflow).

    Returns:
        ``float64`` integral image of the same shape.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("integral_image expects a 2-D array")
    return img.cumsum(axis=0).cumsum(axis=1)


def region_sum(ii: NDArray[np.float64], r0: int, c0: int, r1: int, c1: int) -> float:
    """Sum of the inclusive rectangle ``[r0..r1] x [c0..c1]`` in O(1) via 4 lookups.

    ``S = ii[r1, c1] - ii[r0-1, c1] - ii[r1, c0-1] + ii[r0-1, c0-1]``
    """
    total = ii[r1, c1]
    if r0 > 0:
        total -= ii[r0 - 1, c1]
    if c0 > 0:
        total -= ii[r1, c0 - 1]
    if r0 > 0 and c0 > 0:
        total += ii[r0 - 1, c0 - 1]
    return float(total)


def box_sum(image: NDArray, window: int) -> NDArray[np.float64]:
    """Dense sum over a ``window x window`` box centred at each pixel (edge padded).

    Uses a zero-led integral image so every pixel costs four lookups regardless of
    window size.

    Args:
        image: 2-D image.
        window: Odd window size.

    Returns:
        Array of box sums with the same shape as ``image``.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd integer")
    img = np.asarray(image, dtype=np.float64)
    half = window // 2
    padded = np.pad(img, half + 1, mode="edge")
    ii = integral_image(padded)
    h, w = img.shape
    # Box rows/cols [r - half, r + half] in padded coords are shifted by (half + 1).
    r1 = np.arange(h) + 2 * half + 1
    r0 = np.arange(h)
    c1 = np.arange(w) + 2 * half + 1
    c0 = np.arange(w)
    return ii[np.ix_(r1, c1)] - ii[np.ix_(r0, c1)] - ii[np.ix_(r1, c0)] + ii[np.ix_(r0, c0)]


def surround_center_saliency(
    image: NDArray,
    pairs: Sequence[tuple[int, int]] = DEFAULT_SALIENCY_PAIRS,
    signed: bool = False,
) -> NDArray[np.float64]:
    """Multi-scale surround-centre contrast saliency ``s - c`` via integral images.

    For each ``(center, surround)`` window pair, ``c`` is the mean intensity of the
    centre box and ``s`` the mean of the surrounding annulus (surround box minus
    centre box). Dark pits on bright metal give ``s - c > 0``.

    Args:
        image: Grayscale or RGB image.
        pairs: ``(center_window, surround_window)`` odd sizes with ``center < surround``.
        signed: Return the raw signed sum instead of the normalised magnitude.

    Returns:
        Saliency map; when ``signed`` is ``False`` it is ``|s - c|`` averaged over
        scales and min-max normalised to ``[0, 1]``.
    """
    gray = to_grayscale(image)
    acc = np.zeros_like(gray)
    for center, surround in pairs:
        if center >= surround:
            raise ValueError("center window must be smaller than surround window")
        c_sum = box_sum(gray, center)
        s_sum = box_sum(gray, surround)
        c_mean = c_sum / center**2
        s_mean = (s_sum - c_sum) / (surround**2 - center**2)
        diff = s_mean - c_mean
        acc += diff if signed else np.abs(diff)
    acc /= max(len(pairs), 1)
    if signed:
        return acc
    rng = acc.max() - acc.min()
    return (acc - acc.min()) / rng if rng > 0 else np.zeros_like(acc)

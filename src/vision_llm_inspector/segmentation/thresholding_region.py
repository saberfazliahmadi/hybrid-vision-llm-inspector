"""Global thresholding (iterative, Otsu) and seeded region growing."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from vision_llm_inspector.classical_cv.histograms_saliency import to_grayscale


def iterative_global_threshold(image: NDArray, tol: float = 0.5, max_iter: int = 100) -> float:
    """Basic iterative (Ridler-Calvard / isodata) global threshold.

    Start with the mean intensity, then repeat ``T = (mu_low(T) + mu_high(T)) / 2``
    until ``|T_new - T| < tol``.
    """
    gray = to_grayscale(image).ravel()
    t = float(gray.mean())
    for _ in range(max_iter):
        low, high = gray[gray <= t], gray[gray > t]
        if len(low) == 0 or len(high) == 0:
            break
        t_new = 0.5 * (float(low.mean()) + float(high.mean()))
        if abs(t_new - t) < tol:
            return t_new
        t = t_new
    return t


def otsu_threshold(image: NDArray, nbins: int = 256) -> float:
    """Otsu's threshold from scratch by maximising between-class variance.

    ``sigma_between^2(T) = P1(T) P2(T) (mu1(T) - mu2(T))^2``

    Histogram construction mirrors :func:`skimage.filters.threshold_otsu` so results
    are identical: integer images use one bin per integer value in ``[min, max]``,
    float images use ``nbins`` equal bins over ``[min, max]``. Pixels ``> T`` are
    the foreground class.

    Args:
        image: Grayscale image (RGB is converted with ``(R+G+B)/3``).
        nbins: Number of bins for floating point input.

    Returns:
        Threshold value ``T``.
    """
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = to_grayscale(arr)
    flat = arr.ravel()
    lo, hi = flat.min(), flat.max()
    if lo == hi:
        return float(lo)
    if np.issubdtype(flat.dtype, np.integer):
        counts = np.bincount(flat.astype(np.int64) - int(lo)).astype(np.float64)
        centers = np.arange(int(lo), int(hi) + 1, dtype=np.float64)
    else:
        counts, edges = np.histogram(
            flat.astype(np.float64), bins=nbins, range=(float(lo), float(hi))
        )
        counts = counts.astype(np.float64)
        centers = 0.5 * (edges[:-1] + edges[1:])
    # Class weights and means for a split *after* bin i (class 1 = bins <= i).
    # Unnormalised counts are used: P1 P2 differ only by the constant 1/N^2, so the
    # argmax is unchanged and floating point ops match scikit-image bit-for-bit.
    w1 = np.cumsum(counts)
    w2 = np.cumsum(counts[::-1])[::-1]
    m1 = np.cumsum(counts * centers) / np.maximum(w1, 1e-300)
    m2 = (np.cumsum((counts * centers)[::-1]) / np.maximum(w2[::-1], 1e-300))[::-1]
    between = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return float(centers[int(np.argmax(between))])


def between_class_variance(image: NDArray, threshold: float) -> float:
    """Evaluate ``P1 P2 (mu1 - mu2)^2`` for a given threshold (pixels ``<= T`` are class 1)."""
    gray = to_grayscale(image).ravel()
    c1, c2 = gray[gray <= threshold], gray[gray > threshold]
    if len(c1) == 0 or len(c2) == 0:
        return 0.0
    p1, p2 = len(c1) / len(gray), len(c2) / len(gray)
    return float(p1 * p2 * (c1.mean() - c2.mean()) ** 2)


def region_growing(
    image: NDArray,
    seeds: Iterable[tuple[int, int]],
    tolerance: float = 12.0,
    max_pixels: int | None = None,
    connectivity: int = 4,
) -> NDArray[np.bool_]:
    """Queue-based (BFS) region growing from seed points.

    A neighbour joins the region if ``|I(p) - mean(region)| <= tolerance``; the region
    mean is updated incrementally. Growth stops when no neighbour qualifies or when
    ``max_pixels`` is reached.

    Args:
        image: Grayscale or RGB image.
        seeds: ``(row, col)`` seed coordinates.
        tolerance: Maximum absolute deviation from the running region mean.
        max_pixels: Optional size cap (stopping criterion).
        connectivity: 4 or 8.

    Returns:
        Boolean region mask.
    """
    gray = to_grayscale(image)
    h, w = gray.shape
    if connectivity == 4:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    elif connectivity == 8:
        offsets = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    else:
        raise ValueError("connectivity must be 4 or 8")
    mask = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    total, count = 0.0, 0
    for r, c in seeds:
        if 0 <= r < h and 0 <= c < w and not mask[r, c]:
            mask[r, c] = True
            queue.append((r, c))
            total += gray[r, c]
            count += 1
    cap = max_pixels if max_pixels is not None else h * w
    while queue and count < cap:
        r, c = queue.popleft()
        for dy, dx in offsets:
            rr, cc = r + dy, c + dx
            if 0 <= rr < h and 0 <= cc < w and not mask[rr, cc]:
                mean = total / count
                if abs(gray[rr, cc] - mean) <= tolerance:
                    mask[rr, cc] = True
                    queue.append((rr, cc))
                    total += gray[rr, cc]
                    count += 1
                    if count >= cap:
                        break
    return mask

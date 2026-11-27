"""Clustering, superpixel, watershed and graph-based segmentation.

* K-Means in RGB and in spatially coherent ``(R, G, B, x, y)`` feature space.
* SLIC superpixels (local 5-D k-means) to reduce image primitives.
* Watershed by flooding on the raw gradient (classic over-segmentation) versus
  marker-controlled watershed (distance-transform markers).
* Felzenszwalb-Huttenlocher graph segmentation from scratch (Union-Find, sorted
  edges, ``Int(C)``, ``tau(C) = k / |C|`` and ``MInt``) plus a fast skimage backend.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import sobel
from skimage.segmentation import felzenszwalb as _sk_felzenszwalb
from skimage.segmentation import slic, watershed
from sklearn.cluster import KMeans

from vision_llm_inspector.classical_cv.histograms_saliency import to_grayscale


# ----------------------------------------------------------------------------- K-Means
def kmeans_segmentation(
    image: NDArray,
    k: int = 4,
    spatial: bool = False,
    spatial_weight: float = 0.5,
    seed: int = 0,
) -> NDArray[np.int64]:
    """Cluster pixels with K-Means.

    Args:
        image: RGB or grayscale image.
        k: Number of clusters.
        spatial: Append normalised ``(x, y)`` coordinates -> ``(R, G, B, x, y)``.
        spatial_weight: Weight of the spatial features relative to colour (both
            scaled to ``[0, 1]``).
        seed: Random state.

    Returns:
        ``(H, W)`` label image.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        img = img[..., None]
    h, w, c = img.shape
    feats = img.reshape(-1, c) / 255.0
    if spatial:
        yy, xx = np.mgrid[0:h, 0:w]
        coords = np.column_stack([xx.ravel() / max(w - 1, 1), yy.ravel() / max(h - 1, 1)])
        feats = np.hstack([feats, spatial_weight * coords])
    km = KMeans(n_clusters=k, n_init=3, random_state=seed)
    return km.fit_predict(feats).reshape(h, w).astype(np.int64)


# ----------------------------------------------------------------------------- SLIC
def slic_superpixels(
    image: NDArray, n_segments: int = 150, compactness: float = 10.0, seed: int = 0
) -> NDArray[np.int64]:
    """SLIC superpixels: k-means restricted to a ``2S x 2S`` window in ``(L, a, b, x, y)``.

    The ``compactness`` parameter ``m`` balances colour against spatial distance:
    ``D = sqrt(d_lab^2 + (d_xy / S)^2 m^2)``.
    """
    img = np.asarray(image)
    channel_axis = -1 if img.ndim == 3 else None
    labels = slic(
        img,
        n_segments=n_segments,
        compactness=compactness,
        start_label=0,
        channel_axis=channel_axis,
        enforce_connectivity=True,
    )
    return labels.astype(np.int64)


def superpixel_mean_image(image: NDArray, labels: NDArray[np.int64]) -> NDArray[np.uint8]:
    """Replace each superpixel by its mean colour (visualises primitive reduction)."""
    img = np.asarray(image, dtype=np.float64)
    out = np.zeros_like(img)
    flat = labels.ravel()
    n = int(flat.max()) + 1
    counts = np.bincount(flat, minlength=n).astype(np.float64)
    if img.ndim == 2:
        means = np.bincount(flat, weights=img.ravel(), minlength=n) / np.maximum(counts, 1)
        out = means[labels]
    else:
        for ch in range(img.shape[2]):
            means = np.bincount(flat, weights=img[..., ch].ravel(), minlength=n) / np.maximum(
                counts, 1
            )
            out[..., ch] = means[labels]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- Watershed
def raw_watershed(image: NDArray, sigma: float = 1.0) -> NDArray[np.int64]:
    """Watershed by flooding from *every* regional minimum of the gradient magnitude.

    Without markers, every noise-induced minimum seeds its own basin, producing the
    classic over-segmentation.
    """
    gray = to_grayscale(image) / 255.0
    gradient = sobel(ndimage.gaussian_filter(gray, sigma))
    return watershed(gradient).astype(np.int64)


def marker_watershed(
    image: NDArray,
    foreground: NDArray[np.bool_] | None = None,
    min_distance: int = 5,
    footprint: int = 7,
) -> NDArray[np.int64]:
    """Marker-controlled watershed on the distance transform of a foreground mask.

    1. Foreground: given mask or Otsu-thresholded *dark* structures.
    2. Euclidean distance transform; its smoothed local maxima become markers
       (one per blob centre).
    3. Flood ``-distance`` from the markers, restricted to the foreground.

    Args:
        image: Grayscale or RGB image.
        foreground: Optional boolean mask of candidate defect pixels.
        min_distance: Minimum distance between markers.
        footprint: Peak-detection footprint size.

    Returns:
        Label image (0 = background).
    """
    from vision_llm_inspector.segmentation.thresholding_region import otsu_threshold

    gray = to_grayscale(image)
    fg = gray <= otsu_threshold(gray) if foreground is None else np.asarray(foreground, bool)
    if not fg.any():
        return np.zeros(gray.shape, dtype=np.int64)
    dist = ndimage.gaussian_filter(ndimage.distance_transform_edt(fg), 1.0)
    peaks = peak_local_max(
        dist,
        min_distance=min_distance,
        footprint=np.ones((footprint, footprint)),
        labels=ndimage.label(fg)[0],
        exclude_border=False,
    )
    markers = np.zeros(gray.shape, dtype=np.int64)
    for i, (r, c) in enumerate(peaks, start=1):
        markers[r, c] = i
    # Guarantee every connected component has at least one marker.
    comp, n_comp = ndimage.label(fg)
    next_id = len(peaks) + 1
    for ci in range(1, n_comp + 1):
        region = comp == ci
        if not np.any(markers[region]):
            r, c = np.unravel_index(int(np.argmax(np.where(region, dist, -1))), dist.shape)
            markers[r, c] = next_id
            next_id += 1
    return watershed(-dist, markers, mask=fg).astype(np.int64)


def count_segments(labels: NDArray[np.int64], ignore_background: bool = False) -> int:
    """Number of distinct labels (optionally excluding label 0)."""
    uniq = np.unique(labels)
    if ignore_background:
        uniq = uniq[uniq != 0]
    return int(len(uniq))


# ----------------------------------------------------------------------------- Felzenszwalb
class UnionFind:
    """Disjoint-set forest with union by rank, path compression and FH bookkeeping.

    Tracks per component its size ``|C|`` and internal difference ``Int(C)`` (largest
    edge weight in the component's minimum spanning tree).
    """

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)
        self.rank = np.zeros(n, dtype=np.int64)
        self.size = np.ones(n, dtype=np.int64)
        self.internal = np.zeros(n, dtype=np.float64)

    def find(self, x: int) -> int:
        """Return the representative of ``x`` (with path halving)."""
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(self, a: int, b: int, weight: float) -> int:
        """Merge the components rooted at ``a`` and ``b`` via an edge of ``weight``."""
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1
        self.size[a] += self.size[b]
        # Edges are processed in non-decreasing order, so the merging edge is the
        # new maximum MST edge of the union.
        self.internal[a] = max(self.internal[a], self.internal[b], weight)
        return a


def threshold_tau(component_size: int | NDArray, k: float) -> float | NDArray:
    """FH threshold function ``tau(C) = k / |C|``."""
    return k / component_size


def felzenszwalb_graph(
    n_nodes: int, edges: Sequence[tuple[int, int, float]], k: float, min_size: int = 0
) -> NDArray[np.int64]:
    """Felzenszwalb-Huttenlocher segmentation on an arbitrary weighted graph.

    Edges are sorted by weight; edge ``(C1, C2, w)`` merges its components iff

    ``w <= MInt(C1, C2) = min(Int(C1) + tau(C1), Int(C2) + tau(C2))``.

    Args:
        n_nodes: Number of graph vertices.
        edges: ``(u, v, weight)`` triples.
        k: Scale parameter (larger -> larger components).
        min_size: Post-process: merge components smaller than this along the
            cheapest remaining edges.

    Returns:
        Component label per node, relabelled to ``0..n_components-1``.
    """
    uf = UnionFind(n_nodes)
    ordered = sorted(edges, key=lambda e: e[2])
    for u, v, w in ordered:
        a, b = uf.find(int(u)), uf.find(int(v))
        if a == b:
            continue
        m_int = min(
            uf.internal[a] + threshold_tau(uf.size[a], k),
            uf.internal[b] + threshold_tau(uf.size[b], k),
        )
        if w <= m_int:
            uf.union(a, b, float(w))
    if min_size > 1:
        for u, v, w in ordered:
            a, b = uf.find(int(u)), uf.find(int(v))
            if a != b and (uf.size[a] < min_size or uf.size[b] < min_size):
                uf.union(a, b, float(w))
    roots = np.array([uf.find(i) for i in range(n_nodes)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64)


def grid_graph_edges(image: NDArray, connectivity: int = 8) -> list[tuple[int, int, float]]:
    """Build the pixel grid graph with weights ``|I(p) - I(q)|`` (L2 over channels)."""
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 2:
        img = img[..., None]
    h, w, _ = img.shape
    idx = np.arange(h * w).reshape(h, w)
    shifts = [(0, 1), (1, 0)]
    if connectivity == 8:
        shifts += [(1, 1), (1, -1)]
    edges: list[tuple[int, int, float]] = []
    for dy, dx in shifts:
        # p = (r, c), q = (r + dy, c + dx), both inside the image.
        ys, ys2 = slice(0, h - dy), slice(dy, h)
        xs = slice(max(0, -dx), w - max(0, dx))
        xs2 = slice(max(0, dx), w - max(0, -dx))
        a = idx[ys, xs].ravel()
        b = idx[ys2, xs2].ravel()
        wts = np.sqrt(np.sum((img[ys, xs] - img[ys2, xs2]) ** 2, axis=-1)).ravel()
        edges.extend(zip(a.tolist(), b.tolist(), wts.tolist(), strict=True))
    return edges


def felzenszwalb_segmentation(
    image: NDArray, k: float = 300.0, sigma: float = 0.8, min_size: int = 20, connectivity: int = 8
) -> NDArray[np.int64]:
    """Educational from-scratch FH segmentation on the pixel grid graph.

    Args:
        image: Grayscale or RGB image (pixel units 0-255).
        k: Scale parameter.
        sigma: Pre-smoothing (as in the original paper).
        min_size: Minimum component size.
        connectivity: 4 or 8 neighbourhood.

    Returns:
        ``(H, W)`` label image.
    """
    img = np.asarray(image, dtype=np.float64)
    if sigma > 0:
        img = (
            ndimage.gaussian_filter(img, sigma)
            if img.ndim == 2
            else np.stack(
                [ndimage.gaussian_filter(img[..., c], sigma) for c in range(img.shape[2])], -1
            )
        )
    h, w = img.shape[:2]
    labels = felzenszwalb_graph(h * w, grid_graph_edges(img, connectivity), k, min_size)
    return labels.reshape(h, w)


def felzenszwalb_fast(
    image: NDArray, scale: float = 300.0, sigma: float = 0.8, min_size: int = 20
) -> NDArray[np.int64]:
    """Fast C implementation from scikit-image for high-resolution images."""
    img = np.asarray(image)
    channel_axis = -1 if img.ndim == 3 else None
    return _sk_felzenszwalb(
        img, scale=scale, sigma=sigma, min_size=min_size, channel_axis=channel_axis
    ).astype(np.int64)


# ----------------------------------------------------------------------------- comparison
@dataclass(frozen=True)
class SegmentationSummary:
    """Compact comparison statistics for one segmentation method."""

    method: str
    n_segments: int
    runtime_ms: float

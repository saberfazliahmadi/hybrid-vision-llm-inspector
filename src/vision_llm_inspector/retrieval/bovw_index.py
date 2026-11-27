"""Classical visual retrieval: Bag of Visual Words with TF-IDF and an inverted index,
plus a fixed-bin grayscale histogram nearest-neighbour baseline.

BoVW pipeline: SIFT descriptors (dense grid by default) -> MiniBatchKMeans codebook
-> TF-IDF weighted, L2-normalised codeword histograms -> inverted index (posting
lists ``word -> [(doc_id, weight), ...]``) so a query only touches documents that
share at least one visual word.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import MiniBatchKMeans

from vision_llm_inspector.classical_cv.features_sift import SiftFeatureExtractor
from vision_llm_inspector.classical_cv.histograms_saliency import (
    fixed_bin_edges,
    l1_distance,
    normalized_histogram,
)


@dataclass(frozen=True)
class RetrievalHit:
    """A ranked retrieval result."""

    doc_id: int
    score: float
    label: int
    metadata: dict[str, Any] = field(default_factory=dict)


class BoVWIndex:
    """Bag-of-Visual-Words index with TF-IDF weighting and an inverted file.

    Args:
        n_words: Codebook size ``K``.
        dense: Use dense SIFT on a regular grid (robust for low-texture parts);
            otherwise use DoG keypoints.
        dense_step: Grid step in pixels for dense SIFT.
        dense_size: Keypoint diameter for dense SIFT.
        max_training_descriptors: Sub-sample size for codebook learning.
        seed: Random seed.
    """

    def __init__(
        self,
        n_words: int = 128,
        dense: bool = True,
        dense_step: int = 8,
        dense_size: float = 16.0,
        max_training_descriptors: int = 40_000,
        seed: int = 0,
    ) -> None:
        self.n_words = n_words
        self.dense = dense
        self.dense_step = dense_step
        self.dense_size = dense_size
        self.max_training_descriptors = max_training_descriptors
        self.seed = seed
        self.extractor = SiftFeatureExtractor()
        self.codebook: MiniBatchKMeans | None = None
        self.idf: NDArray[np.float64] = np.zeros(n_words)
        self.doc_vectors: NDArray[np.float64] = np.zeros((0, n_words))
        self.labels: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
        self.metadata: list[dict[str, Any]] = []
        self.inverted_index: dict[int, list[tuple[int, float]]] = {}

    # ------------------------------------------------------------------ features
    def _descriptors(self, image: NDArray) -> NDArray[np.float32]:
        if self.dense:
            return self.extractor.compute_dense(image, self.dense_step, self.dense_size)
        return self.extractor.detect_and_compute(image)[1]

    def _term_frequencies(self, desc: NDArray[np.float32]) -> NDArray[np.float64]:
        assert self.codebook is not None, "index is not fitted"
        if len(desc) == 0:
            return np.zeros(self.n_words)
        words = self.codebook.predict(desc.astype(np.float64))
        tf = np.bincount(words, minlength=self.n_words).astype(np.float64)
        return tf / tf.sum()

    def _tfidf(self, tf: NDArray[np.float64]) -> NDArray[np.float64]:
        v = tf * self.idf
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    # ------------------------------------------------------------------ API
    def fit(
        self,
        images: NDArray[np.uint8] | list[NDArray[np.uint8]],
        labels: NDArray[np.int64] | list[int],
        metadata: list[dict[str, Any]] | None = None,
    ) -> BoVWIndex:
        """Learn the codebook, IDF weights and build the inverted index."""
        rng = np.random.default_rng(self.seed)
        all_desc = [self._descriptors(img) for img in images]
        stacked = np.vstack([d for d in all_desc if len(d)]).astype(np.float64)
        if len(stacked) > self.max_training_descriptors:
            stacked = stacked[
                rng.choice(len(stacked), self.max_training_descriptors, replace=False)
            ]
        self.codebook = MiniBatchKMeans(
            n_clusters=self.n_words, random_state=self.seed, batch_size=2048, n_init=3
        ).fit(stacked)
        tfs = np.stack([self._term_frequencies(d) for d in all_desc])
        df = (tfs > 0).sum(axis=0)
        n_docs = len(tfs)
        self.idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0  # smoothed IDF
        self.doc_vectors = np.stack([self._tfidf(tf) for tf in tfs])
        self.labels = np.asarray(labels, dtype=np.int64)
        self.metadata = list(metadata) if metadata is not None else [{} for _ in range(n_docs)]
        inv: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for doc_id, vec in enumerate(self.doc_vectors):
            for word in np.nonzero(vec)[0]:
                inv[int(word)].append((doc_id, float(vec[word])))
        self.inverted_index = dict(inv)
        return self

    def transform(self, images: NDArray[np.uint8] | list[NDArray[np.uint8]]) -> NDArray[np.float64]:
        """TF-IDF vectors for new images (features for a linear classifier)."""
        return np.stack(
            [self._tfidf(self._term_frequencies(self._descriptors(img))) for img in images]
        )

    def query_vector(self, vec: NDArray[np.float64], k: int = 3) -> list[RetrievalHit]:
        """Cosine top-k via inverted-index score accumulation."""
        scores: dict[int, float] = defaultdict(float)
        for word in np.nonzero(vec)[0]:
            w = float(vec[word])
            for doc_id, dw in self.inverted_index.get(int(word), ()):
                scores[doc_id] += w * dw
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [RetrievalHit(d, s, int(self.labels[d]), self.metadata[d]) for d, s in ranked]

    def query(self, image: NDArray[np.uint8], k: int = 3) -> list[RetrievalHit]:
        """Retrieve the ``k`` most similar indexed images."""
        return self.query_vector(self.transform([image])[0], k)


class HistogramNNClassifier:
    """1-nearest-neighbour classifier on fixed-bin normalised grayscale histograms (L1).

    Args:
        n_bins: Number of fixed, equal-width bins over ``[0, 255]`` (e.g. 2, 10, 51, 255).
    """

    def __init__(self, n_bins: int = 51) -> None:
        self.n_bins = n_bins
        self.edges = fixed_bin_edges(n_bins)
        self.train_hists: NDArray[np.float64] = np.zeros((0, n_bins))
        self.train_labels: NDArray[np.int64] = np.zeros(0, dtype=np.int64)

    def histograms(self, images: NDArray[np.uint8]) -> NDArray[np.float64]:
        """Normalised histograms for a batch of images."""
        return np.stack([normalized_histogram(img, self.edges) for img in images])

    def fit(self, images: NDArray[np.uint8], labels: NDArray[np.int64]) -> HistogramNNClassifier:
        """Store the training histograms."""
        self.train_hists = self.histograms(images)
        self.train_labels = np.asarray(labels, dtype=np.int64)
        return self

    def predict(self, images: NDArray[np.uint8]) -> NDArray[np.int64]:
        """Predict by L1 nearest neighbour."""
        q = self.histograms(images)
        dists = np.abs(q[:, None, :] - self.train_hists[None, :, :]).sum(axis=2)
        return self.train_labels[np.argmin(dists, axis=1)]

    @property
    def stored_values(self) -> int:
        """Model size: number of stored histogram values."""
        return int(self.train_hists.size)

    @staticmethod
    def distance(h1: NDArray[np.float64], h2: NDArray[np.float64]) -> float:
        """L1 distance used by the classifier."""
        return l1_distance(h1, h2)


def precision_at_k(
    retrieved_labels: list[list[int]], query_labels: list[int] | NDArray, k: int = 3
) -> float:
    """Mean fraction of the top-``k`` results sharing the query's label."""
    vals = [
        np.mean([lbl == q for lbl in r[:k]]) if r else 0.0
        for r, q in zip(retrieved_labels, query_labels, strict=True)
    ]
    return float(np.mean(vals)) if vals else 0.0

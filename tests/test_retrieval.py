"""Tests for BoVW / histogram baselines and the CNN vector store."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from vision_llm_inspector.cnn.architectures import build_model
from vision_llm_inspector.data.industrial_generator import IndustrialPartGenerator
from vision_llm_inspector.retrieval.bovw_index import (
    BoVWIndex,
    HistogramNNClassifier,
    precision_at_k,
)
from vision_llm_inspector.retrieval.cnn_vector_store import (
    CNNVectorStore,
    HistoricalCase,
    build_historical_cases,
    l2_normalize,
)


@pytest.fixture(scope="module")
def small_dataset() -> tuple[np.ndarray, np.ndarray]:
    gen = IndustrialPartGenerator(128, seed=11)
    return gen.generate_dataset(4, augment=False)


def test_bovw_inverted_index_topk(small_dataset: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = small_dataset
    idx = BoVWIndex(n_words=32, seed=0).fit(x, y, metadata=[{"i": i} for i in range(len(y))])
    assert idx.doc_vectors.shape == (len(y), 32)
    assert np.allclose(np.linalg.norm(idx.doc_vectors, axis=1), 1.0)
    # Every posting references a valid document with a positive weight.
    for postings in idx.inverted_index.values():
        assert all(0 <= d < len(y) and w > 0 for d, w in postings)
    hits = idx.query(x[13], k=3)
    assert len(hits) == 3
    # The query itself is indexed, so it must be retrieved with cosine ~1 (near-duplicate
    # parts may tie with it).
    assert 13 in [h.doc_id for h in hits] and hits[0].score == pytest.approx(1.0, abs=1e-6)
    assert hits[0].score >= hits[1].score >= hits[2].score
    self_hit = next(h for h in hits if h.doc_id == 13)
    assert self_hit.metadata == {"i": 13} and self_hit.label == y[13]


def test_histogram_nn_classifier(small_dataset: tuple[np.ndarray, np.ndarray]) -> None:
    x, y = small_dataset
    rng = np.random.default_rng(0)
    # Class 0: dark images, class 1: bright images -> separable by any bin count.
    dark = rng.integers(0, 60, size=(6, 16, 16, 3)).astype(np.uint8)
    bright = rng.integers(190, 256, size=(6, 16, 16, 3)).astype(np.uint8)
    xs, ys = np.concatenate([dark[:3], bright[:3]]), np.array([0, 0, 0, 1, 1, 1])
    for bins in (2, 10, 51, 255):
        clf = HistogramNNClassifier(bins).fit(xs, ys)
        assert clf.train_hists.shape == (6, bins)
        assert np.array_equal(clf.predict(np.concatenate([dark[3:], bright[3:]])), ys)
        assert clf.stored_values == 6 * bins
    preds = HistogramNNClassifier(51).fit(x, y).predict(x)
    assert set(preds.tolist()) <= set(y.tolist())


def test_precision_at_k() -> None:
    assert precision_at_k([[1, 1, 0], [2, 2, 2]], [1, 2], k=3) == pytest.approx((2 / 3 + 1) / 2)


def test_cnn_vector_store_cosine_topk(tmp_path) -> None:
    torch.manual_seed(0)
    model = build_model("mobilenet_se").eval()
    images, cases = build_historical_cases(3, seed=1)
    store = CNNVectorStore(model)
    store.add(images, cases)
    assert store.embeddings.shape == (12, model.embedding_dim)
    assert np.allclose(np.linalg.norm(store.embeddings, axis=1), 1.0)
    hits = store.query(images[7], k=3)
    assert len(hits) == 3 and hits[0].index == 7
    assert hits[0].similarity == pytest.approx(1.0, abs=1e-5)
    sims = [h.similarity for h in hits]
    assert sims == sorted(sims, reverse=True)
    assert isinstance(hits[0].case, HistoricalCase) and hits[0].case.root_cause
    store.save(tmp_path / "store")
    loaded = CNNVectorStore(model).load(tmp_path / "store")
    assert np.allclose(loaded.embeddings, store.embeddings) and loaded.cases == store.cases


def test_l2_normalize_handles_zero() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(out[0], [0.6, 0.8]) and np.allclose(out[1], 0.0)

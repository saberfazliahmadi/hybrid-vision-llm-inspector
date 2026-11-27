"""Visual retrieval (classical BoVW and CNN embeddings) for visual RAG."""

from __future__ import annotations

from vision_llm_inspector.retrieval.bovw_index import (
    BoVWIndex,
    HistogramNNClassifier,
    RetrievalHit,
    precision_at_k,
)
from vision_llm_inspector.retrieval.cnn_vector_store import (
    CNNVectorStore,
    HistoricalCase,
    VectorHit,
    build_vector_store,
)

__all__ = [
    "BoVWIndex",
    "CNNVectorStore",
    "HistogramNNClassifier",
    "HistoricalCase",
    "RetrievalHit",
    "VectorHit",
    "build_vector_store",
    "precision_at_k",
]

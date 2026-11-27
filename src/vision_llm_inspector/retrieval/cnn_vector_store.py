"""CNN GAP-embedding vector store for historical defect case retrieval (visual RAG).

Embeddings are L2-normalised so cosine similarity reduces to a dot product. Every
indexed case carries QA metadata (root cause, corrective action, standard reference)
that is surfaced to the LLM as grounded context.

The historical cases are *synthetic* records generated for the demo scenario.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from vision_llm_inspector.cnn.trainer import images_to_tensor
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator

# Synthetic QA knowledge base keyed by class. Standard numbers are real public
# standards cited as typical references for the corresponding QA activity.
DEFECT_KNOWLEDGE: dict[str, list[dict[str, str]]] = {
    "pass_ok": [
        {
            "root_cause": "No nonconformity detected; process within control limits.",
            "corrective_action": "Release lot; continue standard AQL sampling.",
            "qa_reference": "ISO 2859-1 sampling by attributes (normal inspection).",
        },
        {
            "root_cause": "Nominal surface finish and complete hole pattern.",
            "corrective_action": "No action; log as conforming part.",
            "qa_reference": "ISO 9001:2015 clause 8.6 release of products.",
        },
    ],
    "surface_scratch": [
        {
            "root_cause": "Chip re-cutting or burr dragged by end-mill during finishing pass.",
            "corrective_action": "Check coolant/chip evacuation; replace finishing insert; quarantine lot.",
            "qa_reference": "DIN EN ISO 4287 surface profile parameters (Ra/Rz) check.",
        },
        {
            "root_cause": "Handling damage on conveyor transfer (metal-on-metal contact).",
            "corrective_action": "Inspect transfer fixtures; add protective inserts; 100% visual check for shift.",
            "qa_reference": "ISO 9001:2015 clause 8.7 control of nonconforming outputs.",
        },
    ],
    "pit_corrosion": [
        {
            "root_cause": "Chloride contamination from coolant concentrate drift.",
            "corrective_action": "Measure coolant concentration and pH; flush sump; dry parts before storage.",
            "qa_reference": "ISO 8044 corrosion terminology (pitting) / salt-spray per ISO 9227.",
        },
        {
            "root_cause": "Condensation during storage without VCI protection.",
            "corrective_action": "Apply VCI packaging; control warehouse humidity; rework or scrap affected parts.",
            "qa_reference": "ISO 9001:2015 clause 8.5.4 preservation.",
        },
    ],
    "geometric_defect": [
        {
            "root_cause": "Broken or skipped drill in CNC program (missing/deformed bore).",
            "corrective_action": "Stop machine; check for drill breakage, verify drill tool-life counter and NC drilling cycle; 100% check the bore pattern of the last batch.",
            "qa_reference": "ISO 1101 geometrical tolerancing (position of holes).",
        },
        {
            "root_cause": "Edge chip from clamping impact or fixture collision.",
            "corrective_action": "Inspect clamping force, fixture alignment and edge milling/deburring; scrap chipped parts.",
            "qa_reference": "ISO 2768-1 general dimensional tolerances; ISO 13715 edges.",
        },
    ],
}


@dataclass(frozen=True)
class HistoricalCase:
    """Metadata of an indexed historical inspection case."""

    case_id: str
    class_name: str
    root_cause: str
    corrective_action: str
    qa_reference: str


@dataclass(frozen=True)
class VectorHit:
    """A cosine-similarity retrieval result."""

    case: HistoricalCase
    similarity: float
    index: int


def l2_normalize(x: NDArray[np.float64], eps: float = 1e-12) -> NDArray[np.float64]:
    """Row-wise L2 normalisation."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


class CNNVectorStore:
    """In-memory cosine-similarity store over CNN GAP embeddings.

    Args:
        model: Classifier exposing ``extract_embedding``.
        input_size: Image size expected by the model.
    """

    def __init__(self, model: nn.Module, input_size: int = 128) -> None:
        self.model = model
        self.input_size = input_size
        self.embeddings: NDArray[np.float64] = np.zeros((0, 0))
        self.cases: list[HistoricalCase] = []

    @torch.no_grad()
    def embed(self, images: NDArray[np.uint8], batch_size: int = 64) -> NDArray[np.float64]:
        """Compute L2-normalised GAP embeddings for ``(N, H, W, 3)`` images."""
        self.model.eval()
        arr = np.asarray(images)
        if arr.ndim == 3:
            arr = arr[None]
        outs = []
        for i in range(0, len(arr), batch_size):
            x = images_to_tensor(arr[i : i + batch_size], self.input_size)
            outs.append(self.model.extract_embedding(x).cpu().numpy())
        return l2_normalize(np.concatenate(outs).astype(np.float64))

    def add(self, images: NDArray[np.uint8], cases: list[HistoricalCase]) -> None:
        """Embed and index images with their case metadata."""
        if len(images) != len(cases):
            raise ValueError("images and cases must have equal length")
        emb = self.embed(images)
        self.embeddings = emb if self.embeddings.size == 0 else np.vstack([self.embeddings, emb])
        self.cases.extend(cases)

    def query_embedding(self, embedding: NDArray[np.float64], k: int = 3) -> list[VectorHit]:
        """Top-``k`` cases by cosine similarity to a (normalised) embedding."""
        if not self.cases:
            return []
        q = l2_normalize(np.asarray(embedding, dtype=np.float64).reshape(1, -1))[0]
        sims = self.embeddings @ q
        order = np.argsort(-sims, kind="stable")[:k]
        return [VectorHit(self.cases[i], float(sims[i]), int(i)) for i in order]

    def query(self, image: NDArray[np.uint8], k: int = 3) -> list[VectorHit]:
        """Top-``k`` most similar historical cases for an image."""
        return self.query_embedding(self.embed(image)[0], k)

    def save(self, path: Path) -> None:
        """Persist embeddings (``.npz``) and case metadata (``.json``)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), embeddings=self.embeddings)
        path.with_suffix(".json").write_text(json.dumps([asdict(c) for c in self.cases], indent=1))

    def load(self, path: Path) -> CNNVectorStore:
        """Load embeddings and metadata saved by :meth:`save`."""
        path = Path(path)
        self.embeddings = np.load(path.with_suffix(".npz"))["embeddings"]
        self.cases = [
            HistoricalCase(**c) for c in json.loads(path.with_suffix(".json").read_text())
        ]
        return self


def build_historical_cases(
    n_per_class: int, seed: int = 7, image_size: int = 128
) -> tuple[NDArray[np.uint8], list[HistoricalCase]]:
    """Generate a synthetic historical case archive (images + QA metadata)."""
    gen = IndustrialPartGenerator(size=image_size, seed=seed)
    images, labels = gen.generate_dataset(n_per_class, offset=900_000)
    cases = []
    for i, lbl in enumerate(labels):
        name = CLASS_NAMES[int(lbl)]
        info = DEFECT_KNOWLEDGE[name][i % len(DEFECT_KNOWLEDGE[name])]
        cases.append(HistoricalCase(case_id=f"QA-{2024 + i % 3}-{i:04d}", class_name=name, **info))
    return images, cases


def build_vector_store(
    model: nn.Module, n_per_class: int = 25, seed: int = 7, input_size: int = 128
) -> CNNVectorStore:
    """Build a vector store over the synthetic historical case archive."""
    images, cases = build_historical_cases(n_per_class, seed, input_size)
    store = CNNVectorStore(model, input_size)
    store.add(images, cases)
    return store

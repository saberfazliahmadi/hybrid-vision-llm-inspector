"""FastAPI service exposing the hybrid inspection pipeline.

Run locally::

    uvicorn vision_llm_inspector.api.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import re
import threading
import time
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from vision_llm_inspector import __version__
from vision_llm_inspector.config import ModelName, ProviderName, get_settings
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator
from vision_llm_inspector.llm_integration.orchestrator import HybridInspectionOrchestrator
from vision_llm_inspector.llm_integration.schemas import GroundedInspectionReport
from vision_llm_inspector.segmentation.superpixels_graph import (
    count_segments,
    felzenszwalb_fast,
    felzenszwalb_segmentation,
    marker_watershed,
    raw_watershed,
    slic_superpixels,
)
from vision_llm_inspector.segmentation.thresholding_region import otsu_threshold

app = FastAPI(
    title="Hybrid Vision-LLM Inspector",
    version=__version__,
    description="Deterministic-first industrial visual inspection: classical CV gate, ROI segmentation, attention CNNs, visual RAG and grounded LLM reports.",
)

MAX_UPLOAD_BYTES = 10 * 2**20  # 10 MB
MAX_IMAGE_SIDE = 4096  # px, per side

_SAMPLE_RE = re.compile(r"^(?P<cls>[a-z_]+)-(?P<idx>\d{1,7})$")
_ORCHESTRATORS: dict[str, HybridInspectionOrchestrator] = {}
_LOCK = threading.Lock()


def get_orchestrator(model_name: str) -> HybridInspectionOrchestrator:
    """Return a cached orchestrator per CNN model (loads or quick-trains on first use)."""
    with _LOCK:
        if model_name not in _ORCHESTRATORS:
            _ORCHESTRATORS[model_name] = HybridInspectionOrchestrator(
                get_settings(), model_name=model_name
            )
        return _ORCHESTRATORS[model_name]


def sample_image(sample_id: str) -> NDArray[np.uint8]:
    """Render a built-in sample ``<class_name>-<index>`` under factory conditions.

    Every sample is misaligned; odd indices get 2 % salt-and-pepper noise and indices
    divisible by 3 get illumination drift.
    """
    m = _SAMPLE_RE.match(sample_id.strip())
    if not m or m["cls"] not in CLASS_NAMES:
        raise HTTPException(
            422, f"sample_id must look like '<class>-<index>' with class in {list(CLASS_NAMES)}"
        )
    idx = int(m["idx"])
    gen = IndustrialPartGenerator(get_settings().inspection_size, seed=get_settings().seed)
    return gen.generate(
        m["cls"], idx, misalign=True, noise=0.02 if idx % 2 else 0.0, drift=idx % 3 == 0
    ).image


def check_image_dimensions(data: bytes) -> None:
    """Reject images above ``MAX_IMAGE_SIDE`` from the header alone, before full decoding.

    This blocks decompression bombs (tiny files that expand to huge pixel buffers).
    Undecodable bytes are left to the decoder, which reports them as invalid images.
    """
    try:
        with Image.open(io.BytesIO(data)) as header:
            width, height = header.size
    except Image.DecompressionBombError as exc:
        raise HTTPException(422, f"image larger than {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} px") from exc
    except (UnidentifiedImageError, OSError):
        return
    if max(width, height) > MAX_IMAGE_SIDE:
        raise HTTPException(422, f"image larger than {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} px")


async def load_image(
    file: UploadFile | None, sample_id: str | None
) -> tuple[NDArray[np.uint8], str]:
    """Decode an uploaded image or render a built-in sample."""
    if file is not None and file.filename:
        # Read at most one byte past the cap so oversized uploads are never buffered whole.
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"uploaded file exceeds {MAX_UPLOAD_BYTES // 2**20} MB")
        if not data:
            raise HTTPException(422, "uploaded file is empty")
        check_image_dimensions(data)
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(422, "could not decode image (expected PNG/JPEG/BMP)")
        if max(decoded.shape[:2]) > MAX_IMAGE_SIDE:  # formats Pillow could not pre-check
            raise HTTPException(422, f"image larger than {MAX_IMAGE_SIDE}x{MAX_IMAGE_SIDE} px")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), file.filename
    if sample_id:
        return sample_image(sample_id), sample_id
    raise HTTPException(422, "provide either an image file or a sample_id")


class HealthResponse(BaseModel):
    """Service health information."""

    status: str
    version: str
    default_llm_provider: str
    default_cnn_model: str
    available_checkpoints: list[str]
    loaded_models: list[str]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness probe."""
    s = get_settings()
    ckpts = (
        sorted(p.stem for p in s.checkpoints_dir.glob("*.pt")) if s.checkpoints_dir.exists() else []
    )
    return HealthResponse(
        status="ok",
        version=__version__,
        default_llm_provider=s.llm_provider,
        default_cnn_model=s.default_cnn_model,
        available_checkpoints=ckpts,
        loaded_models=sorted(_ORCHESTRATORS),
    )


@app.get("/samples")
def samples() -> dict[str, Any]:
    """Describe the built-in sample ID format."""
    return {
        "format": "<class_name>-<index>",
        "classes": list(CLASS_NAMES),
        "examples": [f"{c}-3" for c in CLASS_NAMES],
    }


@app.post("/inspect", response_model=GroundedInspectionReport)
async def inspect(
    file: Annotated[UploadFile | None, File(description="Part image (PNG/JPEG)")] = None,
    sample_id: Annotated[
        str | None, Form(description="Built-in sample, e.g. 'pit_corrosion-3'")
    ] = None,
    cnn_model: Annotated[ModelName | None, Form()] = None,
    llm_provider: Annotated[ProviderName | None, Form()] = None,
) -> GroundedInspectionReport:
    """Run the full hybrid inspection and return a grounded, schema-validated report."""
    image, part_id = await load_image(file, sample_id)
    orch = get_orchestrator(cnn_model or get_settings().default_cnn_model)
    report, _ = orch.inspect(image, part_id=part_id, provider=llm_provider)
    return report


class SegmentationMethodResult(BaseModel):
    """Per-method segmentation statistics."""

    method: str
    n_segments: int
    runtime_ms: float


class SegmentResponse(BaseModel):
    """Segmentation comparison output."""

    part_id: str
    image_size: int
    results: list[SegmentationMethodResult]


@app.post("/segment", response_model=SegmentResponse)
async def segment(
    file: Annotated[UploadFile | None, File()] = None,
    sample_id: Annotated[str | None, Form()] = None,
    felzenszwalb_backend: Annotated[str, Form(pattern="^(skimage|scratch)$")] = "skimage",
) -> SegmentResponse:
    """Compare Otsu, SLIC, raw watershed, marker watershed and Felzenszwalb."""
    image, part_id = await load_image(file, sample_id)
    size = 128 if felzenszwalb_backend == "scratch" else get_settings().inspection_size
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    gray = image.astype(np.float64).mean(axis=2)
    results: list[SegmentationMethodResult] = []

    def timed(name: str, fn: Any) -> None:
        t0 = time.perf_counter()
        labels = fn()
        results.append(
            SegmentationMethodResult(
                method=name,
                n_segments=count_segments(labels),
                runtime_ms=round((time.perf_counter() - t0) * 1e3, 2),
            )
        )

    timed("otsu", lambda: (gray > otsu_threshold(gray)).astype(np.int64))
    timed("slic", lambda: slic_superpixels(image, n_segments=150))
    timed("raw_watershed", lambda: raw_watershed(image))
    timed("marker_watershed", lambda: marker_watershed(image))
    if felzenszwalb_backend == "scratch":
        timed("felzenszwalb_scratch", lambda: felzenszwalb_segmentation(image, k=300, min_size=20))
    else:
        timed("felzenszwalb_skimage", lambda: felzenszwalb_fast(image, scale=300, min_size=20))
    return SegmentResponse(part_id=part_id, image_size=size, results=results)


@app.get("/benchmark/summary")
def benchmark_summary() -> dict[str, Any]:
    """Return the verified benchmark metrics produced by the ablation script."""
    path = get_settings().metrics_dir / "ablation_results.json"
    if not path.exists():
        raise HTTPException(
            404, "no benchmark results yet; run `python benchmarks/run_cv_vs_cnn_ablation.py`"
        )
    return json.loads(path.read_text(encoding="utf-8"))

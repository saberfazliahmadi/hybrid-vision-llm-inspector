"""Inspection tools: every pipeline stage as a JSON-serialisable function.

:class:`InspectionToolbox` owns the expensive, reusable state (golden reference,
cached SIFT reference descriptors, CNN model, vector store). :class:`InspectionSession`
holds the per-image intermediate artefacts so that stages can be chained and also
invoked individually by a tool-calling LLM through :meth:`InspectionSession.call_tool`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray

from vision_llm_inspector.classical_cv.filters_edges import (
    canny,
    denoise_rgb_median,
    estimate_salt_pepper_fraction,
)
from vision_llm_inspector.classical_cv.histograms_saliency import (
    l1_distance,
    l2_distance,
    normalized_histogram,
    to_grayscale,
)
from vision_llm_inspector.classical_cv.model_fitting import (
    AlignmentResult,
    HoleVerification,
    ReferenceAligner,
    verify_mounting_holes,
    verify_plate_border,
)
from vision_llm_inspector.cnn.architectures import GAPClassifier
from vision_llm_inspector.cnn.explainability import GradCAM, attention_peak, cbam_attention_map
from vision_llm_inspector.cnn.trainer import images_to_tensor
from vision_llm_inspector.config import Settings
from vision_llm_inspector.data.industrial_generator import CLASS_NAMES, IndustrialPartGenerator
from vision_llm_inspector.llm_integration.schemas import (
    ClassicalGateResult,
    CNNClassificationResult,
    GeometryVerification,
    HoleStatus,
    RetrievedHistoricalCase,
    ROIAnomaly,
    ROISummary,
)
from vision_llm_inspector.retrieval.cnn_vector_store import CNNVectorStore
from vision_llm_inspector.segmentation.roi_extractor import ROIExtractionResult, extract_rois

#: OpenAI-compatible function/tool schemas (``tools=[...]`` in chat completions).
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "classical_gate",
            "description": "Histogram drift (L1/L2 vs. golden reference) and salt-and-pepper noise gate; applies 3x3 median denoising if needed.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "geometry_verification",
            "description": "SIFT + RANSAC registration to the golden reference, Hough-circle mounting-hole verification and Hough/RANSAC plate-border check.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "roi_segmentation",
            "description": "Reference-guided anomaly segmentation returning ROI boxes and the VLM token-savings estimate.",
            "parameters": {
                "type": "object",
                "properties": {"method": {"type": "string", "enum": ["watershed", "otsu"]}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cnn_classifier",
            "description": "CNN defect classification with CBAM attention / Grad-CAM focus coordinates.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "visual_rag",
            "description": "Retrieve the most similar historical QA cases (root cause, corrective action, standard reference) by CNN embedding cosine similarity.",
            "parameters": {
                "type": "object",
                "properties": {"k": {"type": "integer", "minimum": 1, "maximum": 10}},
                "additionalProperties": False,
            },
        },
    },
]


def to_gemini_tools(schemas: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Convert OpenAI tool schemas into Gemini ``functionDeclarations`` format."""
    decls = []
    for tool in schemas or TOOL_SCHEMAS:
        fn = tool["function"]
        params = {k: v for k, v in fn["parameters"].items() if k != "additionalProperties"}
        decls.append({"name": fn["name"], "description": fn["description"], "parameters": params})
    return [{"functionDeclarations": decls}]


def prepare_image(image: NDArray, size: int) -> NDArray[np.uint8]:
    """Coerce any decoded image to square RGB ``uint8`` at the inspection size."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = np.clip(img.astype(np.float64), 0, 255).astype(np.uint8)
    if img.shape[0] != size or img.shape[1] != size:
        interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_LINEAR
        img = cv2.resize(img, (size, size), interpolation=interp)
    return img


class InspectionToolbox:
    """Shared, reusable state for all inspection tools.

    Args:
        settings: Runtime settings.
        model: Trained CNN classifier.
        model_name: Registry name of the classifier.
        vector_store: Visual RAG store (built from ``model`` embeddings).
    """

    def __init__(
        self,
        settings: Settings,
        model: GAPClassifier,
        model_name: str,
        vector_store: CNNVectorStore,
    ) -> None:
        self.settings = settings
        self.model = model.eval()
        self.model_name = model_name
        self.vector_store = vector_store
        self.generator = IndustrialPartGenerator(size=settings.inspection_size, seed=settings.seed)
        self.reference = self.generator.golden_reference()
        self.reference_hist = normalized_histogram(self.reference)
        self.design_mask = self.generator.design_feature_mask()
        self.aligner = ReferenceAligner(self.reference)

    def new_session(self, image: NDArray, part_id: str = "part") -> InspectionSession:
        """Start a per-image session."""
        return InspectionSession(self, prepare_image(image, self.settings.inspection_size), part_id)


@dataclass
class InspectionSession:
    """Per-image state and artefacts produced by the tools."""

    toolbox: InspectionToolbox
    image: NDArray[np.uint8]
    part_id: str
    preprocessed: NDArray[np.uint8] | None = None
    alignment: AlignmentResult | None = None
    holes: HoleVerification | None = None
    edges: NDArray[np.bool_] | None = None
    roi_result: ROIExtractionResult | None = None
    heatmap: NDArray[np.float64] | None = None
    latencies_ms: dict[str, float] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ helpers
    @property
    def working_image(self) -> NDArray[np.uint8]:
        """Aligned image if registration succeeded, else the preprocessed input."""
        if self.alignment is not None and self.alignment.success:
            return self.alignment.aligned
        return self.preprocessed if self.preprocessed is not None else self.image

    def _timed(self, name: str, t0: float) -> None:
        self.latencies_ms[name] = round((time.perf_counter() - t0) * 1e3, 2)

    # ------------------------------------------------------------------ tools
    def classical_gate(self) -> ClassicalGateResult:
        """Histogram drift + impulse-noise gate (applies median denoising if needed)."""
        t0 = time.perf_counter()
        s = self.toolbox.settings
        hist = normalized_histogram(self.image)
        l1 = l1_distance(hist, self.toolbox.reference_hist)
        l2 = l2_distance(hist, self.toolbox.reference_hist)
        sp = estimate_salt_pepper_fraction(self.image)
        denoise = sp > s.salt_pepper_threshold
        self.preprocessed = denoise_rgb_median(self.image) if denoise else self.image
        notes = []
        if denoise:
            notes.append(
                f"impulse noise {sp:.2%} > {s.salt_pepper_threshold:.2%}: applied 3x3 median filter"
            )
        drift_ok = l1 <= s.drift_l1_threshold
        if not drift_ok:
            notes.append(
                "histogram drift above warning threshold: photometric normalisation applied downstream"
            )
        # Hard reject on physical exposure statistics (calibrated on the generator's
        # in-spec drift range): highlight clipping or an under-exposed plate.
        gray_pp = to_grayscale(self.preprocessed)
        clipped = float((gray_pp >= 250).mean())
        p90 = float(np.percentile(gray_pp, 90))
        severe = clipped > s.exposure_clip_max or p90 < s.exposure_p90_min
        if severe:
            notes.append(
                f"exposure out of range (clipped {clipped:.1%}, p90 {p90:.0f}): "
                "image quality insufficient for automatic release"
            )
        res = ClassicalGateResult(
            l1_histogram_drift=round(l1, 4),
            l2_histogram_drift=round(l2, 4),
            drift_threshold=s.drift_l1_threshold,
            drift_ok=drift_ok,
            salt_pepper_fraction=round(sp, 5),
            denoised=denoise,
            mean_intensity=round(float(to_grayscale(self.image).mean()), 2),
            clipped_fraction=round(clipped, 5),
            p90_intensity=round(p90, 2),
            passed=not severe,
            notes=notes,
        )
        self.results["classical_gate"] = res
        self._timed("classical_gate", t0)
        return res

    def geometry_verification(self) -> GeometryVerification:
        """SIFT/RANSAC registration, Hough hole verification and border check."""
        if self.preprocessed is None:
            self.classical_gate()
        t0 = time.perf_counter()
        tb = self.toolbox
        assert self.preprocessed is not None
        self.alignment = tb.aligner.align(self.preprocessed)
        al = self.alignment
        target = self.working_image
        self.edges = canny(target, sigma=1.0, low=0.1, high=0.25).edges
        self.holes = verify_mounting_holes(
            target, tb.generator.reference_hole_centers(), tb.generator.hole_radius
        )
        border = verify_plate_border(target, tb.generator.plate_bounds(), valid_mask=al.valid_mask)
        holes = [
            HoleStatus(
                index=c.index,
                expected_xy=(round(c.expected_xy[0], 1), round(c.expected_xy[1], 1)),
                detected_xy=None
                if c.detected_xy is None
                else (round(c.detected_xy[0], 1), round(c.detected_xy[1], 1)),
                detected_radius_px=None
                if c.detected_radius is None
                else round(c.detected_radius, 2),
                hough_vote_ratio=round(c.vote_ratio, 3),
                bore_contrast=round(c.bore_contrast, 3),
                present=c.present,
            )
            for c in self.holes.checks
        ]
        res = GeometryVerification(
            alignment_success=al.success,
            n_sift_matches=al.n_matches,
            n_ransac_inliers=al.n_inliers,
            inlier_ratio=round(min(1.0, max(0.0, al.inlier_ratio)), 4),
            rotation_deg=round(al.rotation_deg, 2),
            translation_px=(round(al.translation_px[0], 2), round(al.translation_px[1], 2)),
            reprojection_error_px=round(al.mean_reprojection_error, 3)
            if np.isfinite(al.mean_reprojection_error)
            else None,
            holes_detected=self.holes.n_found,
            missing_hole_indices=self.holes.missing_indices,
            holes=holes,
            border_lines_matched=border.n_lines_matched,
            border_side_support=[round(v, 3) for v in border.side_support],
            border_intact=border.intact,
            geometry_ok=bool(al.success and self.holes.all_present and border.intact),
        )
        self.results["geometry_verification"] = res
        self._timed("geometry_verification", t0)
        return res

    def roi_segmentation(self, method: str = "watershed") -> ROISummary:
        """Reference-guided ROI extraction with token-savings estimate."""
        if self.alignment is None:
            self.geometry_verification()
        t0 = time.perf_counter()
        tb = self.toolbox
        valid = self.alignment.valid_mask if self.alignment and self.alignment.success else None
        reference = tb.reference if self.alignment and self.alignment.success else None
        r = extract_rois(self.working_image, reference, tb.design_mask, valid, method=method)
        self.roi_result = r
        res = ROISummary(
            method=method,
            anomalies=[
                ROIAnomaly(
                    roi_id=i,
                    bbox_xyxy=(b.x0, b.y0, b.x1, b.y1),
                    area_px=b.area_px,
                    mean_anomaly_score=round(b.mean_score, 2),
                    centroid_xy=(round(b.centroid[0], 1), round(b.centroid[1], 1)),
                )
                for i, b in enumerate(r.crops_boxes)
            ],
            n_instances=len(r.instances),
            anomaly_area_fraction=round(float(r.mask.mean()), 5),
            full_frame_tokens=r.full_frame_tokens,
            roi_tokens=r.roi_tokens,
            token_savings_estimate_pct=round(r.token_savings_estimate, 2),
        )
        self.results["roi_segmentation"] = res
        self._timed("roi_segmentation", t0)
        return res

    def cnn_classifier(self) -> CNNClassificationResult:
        """CNN classification with CBAM attention (or Grad-CAM) focus."""
        if self.alignment is None:
            self.geometry_verification()
        t0 = time.perf_counter()
        tb = self.toolbox
        size = tb.settings.cnn_input_size
        x = images_to_tensor(self.working_image, size)
        with torch.no_grad():
            probs = torch.softmax(tb.model(x), dim=1)[0].numpy()
        latency = (time.perf_counter() - t0) * 1e3
        heat = cbam_attention_map(tb.model, x)
        source = "cbam_spatial_attention"
        if heat is None:
            heat, _ = GradCAM(tb.model, tb.model.gradcam_layer)(x)
            source = "grad_cam"
        self.heatmap = heat
        scale = self.working_image.shape[0] / size
        (px, py), (x0, y0, x1, y1) = attention_peak(heat)
        idx = int(np.argmax(probs))
        res = CNNClassificationResult(
            model_name=tb.model_name,
            predicted_class=CLASS_NAMES[idx],
            confidence=round(float(probs[idx]), 4),
            probabilities={c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs, strict=True)},
            attention_source=source,
            attention_peak_xy=(int(px * scale), int(py * scale)),
            attention_bbox_xyxy=(
                int(x0 * scale),
                int(y0 * scale),
                int(x1 * scale),
                int(y1 * scale),
            ),
            latency_ms=round(latency, 2),
        )
        self.results["cnn_classifier"] = res
        self._timed("cnn_classifier", t0)
        return res

    def visual_rag(self, k: int | None = None) -> list[RetrievedHistoricalCase]:
        """Top-k similar historical QA cases by embedding cosine similarity."""
        if self.alignment is None:
            self.geometry_verification()
        t0 = time.perf_counter()
        k = k or self.toolbox.settings.rag_top_k
        hits = self.toolbox.vector_store.query(self.working_image, k)
        res = [
            RetrievedHistoricalCase(
                case_id=h.case.case_id,
                class_name=h.case.class_name,
                similarity=round(h.similarity, 4),
                root_cause=h.case.root_cause,
                corrective_action=h.case.corrective_action,
                qa_reference=h.case.qa_reference,
            )
            for h in hits
        ]
        self.results["visual_rag"] = res
        self._timed("visual_rag", t0)
        return res

    # ------------------------------------------------------------------ dispatch
    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Execute a tool by name and return its JSON-serialisable output."""
        args = arguments or {}
        dispatch = {
            "classical_gate": self.classical_gate,
            "geometry_verification": self.geometry_verification,
            "roi_segmentation": self.roi_segmentation,
            "cnn_classifier": self.cnn_classifier,
            "visual_rag": self.visual_rag,
        }
        if name not in dispatch:
            raise KeyError(f"unknown tool {name!r}")
        out = dispatch[name](**args)
        if isinstance(out, list):
            return [o.model_dump(mode="json") for o in out]
        return out.model_dump(mode="json")

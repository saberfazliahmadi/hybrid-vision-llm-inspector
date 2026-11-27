"""Strict Pydantic v2 schemas for tool outputs and grounded inspection reports."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

TOOL_NAMES: tuple[str, ...] = (
    "classical_gate",
    "geometry_verification",
    "roi_segmentation",
    "cnn_classifier",
    "visual_rag",
)


class StrictModel(BaseModel):
    """Base model forbidding unknown fields."""

    model_config = ConfigDict(extra="forbid")


class InspectionVerdict(StrEnum):
    """Final shop-floor verdict."""

    PASS = "PASS"
    FAIL_SCRATCH = "FAIL_SCRATCH"
    FAIL_CORROSION = "FAIL_CORROSION"
    FAIL_GEOMETRY = "FAIL_GEOMETRY"
    MANUAL_REVIEW = "MANUAL_REVIEW"


CLASS_TO_VERDICT: dict[str, InspectionVerdict] = {
    "pass_ok": InspectionVerdict.PASS,
    "surface_scratch": InspectionVerdict.FAIL_SCRATCH,
    "pit_corrosion": InspectionVerdict.FAIL_CORROSION,
    "geometric_defect": InspectionVerdict.FAIL_GEOMETRY,
}


class ClassicalGateResult(StrictModel):
    """Image-quality gate against the golden reference."""

    l1_histogram_drift: float = Field(ge=0.0, le=2.0)
    l2_histogram_drift: float = Field(ge=0.0)
    drift_threshold: float
    drift_ok: bool
    salt_pepper_fraction: float = Field(ge=0.0, le=1.0)
    denoised: bool
    mean_intensity: float
    clipped_fraction: float = Field(ge=0.0, le=1.0)
    p90_intensity: float
    passed: bool
    notes: list[str] = Field(default_factory=list)


class HoleStatus(StrictModel):
    """Verification of one mounting hole."""

    index: int = Field(ge=0)
    expected_xy: tuple[float, float]
    detected_xy: tuple[float, float] | None
    detected_radius_px: float | None
    hough_vote_ratio: float
    bore_contrast: float
    present: bool


class GeometryVerification(StrictModel):
    """SIFT/RANSAC registration and Hough-based geometry checks."""

    alignment_success: bool
    n_sift_matches: int = Field(ge=0)
    n_ransac_inliers: int = Field(ge=0)
    inlier_ratio: float = Field(ge=0.0, le=1.0)
    rotation_deg: float
    translation_px: tuple[float, float]
    reprojection_error_px: float | None
    holes_expected: int = 4
    holes_detected: int = Field(ge=0)
    missing_hole_indices: list[int] = Field(default_factory=list)
    holes: list[HoleStatus] = Field(default_factory=list)
    border_lines_matched: int = Field(ge=0, le=4)
    border_side_support: list[float] = Field(default_factory=list)
    border_intact: bool
    geometry_ok: bool


class ROIAnomaly(StrictModel):
    """One anomaly crop proposed for downstream analysis."""

    roi_id: int = Field(ge=0)
    bbox_xyxy: tuple[int, int, int, int]
    area_px: int = Field(ge=0)
    mean_anomaly_score: float
    centroid_xy: tuple[float, float]


class ROISummary(StrictModel):
    """Segmentation summary including token-cost telemetry."""

    method: str
    anomalies: list[ROIAnomaly] = Field(default_factory=list)
    n_instances: int = Field(ge=0)
    anomaly_area_fraction: float = Field(ge=0.0, le=1.0)
    full_frame_tokens: int = Field(ge=0)
    roi_tokens: int = Field(ge=0)
    token_savings_estimate_pct: float = Field(ge=0.0, le=100.0)


class CNNClassificationResult(StrictModel):
    """CNN prediction with attention focus."""

    model_name: str
    predicted_class: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    attention_source: str
    attention_peak_xy: tuple[int, int]
    attention_bbox_xyxy: tuple[int, int, int, int]
    latency_ms: float = Field(ge=0.0)


class RetrievedHistoricalCase(StrictModel):
    """A similar historical case from the visual RAG store."""

    case_id: str
    class_name: str
    similarity: float
    root_cause: str
    corrective_action: str
    qa_reference: str


class EvidenceCitation(StrictModel):
    """A claim grounded in a specific tool output field."""

    tool: str
    field: str
    value: str
    claim: str

    @field_validator("tool")
    @classmethod
    def _known_tool(cls, v: str) -> str:
        if v not in TOOL_NAMES:
            raise ValueError(f"unknown tool {v!r}; must be one of {TOOL_NAMES}")
        return v


class LLMDraftReport(StrictModel):
    """The structured output the LLM must produce (validated before use)."""

    verdict: InspectionVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=10, max_length=1500)
    evidence: list[EvidenceCitation] = Field(min_length=1)
    recommended_action: str = Field(min_length=5, max_length=800)


class TelemetrySummary(StrictModel):
    """Token, cost and latency telemetry."""

    provider: str
    model: str
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    full_frame_image_tokens: int = Field(ge=0)
    roi_image_tokens: int = Field(ge=0)
    image_token_savings_pct: float = Field(ge=0.0, le=100.0)
    stage_latency_ms: dict[str, float]
    total_latency_ms: float = Field(ge=0.0)
    estimated_cost_usd: float = Field(ge=0.0)
    llm_fallback_used: bool = False


class GroundedInspectionReport(StrictModel):
    """Final validated report returned by the orchestrator and the API."""

    part_id: str
    verdict: InspectionVerdict
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str
    evidence: list[EvidenceCitation] = Field(min_length=1)
    recommended_action: str
    llm_proposed_verdict: InspectionVerdict | None = None
    guardrail_overrides: list[str] = Field(default_factory=list)
    classical_gate: ClassicalGateResult
    geometry: GeometryVerification
    roi: ROISummary
    cnn: CNNClassificationResult
    retrieved_cases: list[RetrievedHistoricalCase] = Field(default_factory=list)
    telemetry: TelemetrySummary

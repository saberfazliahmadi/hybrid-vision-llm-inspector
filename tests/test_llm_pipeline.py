"""End-to-end tests of the orchestrator, guardrails and FastAPI service (mock mode)."""

from __future__ import annotations

import json
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from vision_llm_inspector.api import main as api
from vision_llm_inspector.cnn.architectures import build_model
from vision_llm_inspector.config import Settings
from vision_llm_inspector.data.industrial_generator import IndustrialPartGenerator
from vision_llm_inspector.llm_integration.orchestrator import (
    HybridInspectionOrchestrator,
    parse_llm_json,
)
from vision_llm_inspector.llm_integration.providers import LLMProvider, LLMResponse, get_provider
from vision_llm_inspector.llm_integration.schemas import (
    EvidenceCitation,
    GroundedInspectionReport,
    InspectionVerdict,
    LLMDraftReport,
)
from vision_llm_inspector.llm_integration.tools import (
    TOOL_SCHEMAS,
    InspectionToolbox,
    to_gemini_tools,
)
from vision_llm_inspector.retrieval.cnn_vector_store import build_vector_store


@pytest.fixture(scope="module")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return Settings(artifacts_dir=tmp_path_factory.mktemp("artifacts"), llm_provider="mock")


@pytest.fixture(scope="module")
def orchestrator(settings: Settings) -> HybridInspectionOrchestrator:
    torch.manual_seed(0)
    model = build_model("resnet_cbam").eval()  # untrained: guardrails must not depend on accuracy
    store = build_vector_store(model, n_per_class=2, seed=settings.seed)
    toolbox = InspectionToolbox(settings, model, "resnet_cbam", store)
    return HybridInspectionOrchestrator(settings, toolbox=toolbox)


@pytest.fixture(scope="module")
def generator(settings: Settings) -> IndustrialPartGenerator:
    return IndustrialPartGenerator(settings.inspection_size, seed=settings.seed)


def _missing_hole_sample(gen: IndustrialPartGenerator) -> Any:
    for i in range(200):
        s = gen.generate("geometric_defect", i, misalign=True)
        if s.defect_subtype.startswith("missing_hole"):
            return s
    raise AssertionError("no missing-hole sample found")


class AlwaysPassProvider(LLMProvider):
    """A 'hallucinating' LLM that always claims PASS."""

    name = "always_pass"

    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        draft = {
            "verdict": "PASS",
            "confidence": 0.99,
            "summary": "Everything looks perfect to me.",
            "evidence": [
                {
                    "tool": "cnn_classifier",
                    "field": "predicted_class",
                    "value": "pass_ok",
                    "claim": "looks fine",
                }
            ],
            "recommended_action": "Ship it immediately.",
        }
        return LLMResponse(json.dumps(draft), "fake", 10, 10, 1.0)


class GarbageProvider(LLMProvider):
    """An LLM returning schema-invalid output."""

    name = "garbage"

    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        return LLMResponse('```json\n{"verdict": "MAYBE", "confidence": 7}\n```', "fake", 5, 5, 1.0)


def test_schema_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        LLMDraftReport.model_validate(
            {
                "verdict": "MAYBE",
                "confidence": 0.5,
                "summary": "x" * 20,
                "evidence": [],
                "recommended_action": "none!",
            }
        )
    with pytest.raises(ValueError):
        EvidenceCitation(tool="made_up_tool", field="f", value="v", claim="c")
    assert parse_llm_json('noise ```json {"a": 1} ``` tail') == {"a": 1}


def test_tool_schemas_are_openai_and_gemini_compatible() -> None:
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert names == {
        "classical_gate",
        "geometry_verification",
        "roi_segmentation",
        "cnn_classifier",
        "visual_rag",
    }
    decls = to_gemini_tools()[0]["functionDeclarations"]
    assert {d["name"] for d in decls} == names
    assert all("additionalProperties" not in d["parameters"] for d in decls)


def test_end_to_end_mock_report_is_valid(
    orchestrator: HybridInspectionOrchestrator, generator: IndustrialPartGenerator
) -> None:
    sample = generator.generate("pit_corrosion", 1, misalign=True, noise=0.02)
    report, session = orchestrator.inspect(sample.image, part_id="corrosion-1")
    roundtrip = GroundedInspectionReport.model_validate_json(report.model_dump_json())
    assert roundtrip == report
    assert report.classical_gate.denoised  # 2 % salt-and-pepper must trigger the median filter
    assert report.geometry.alignment_success and report.geometry.holes_detected == 4
    assert report.roi.anomalies and report.roi.token_savings_estimate_pct > 50
    assert report.telemetry.provider == "mock" and report.telemetry.estimated_cost_usd == 0.0
    assert set(report.telemetry.stage_latency_ms) >= {
        "classical_gate",
        "geometry_verification",
        "roi_segmentation",
        "cnn_classifier",
        "visual_rag",
        "llm",
    }
    assert len(report.retrieved_cases) == orchestrator.settings.rag_top_k
    assert all(
        e.tool
        in {
            "classical_gate",
            "geometry_verification",
            "roi_segmentation",
            "cnn_classifier",
            "visual_rag",
        }
        for e in report.evidence
    )
    assert session.heatmap is not None
    # Deterministic: identical input -> identical verdict and evidence.
    report2, _ = orchestrator.inspect(sample.image, part_id="corrosion-1")
    assert report2.verdict == report.verdict and report2.evidence == report.evidence


def test_guardrail_blocks_hallucinated_pass_on_missing_hole(
    orchestrator: HybridInspectionOrchestrator,
    generator: IndustrialPartGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _missing_hole_sample(generator)
    monkeypatch.setattr(orchestrator, "_provider", lambda name: (AlwaysPassProvider(), []))
    report, _ = orchestrator.inspect(sample.image, part_id="missing-hole")
    assert report.llm_proposed_verdict == InspectionVerdict.PASS
    assert report.verdict == InspectionVerdict.FAIL_GEOMETRY
    assert report.geometry.missing_hole_indices
    assert any("PASS -> FAIL_GEOMETRY" in o for o in report.guardrail_overrides)
    assert report.recommended_action != "Ship it immediately."


def test_guardrail_blocks_pass_with_anomaly_rois(
    orchestrator: HybridInspectionOrchestrator,
    generator: IndustrialPartGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = generator.generate("surface_scratch", 0, misalign=True)
    monkeypatch.setattr(orchestrator, "_provider", lambda name: (AlwaysPassProvider(), []))
    report, _ = orchestrator.inspect(sample.image)
    assert report.verdict != InspectionVerdict.PASS
    assert report.guardrail_overrides


def test_invalid_llm_output_falls_back_to_deterministic_draft(
    orchestrator: HybridInspectionOrchestrator,
    generator: IndustrialPartGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = generator.generate("pass_ok", 0)
    monkeypatch.setattr(orchestrator, "_provider", lambda name: (GarbageProvider(), []))
    report, _ = orchestrator.inspect(sample.image)
    assert report.telemetry.llm_fallback_used
    assert any("schema validation" in o for o in report.guardrail_overrides)


def test_underexposed_image_is_routed_to_manual_review(
    orchestrator: HybridInspectionOrchestrator, generator: IndustrialPartGenerator
) -> None:
    from vision_llm_inspector.data.industrial_generator import apply_illumination_drift

    dark = apply_illumination_drift(generator.generate("pass_ok", 2).image, gain=0.45)
    report, _ = orchestrator.inspect(dark)
    assert not report.classical_gate.passed
    assert report.verdict == InspectionVerdict.MANUAL_REVIEW
    in_spec = generator.generate("pass_ok", 2, misalign=True, drift=(0.82, -15.0)).image
    assert orchestrator.inspect(in_spec)[0].classical_gate.passed


def test_missing_api_key_falls_back_to_mock(
    orchestrator: HybridInspectionOrchestrator, generator: IndustrialPartGenerator
) -> None:
    orchestrator.settings.openai_api_key = None
    report, _ = orchestrator.inspect(generator.generate("pass_ok", 1).image, provider="openai")
    assert report.telemetry.provider == "mock"
    assert any("unavailable" in o for o in report.guardrail_overrides)
    assert get_provider("mock", orchestrator.settings).name == "mock"


@pytest.fixture()
def client(
    orchestrator: HybridInspectionOrchestrator, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    monkeypatch.setattr(api, "get_orchestrator", lambda name: orchestrator)
    monkeypatch.setattr(api, "get_settings", lambda: settings)
    return TestClient(api.app)


def test_api_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_api_inspect_sample_and_upload(
    client: TestClient, generator: IndustrialPartGenerator
) -> None:
    r = client.post("/inspect", data={"sample_id": "geometric_defect-3", "llm_provider": "mock"})
    assert r.status_code == 200, r.text
    report = GroundedInspectionReport.model_validate(r.json())
    assert report.part_id == "geometric_defect-3"

    img = generator.generate("surface_scratch", 4, misalign=True).image
    ok, png = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    r = client.post("/inspect", files={"file": ("part.png", png.tobytes(), "image/png")})
    assert r.status_code == 200, r.text
    assert GroundedInspectionReport.model_validate(r.json()).part_id == "part.png"


def test_api_inspect_validation_errors(client: TestClient) -> None:
    assert client.post("/inspect", data={"sample_id": "nonsense"}).status_code == 422
    assert client.post("/inspect").status_code == 422
    bad = client.post("/inspect", files={"file": ("x.png", b"not an image", "image/png")})
    assert bad.status_code == 422


def test_api_rejects_oversized_uploads(client: TestClient) -> None:
    too_big = b"\x00" * (api.MAX_UPLOAD_BYTES + 1)
    r = client.post("/inspect", files={"file": ("big.png", too_big, "image/png")})
    assert r.status_code == 413, r.text

    # Small file, huge resolution: rejected from the header before any full decode.
    ok, wide = cv2.imencode(".png", np.zeros((8, api.MAX_IMAGE_SIDE + 1, 3), np.uint8))
    assert ok and len(wide) < api.MAX_UPLOAD_BYTES
    r = client.post("/inspect", files={"file": ("wide.png", wide.tobytes(), "image/png")})
    assert r.status_code == 422 and "4096x4096" in r.json()["detail"]

    r = client.post("/segment", files={"file": ("big.png", too_big, "image/png")})
    assert r.status_code == 413


def test_api_segment_and_benchmark(client: TestClient, settings: Settings) -> None:
    r = client.post("/segment", data={"sample_id": "pit_corrosion-2"})
    assert r.status_code == 200, r.text
    methods = {m["method"]: m["n_segments"] for m in r.json()["results"]}
    assert methods["raw_watershed"] > methods["marker_watershed"]
    assert client.get("/benchmark/summary").status_code == 404
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)
    (settings.metrics_dir / "ablation_results.json").write_text(json.dumps({"ok": True}))
    assert client.get("/benchmark/summary").json() == {"ok": True}


def test_quick_train_fallback_creates_checkpoint(settings: Settings) -> None:
    from vision_llm_inspector.cnn.trainer import get_or_train_model

    model, trained = get_or_train_model(
        "mobilenet_se", settings.checkpoints_dir, quick_epochs=1, n_per_class=4
    )
    assert trained and (settings.checkpoints_dir / "mobilenet_se.pt").exists()
    _, trained_again = get_or_train_model("mobilenet_se", settings.checkpoints_dir)
    assert not trained_again
    assert model(torch.zeros(1, 3, 128, 128)).shape == (1, 4)
    assert np.isfinite(model(torch.zeros(1, 3, 128, 128)).detach().numpy()).all()


# ----------------------------------------------------------------------------- action consistency
_EDGE_CASE = {
    "case_id": "QA-2024-0001",
    "class_name": "geometric_defect",
    "similarity": 0.9,
    "root_cause": "Edge chip from clamping impact or fixture collision.",
    "corrective_action": "Inspect clamping force, fixture alignment and edge milling/deburring; scrap chipped parts.",
    "qa_reference": "ISO 2768-1 general dimensional tolerances; ISO 13715 edges.",
}
_HOLE_CASE = {
    "case_id": "QA-2024-0002",
    "class_name": "geometric_defect",
    "similarity": 0.8,
    "root_cause": "Broken or skipped drill in CNC program (missing/deformed bore).",
    "corrective_action": "Stop machine; check for drill breakage; 100% check the bore pattern.",
    "qa_reference": "ISO 1101 geometrical tolerancing (position of holes).",
}


def _geometry_evidence(missing: list[int], border_intact: bool, rag: list[dict]) -> dict[str, Any]:
    return {
        "geometry_verification": {
            "alignment_success": True,
            "missing_hole_indices": missing,
            "border_intact": border_intact,
        },
        "visual_rag": rag,
    }


def _is_hole_action(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ("drill", "bore", "hole")) and not any(
        k in low for k in ("edge", "chip", "clamp", "milling")
    )


def test_select_action_prefers_drilling_case_for_missing_hole() -> None:
    from vision_llm_inspector.llm_integration.providers import select_corrective_action

    # Edge-chip case is the most similar, but the geometry tool proved a missing hole.
    ev = _geometry_evidence([1], True, [_EDGE_CASE, _HOLE_CASE])
    action = select_corrective_action(InspectionVerdict.FAIL_GEOMETRY, ev)
    assert "QA-2024-0002" in action and _is_hole_action(action)
    # No drilling case retrieved -> canonical drilling action, never the edge-chip one.
    action = select_corrective_action(
        InspectionVerdict.FAIL_GEOMETRY, _geometry_evidence([0], True, [_EDGE_CASE])
    )
    assert "QA-2024-0001" not in action and _is_hole_action(action)


def test_select_action_cites_edge_case_for_broken_border() -> None:
    from vision_llm_inspector.llm_integration.providers import select_corrective_action

    ev = _geometry_evidence([], False, [_HOLE_CASE, _EDGE_CASE])
    action = select_corrective_action(InspectionVerdict.FAIL_GEOMETRY, ev).lower()
    assert "qa-2024-0001" in action and "edge" in action and "drill" not in action


def test_missing_hole_report_has_drilling_action(
    orchestrator: HybridInspectionOrchestrator, generator: IndustrialPartGenerator
) -> None:
    sample = _missing_hole_sample(generator)
    report, _ = orchestrator.inspect(sample.image, part_id="missing-hole-action")
    assert report.verdict == InspectionVerdict.FAIL_GEOMETRY
    assert report.geometry.missing_hole_indices
    assert _is_hole_action(report.recommended_action), report.recommended_action


class EdgeActionProvider(LLMProvider):
    """An LLM that gets the verdict right but recommends the wrong (edge-chip) action."""

    name = "edge_action"

    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        draft = {
            "verdict": "FAIL_GEOMETRY",
            "confidence": 0.9,
            "summary": "Geometric defect detected on the plate.",
            "evidence": [
                {
                    "tool": "geometry_verification",
                    "field": "holes_detected",
                    "value": "3",
                    "claim": "3/4 holes",
                }
            ],
            "recommended_action": "Inspect clamping force and scrap chipped parts.",
        }
        return LLMResponse(json.dumps(draft), "fake", 10, 10, 1.0)


def test_llm_edge_action_replaced_for_missing_hole(
    orchestrator: HybridInspectionOrchestrator,
    generator: IndustrialPartGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = _missing_hole_sample(generator)
    monkeypatch.setattr(orchestrator, "_provider", lambda name: (EdgeActionProvider(), []))
    report, _ = orchestrator.inspect(sample.image)
    assert report.verdict == InspectionVerdict.FAIL_GEOMETRY
    assert _is_hole_action(report.recommended_action)
    assert any("recommended action replaced" in o for o in report.guardrail_overrides)

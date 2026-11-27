"""Deterministic-first hybrid inspection orchestrator.

1. Classical CV gate (L1 drift, impulse-noise detection + median denoising).
2. SIFT/RANSAC registration, Hough hole verification, border check.
3. ROI segmentation (crops + token savings).
4. CNN classification + CBAM / Grad-CAM focus.
5. Visual RAG lookup of similar historical cases.
6. The LLM receives ONLY compact verified evidence and drafts a report, which is
   schema-validated and then subjected to deterministic safety guardrails
   (e.g. a PASS can never survive missing mounting holes).
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from numpy.typing import NDArray
from pydantic import ValidationError

from vision_llm_inspector.cnn.trainer import get_or_train_model
from vision_llm_inspector.config import Settings, get_settings
from vision_llm_inspector.llm_integration.providers import (
    SYSTEM_PROMPT,
    LLMProvider,
    LLMResponse,
    MockProvider,
    ProviderConfigurationError,
    deterministic_draft,
    estimate_tokens,
    geometric_failure_mode,
    get_provider,
    select_corrective_action,
    text_matches_mode,
)
from vision_llm_inspector.llm_integration.schemas import (
    EvidenceCitation,
    GroundedInspectionReport,
    InspectionVerdict,
    LLMDraftReport,
    TelemetrySummary,
)
from vision_llm_inspector.llm_integration.tools import InspectionSession, InspectionToolbox
from vision_llm_inspector.retrieval.cnn_vector_store import build_vector_store

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_llm_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from an LLM response (tolerates code fences)."""
    match = _JSON_RE.search(text)
    if not match:
        raise ValueError("no JSON object found in LLM response")
    return json.loads(match.group(0))


def compact_evidence(session: InspectionSession) -> dict[str, Any]:
    """Compact, verified tool evidence sent to the LLM (no pixels)."""
    r = session.results
    geo = r["geometry_verification"].model_dump(mode="json")
    geo.pop("holes", None)  # per-hole detail is summarised by holes_detected / missing indices
    roi = r["roi_segmentation"].model_dump(mode="json")
    roi["anomalies"] = roi["anomalies"][:5]
    return {
        "part_id": session.part_id,
        "classical_gate": r["classical_gate"].model_dump(mode="json"),
        "geometry_verification": geo,
        "roi_segmentation": roi,
        "cnn_classifier": r["cnn_classifier"].model_dump(mode="json"),
        "visual_rag": [c.model_dump(mode="json") for c in r["visual_rag"]],
    }


def apply_guardrails(
    draft: LLMDraftReport, evidence: dict[str, Any]
) -> tuple[InspectionVerdict, float, list[str]]:
    """Deterministic safety overrides on top of the LLM's proposed verdict.

    Rules (hard evidence beats generated text):

    * Severe image-quality failure -> MANUAL_REVIEW.
    * Registered part with missing/deformed holes -> FAIL_GEOMETRY.
    * Failed registration -> no automatic PASS (MANUAL_REVIEW).
    * PASS with a broken plate border, segmented anomalies or a confident CNN defect
      prediction -> MANUAL_REVIEW.
    * FAIL_GEOMETRY without any geometric or ROI evidence -> MANUAL_REVIEW.
    """
    verdict, conf = draft.verdict, draft.confidence
    notes: list[str] = []
    gate, geo = evidence["classical_gate"], evidence["geometry_verification"]
    roi, cnn = evidence["roi_segmentation"], evidence["cnn_classifier"]

    def override(new: InspectionVerdict, new_conf: float, reason: str) -> None:
        nonlocal verdict, conf
        if verdict != new:
            notes.append(f"{verdict.value} -> {new.value}: {reason}")
            verdict, conf = new, new_conf

    if not gate["passed"]:
        override(InspectionVerdict.MANUAL_REVIEW, 0.5, "classical image-quality gate failed")
    elif geo["alignment_success"] and geo["missing_hole_indices"]:
        override(
            InspectionVerdict.FAIL_GEOMETRY,
            max(conf, 0.95),
            f"Hough verification: hole(s) {geo['missing_hole_indices']} missing/deformed",
        )
    elif verdict == InspectionVerdict.PASS:
        if not geo["alignment_success"]:
            override(
                InspectionVerdict.MANUAL_REVIEW, 0.5, "registration failed; geometry unverified"
            )
        elif not geo["border_intact"]:
            override(InspectionVerdict.MANUAL_REVIEW, 0.55, "plate border support below tolerance")
        elif roi["anomalies"]:
            override(
                InspectionVerdict.MANUAL_REVIEW,
                0.55,
                f"{len(roi['anomalies'])} anomaly ROI(s) contradict PASS",
            )
        elif cnn["predicted_class"] != "pass_ok" and cnn["confidence"] >= 0.8:
            override(
                InspectionVerdict.MANUAL_REVIEW,
                0.55,
                "confident CNN defect prediction contradicts PASS",
            )
    elif verdict == InspectionVerdict.FAIL_GEOMETRY:
        geometric_evidence = (
            (not geo["border_intact"])
            or bool(roi["anomalies"])
            or cnn["predicted_class"] == "geometric_defect"
        )
        if not geometric_evidence:
            override(
                InspectionVerdict.MANUAL_REVIEW,
                0.5,
                "FAIL_GEOMETRY without supporting tool evidence",
            )
    return verdict, round(float(min(max(conf, 0.0), 1.0)), 3), notes


def enforce_action_consistency(
    verdict: InspectionVerdict, draft: LLMDraftReport, evidence: dict[str, Any]
) -> tuple[str, str | None]:
    """Keep the recommended action consistent with the final verdict and hard evidence.

    * If a guardrail changed the verdict, the draft's action no longer applies and the
      deterministic action for the final verdict is used.
    * For ``FAIL_GEOMETRY`` with a proven failure mode (missing/deformed hole vs. broken
      border), an action that does not address that mode (e.g. an edge-chip action for
      a missing hole) is replaced by the mode-specific deterministic action.
    """
    deterministic = select_corrective_action(verdict, evidence)
    if verdict != draft.verdict:
        return deterministic, None
    mode = geometric_failure_mode(evidence["geometry_verification"])
    if (
        verdict == InspectionVerdict.FAIL_GEOMETRY
        and mode is not None
        and not text_matches_mode(draft.recommended_action, mode)
    ):
        return (
            deterministic,
            f"recommended action replaced: must address the proven '{mode}' failure mode",
        )
    return draft.recommended_action, None


class HybridInspectionOrchestrator:
    """End-to-end deterministic-first inspection pipeline.

    Args:
        settings: Runtime settings (defaults to environment).
        model_name: CNN architecture (defaults to ``settings.default_cnn_model``).
        provider: LLM provider name (defaults to ``settings.llm_provider``).
        toolbox: Pre-built toolbox (skips model loading; useful for tests).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        provider: str | None = None,
        toolbox: InspectionToolbox | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.default_cnn_model
        self.provider_name = provider or self.settings.llm_provider
        if toolbox is None:
            model, _ = get_or_train_model(
                self.model_name,
                self.settings.checkpoints_dir,
                image_size=self.settings.cnn_input_size,
                quick_epochs=self.settings.quick_train_epochs,
                seed=self.settings.seed,
            )
            store = build_vector_store(
                model,
                n_per_class=25,
                seed=self.settings.seed,
                input_size=self.settings.cnn_input_size,
            )
            toolbox = InspectionToolbox(self.settings, model, self.model_name, store)
        self.toolbox = toolbox

    def _provider(self, name: str) -> tuple[LLMProvider, list[str]]:
        try:
            return get_provider(name, self.settings), []
        except ProviderConfigurationError as exc:
            return MockProvider(), [
                f"provider '{name}' unavailable ({exc}); used deterministic mock"
            ]

    def run_tools(self, image: NDArray, part_id: str = "part") -> InspectionSession:
        """Run all deterministic stages and return the populated session."""
        session = self.toolbox.new_session(image, part_id)
        session.classical_gate()
        session.geometry_verification()
        session.roi_segmentation()
        session.cnn_classifier()
        session.visual_rag()
        return session

    def inspect(
        self, image: NDArray, part_id: str = "part", provider: str | None = None
    ) -> tuple[GroundedInspectionReport, InspectionSession]:
        """Inspect one image and return the validated grounded report plus artefacts."""
        t_start = time.perf_counter()
        session = self.run_tools(image, part_id)
        evidence = compact_evidence(session)
        llm, notes = self._provider(provider or self.provider_name)

        fallback = False
        t0 = time.perf_counter()
        response: LLMResponse | None = None
        try:
            response = llm.generate(SYSTEM_PROMPT, evidence)
            draft = LLMDraftReport.model_validate(parse_llm_json(response.text))
        except (ValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
            notes.append(
                f"LLM output rejected by schema validation ({type(exc).__name__}); used deterministic draft"
            )
            draft, fallback = LLMDraftReport.model_validate(deterministic_draft(evidence)), True
        except Exception as exc:  # network errors, timeouts, HTTP status errors
            notes.append(f"LLM provider error ({type(exc).__name__}); used deterministic draft")
            draft, fallback = LLMDraftReport.model_validate(deterministic_draft(evidence)), True
        session.latencies_ms["llm"] = round((time.perf_counter() - t0) * 1e3, 2)

        verdict, confidence, overrides = apply_guardrails(draft, evidence)
        evidence_list = list(draft.evidence) or [
            EvidenceCitation(
                tool="cnn_classifier",
                field="predicted_class",
                value=evidence["cnn_classifier"]["predicted_class"],
                claim="CNN prediction",
            )
        ]
        roi = evidence["roi_segmentation"]
        prompt_tokens = (
            response.prompt_tokens
            if response
            else estimate_tokens(SYSTEM_PROMPT + json.dumps(evidence))
        )
        completion_tokens = response.completion_tokens if response else 0
        s = self.settings
        cost = (
            prompt_tokens * s.llm_input_usd_per_mtok + completion_tokens * s.llm_output_usd_per_mtok
        ) / 1e6
        if llm.name in ("mock", "ollama"):
            cost = 0.0
        telemetry = TelemetrySummary(
            provider=llm.name,
            model=response.model if response else "deterministic-mock-v1",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            full_frame_image_tokens=roi["full_frame_tokens"],
            roi_image_tokens=roi["roi_tokens"],
            image_token_savings_pct=roi["token_savings_estimate_pct"],
            stage_latency_ms=dict(session.latencies_ms),
            total_latency_ms=round((time.perf_counter() - t_start) * 1e3, 2),
            estimated_cost_usd=round(cost, 6),
            llm_fallback_used=fallback,
        )
        action, action_note = enforce_action_consistency(verdict, draft, evidence)
        if action_note:
            overrides.append(action_note)
        r = session.results
        report = GroundedInspectionReport(
            part_id=part_id,
            verdict=verdict,
            confidence=confidence,
            summary=draft.summary,
            evidence=evidence_list,
            recommended_action=action,
            llm_proposed_verdict=draft.verdict,
            guardrail_overrides=notes + overrides,
            classical_gate=r["classical_gate"],
            geometry=r["geometry_verification"],
            roi=r["roi_segmentation"],
            cnn=r["cnn_classifier"],
            retrieved_cases=r["visual_rag"],
            telemetry=telemetry,
        )
        return report, session

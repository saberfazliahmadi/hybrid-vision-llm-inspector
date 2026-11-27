"""Unified sync/async LLM provider abstraction (mock, Ollama, OpenAI, Gemini).

All network providers use plain ``httpx`` REST calls (no vendor SDK lock-in) and are
asked to return a JSON object matching :class:`LLMDraftReport`. The ``mock`` provider
is fully deterministic: it synthesises the report directly from the verified tool
evidence, so the complete system can be exercised offline without API keys.
"""

from __future__ import annotations

import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

from vision_llm_inspector.config import Settings
from vision_llm_inspector.llm_integration.schemas import CLASS_TO_VERDICT, InspectionVerdict
from vision_llm_inspector.retrieval.cnn_vector_store import DEFECT_KNOWLEDGE


class ProviderConfigurationError(RuntimeError):
    """Raised when a provider is selected without the required configuration."""


@dataclass(frozen=True)
class LLMResponse:
    """Raw provider response with usage telemetry."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 characters per token) for providers without usage data."""
    return max(1, len(text) // 4)


SYSTEM_PROMPT = (
    "You are a quality-assurance engineer for precision machined aluminium plates. "
    "You receive ONLY verified, structured evidence from deterministic computer-vision tools "
    "(no raw image). Produce a JSON object with keys: verdict (one of PASS, FAIL_SCRATCH, "
    "FAIL_CORROSION, FAIL_GEOMETRY, MANUAL_REVIEW), confidence (0-1), summary, evidence "
    "(list of {tool, field, value, claim} where tool is one of classical_gate, "
    "geometry_verification, roi_segmentation, cnn_classifier, visual_rag and field/value quote "
    "the exact tool output), recommended_action. Never claim anything not supported by the "
    "evidence. If evidence conflicts or is weak, choose MANUAL_REVIEW."
)


class LLMProvider(ABC):
    """Abstract provider interface."""

    name: str = "base"

    @abstractmethod
    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        """Return a JSON report for the given evidence (synchronous)."""

    async def agenerate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        """Asynchronous variant (default: run :meth:`generate` in a worker thread)."""
        return await asyncio.to_thread(self.generate, system, evidence)


# ----------------------------------------------------------------------------- actions
#: Keywords identifying which geometric failure mode a text addresses.
FAILURE_MODE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "hole": ("drill", "bore", "hole"),
    "edge": ("edge", "chip", "clamp", "milling"),
}


def geometric_failure_mode(geometry: dict[str, Any]) -> str | None:
    """Failure mode established by *hard* geometric evidence.

    Returns ``"hole"`` if the registered part has missing/deformed holes, ``"edge"`` if
    all holes are intact but the plate border failed, otherwise ``None``.
    """
    if geometry.get("alignment_success") and geometry.get("missing_hole_indices"):
        return "hole"
    if geometry.get("alignment_success") and not geometry.get("border_intact", True):
        return "edge"
    return None


def text_matches_mode(text: str, mode: str) -> bool:
    """``True`` if ``text`` addresses ``mode`` and none of the other failure modes."""
    low = text.lower()
    other = [k for m, kws in FAILURE_MODE_KEYWORDS.items() if m != mode for k in kws]
    return any(k in low for k in FAILURE_MODE_KEYWORDS[mode]) and not any(k in low for k in other)


def select_corrective_action(verdict: InspectionVerdict, evidence: dict[str, Any]) -> str:
    """Deterministic, evidence-consistent recommended action for a verdict.

    For ``FAIL_GEOMETRY`` the retrieved historical cases are filtered to the failure
    mode proven by the geometry tool (drilling for missing/deformed holes, edge/milling
    for a broken border); if no retrieved case matches, the canonical knowledge-base
    action for that mode is used instead. Other FAIL verdicts cite the most similar
    retrieved case of the same class.
    """
    if verdict == InspectionVerdict.PASS:
        return "Release part; continue standard sampling plan."
    if verdict == InspectionVerdict.MANUAL_REVIEW:
        return "Route to manual inspection station; do not release until reviewed."
    rag = evidence.get("visual_rag", [])
    candidates = [c for c in rag if CLASS_TO_VERDICT.get(c["class_name"]) == verdict]
    mode = (
        geometric_failure_mode(evidence["geometry_verification"])
        if verdict == InspectionVerdict.FAIL_GEOMETRY
        else None
    )
    if mode is not None:
        candidates = [
            c
            for c in candidates
            if text_matches_mode(f"{c['root_cause']} {c['corrective_action']}", mode)
        ]
    if candidates:
        top = candidates[0]
        return (
            f"Quarantine part. Historical case {top['case_id']} ({top['root_cause']}): "
            f"{top['corrective_action']} ({top['qa_reference']})"
        )
    if mode is not None:
        entry = next(
            e
            for e in DEFECT_KNOWLEDGE["geometric_defect"]
            if text_matches_mode(f"{e['root_cause']} {e['corrective_action']}", mode)
        )
        return f"Quarantine part. {entry['root_cause']} {entry['corrective_action']} ({entry['qa_reference']})"
    return "Quarantine part and open a nonconformity report."


# ----------------------------------------------------------------------------- mock
def deterministic_draft(evidence: dict[str, Any]) -> dict[str, Any]:
    """Rule-based grounded report used by the mock provider and as a safe fallback."""
    gate = evidence["classical_gate"]
    geo = evidence["geometry_verification"]
    roi = evidence["roi_segmentation"]
    cnn = evidence["cnn_classifier"]
    rag = evidence.get("visual_rag", [])
    cls, conf = cnn["predicted_class"], float(cnn["confidence"])
    rag_classes = [c["class_name"] for c in rag]
    rag_agree = rag_classes.count(cls) / len(rag_classes) if rag_classes else 0.0
    n_roi = len(roi["anomalies"])

    cite = [
        {
            "tool": "cnn_classifier",
            "field": "predicted_class/confidence",
            "value": f"{cls}/{conf:.3f}",
            "claim": f"{cnn['model_name']} predicts {cls} with confidence {conf:.1%}.",
        },
        {
            "tool": "geometry_verification",
            "field": "holes_detected",
            "value": str(geo["holes_detected"]),
            "claim": f"Hough verification found {geo['holes_detected']}/{geo['holes_expected']} mounting holes.",
        },
        {
            "tool": "roi_segmentation",
            "field": "anomalies",
            "value": str(n_roi),
            "claim": f"{n_roi} anomaly ROI(s) segmented; {roi['token_savings_estimate_pct']:.1f}% image tokens saved.",
        },
    ]
    if rag:
        cite.append(
            {
                "tool": "visual_rag",
                "field": "class_name",
                "value": ",".join(rag_classes),
                "claim": f"{rag_agree:.0%} of the top-{len(rag)} historical cases share the predicted class.",
            }
        )

    if not gate["passed"]:
        verdict, confidence = InspectionVerdict.MANUAL_REVIEW, 0.5
        summary = "Image quality gate failed (exposure out of range); automatic decision withheld."
    elif geo["alignment_success"] and geo["missing_hole_indices"]:
        verdict = InspectionVerdict.FAIL_GEOMETRY
        confidence = 0.97
        summary = f"Mounting hole(s) {geo['missing_hole_indices']} missing or deformed per Hough/bore verification."
    elif not geo["alignment_success"]:
        verdict, confidence = InspectionVerdict.MANUAL_REVIEW, 0.5
        summary = "Part could not be registered to the golden reference; geometry unverifiable."
    elif not geo["border_intact"]:
        corroborated = cls == "geometric_defect" and conf >= 0.5
        verdict = (
            InspectionVerdict.FAIL_GEOMETRY if corroborated else InspectionVerdict.MANUAL_REVIEW
        )
        confidence = 0.85 if corroborated else 0.55
        summary = (
            f"Plate border support below tolerance (min {min(geo['border_side_support']):.2f})"
            + (
                " and CNN corroborates a geometric defect."
                if corroborated
                else "; not corroborated by CNN."
            )
        )
    elif conf >= 0.6:
        verdict = CLASS_TO_VERDICT[cls]
        confidence = min(
            0.99,
            0.6 * conf
            + 0.25 * rag_agree
            + 0.15 * (1.0 if (n_roi > 0) != (cls == "pass_ok") else 0.0),
        )
        if cls == "pass_ok" and n_roi > 0 and conf < 0.9:
            verdict, confidence = InspectionVerdict.MANUAL_REVIEW, 0.55
            summary = f"CNN indicates a conforming part but {n_roi} anomaly ROI(s) were segmented."
        elif cls == "geometric_defect" and geo["geometry_ok"] and n_roi == 0:
            verdict, confidence = InspectionVerdict.MANUAL_REVIEW, 0.55
            summary = (
                "CNN suggests a geometric defect, but holes, border and ROI checks are nominal."
            )
        else:
            summary = f"Classified as {cls} ({conf:.1%}); supported by {n_roi} ROI(s) and {rag_agree:.0%} RAG agreement."
    else:
        verdict, confidence = InspectionVerdict.MANUAL_REVIEW, 0.5
        summary = f"Low CNN confidence ({conf:.1%}) for {cls}; human review required."

    action = select_corrective_action(verdict, evidence)
    return {
        "verdict": verdict.value,
        "confidence": round(float(confidence), 3),
        "summary": summary,
        "evidence": cite,
        "recommended_action": action,
    }


class MockProvider(LLMProvider):
    """Deterministic, offline provider (default)."""

    name = "mock"

    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        """Synthesise the grounded report from tool evidence."""
        t0 = time.perf_counter()
        prompt = system + json.dumps(evidence)
        text = json.dumps(deterministic_draft(evidence))
        return LLMResponse(
            text=text,
            model="deterministic-mock-v1",
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - t0) * 1e3,
        )


# ----------------------------------------------------------------------------- HTTP providers
class _HTTPProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.timeout = settings.llm_timeout_s

    def _request(self) -> tuple[str, dict[str, str], dict[str, Any]]:
        raise NotImplementedError

    def _payload(self, system: str, evidence: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _parse(self, data: dict[str, Any]) -> tuple[str, int | None, int | None]:
        raise NotImplementedError

    @property
    def model(self) -> str:
        raise NotImplementedError

    def _finish(
        self, system: str, evidence: dict[str, Any], data: dict[str, Any], t0: float
    ) -> LLMResponse:
        text, p_tok, c_tok = self._parse(data)
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=p_tok
            if p_tok is not None
            else estimate_tokens(system + json.dumps(evidence)),
            completion_tokens=c_tok if c_tok is not None else estimate_tokens(text),
            latency_ms=(time.perf_counter() - t0) * 1e3,
        )

    def generate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        url, headers, params = self._request()
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            r = client.post(
                url, headers=headers, params=params, json=self._payload(system, evidence)
            )
            r.raise_for_status()
            return self._finish(system, evidence, r.json(), t0)

    async def agenerate(self, system: str, evidence: dict[str, Any]) -> LLMResponse:
        url, headers, params = self._request()
        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            r = await client.post(
                url, headers=headers, params=params, json=self._payload(system, evidence)
            )
            r.raise_for_status()
            return self._finish(system, evidence, r.json(), t0)


class OllamaProvider(_HTTPProvider):
    """Local, GDPR-friendly LLM via Ollama's ``/api/chat`` (data never leaves the host)."""

    name = "ollama"

    @property
    def model(self) -> str:
        return self.settings.ollama_model

    def _request(self) -> tuple[str, dict[str, str], dict[str, Any]]:
        return f"{self.settings.ollama_base_url.rstrip('/')}/api/chat", {}, {}

    def _payload(self, system: str, evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(evidence)},
            ],
        }

    def _parse(self, data: dict[str, Any]) -> tuple[str, int | None, int | None]:
        return data["message"]["content"], data.get("prompt_eval_count"), data.get("eval_count")


class OpenAIProvider(_HTTPProvider):
    """OpenAI-compatible Chat Completions endpoint (``OPENAI_API_KEY``)."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        if not settings.openai_api_key:
            raise ProviderConfigurationError("OPENAI_API_KEY is not set")
        super().__init__(settings)

    @property
    def model(self) -> str:
        return self.settings.openai_model

    def _request(self) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        return url, {"Authorization": f"Bearer {self.settings.openai_api_key}"}, {}

    def _payload(self, system: str, evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(evidence)},
            ],
        }

    def _parse(self, data: dict[str, Any]) -> tuple[str, int | None, int | None]:
        usage = data.get("usage", {})
        return (
            data["choices"][0]["message"]["content"],
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )


class GeminiProvider(_HTTPProvider):
    """Google Gemini ``generateContent`` REST endpoint (``GEMINI_API_KEY``)."""

    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        if not settings.gemini_api_key:
            raise ProviderConfigurationError("GEMINI_API_KEY is not set")
        super().__init__(settings)

    @property
    def model(self) -> str:
        return self.settings.gemini_model

    def _request(self) -> tuple[str, dict[str, str], dict[str, Any]]:
        url = f"{self.settings.gemini_base_url.rstrip('/')}/models/{self.model}:generateContent"
        return url, {"x-goog-api-key": str(self.settings.gemini_api_key)}, {}

    def _payload(self, system: str, evidence: dict[str, Any]) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(evidence)}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
        }

    def _parse(self, data: dict[str, Any]) -> tuple[str, int | None, int | None]:
        usage = data.get("usageMetadata", {})
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return text, usage.get("promptTokenCount"), usage.get("candidatesTokenCount")


PROVIDERS: dict[str, type[LLMProvider]] = {
    "mock": MockProvider,
    "ollama": OllamaProvider,
    "openai": OpenAIProvider,
    "gemini": GeminiProvider,
}


def get_provider(name: str, settings: Settings) -> LLMProvider:
    """Instantiate a provider by name.

    Raises:
        ProviderConfigurationError: Unknown provider or missing API key.
    """
    if name not in PROVIDERS:
        raise ProviderConfigurationError(
            f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}"
        )
    if name == "mock":
        return MockProvider()
    return PROVIDERS[name](settings)  # type: ignore[call-arg]

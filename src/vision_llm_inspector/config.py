"""Environment-driven runtime configuration.

All settings have safe, offline defaults so the full pipeline runs on a CPU-only
laptop without API keys. Override any field with an ``INSPECTOR_`` prefixed
environment variable (e.g. ``INSPECTOR_LLM_PROVIDER=ollama``). Provider API keys
use their conventional names (``OPENAI_API_KEY``, ``GEMINI_API_KEY``).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

ProviderName = Literal["mock", "ollama", "openai", "gemini"]
ModelName = Literal["mini_vgg", "mini_inception", "resnet_cbam", "mobilenet_se"]


class Settings(BaseSettings):
    """Runtime settings for the inspection service.

    Attributes:
        artifacts_dir: Directory holding checkpoints and metrics JSON.
        inspection_size: Side length (px) at which the deterministic CV stages run.
        cnn_input_size: Side length (px) the CNN classifiers are trained on.
        default_cnn_model: CNN used by the orchestrator when none is requested.
        llm_provider: LLM backend. ``mock`` is deterministic and needs no network.
        quick_train_epochs: Epochs used when a checkpoint is missing and the
            service trains a fallback model on the fly.
        drift_l1_threshold: L1 histogram distance to the golden reference above which
            drift is flagged (photometric normalisation still compensates it).
        exposure_clip_max: Max fraction of clipped (>= 250) pixels before rejection.
        exposure_p90_min: Min 90th-percentile intensity (under-exposure rejection).
        rag_top_k: Number of historical cases retrieved per inspection.
        seed: Global seed for deterministic data generation and training.
    """

    model_config = SettingsConfigDict(env_prefix="INSPECTOR_", extra="ignore")

    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    inspection_size: int = Field(default=256, ge=96, le=1024)
    cnn_input_size: int = Field(default=128, ge=32, le=512)
    default_cnn_model: ModelName = "resnet_cbam"
    llm_provider: ProviderName = "mock"
    quick_train_epochs: int = Field(default=4, ge=1, le=100)
    drift_l1_threshold: float = Field(default=1.75, gt=0.0, le=2.0)
    exposure_clip_max: float = Field(default=0.10, ge=0.0, le=1.0)
    exposure_p90_min: float = Field(default=110.0, ge=0.0, le=255.0)
    salt_pepper_threshold: float = Field(default=0.004, ge=0.0, le=1.0)
    rag_top_k: int = Field(default=3, ge=1, le=20)
    seed: int = 7

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_model: str = "gemini-2.5-flash"
    llm_timeout_s: float = Field(default=60.0, gt=0.0)
    # Pricing is deliberately not hard-coded; set your provider's current USD prices.
    llm_input_usd_per_mtok: float = Field(default=0.0, ge=0.0)
    llm_output_usd_per_mtok: float = Field(default=0.0, ge=0.0)

    openai_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "INSPECTOR_OPENAI_API_KEY")
    )
    gemini_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "INSPECTOR_GEMINI_API_KEY")
    )

    @property
    def checkpoints_dir(self) -> Path:
        """Directory containing trained model checkpoints."""
        return self.artifacts_dir / "checkpoints"

    @property
    def metrics_dir(self) -> Path:
        """Directory containing small, versioned metrics JSON files."""
        return self.artifacts_dir / "metrics"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached settings instance."""
    return Settings()

"""Runtime configuration, read once from environment variables (and `.env`).

Every tunable threshold lives here so it can be explained and changed in one place.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # --- LLM -------------------------------------------------------------
    model: str = field(default_factory=lambda: os.getenv("SCOUT_MODEL", "claude-opus-5-5"))
    fallback_model: str = field(
        default_factory=lambda: os.getenv("SCOUT_FALLBACK_MODEL", "claude-sonnet-5-5")
    )
    # Claude Opus 5.5 always thinks; effort is the only depth control. "low" keeps
    # extraction calls cheap and fast, the brief writer uses "medium".
    extraction_effort: str = field(default_factory=lambda: os.getenv("SCOUT_EXTRACTION_EFFORT", "low"))
    writing_effort: str = field(default_factory=lambda: os.getenv("SCOUT_WRITING_EFFORT", "medium"))
    llm_max_tokens: int = field(default_factory=lambda: _int("SCOUT_LLM_MAX_TOKENS", 16000))
    llm_timeout_s: int = field(default_factory=lambda: _int("SCOUT_LLM_TIMEOUT_S", 300))
    llm_attempts: int = field(default_factory=lambda: _int("SCOUT_LLM_ATTEMPTS", 3))

    # --- Jobs API (Adzuna) ------------------------------------------------
    adzuna_app_id: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_ID", ""))
    adzuna_app_key: str = field(default_factory=lambda: os.getenv("ADZUNA_APP_KEY", ""))
    adzuna_base_url: str = field(
        default_factory=lambda: os.getenv("ADZUNA_BASE_URL", "https://api.adzuna.com/v1/api/jobs")
    )
    api_timeout_s: float = field(default_factory=lambda: float(os.getenv("ADZUNA_TIMEOUT_S", "20")))
    api_max_attempts: int = field(default_factory=lambda: _int("ADZUNA_MAX_ATTEMPTS", 4))
    results_per_page: int = 50  # Adzuna maximum

    # --- Graph behaviour ----------------------------------------------------
    max_clarify_rounds: int = field(default_factory=lambda: _int("SCOUT_MAX_CLARIFY_ROUNDS", 2))
    max_broaden_retries: int = 2  # fixed by the brief: "at most twice"
    min_relevant_postings: int = field(default_factory=lambda: _int("SCOUT_MIN_RELEVANT_POSTINGS", 30))
    default_target_postings: int = field(default_factory=lambda: _int("SCOUT_TARGET_POSTINGS", 150))
    max_postings: int = field(default_factory=lambda: _int("SCOUT_MAX_POSTINGS", 400))
    max_tool_rounds: int = field(default_factory=lambda: _int("SCOUT_MAX_TOOL_ROUNDS", 4))
    # Batch size for LLM analysis. The brief requires batching above 200 postings;
    # we batch at 50 because per-posting extraction output stays reliable at that size.
    batch_size: int = field(default_factory=lambda: _int("SCOUT_BATCH_SIZE", 50))
    max_parallel_batches: int = field(default_factory=lambda: _int("SCOUT_MAX_PARALLEL_BATCHES", 4))
    require_plan_approval: bool = field(default_factory=lambda: _bool("SCOUT_REQUIRE_PLAN_APPROVAL", False))

    # --- Long-term memory -------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SCOUT_DATA_DIR", ".scout_data")))

    @property
    def has_llm_key(self) -> bool:
        return bool(os.getenv("ANTHROPIC_API_KEY"))

    @property
    def has_jobs_key(self) -> bool:
        return bool(self.adzuna_app_id and self.adzuna_app_key)


# ---------------------------------------------------------------------------
# Confidence thresholds (justified in README "Confidence tags")
# ---------------------------------------------------------------------------
HIGH_CONFIDENCE_MIN_POSTINGS = 30  # stable share/median estimates; IQR well-defined
MEDIUM_CONFIDENCE_MIN_POSTINGS = 10  # enough for a direction, not a precise figure
# Salary spread: if (P75-P25)/median exceeds this, the evidence is "mixed".
SALARY_SPREAD_MIXED = 0.6
# Minimum salaried postings before we recommend a salary band at all.
MIN_SALARIES_FOR_BAND = 5


def get_settings() -> Settings:
    return Settings()

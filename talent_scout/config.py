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
class Provider:
    """An LLM endpoint. `kind` picks the LangChain client; `key_env` None = no key needed."""

    name: str
    kind: str  # "nvidia" (ChatNVIDIA) | "openai" (ChatOpenAI, any OpenAI-compatible API) | "anthropic"
    base_url: str | None
    key_env: str | None
    rpm: int  # client-side throttle, requests per minute
    base_url_env: str | None = None

    def key(self) -> str:
        return os.getenv(self.key_env, "") if self.key_env else "not-needed"

    def url(self) -> str | None:
        return (os.getenv(self.base_url_env) if self.base_url_env else None) or self.base_url

    @property
    def available(self) -> bool:
        return bool(self.key())


# Free providers (see README "Choice of LLM"). Limits are each provider's published free tier.
PROVIDERS: dict[str, Provider] = {
    # A local free-LLM router (e.g. FreeLLMAPI) that itself fails over across free providers.
    "local": Provider("local", "openai", "http://127.0.0.1:31415/v1", "FREELLMAPI_KEY", 60, "FREELLMAPI_BASE_URL"),
    "nvidia": Provider("nvidia", "nvidia", "https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", 30),
    "kilo": Provider("kilo", "openai", "https://api.kilo.ai/api/gateway", None, 3),  # keyless, ~200 req/hour/IP
    "groq": Provider("groq", "openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY", 30),
    "openrouter": Provider("openrouter", "openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", 20),
    "gemini": Provider("gemini", "openai", "https://generativelanguage.googleapis.com/v1beta/openai/",
                       "GEMINI_API_KEY", 10),
    "anthropic": Provider("anthropic", "anthropic", None, "ANTHROPIC_API_KEY", 50),
}

# Ordered fallback chain of "provider:model". Routes whose provider has no key are skipped.
FREE_CHAIN = (
    "local:auto",
    "nvidia:nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b",
    "groq:openai/gpt-oss-120b",
    "gemini:gemini-2.5-flash-lite",
    "openrouter:openai/gpt-oss-120b:free",
    "kilo:nvidia/nemotron-3-ultra-550b-a55b:free",
)
CLAUDE_CHAIN = ("anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5")


def parse_route(route: str) -> tuple[Provider, str]:
    """'nvidia:nvidia/nemotron-3-ultra-550b-a55b' -> (PROVIDERS['nvidia'], 'nvidia/nemotron-...')."""
    name, _, model = route.strip().partition(":")
    if name not in PROVIDERS or not model:
        raise ValueError(f"bad route '{route}': use provider:model with provider in {sorted(PROVIDERS)}")
    return PROVIDERS[name], model


def _default_chain() -> tuple[str, ...]:
    raw = os.getenv("SCOUT_LLM_CHAIN", "").strip()
    if raw:
        return tuple(r.strip() for r in raw.split(",") if r.strip())
    if os.getenv("SCOUT_PROVIDER", "").strip().lower() == "anthropic":
        return CLAUDE_CHAIN
    return FREE_CHAIN


@dataclass(frozen=True)
class Settings:
    # --- LLM -------------------------------------------------------------
    # Ordered fallback chain of "provider:model" routes (SCOUT_LLM_CHAIN). The first
    # available route is the primary model; the rest are fallbacks, tried in order.
    llm_chain: tuple[str, ...] = field(default_factory=_default_chain)
    nvidia_max_tokens: int = field(default_factory=lambda: _int("SCOUT_NVIDIA_MAX_TOKENS", 8192))
    # Claude Opus 5.5 always thinks; effort is the only depth control. "low" keeps
    # extraction calls cheap and fast, the brief writer uses "medium". (Ignored by NVIDIA.)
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
    # Batch size for LLM analysis. The brief requires batching above 200 postings; we
    # batch smaller (50 for Claude, 25 for NVIDIA models) because per-posting extraction
    # output stays reliable at that size. 0 = provider default.
    batch_size: int = field(default_factory=lambda: _int("SCOUT_BATCH_SIZE", 0))
    max_parallel_batches: int = field(default_factory=lambda: _int("SCOUT_MAX_PARALLEL_BATCHES", 0))
    require_plan_approval: bool = field(default_factory=lambda: _bool("SCOUT_REQUIRE_PLAN_APPROVAL", False))

    # --- Long-term memory -------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SCOUT_DATA_DIR", ".scout_data")))

    def __post_init__(self):
        for route in self.llm_chain:
            parse_route(route)  # fail fast on a typo in SCOUT_LLM_CHAIN
        # Claude handles bigger batches and more parallel calls than free tiers allow.
        claude_only = all(r.startswith("anthropic:") for r in self.llm_chain)
        object.__setattr__(self, "batch_size", self.batch_size or (50 if claude_only else 25))
        object.__setattr__(self, "max_parallel_batches", self.max_parallel_batches or (4 if claude_only else 2))

    @property
    def available_routes(self) -> list[str]:
        """Chain routes whose provider is configured (has a key, or needs none)."""
        return [r for r in self.llm_chain if parse_route(r)[0].available]

    @property
    def model(self) -> str:
        routes = self.available_routes
        return routes[0] if routes else "(none)"

    @property
    def fallback_model(self) -> str:
        routes = self.available_routes
        return ", ".join(routes[1:]) or "(none)"

    @property
    def nvidia_api_key(self) -> str:
        return os.getenv("NVIDIA_API_KEY", "")

    @property
    def llm_key_name(self) -> str:
        keys = sorted({p.key_env for p in (parse_route(r)[0] for r in self.llm_chain) if p.key_env})
        return "an LLM key (" + " / ".join(keys) + ")"

    @property
    def has_llm_key(self) -> bool:
        return bool(self.available_routes)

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

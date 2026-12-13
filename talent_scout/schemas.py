"""Pydantic models.

Three groups:

1. Domain records (`HiringRequest`, `Posting`, ...) are stored in graph state.
2. LLM-facing schemas (`RequestAssessment`, `SearchPlan`, `BatchExtraction`, `BriefDraft`)
   are passed to `with_structured_output`, so the model is constrained to them. They
   avoid JSON-schema keywords that structured outputs reject (min/max etc.); the
   code clamps and validates values after parsing.
3. Output models (`MarketBrief` and parts) form the final deliverable, serialised to
   JSON and rendered to Markdown. Every number in them is computed by code from postings.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

# ---------------------------------------------------------------------------
# Shared vocabularies
# ---------------------------------------------------------------------------

# Countries the Adzuna API covers, with their local currency.
ADZUNA_COUNTRIES: dict[str, tuple[str, str]] = {
    "gb": ("United Kingdom", "GBP"),
    "us": ("United States", "USD"),
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "za": ("South Africa", "ZAR"),
}

CountryCode = Literal[
    "gb", "us", "at", "au", "be", "br", "ca", "ch", "de", "es",
    "fr", "in", "it", "mx", "nl", "nz", "pl", "sg", "za", "unsupported", "unknown",
]
Seniority = Literal["any", "entry", "mid", "senior", "lead"]
WorkMode = Literal["any", "remote", "hybrid", "onsite"]
LocationScope = Literal["city", "metro", "region", "country", "remote", "unknown"]
Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["hour", "day", "week", "month", "year", "unspecified"]


# ---------------------------------------------------------------------------
# 1. Domain records
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """The normalised hiring request. Empty fields are filled by clarification or defaults."""

    raw_text: str = ""
    role: Optional[str] = None
    location: Optional[str] = None
    country: Optional[str] = None  # Adzuna country code, e.g. "in"
    location_scope: LocationScope = "unknown"
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: Optional[str] = None  # ISO code; defaults to the country's currency


class QAPair(BaseModel):
    round: int
    question: str
    answer: str


class Posting(BaseModel):
    """One job posting as returned by the jobs API, trimmed to the fields we use."""

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    area: list[str] = Field(default_factory=list)
    description: str = ""
    created: Optional[str] = None  # ISO-8601
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # Adzuna estimates salaries for some ads
    contract_time: Optional[str] = None
    contract_type: Optional[str] = None
    category: Optional[str] = None
    url: Optional[str] = None
    country: str = ""
    query: str = ""  # which search found it (for run notes)


class FetchRecord(BaseModel):
    """One call to the jobs tool, kept for run notes and debugging."""

    attempt: int  # 0 = first fetch, 1-2 = broaden retries
    what: str
    where: str
    country: str
    page: int = 1
    max_days_old: int = 30
    total_available: Optional[int] = None
    returned: int = 0
    new_unique: int = 0
    error: Optional[str] = None
    caller: Literal["model", "fallback"] = "model"


# ---------------------------------------------------------------------------
# 2. LLM-facing schemas (structured output)
# ---------------------------------------------------------------------------


class ParsedRequest(BaseModel):
    role: Optional[str] = Field(None, description="Specific job role, e.g. 'Software Engineer'. Null if missing.")
    location: Optional[str] = Field(None, description="Searchable location as the user means it, e.g. 'Austin, TX'.")
    country_code: CountryCode = Field(
        "unknown", description="Adzuna country code for the location; 'unsupported' if the country is not covered."
    )
    location_scope: LocationScope = "unknown"
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: Optional[str] = Field(None, description="ISO currency code only if the user asked for one.")


class RequestAssessment(BaseModel):
    """Output of the clarity check: the parsed request plus whether we must ask the user."""

    parsed: ParsedRequest
    is_clear: bool = Field(description="True only if role and location are specific enough to search.")
    ambiguities: list[str] = Field(default_factory=list, description="What is ambiguous or missing.")
    questions: list[str] = Field(
        default_factory=list, description="1-3 targeted questions for the user. Empty when is_clear is true."
    )
    assumptions: list[str] = Field(
        default_factory=list, description="Defaults applied for optional fields (seniority, work mode, currency)."
    )

    @model_validator(mode="after")
    def _unclear_needs_a_reason(self):
        # Weak models sometimes return an empty object ({"is_clear": false}). An
        # "unclear" verdict that names nothing unclear is malformed: raising makes the
        # LLM layer retry and then fall back to the next route.
        if not self.is_clear and not self.ambiguities and not self.questions:
            raise ValueError("is_clear is false but no ambiguities or questions were given")
        return self


class SearchPlan(BaseModel):
    """Search plan drafted by the LLM, editable by the user, clamped by code."""

    title_variants: list[str] = Field(description="2-5 job titles employers use for this role, most common first.")
    broader_titles: list[str] = Field(
        default_factory=list, description="1-3 broader or adjacent titles to use only if too few postings are found."
    )
    where: str = Field(description="Location string for the jobs API ('' for country-wide).")
    broader_where: str = Field(
        "", description="A wider location for a broadened search (e.g. the state or '' for country-wide)."
    )
    country: str = Field(description="Adzuna country code.")
    max_days_old: int = Field(30, description="Date range: only postings from the last N days (7-90).")
    target_postings: int = Field(150, description="How many unique postings to aim for (50-400).")
    exclude_keywords: list[str] = Field(
        default_factory=list, description="Words that mark irrelevant titles, e.g. 'civil' for software roles."
    )
    rationale: str = Field("", description="One sentence on why these titles and location.")


class PayMention(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None
    currency: Optional[str] = None
    period: PayPeriod = "unspecified"


class PostingExtraction(BaseModel):
    posting_id: str
    is_relevant: bool = Field(description="Is this posting actually for the requested role (and seniority if set)?")
    seniority: Literal["entry", "mid", "senior", "lead", "unspecified"] = "unspecified"
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = "unspecified"
    skills: list[str] = Field(
        default_factory=list, description="Canonical names of skills/tools explicitly requested in this posting."
    )
    pay_in_text: Optional[PayMention] = Field(
        None, description="Pay stated in the title/description text, if any. Null if not stated."
    )


class BatchExtraction(BaseModel):
    postings: list[PostingExtraction]


class InsightDraft(BaseModel):
    fact_id: str = Field(description="The id of the computed fact this insight is based on.")
    statement: str = Field(description="One-sentence finding. Use only numbers present in that fact.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers, confidence and counts are attached by code."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(description="4-7 insights, each tied to one fact_id.")
    recommended_title: str = Field(description="Job title to advertise, chosen from the observed titles.")
    title_rationale: str
    lead_skills: list[str] = Field(description="3-6 skills to lead the job description with, from the skill list.")
    outlook_reason: str = Field(description="One line explaining the given hiring outlook rating.")


# ---------------------------------------------------------------------------
# 3. Analysis results and final output
# ---------------------------------------------------------------------------


class BatchResult(BaseModel):
    batch_id: int
    posting_ids: list[str]
    extractions: list[PostingExtraction] = Field(default_factory=list)
    failed: bool = False
    error: Optional[str] = None


class EmployerCount(BaseModel):
    name: str
    postings: int


class DemandStats(BaseModel):
    relevant_postings: int
    # The jobs API's own count of matching postings (largest single query), and whether our
    # sample is truncated: it then holds only the newest postings, which biases recency.
    market_postings_available: Optional[int] = None
    sample_truncated: bool = False
    postings_last_7_days: int
    postings_last_30_days: int
    median_age_days: Optional[float]
    oldest_posting_days: Optional[int]
    distinct_employers: int
    top_employers: list[EmployerCount]
    work_mode_counts: dict[str, int] = Field(default_factory=dict)
    seniority_counts: dict[str, int] = Field(default_factory=dict)


class ConvertedPay(BaseModel):
    """Display-only conversion of the pay figures into the user's preferred currency."""

    currency: str
    rate: float  # 1 unit of local currency = `rate` units of `currency`
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    note: str


class CompensationStats(BaseModel):
    currency: str
    period: Literal["year"] = "year"
    postings_with_pay: int
    disclosure_share: float  # 0..1 of relevant postings
    median: Optional[float] = None
    p25: Optional[float] = None
    p75: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    excluded_predicted: int = 0  # Adzuna-estimated salaries we refused to count
    excluded_outliers: int = 0
    normalisation_notes: list[str] = Field(default_factory=list)
    converted: Optional[ConvertedPay] = None


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float  # of analysed relevant postings
    variants: list[str] = Field(default_factory=list)  # spellings merged into this skill
    example_posting_ids: list[str] = Field(default_factory=list)


class Fact(BaseModel):
    """A computed, citable number. Insights must point to one of these."""

    fact_id: str
    dimension: Literal["demand", "compensation", "skills", "market"]
    text: str
    supporting_postings: int
    confidence: Confidence
    confidence_reason: str


class Insight(BaseModel):
    dimension: str
    statement: str
    confidence: Confidence
    supporting_postings: int
    fact_id: str
    basis: str  # the computed fact it rests on


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: Literal["year"] = "year"
    basis: str
    converted_low: Optional[float] = None
    converted_high: Optional[float] = None
    converted_currency: Optional[str] = None


class Recommendations(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: Optional[SalaryBand]
    lead_skills: list[str]
    notes: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str
    signals: list[str] = Field(default_factory=list)


class EvidenceRef(BaseModel):
    id: str
    title: str
    company: str
    location: str
    created: Optional[str]
    url: Optional[str]


class RunNotes(BaseModel):
    questions_asked: list[QAPair] = Field(default_factory=list)
    plan_review: Optional[str] = None
    search_plan: Optional[SearchPlan] = None
    search_attempts: list[FetchRecord] = Field(default_factory=list)
    broaden_retries_used: int = 0
    postings_fetched: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    batches: int = 0
    failed_batches: int = 0
    sufficient_data: bool = True
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    data_source: str = "Adzuna Jobs API (https://developer.adzuna.com)"
    models: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds"))


class RequestEcho(BaseModel):
    role: str
    location: str
    country: str
    seniority: str
    work_mode: str
    currency: str


class MarketBrief(BaseModel):
    request: RequestEcho
    summary: str
    demand: DemandStats
    compensation: CompensationStats
    skills: list[SkillStat]
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
    evidence: list[EvidenceRef] = Field(default_factory=list)

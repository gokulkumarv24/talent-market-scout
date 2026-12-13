"""Deterministic normalisation: salaries, skills, employers, duplicates, relevance.

Kept out of the LLM on purpose: these rules must be repeatable, testable and
explainable, and every number in the brief is derived from them.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

from .schemas import PayMention, Posting, PostingExtraction

# ---------------------------------------------------------------------------
# Salary
# ---------------------------------------------------------------------------

PERIOD_TO_ANNUAL = {"hour": 2080, "day": 260, "week": 52, "month": 12, "year": 1}

# Plausible annual pay per currency (local units). Used to infer the pay period
# when it isn't stated, and to drop obvious junk (e.g. "1" or "99999999").
ANNUAL_BOUNDS: dict[str, tuple[float, float]] = {
    "USD": (15_000, 1_000_000), "GBP": (12_000, 600_000), "EUR": (12_000, 600_000),
    "CAD": (20_000, 800_000), "AUD": (25_000, 800_000), "NZD": (25_000, 700_000),
    "CHF": (30_000, 900_000), "SGD": (18_000, 900_000), "INR": (100_000, 30_000_000),
    "BRL": (15_000, 2_000_000), "MXN": (60_000, 6_000_000), "PLN": (25_000, 2_000_000),
    "ZAR": (40_000, 6_000_000),
}
# Upper bound for a value to be read as an hourly rate when no period is stated.
HOURLY_MAX: dict[str, float] = {"INR": 5_000, "MXN": 1_500, "ZAR": 1_500, "BRL": 600, "PLN": 600}
DEFAULT_HOURLY_MAX = 250


def infer_period(value: float, currency: str) -> Optional[str]:
    """Guess the pay period of an unlabelled amount from its magnitude."""
    lo, hi = ANNUAL_BOUNDS.get(currency, (10_000, 2_000_000))
    if lo <= value <= hi:
        return "year"
    if lo <= value * 12 <= hi:
        return "month"
    if value <= HOURLY_MAX.get(currency, DEFAULT_HOURLY_MAX) and lo <= value * 2080 <= hi:
        return "hour"
    if lo <= value * 260 <= hi:
        return "day"
    return None


@dataclass
class NormalisedPay:
    annual: Optional[float]  # annualised midpoint in local currency, or None
    status: str  # "adzuna" | "text" | "predicted_excluded" | "none" | "outlier" | "foreign_currency"
    period: Optional[str] = None


def normalise_pay(posting: Posting, extraction: Optional[PostingExtraction], currency: str) -> NormalisedPay:
    """Return the annualised pay midpoint for one posting, or why it has none.

    Priority: advertised salary from the API (if not an Adzuna estimate), then pay
    stated in the posting text (extracted by the LLM). Adzuna "predicted" salaries are
    model estimates, not disclosures, so they are excluded and counted separately.
    """
    lo, hi = posting.salary_min, posting.salary_max
    text_pay: Optional[PayMention] = extraction.pay_in_text if extraction else None
    period_hint = text_pay.period if text_pay and text_pay.period != "unspecified" else None

    if (lo or hi) and not posting.salary_is_predicted:
        source = "adzuna"
    elif text_pay and (text_pay.min or text_pay.max):
        if text_pay.currency and text_pay.currency.upper() != currency.upper():
            return NormalisedPay(None, "foreign_currency")
        lo, hi, source = text_pay.min, text_pay.max, "text"
    elif posting.salary_is_predicted and (lo or hi):
        return NormalisedPay(None, "predicted_excluded")
    else:
        return NormalisedPay(None, "none")

    values = [v for v in (lo, hi) if v and v > 0]
    if not values:
        return NormalisedPay(None, "none")
    mid = sum(values) / len(values)
    period = period_hint or infer_period(mid, currency)
    if period is None:
        return NormalisedPay(None, "outlier")
    annual = mid * PERIOD_TO_ANNUAL[period]
    b_lo, b_hi = ANNUAL_BOUNDS.get(currency, (10_000, 2_000_000))
    if not (b_lo <= annual <= b_hi):
        return NormalisedPay(None, "outlier", period)
    return NormalisedPay(round(annual, 2), source, period)


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default) on sorted data."""
    if not sorted_values:
        raise ValueError("no values")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lower = int(pos)
    frac = pos - lower
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * frac


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------

# normalised key -> canonical display name. Keys are produced by `skill_key`.
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js",
    "react": "React", "reactjs": "React",
    "vue": "Vue.js", "vuejs": "Vue.js",
    "angular": "Angular", "angularjs": "Angular",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "aws": "AWS", "amazonwebservices": "AWS",
    "gcp": "Google Cloud", "googlecloud": "Google Cloud", "googlecloudplatform": "Google Cloud",
    "azure": "Azure", "microsoftazure": "Azure",
    "excel": "Excel", "msexcel": "Excel", "microsoftexcel": "Excel", "advancedexcel": "Excel",
    "powerbi": "Power BI", "microsoftpowerbi": "Power BI", "msbi": "Power BI",
    "tableau": "Tableau",
    "sql": "SQL", "structuredquerylanguage": "SQL",
    "mysql": "MySQL",
    "mssql": "SQL Server", "sqlserver": "SQL Server", "microsoftsqlserver": "SQL Server",
    "python": "Python", "python3": "Python",
    "r": "R", "rprogramming": "R", "rlanguage": "R",
    "ml": "Machine learning", "machinelearning": "Machine learning",
    "ai": "AI", "artificialintelligence": "AI",
    "genai": "Generative AI", "generativeai": "Generative AI",
    "llm": "LLMs", "llms": "LLMs", "largelanguagemodels": "LLMs", "largelanguagemodel": "LLMs",
    "nlp": "NLP", "naturallanguageprocessing": "NLP",
    "golang": "Go", "go": "Go",
    "c#": "C#", "csharp": "C#",
    "c++": "C++", "cpp": "C++",
    "net": ".NET", "dotnet": ".NET", "netcore": ".NET", "aspnet": ".NET",
    "cicd": "CI/CD", "continuousintegration": "CI/CD",
    "scikitlearn": "scikit-learn", "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "spark": "Apache Spark", "apachespark": "Apache Spark", "pyspark": "PySpark",
    "datavisualization": "Data visualisation", "datavisualisation": "Data visualisation",
    "statistics": "Statistics", "statisticalanalysis": "Statistics",
    "communication": "Communication", "communicationskills": "Communication",
    "stakeholdermanagement": "Stakeholder management",
    "problemsolving": "Problem solving",
    "docker": "Docker", "git": "Git", "github": "GitHub", "linux": "Linux",
    "autocad": "AutoCAD", "solidworks": "SolidWorks",
    "restapi": "REST APIs", "restapis": "REST APIs", "rest": "REST APIs", "restfulapis": "REST APIs",
    "etl": "ETL", "datawarehousing": "Data warehousing", "datawarehouse": "Data warehousing",
    "snowflake": "Snowflake", "databricks": "Databricks", "airflow": "Airflow", "apacheairflow": "Airflow",
    "googleanalytics": "Google Analytics", "lookerstudio": "Looker Studio", "googledatastudio": "Looker Studio",
    "agile": "Agile", "scrum": "Scrum", "jira": "Jira",
}


def skill_key(name: str) -> str:
    """Normalise a skill name to a matching key: lower-case, '&'->'and', drop
    whitespace and punctuation except '+' and '#' (so C++ and C# survive)."""
    s = name.strip().lower().replace("&", "and")
    s = re.sub(r"\(.*?\)", "", s)  # "Power BI (DAX)" -> "power bi"
    return re.sub(r"[^a-z0-9+#]", "", s)


# Surface forms scanned for in posting text, to complement the LLM's extraction.
# Deliberately excludes ambiguous short words (Go, R, AI, ML, React, REST, Node, .NET).
_DICTIONARY_SKILLS = [
    "SQL", "MySQL", "PostgreSQL", "Postgres", "SQL Server", "Python", "Java", "JavaScript", "TypeScript",
    "C++", "C#", "Scala", "Excel", "Power BI", "PowerBI", "Tableau", "Looker", "Qlik", "SAS", "SPSS",
    "Machine Learning", "Deep Learning", "Statistics", "Data Visualization", "Data Visualisation", "ETL",
    "Data Warehousing", "Data Modeling", "Data Modelling", "AWS", "Azure", "GCP", "Google Cloud",
    "Snowflake", "Databricks", "Apache Spark", "PySpark", "Hadoop", "Kafka", "Airflow", "dbt",
    "Docker", "Kubernetes", "Git", "Linux", "Jira", "Agile", "Scrum", "Pandas", "NumPy",
    "scikit-learn", "TensorFlow", "PyTorch", "NLP", "Generative AI", "LLMs", "Google Analytics",
    "SAP", "Salesforce", "VBA", "DAX", "Power Query", "AutoCAD", "SolidWorks", "CI/CD", "Microservices",
    "Stakeholder Management", "A/B Testing",
]
_DICTIONARY_RE = [
    (s, re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(s) + r"(?![A-Za-z0-9+#])", re.IGNORECASE))
    for s in _DICTIONARY_SKILLS
]


def dictionary_skills(text: str) -> list[str]:
    """Known skills written verbatim in the text (case-insensitive, whole words)."""
    return [s for s, rx in _DICTIONARY_RE if rx.search(text or "")]


_TRACKING = re.compile(r"[?&](utm_[a-z]+|se|v)=[^&#]*", re.IGNORECASE)


def clean_url(url: Optional[str]) -> Optional[str]:
    """Drop tracking parameters (Adzuna adds utm_source=<your app id>) from evidence links."""
    if not url:
        return url
    cleaned = _TRACKING.sub("", url)
    if "?" not in cleaned and "&" in cleaned:
        cleaned = cleaned.replace("&", "?", 1)
    return cleaned


def canonical_skill_key(name: str) -> str:
    """Key after alias resolution: 'Postgres', 'postgresql' and 'PostgreSQL' all match."""
    key = skill_key(name)
    return skill_key(SKILL_ALIASES[key]) if key in SKILL_ALIASES else key


@dataclass
class SkillAggregate:
    canonical: str
    postings: set[str]
    variants: Counter


def aggregate_skills(per_posting: dict[str, Iterable[str]]) -> list[SkillAggregate]:
    """Count skills once per posting, merging spelling variants.

    `per_posting` maps posting id -> raw skill names from the LLM. Two names are the
    same skill if they map to the same alias or share the same normalised key.
    """
    buckets: dict[str, SkillAggregate] = {}
    raw_spellings: dict[str, Counter] = defaultdict(Counter)
    for posting_id, skills in per_posting.items():
        seen_in_posting: set[str] = set()
        for raw in skills:
            if not raw or not raw.strip():
                continue
            canonical_key = canonical_skill_key(raw)
            if not canonical_key:
                continue
            raw_spellings[canonical_key][raw.strip()] += 1
            if canonical_key in seen_in_posting:
                continue  # count once per posting
            seen_in_posting.add(canonical_key)
            agg = buckets.setdefault(canonical_key, SkillAggregate("", set(), Counter()))
            agg.postings.add(posting_id)
    for canonical_key, agg in buckets.items():
        agg.variants = raw_spellings[canonical_key]
        alias = next((v for k, v in SKILL_ALIASES.items() if skill_key(v) == canonical_key), None)
        agg.canonical = alias or agg.variants.most_common(1)[0][0]
    return sorted(buckets.values(), key=lambda a: (-len(a.postings), a.canonical.lower()))


# ---------------------------------------------------------------------------
# Employers, duplicates, relevance
# ---------------------------------------------------------------------------

_COMPANY_SUFFIX = re.compile(
    r"\b(inc|incorporated|ltd|limited|llc|llp|plc|pvt|private|corp|corporation|co|company|gmbh|ag|sa|bv)\b\.?",
    re.IGNORECASE,
)


def company_key(name: str) -> str:
    s = _COMPANY_SUFFIX.sub(" ", name.lower())
    return re.sub(r"[^a-z0-9]", "", s)


def top_employers(postings: list[Posting], n: int = 5) -> tuple[list[tuple[str, int]], int]:
    """Top employers by posting count (name variants merged) and number of distinct employers."""
    counts: Counter = Counter()
    display: dict[str, Counter] = defaultdict(Counter)
    for p in postings:
        if not p.company or p.company.lower() in {"unknown", "confidential", "n/a"}:
            continue
        key = company_key(p.company)
        if not key:
            continue
        counts[key] += 1
        display[key][p.company] += 1
    ranked = [(display[k].most_common(1)[0][0], c) for k, c in counts.most_common(n)]
    return ranked, len(counts)


def _norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe_postings(postings: list[Posting]) -> tuple[list[Posting], int]:
    """Drop reposts: same normalised title + employer + location under different ids.

    Adzuna aggregates many job boards, so one ad often appears several times.
    Keeps the most recent copy. Returns (unique postings, number removed).
    """
    best: dict[tuple, Posting] = {}
    for p in postings:
        key = (_norm_text(p.title), company_key(p.company), _norm_text(p.location))
        current = best.get(key)
        if current is None or (p.created or "") > (current.created or ""):
            best[key] = p
    unique = list(best.values())
    return unique, len(postings) - len(unique)


_STOP = {"and", "or", "of", "the", "a", "an", "for", "in", "with", "to", "i", "ii", "iii", "-", "&"}


def _tokens(text: str) -> list[str]:
    return [t for t in _norm_text(text).split() if t not in _STOP]


def _token_match(needle: str, hay: list[str]) -> bool:
    # prefix match so "engineer" ~ "engineering", "analyst" ~ "analysts"
    stem = needle[:6] if len(needle) > 6 else needle
    return any(h.startswith(stem) for h in hay)


def is_title_relevant(title: str, title_variants: list[str], exclude_keywords: list[str] | None = None) -> bool:
    """Cheap relevance check used by the 'enough postings?' gate.

    A posting is relevant when every meaningful word of at least one title variant
    appears in its title, and none of the exclusion words do. The LLM makes the
    final, finer relevance call during analysis.
    """
    hay = _tokens(title)
    if not hay:
        return False
    for word in exclude_keywords or []:
        if word and any(_token_match(t, hay) for t in _tokens(word)):
            return False
    for variant in title_variants:
        needles = _tokens(variant)
        if needles and all(_token_match(n, hay) for n in needles):
            return True
    return False


# ---------------------------------------------------------------------------
# Currency requests
# ---------------------------------------------------------------------------

_CURRENCY_WORDS: dict[str, tuple[str, ...]] = {
    "USD": ("usd", "us$", "$", "dollar"), "INR": ("inr", "₹", "rupee", "rs."), "GBP": ("gbp", "£", "pound", "sterling"),
    "EUR": ("eur", "€", "euro"), "CAD": ("cad", "c$"), "AUD": ("aud", "a$"), "SGD": ("sgd", "s$"),
    "CHF": ("chf", "franc"), "NZD": ("nzd",), "BRL": ("brl", "real", "reais"), "MXN": ("mxn", "peso"),
    "PLN": ("pln", "zloty", "złoty"), "ZAR": ("zar", "rand"), "AED": ("aed", "dirham"), "JPY": ("jpy", "¥", "yen"),
}


def currency_mentioned(text: str, code: str) -> bool:
    """Did the user's own words ask for this currency (code, symbol or name)?"""
    text = (text or "").lower()
    for word in _CURRENCY_WORDS.get(code.upper(), (code.lower(),)):
        if word.isalpha():
            if re.search(rf"\b{re.escape(word)}s?\b", text):
                return True
        elif word in text:
            return True
    return False


# ---------------------------------------------------------------------------
# Generic "skills"
# ---------------------------------------------------------------------------

_FILLER = {
    "development", "developer", "engineering", "engineer", "analysis", "analyst", "analytics", "programming",
    "coding", "software", "technology", "technical", "skills", "skill", "experience", "knowledge", "it",
    "solutions", "systems", "automation", "infrastructure", "cloud", "platform", "computer", "science",
    "management", "work", "working", "ability", "strong", "good", "excellent", "and", "of", "in", "the",
}


def is_generic_skill(skill: str, role: str | None) -> bool:
    """True for 'skills' that only restate the role or are filler (no concrete tool or method).

    'software development' for a Software Engineer, 'data analysis' for a Data Analyst,
    'cloud infrastructure', 'automation': every word is a role word or a filler word.
    Real skills ('Python', 'Power BI', 'Stakeholder management', 'CI/CD') keep at least one
    concrete word and pass.
    """
    words = re.findall(r"[a-z0-9+#]+", skill.lower())
    if not words:
        return True
    role_words = set(re.findall(r"[a-z0-9+#]+", (role or "").lower()))
    return all(w in _FILLER or w in role_words for w in words)


# ---------------------------------------------------------------------------
# Titles
# ---------------------------------------------------------------------------

_TITLE_NOISE = re.compile(
    r"\((?:[^)]*)\)|\[(?:[^]]*)\]|\b(full[- ]?time|part[- ]?time|permanent|contract|remote|hybrid|on[- ]?site|"
    r"urgent(?:ly)?|hiring|immediate joiner[s]?|wfh|wfo)\b",
    re.IGNORECASE,
)


def normalise_title(title: str) -> str:
    """Advertised title -> comparable job title.

    'Software Engineer Full Stack / Backend I (Full Time) - United States' -> 'Software Engineer Full Stack / Backend I'
    Drops bracketed notes, contract words and anything after ' - ', ' | ', ' – ' or ','
    (usually a location, team or company), then normalises spacing and case.
    """
    t = re.split(r"\s[-|–—]\s|,", title or "")[0]
    t = _TITLE_NOISE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip(" -/|")
    return t.title() if t.isupper() or t.islower() else t


def top_normalised_titles(postings: list[Posting], n: int = 6) -> list[tuple[str, int]]:
    """Most common normalised titles, counted by DISTINCT EMPLOYERS (not ads).

    One employer reposting the same ad many times should not decide the recommended title.
    """
    employers: dict[str, set[str]] = defaultdict(set)
    display: dict[str, Counter] = defaultdict(Counter)
    for p in postings:
        title = normalise_title(p.title)
        if not title:
            continue
        key = title.lower()
        employers[key].add(company_key(p.company) or p.id)
        display[key][title] += 1
    ranked = sorted(employers.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return [(display[k].most_common(1)[0][0], len(v)) for k, v in ranked[:n]]


# ---------------------------------------------------------------------------
# Grounding: is an extracted skill actually written in the posting?
# ---------------------------------------------------------------------------

_ALIASES_BY_CANONICAL: dict[str, set[str]] = defaultdict(set)
for _k, _v in SKILL_ALIASES.items():
    _ALIASES_BY_CANONICAL[skill_key(_v)].add(_k)


def skill_in_text(skill: str, text: str) -> bool:
    """True if the skill (or a known spelling of it) appears in the text.

    Used to drop skills the LLM inferred rather than read ("a data analyst surely needs
    SQL"): every counted skill must be traceable to the posting. Comparison uses the same
    squashed keys as skill merging, so 'Power BI' matches 'PowerBI' and 'PostgreSQL'
    matches 'Postgres'. Aliases shorter than 3 characters (ml, js, go, r) need a whole word.
    """
    squashed = skill_key(text)
    words = set(re.findall(r"[a-z0-9+#]+", (text or "").lower()))
    key = skill_key(skill)
    if key and len(key) >= 3 and key in squashed:
        return True
    canonical = canonical_skill_key(skill)
    for alias in _ALIASES_BY_CANONICAL.get(canonical, set()) | {canonical}:
        if len(alias) >= 3 and alias in squashed:
            return True
        if len(alias) < 3 and alias in words:
            return True
    return bool(key) and len(key) < 3 and key in words

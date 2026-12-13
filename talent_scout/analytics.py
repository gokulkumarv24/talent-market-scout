"""Merge per-batch LLM extractions into market statistics, citable facts and an outlook.

Design rule: the LLM reads postings and extracts per-posting attributes; this
module does all of the counting and arithmetic. Each `Fact` carries its own posting
count and confidence tag, so insights built from facts trace back to real postings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from .config import (
    HIGH_CONFIDENCE_MIN_POSTINGS,
    MEDIUM_CONFIDENCE_MIN_POSTINGS,
    SALARY_SPREAD_MIXED,
)
from .normalize import (
    top_normalised_titles,
    aggregate_skills,
    dictionary_skills,
    is_generic_skill,
    normalise_pay,
    percentile,
    skill_in_text,
    top_employers,
)
from .schemas import (
    BatchResult,
    CompensationStats,
    Confidence,
    DemandStats,
    EmployerCount,
    Fact,
    HiringRequest,
    OutlookRating,
    Posting,
    PostingExtraction,
    SkillStat,
)

TOP_SKILLS = 15


# ---------------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------------


def confidence_for(base: int, *, hits: Optional[int] = None, mixed: bool = False,
                   broadened: bool = False) -> tuple[Confidence, str]:
    """Confidence tag for a fact.

    base   = postings the fact is computed over (its denominator)
    hits   = postings that exhibit the finding (for shares), if different from base
    mixed  = the evidence disagrees with itself (e.g. very wide salary spread)
    broadened = the search had to be widened beyond the original request

    High  : base >= 30 and hits >= 10, consistent, from the requested search
    Medium: base >= 10, or a High fact downgraded for mixed/broadened evidence
    Low   : base < 10, or hits < 5 (thin, directional only)
    """
    if base < MEDIUM_CONFIDENCE_MIN_POSTINGS or (hits is not None and hits < 5):
        return "Low", f"thin evidence ({hits if hits is not None else base} postings)"
    level: Confidence = "High" if base >= HIGH_CONFIDENCE_MIN_POSTINGS and (hits is None or hits >= 10) else "Medium"
    reason = f"based on {base} postings" if level == "High" else f"moderate sample ({base} postings)"
    if level == "High" and mixed:
        return "Medium", "large sample but inconsistent values"
    if level == "High" and broadened:
        return "Medium", "large sample, but the search had to be broadened beyond the original request"
    return level, reason


# ---------------------------------------------------------------------------
# Market computation
# ---------------------------------------------------------------------------


@dataclass
class MarketComputation:
    relevant: list[Posting]
    demand: DemandStats
    compensation: CompensationStats
    skills: list[SkillStat]
    facts: list[Fact]
    outlook: OutlookRating
    outlook_signals: list[str]
    top_titles: list[tuple[str, int]]
    warnings: list[str] = field(default_factory=list)


def _age_days(created: Optional[str], now: datetime) -> Optional[float]:
    if not created:
        return None
    try:
        dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return max(0.0, (now - dt).total_seconds() / 86400)


def _fmt_money(value: float, currency: str) -> str:
    if currency == "INR":
        # Indian convention: lakhs (1 lakh = 100,000)
        return f"INR {value / 100_000:,.1f} lakh"
    return f"{currency} {value:,.0f}"


def _pct(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def compute_market(
    *,
    request: HiringRequest,
    postings: list[Posting],
    batch_results: list[BatchResult],
    currency: str,
    max_days_old: int,
    broadened: bool,
    reposts_removed: int = 0,
    market_available: Optional[int] = None,
    sample_truncated: bool = False,
    now: Optional[datetime] = None,
) -> MarketComputation:
    now = now or datetime.now(timezone.utc)
    warnings: list[str] = []
    extractions: dict[str, PostingExtraction] = {}
    for br in batch_results:
        for ex in br.extractions:
            extractions[ex.posting_id] = ex

    # 1. Relevance: trust the LLM's per-posting verdict; postings from failed batches
    #    keep the title-based relevance they already passed.
    relevant = [p for p in postings if extractions.get(p.id) is None or extractions[p.id].is_relevant]
    if postings and not relevant:
        warnings.append("The LLM marked every posting irrelevant; fell back to title matching.")
        relevant = list(postings)
    n = len(relevant)

    # 2. Demand
    ages = [a for a in (_age_days(p.created, now) for p in relevant) if a is not None]
    ages_sorted = sorted(ages)
    employers, distinct = top_employers(relevant, n=5)
    work_modes = Counter(extractions[p.id].work_mode for p in relevant if p.id in extractions)
    seniorities = Counter(extractions[p.id].seniority for p in relevant if p.id in extractions)
    demand = DemandStats(
        relevant_postings=n,
        market_postings_available=market_available,
        sample_truncated=sample_truncated,
        postings_last_7_days=sum(1 for a in ages if a <= 7),
        postings_last_30_days=sum(1 for a in ages if a <= 30),
        median_age_days=round(percentile(ages_sorted, 0.5), 1) if ages_sorted else None,
        oldest_posting_days=int(max(ages)) if ages else None,
        distinct_employers=distinct,
        top_employers=[EmployerCount(name=name, postings=c) for name, c in employers],
        work_mode_counts={k: v for k, v in work_modes.items() if k != "unspecified"},
        seniority_counts={k: v for k, v in seniorities.items() if k != "unspecified"},
    )

    # 3. Compensation: one currency (the postings' local currency), one period (annual)
    pays: list[float] = []
    status_counts: Counter = Counter()
    period_counts: Counter = Counter()
    for p in relevant:
        res = normalise_pay(p, extractions.get(p.id), currency)
        status_counts[res.status] += 1
        if res.annual is not None:
            pays.append(res.annual)
            period_counts[res.period] += 1
    pays.sort()
    notes = [f"All pay converted to annual {currency}, using the midpoint of each advertised range."]
    converted = {k: v for k, v in period_counts.items() if k != "year"}
    if converted:
        notes.append("Annualised: " + ", ".join(f"{v} {k}ly" for k, v in sorted(converted.items()))
                     + " rates (hour x2080, day x260, week x52, month x12).")
    if status_counts["text"]:
        notes.append(f"{status_counts['text']} salaries were read from the posting text (no structured salary field).")
    if status_counts["predicted_excluded"]:
        notes.append(f"{status_counts['predicted_excluded']} Adzuna-estimated salaries excluded (estimates, not disclosures).")
    if status_counts["outlier"]:
        notes.append(f"{status_counts['outlier']} implausible pay values dropped.")
    if status_counts["foreign_currency"]:
        notes.append(f"{status_counts['foreign_currency']} salaries in another currency dropped.")
    compensation = CompensationStats(
        currency=currency,
        postings_with_pay=len(pays),
        disclosure_share=round(len(pays) / n, 3) if n else 0.0,
        median=round(percentile(pays, 0.5)) if pays else None,
        p25=round(percentile(pays, 0.25)) if len(pays) >= 2 else None,
        p75=round(percentile(pays, 0.75)) if len(pays) >= 2 else None,
        min=round(pays[0]) if pays else None,
        max=round(pays[-1]) if pays else None,
        excluded_predicted=status_counts["predicted_excluded"],
        excluded_outliers=status_counts["outlier"],
        normalisation_notes=notes,
    )

    # 4. Skills: counted once per posting, variants merged, over postings the LLM analysed
    analysed = [p for p in relevant if p.id in extractions]
    n_analysed = len(analysed)
    # Skills per posting = what the LLM extracted + known skills written verbatim in the
    # title/snippet (a deterministic scan that catches what the model misses).
    # LLM skills are kept only if they are written in the posting (grounding), so every
    # skill count traces back to ad text; inferred skills are counted and reported.
    per_posting: dict[str, list[str]] = {}
    ungrounded = 0
    for p in analysed:
        text = f"{p.title}\n{p.description}"
        llm_skills = list(extractions[p.id].skills)
        grounded = [s for s in llm_skills if skill_in_text(s, text)]
        ungrounded += len(llm_skills) - len(grounded)
        per_posting[p.id] = grounded + dictionary_skills(text)
    skill_aggs = aggregate_skills(per_posting)
    if ungrounded:
        warnings.append(f"Dropped {ungrounded} LLM-extracted skills that do not appear in the posting text "
                        "(inferred, not stated).")
    skills = [
        SkillStat(
            skill=a.canonical,
            postings=len(a.postings),
            share=round(len(a.postings) / n_analysed, 3) if n_analysed else 0.0,
            variants=sorted(a.variants)[:6],
            example_posting_ids=sorted(a.postings)[:3],
        )
        for a in [a for a in skill_aggs if not is_generic_skill(a.canonical, request.role)][:TOP_SKILLS]
    ]

    # 5. Titles actually used by employers (for the title recommendation)
    top_titles = top_normalised_titles(relevant)

    # 6. Facts
    facts = _build_facts(request, demand, compensation, skills, n, n_analysed, top_titles,
                         max_days_old, broadened, pays)

    # 7. Outlook
    outlook, signals = score_outlook(demand, n, reposts_removed, len(postings) + reposts_removed, max_days_old)
    return MarketComputation(relevant, demand, compensation, skills, facts, outlook, signals, top_titles, warnings)


def _build_facts(request, demand: DemandStats, comp: CompensationStats, skills: list[SkillStat],
                 n: int, n_analysed: int, top_titles, max_days_old: int, broadened: bool,
                 pays: list[float]) -> list[Fact]:
    facts: list[Fact] = []

    def add(fid, dim, text, support, conf):
        facts.append(Fact(fact_id=fid, dimension=dim, text=text, supporting_postings=support,
                          confidence=conf[0], confidence_reason=conf[1]))

    where = request.location or request.country or "the searched area"
    volume = (f"{n} relevant postings for {request.role} in {where} in the last {max_days_old} days, "
              f"from {demand.distinct_employers} distinct employers.")
    if demand.sample_truncated and demand.market_postings_available:
        volume += (f" The jobs API lists {demand.market_postings_available} matching postings in total; "
                   f"these are the most recent ones.")
    add("demand.volume", "demand", volume, n, confidence_for(n, broadened=broadened))
    if n:
        recency = (f"{demand.postings_last_7_days} of {n} postings ({_pct(demand.postings_last_7_days, n)}%) were posted "
                   f"in the last 7 days; median posting age is {demand.median_age_days} days.")
        conf = confidence_for(n, broadened=broadened)
        if demand.sample_truncated:
            # Newest-first sample of a larger market: recency describes the sample, not the market.
            recency += " (Newest-first sample of a larger market, so this overstates recency.)"
            conf = ("Low", "newest-first sample; recency not representative")
        add("demand.recency", "demand", recency, n, conf)
    if demand.top_employers:
        top5 = sum(e.postings for e in demand.top_employers)
        names = ", ".join(f"{e.name} ({e.postings})" for e in demand.top_employers)
        add("demand.employers", "demand",
            f"Top hiring employers: {names}. The top {len(demand.top_employers)} account for "
            f"{_pct(top5, n)}% of postings.",
            n, confidence_for(n, hits=top5, broadened=broadened))
    wm_total = sum(demand.work_mode_counts.values())
    if wm_total:
        parts = ", ".join(f"{v} {k}" for k, v in sorted(demand.work_mode_counts.items(), key=lambda x: -x[1]))
        add("demand.work_mode", "demand",
            f"Of {wm_total} postings that state a work arrangement: {parts}.",
            wm_total, confidence_for(wm_total, broadened=broadened))
    sen_total = sum(demand.seniority_counts.values())
    if sen_total:
        parts = ", ".join(f"{v} {k}" for k, v in sorted(demand.seniority_counts.items(), key=lambda x: -x[1]))
        add("demand.seniority", "demand",
            f"Seniority mix across {sen_total} postings that indicate it: {parts}.",
            sen_total, confidence_for(sen_total, broadened=broadened))

    # Compensation
    k = comp.postings_with_pay
    add("comp.disclosure", "compensation",
        f"{k} of {n} relevant postings ({_pct(k, n)}%) disclose pay.",
        n, confidence_for(n, broadened=broadened))
    if comp.median is not None:
        if comp.p25 is not None and comp.p75 is not None:
            spread = (comp.p75 - comp.p25) / comp.median if comp.median else 0
            text = (f"Median advertised pay is {_fmt_money(comp.median, comp.currency)} per year; the middle 50% "
                    f"range is {_fmt_money(comp.p25, comp.currency)} to {_fmt_money(comp.p75, comp.currency)} "
                    f"(from {k} postings that disclose pay).")
        else:
            spread = 0
            text = f"Only {k} posting discloses pay: {_fmt_money(comp.median, comp.currency)} per year."
        add("comp.range", "compensation", text, k,
            confidence_for(k, mixed=spread > SALARY_SPREAD_MIXED, broadened=broadened))

    # Skills
    for s in skills[:8]:
        add(f"skills.{s.skill.lower().replace(' ', '_')}", "skills",
            f"{s.skill} is requested in {s.postings} of {n_analysed} analysed postings ({round(100 * s.share)}%).",
            s.postings, confidence_for(n_analysed, hits=s.postings, broadened=broadened))

    # Titles
    if top_titles:
        names = "; ".join(f"{t} ({c} employers)" for t, c in top_titles[:4])
        add("market.titles", "market", f"Most common advertised titles, by number of employers using them: {names}.",
            sum(c for _, c in top_titles[:4]), confidence_for(n, broadened=broadened))
    return facts


def score_outlook(demand: DemandStats, n: int, reposts_removed: int, fetched_total: int,
                  max_days_old: int) -> tuple[OutlookRating, list[str]]:
    """Rule-based hiring outlook from demand-side signals.

    Postings measure demand, not candidate supply, so the outlook is a demand-pressure
    score: more postings, more competing employers, a hot posting rate, reposting and
    senior-heavy demand all push towards "Hard to fill".
    """
    signals: list[str] = []
    score = 0
    # Volume: our relevant count, or the API's market total when our sample is truncated.
    volume = max(n, demand.market_postings_available or 0) if demand.sample_truncated else n
    label = f"{volume} postings listed" if volume != n else f"{n} postings"
    if volume >= 150:
        score += 2
        signals.append(f"high demand volume ({label})")
    elif volume >= 50:
        score += 1
        signals.append(f"moderate demand volume ({label})")
    else:
        signals.append(f"low demand volume ({label})")

    if demand.distinct_employers >= 30:
        score += 1
        signals.append(f"{demand.distinct_employers} distinct employers competing")
    if n and not demand.sample_truncated and demand.postings_last_7_days / n >= 0.4 and max_days_old >= 14:
        score += 1
        signals.append(f"{_pct(demand.postings_last_7_days, n)}% posted in the last week")
    if fetched_total and reposts_removed / fetched_total >= 0.2:
        score += 1
        signals.append(f"{_pct(reposts_removed, fetched_total)}% of ads were reposts")
    sen_total = sum(demand.seniority_counts.values())
    senior = demand.seniority_counts.get("senior", 0) + demand.seniority_counts.get("lead", 0)
    senior_heavy = sen_total >= 5 and senior / sen_total >= 0.5
    if senior_heavy:
        score += 1
        signals.append(f"{_pct(senior, sen_total)}% of the {sen_total} postings that state a level are senior or lead")

    if n < MEDIUM_CONFIDENCE_MIN_POSTINGS:
        # Too little data for a demand score. Scarce senior demand suggests a niche
        # profile; scarce junior/mid demand means little competition for candidates.
        return ("Hard to fill" if senior_heavy else "Favourable"), signals + ["very few postings: outlook is directional"]
    if score >= 4:
        return "Hard to fill", signals
    if score >= 2:
        return "Competitive", signals
    return "Favourable", signals


def money(value: Optional[float], currency: str) -> str:
    return _fmt_money(value, currency) if value is not None else "n/a"

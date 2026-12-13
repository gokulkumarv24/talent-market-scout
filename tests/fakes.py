"""Offline fakes: a scripted LLM and a synthetic jobs API, so the whole graph runs in tests."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage

from talent_scout.jobs_api import JobsAPIError, SearchResult
from talent_scout.schemas import (
    BatchExtraction,
    BriefDraft,
    ParsedRequest,
    PayMention,
    Posting,
    PostingExtraction,
    RequestAssessment,
    SearchPlan,
)

SKILL_POOL = ["Python", "SQL", "Postgres", "PostgreSQL", "Excel", "Power BI", "Tableau", "AWS"]


def _context(messages) -> dict:
    human = [m for m in messages if isinstance(m, HumanMessage)][0]
    return json.loads(human.content)


class FakeToolModel:
    """Calls search_jobs once per title in the first round, then stops."""

    def __init__(self):
        self.rounds = 0

    def invoke(self, messages):
        self.rounds += 1
        ctx = _context(messages)
        if self.rounds == 1:
            calls = [{"name": "search_jobs", "id": f"call_{i}", "type": "tool_call",
                      "args": {"what": t, "where": "" if ctx["where"] == "(whole country)" else ctx["where"], "page": 1}}
                     for i, t in enumerate(ctx["titles_to_search"])]
            return AIMessage(content="", tool_calls=calls)
        return AIMessage(content="Collected postings.")


@dataclass
class FakeLLM:
    """Scripted stand-in for `AnthropicLLM` that follows the same contract."""

    ambiguous_words: tuple = ("engineer",)
    vague_answers: bool = False  # keep the request ambiguous after answers
    fail_schemas: tuple = ()  # schema names that raise LLMError
    fabricate_numbers: bool = False  # brief writer invents a number
    calls: list = field(default_factory=list)

    model_names = ["fake-primary"]

    def structured(self, schema, messages, *, effort="low"):
        from talent_scout.llm import LLMError

        self.calls.append(schema.__name__)
        if schema.__name__ in self.fail_schemas:
            raise LLMError(f"forced failure for {schema.__name__}")
        ctx = _context(messages)
        return getattr(self, f"_{schema.__name__}")(ctx), "fake-primary"

    def tool_model(self, tools):
        return FakeToolModel()

    # --- per-schema behaviour ----------------------------------------
    def _RequestAssessment(self, ctx):
        text = ctx["request_text"]
        qa = ctx.get("previous_questions_and_answers") or []
        if text == "(empty)" and not qa:
            return RequestAssessment(parsed=ParsedRequest(), is_clear=False, ambiguities=["empty request"])
        role, _, loc = text.partition(",")
        role, loc = role.strip(), loc.strip()
        if role.lower() in self.ambiguous_words and (not qa or self.vague_answers):
            return RequestAssessment(
                parsed=ParsedRequest(role=None, location=loc, country_code="us", location_scope="region"),
                is_clear=False,
                ambiguities=["'Engineer' covers several disciplines", "'Texas' is a whole state"],
                questions=["Which kind of engineer: software, civil or mechanical?",
                           "Statewide, or one city (Austin, Dallas, Houston)?"],
            )
        if qa:
            return RequestAssessment(
                parsed=ParsedRequest(role="Software Engineer", location="Austin, TX", country_code="us",
                                     location_scope="city"),
                is_clear=True, assumptions=["Seniority: any"])
        country = "in" if "bangalore" in loc.lower() else ("gb" if "london" in loc.lower() else "us")
        currency = "USD" if "usd" in text.lower() else None
        return RequestAssessment(
            parsed=ParsedRequest(role=role, location=loc.replace(" in USD", ""), country_code=country,
                                 location_scope="city", currency=currency),
            is_clear=True, assumptions=["Seniority: any", "Work mode: any"])

    def _SearchPlan(self, ctx):
        return SearchPlan(title_variants=[ctx["role"], f"Junior {ctx['role']}"],
                          broader_titles=["Analyst"], where=ctx["location"] or "", broader_where="",
                          country=ctx["country_code"], max_days_old=30, target_postings=150,
                          exclude_keywords=["civil"], rationale="test plan")

    def _BatchExtraction(self, ctx):
        out = []
        for p in ctx["postings"]:
            desc = p["description"]
            skills = [s for s in SKILL_POOL if s.lower() in desc.lower()]
            pay = PayMention(min=40, max=50, currency=None, period="hour") if "per hour" in desc else None
            out.append(PostingExtraction(posting_id=p["posting_id"], is_relevant="spam" not in p["title"].lower(),
                                         seniority="senior" if "Senior" in p["title"] else "mid",
                                         work_mode="hybrid", skills=skills, pay_in_text=pay))
        return BatchExtraction(postings=out)

    def _BriefDraft(self, ctx):
        facts = ctx["facts"]
        insights = [{"fact_id": f["fact_id"], "statement": f["text"]} for f in facts[:5]]
        if self.fabricate_numbers and insights:
            insights[0]["statement"] = "Demand grew 437% year on year."
        return BriefDraft(
            summary="Steady demand for this role." + (" Pay rose 999%." if self.fabricate_numbers else ""),
            insights=insights,
            recommended_title=(ctx["observed_titles"] or [{"title": ctx["role"]}])[0]["title"],
            title_rationale="Most common title.",
            lead_skills=["postgres", "Python", "Not A Real Skill"],
            outlook_reason="Demand signals as listed.",
        )


@dataclass
class FakeJobs:
    """Synthetic Adzuna. `per_query` postings per (what, where) query; `error` raises every call."""

    per_query: int = 60
    where_counts: Optional[dict] = None  # where -> count, overrides per_query
    error: Optional[JobsAPIError] = None
    calls: list = field(default_factory=list)

    def search(self, *, what, where, country, page=1, max_days_old=30, title_only=True, distance_km=None):
        self.calls.append({"what": what, "where": where, "page": page, "max_days_old": max_days_old})
        if self.error:
            raise self.error
        n = self.per_query if self.where_counts is None else self.where_counts.get(where, 0)
        now = datetime.now(timezone.utc)
        postings = []
        for i in range(min(n, 50)):
            idx = (page - 1) * 50 + i
            if idx >= n:
                break
            company = f"Company {idx % 23}"
            team = idx // 23 if idx % 25 != 24 else (idx - 1) // 23  # every 25th ad is a repost
            if idx % 25 == 24:
                company = f"Company {(idx - 1) % 23}"
            salary = None
            if idx % 3 == 0:
                salary = (60_000 + (idx % 10) * 5_000) if country != "in" else (600_000 + (idx % 10) * 50_000)
            predicted = False
            if salary is None and idx % 7 == 0:  # an Adzuna estimate, not a disclosure
                salary, predicted = (999_000 if country != "in" else 9_990_000), True
            desc = " ".join(SKILL_POOL[j] for j in range(len(SKILL_POOL)) if (idx + j) % 3 == 0)
            if idx % 17 == 0:
                desc += " pay 45 per hour"
            postings.append(Posting(
                id=f"{what}-{where}-{idx}",
                title=(f"{what}" if (idx if idx % 25 != 24 else idx - 1) % 5 else f"Senior {what}") + f" - Team {team}",
                company=company, location=where or country.upper(), description=desc,
                created=(now - timedelta(days=idx % 40)).isoformat(),
                salary_min=salary, salary_max=(salary * 1.2 if salary else None),
                salary_is_predicted=predicted, country=country,
                url=f"https://example.test/{idx}",
            ))
        return SearchResult(total_available=n, postings=postings)

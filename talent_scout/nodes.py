"""Graph nodes and routing functions.

Each node takes the state and returns a partial update. Routing decisions live in
the small `route_*` functions wired up as conditional edges in `graph.py`, so the
control flow can be read from the graph, not buried inside nodes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Send, interrupt

from . import fx, prompts
from .analytics import compute_market, money
from .config import MIN_SALARIES_FOR_BAND, Settings
from .jobs_api import JobsClient
from .llm import LLMError, ScoutLLM
from .memory import load_preferences, save_preferences
from .normalize import canonical_skill_key, currency_mentioned, dedupe_postings, is_title_relevant
from .render import render_markdown
from .schemas import (
    ADZUNA_COUNTRIES,
    BatchExtraction,
    BatchResult,
    BriefDraft,
    ConvertedPay,
    EvidenceRef,
    FetchRecord,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    ParsedRequest,
    Posting,
    QAPair,
    Recommendations,
    RequestAssessment,
    RequestEcho,
    RunNotes,
    SalaryBand,
    SearchPlan,
)
from .state import ScoutState
from .tools import make_search_jobs_tool

log = logging.getLogger(__name__)

MAX_QUESTIONS = 3
MAX_CALLS_PER_ROUND = 6
MAX_TOPUP_PAGE = 3  # code-driven pagination stops after page 3 (150 postings per title)
EVIDENCE_SAMPLE = 15


class ScoutNodes:
    """All node functions, sharing the LLM, the jobs tool and settings."""

    def __init__(self, llm: ScoutLLM, jobs: JobsClient, settings: Settings):
        self.llm = llm
        self.settings = settings
        self.search_tool = make_search_jobs_tool(jobs)

    # ------------------------------------------------------------------
    # 1. Intake
    # ------------------------------------------------------------------
    def intake(self, state: ScoutState, runtime: Runtime) -> dict:
        """Normalise the raw request and load long-term preferences from the Store."""
        text = re.sub(r"\s+", " ", (state.get("request_text") or "")).strip()[:500]
        user_id = state.get("user_id") or "anonymous"
        prefs = load_preferences(runtime.store, user_id)
        return {
            "user_id": user_id,
            "request": HiringRequest(raw_text=text),
            "preferences": prefs,
            "clarify_rounds": 0,
            "fetch_attempt": 0,
            "review_plan_enabled": state.get("review_plan_enabled", self.settings.require_plan_approval),
        }

    # ------------------------------------------------------------------
    # 2. Clarity check (LLM) + clarify (HITL pause #1)
    # ------------------------------------------------------------------
    def assess_request(self, state: ScoutState) -> dict:
        """Parse the request (plus any answers so far) and decide if it is clear enough."""
        request = state["request"]
        rounds = state.get("clarify_rounds", 0)
        force = rounds >= self.settings.max_clarify_rounds
        prefs = state.get("preferences") or {}
        context = {
            "request_text": request.raw_text or "(empty)",
            "saved_user_preferences": prefs or None,
            "previous_questions_and_answers": [qa.model_dump() for qa in state.get("qa_log", [])] or None,
        }
        system = prompts.ASSESS_SYSTEM + ("\n\n" + prompts.ASSESS_FORCE_NOTE if force else "")
        messages = [SystemMessage(system), HumanMessage(json.dumps(context, ensure_ascii=False, indent=2))]
        update: dict[str, Any] = {}
        try:
            assessment, model = self.llm.structured(RequestAssessment, messages,
                                                    effort=self.settings.extraction_effort)
            update["models_used"] = [model]
        except LLMError as exc:
            assessment = _heuristic_assessment(request.raw_text, state.get("qa_log", []), prefs)
            update["warnings"] = [f"LLM unavailable for the clarity check, used a rule-based parse ({exc})."]

        assessment, notes = _validate_assessment(assessment, force=force, prefs=prefs)
        parsed = assessment.parsed
        country = parsed.country_code if parsed.country_code in ADZUNA_COUNTRIES else None
        # Keep a currency only if the user actually asked for one (models tend to fill in
        # the local currency on their own, which would then be saved as a "preference").
        said = " ".join([request.raw_text] + [qa.answer for qa in state.get("qa_log", [])])
        asked = parsed.currency if parsed.currency and currency_mentioned(said, parsed.currency) else None
        currency = (asked or prefs.get("currency") or "").upper() or None
        new_request = request.model_copy(update={
            "role": parsed.role,
            "location": parsed.location,
            "country": country,
            "location_scope": parsed.location_scope,
            "seniority": parsed.seniority,
            "work_mode": parsed.work_mode,
            "currency": currency,
        })
        update.update({"assessment": assessment, "request": new_request})
        if assessment.is_clear:
            # Assumptions only become final once we stop asking.
            update["assumptions"] = list(dict.fromkeys(assessment.assumptions + notes))
        return update

    def clarify(self, state: ScoutState) -> dict:
        """HITL pause #1: show 1-3 questions, wait, then record the answers.

        `interrupt()` saves the run in the checkpointer and returns the payload to
        the caller. `Command(resume=answers)` on the same thread_id re-enters this node
        from the top; `interrupt()` then returns the answers instead of pausing.
        Code before `interrupt()` must therefore be side-effect free.
        """
        assessment = state["assessment"]
        round_no = state.get("clarify_rounds", 0) + 1
        questions = assessment.questions[:MAX_QUESTIONS]
        reply = interrupt({
            "type": "clarification",
            "round": round_no,
            "request": state["request"].raw_text,
            "ambiguities": assessment.ambiguities,
            "questions": questions,
        })
        answers = _normalise_answers(reply, questions)
        qa = [QAPair(round=round_no, question=q, answer=a) for q, a in zip(questions, answers)]
        return {"qa_log": qa, "clarify_rounds": round_no}

    # ------------------------------------------------------------------
    # 3. Plan (LLM) + optional plan review (HITL pause #2)
    # ------------------------------------------------------------------
    def plan_search(self, state: ScoutState) -> dict:
        request = state["request"]
        context = {
            "role": request.role,
            "location": request.location,
            "location_scope": request.location_scope,
            "country_code": request.country,
            "seniority": request.seniority,
            "work_mode": request.work_mode,
            "clarifications": [qa.model_dump() for qa in state.get("qa_log", [])] or None,
            "previous_plan": state["plan"].model_dump() if state.get("plan") else None,
            "user_feedback_on_previous_plan": state.get("plan_feedback"),
        }
        messages = [SystemMessage(prompts.PLAN_SYSTEM), HumanMessage(json.dumps(context, ensure_ascii=False, indent=2))]
        update: dict[str, Any] = {"plan_feedback": None}
        try:
            plan, model = self.llm.structured(SearchPlan, messages, effort=self.settings.extraction_effort)
            update["models_used"] = [model]
        except LLMError as exc:
            plan = _default_plan(request, self.settings)
            update["warnings"] = [f"LLM unavailable for search planning, used a default plan ({exc})."]
        update["plan"] = _clamp_plan(plan, request, self.settings)
        return update

    def review_plan(self, state: ScoutState) -> dict:
        """HITL pause #2 (optional): approve, edit, or ask for a revised plan."""
        plan = state["plan"]
        decision = interrupt({
            "type": "plan_review",
            "plan": plan.model_dump(),
            "options": {
                "approve": "'approve' (or empty) to fetch with this plan",
                "edit": "{'action': 'edit', 'plan': {<fields to change>}}",
                "revise": "{'action': 'revise', 'feedback': '...'} or any free text",
            },
        })
        action, payload = _parse_plan_decision(decision)
        if action == "edit":
            try:
                edited = SearchPlan.model_validate({**plan.model_dump(), **payload})
            except Exception as exc:  # invalid edit: keep the plan, say so
                return {"plan_review_note": "approved (edit rejected as invalid)",
                        "warnings": [f"Plan edit ignored: {exc}"]}
            changed = sorted(k for k in payload if k in SearchPlan.model_fields)
            return {"plan": _clamp_plan(edited, state["request"], self.settings),
                    "plan_review_note": f"edited by user ({', '.join(changed) or 'no fields'})"}
        if action == "revise":
            return {"plan_feedback": payload, "plan_review_note": f"revised on user feedback: {payload}"}
        return {"plan_review_note": "approved by user as proposed"}

    # ------------------------------------------------------------------
    # 4. Fetch (model-driven tool calling) + broaden
    # ------------------------------------------------------------------
    def fetch_postings(self, state: ScoutState) -> dict:
        """Let the model call `search_jobs` (bound tool) to collect postings for this attempt."""
        plan = state["plan"]
        attempt = state.get("fetch_attempt", 0)
        existing: list[Posting] = state.get("postings", []) or []
        titles, where, days = search_scope(plan, attempt)
        target = min(plan.target_postings, self.settings.max_postings)
        seen = {p.id for p in existing}
        new: list[Posting] = []
        records: list[FetchRecord] = []
        warnings: list[str] = []

        def run_call(args: dict, call_id: str, caller: str) -> str:
            # The model chooses the query and page; the plan fixes country and date range.
            args = {**args, "country": plan.country, "max_days_old": days}
            msg: ToolMessage = self.search_tool.invoke(
                {"type": "tool_call", "name": "search_jobs", "args": args, "id": call_id})
            artifact = msg.artifact or {"postings": [], "total": None, "error": "no result"}
            fresh = [p for p in artifact["postings"] if p.id not in seen]
            seen.update(p.id for p in fresh)
            new.extend(fresh)
            records.append(FetchRecord(
                attempt=attempt, what=str(args.get("what", "")), where=str(args.get("where", "")),
                country=plan.country, page=int(args.get("page", 1) or 1), max_days_old=days,
                total_available=artifact.get("total"), returned=len(artifact["postings"]),
                new_unique=len(fresh), error=artifact.get("error"), caller=caller,
            ))
            try:
                content = json.loads(msg.content)
            except (TypeError, ValueError):
                content = {"result": str(msg.content)}
            content.update({"new_unique_postings": len(fresh), "collected_total": len(existing) + len(new),
                            "target": target})
            return json.dumps(content)

        tool_calls_made = 0
        try:
            model = self.llm.tool_model([self.search_tool])
            messages: list = [SystemMessage(prompts.FETCH_SYSTEM), HumanMessage(json.dumps({
                "search_attempt": attempt,
                "titles_to_search": titles,
                "where": where or "(whole country)",
                "country": plan.country,
                "max_days_old": days,
                "target_unique_postings": target,
                "already_collected": len(existing),
                "note": _broaden_note(attempt),
            }, indent=2))]
            for _ in range(self.settings.max_tool_rounds):
                ai = model.invoke(messages)
                messages.append(ai)
                calls = getattr(ai, "tool_calls", None) or []
                if not calls:
                    break
                for call in calls[:MAX_CALLS_PER_ROUND]:
                    if call.get("name") != "search_jobs":
                        content = json.dumps({"error": f"unknown tool {call.get('name')}"})
                    else:
                        try:
                            content = run_call(dict(call.get("args") or {}), call["id"], "model")
                            tool_calls_made += 1
                        except Exception as exc:  # e.g. missing/invalid arguments from the model
                            content = json.dumps({"error": "invalid_arguments", "message": str(exc)[:300],
                                                  "hint": "Call search_jobs with at least 'what' (a job title)."})
                    messages.append(ToolMessage(content=content, tool_call_id=call["id"], name="search_jobs"))
                for call in calls[MAX_CALLS_PER_ROUND:]:  # every tool_use needs a tool_result
                    messages.append(ToolMessage(content='{"error": "too many calls in one turn; skipped"}',
                                                tool_call_id=call["id"], name="search_jobs"))
                if len(existing) + len(new) >= min(target, self.settings.max_postings):
                    break
        except Exception as exc:  # LLM down/malformed: keep going without it
            warnings.append(f"Tool-calling model failed ({exc.__class__.__name__}); searched each title directly.")
            log.warning("fetch model failed: %s", exc)

        if tool_calls_made == 0:
            # Deterministic fallback so a model hiccup never means "no data".
            for i, title in enumerate(titles):
                run_call({"what": title, "where": where, "page": 1}, f"fallback-{attempt}-{i}", "fallback")

        # Coverage top-up: the model chooses the searches, but how complete the data is should
        # not depend on whether it remembered to ask for page 2. While under target, fetch the
        # next page of any search that reported more results (up to page MAX_TOPUP_PAGE).
        topups = 0
        while len(existing) + len(new) < min(target, self.settings.max_postings) and topups < 6:
            fetched = {(r.what.lower(), r.where.lower()): r for r in sorted(records, key=lambda r: r.page)
                       if not r.error}
            nxt = next(((r.what, r.where, r.page + 1) for r in fetched.values()
                        if r.page < MAX_TOPUP_PAGE and (r.total_available or 0) > r.page * 50 and r.returned), None)
            if nxt is None:
                break
            run_call({"what": nxt[0], "where": nxt[1], "page": nxt[2]}, f"topup-{attempt}-{topups}", "fallback")
            topups += 1

        all_postings = existing + new
        relevant = count_relevant(all_postings, plan, attempt)
        errors = sorted({r.error for r in records if r.error})
        if errors:
            warnings.append(f"Jobs API errors in search attempt {attempt}: " + "; ".join(errors))
        return {"postings": new, "fetch_log": records, "relevant_count": relevant, "warnings": warnings}

    def broaden_search(self, state: ScoutState) -> dict:
        nxt = state.get("fetch_attempt", 0) + 1
        plan = state["plan"]
        _, where, days = search_scope(plan, nxt)
        what = ("adding broader titles " + ", ".join(plan.broader_titles)) if plan.broader_titles else "same titles"
        return {
            "fetch_attempt": nxt,
            "assumptions": [
                f"Only {state.get('relevant_count', 0)} relevant postings after search attempt {nxt - 1}; "
                f"broadened (retry {nxt}/{self.settings.max_broaden_retries}): {what}, "
                f"location '{where or 'whole country'}', last {days} days."
            ],
        }

    # ------------------------------------------------------------------
    # 5. Analysis: prepare -> parallel batches (Send) -> aggregate
    # ------------------------------------------------------------------
    def prepare_analysis(self, state: ScoutState) -> dict:
        plan = state["plan"]
        attempt = state.get("fetch_attempt", 0)
        postings = state.get("postings", []) or []
        titles = plan.title_variants + (plan.broader_titles if attempt >= 1 else [])
        relevant = [p for p in postings if is_title_relevant(p.title, titles, plan.exclude_keywords)]
        warnings: list[str] = []
        if postings and not relevant:
            warnings.append("No posting titles matched the planned titles exactly; analysing all fetched postings "
                            "and letting the LLM judge relevance.")
            relevant = list(postings)
        unique, removed = dedupe_postings(relevant)
        unique.sort(key=lambda p: p.created or "", reverse=True)
        cap = self.settings.max_postings
        if len(unique) > cap:
            warnings.append(f"{len(unique)} relevant postings found; analysed the {cap} most recent.")
            unique = unique[:cap]
        assumptions = []
        if removed:
            assumptions.append(f"Removed {removed} duplicate ads (same title, employer and location under different ids).")
        sufficient = len(unique) >= self.settings.min_relevant_postings
        if not sufficient:
            warnings.append(f"Only {len(unique)} relevant postings after {attempt} broadened search(es) "
                            f"(target minimum {self.settings.min_relevant_postings}); figures are directional.")
        return {
            "analysis_postings": unique,
            "reposts_removed": removed,
            "sufficient_data": sufficient,
            "batch_results": [None],  # reset marker for the batch reducer
            "warnings": warnings,
            "assumptions": assumptions,
        }

    def analyse_batch(self, batch: dict) -> dict:
        """One parallel branch (via `Send`): LLM extracts per-posting facts for <= batch_size postings."""
        postings: list[Posting] = batch["postings"]
        request: HiringRequest = batch["request"]
        ids = [p.id for p in postings]
        payload = {
            "requested_role": request.role,
            "requested_seniority": request.seniority,
            "location": request.location,
            "postings": [
                {"posting_id": p.id, "title": p.title, "company": p.company, "location": p.location,
                 "contract": " ".join(x for x in (p.contract_time, p.contract_type) if x) or None,
                 "description": p.description[:900]}
                for p in postings
            ],
        }
        messages = [SystemMessage(prompts.EXTRACT_SYSTEM), HumanMessage(json.dumps(payload, ensure_ascii=False))]
        try:
            result, model = self.llm.structured(BatchExtraction, messages, effort=self.settings.extraction_effort)
        except LLMError as exc:
            return {
                "batch_results": [BatchResult(batch_id=batch["batch_id"], posting_ids=ids, failed=True, error=str(exc)[:300])],
                "warnings": [f"Analysis batch {batch['batch_id']} failed after retries and fallback; "
                             f"its {len(ids)} postings count toward demand only."],
            }
        valid = set(ids)
        extractions, seen = [], set()
        for ex in result.postings:
            if ex.posting_id in valid and ex.posting_id not in seen:
                seen.add(ex.posting_id)
                extractions.append(ex)
        warnings = []
        if len(seen) < len(ids):
            warnings.append(f"Batch {batch['batch_id']}: the LLM skipped {len(ids) - len(seen)} of {len(ids)} postings.")
        return {
            "batch_results": [BatchResult(batch_id=batch["batch_id"], posting_ids=ids, extractions=extractions)],
            "warnings": warnings,
            "models_used": [model],
        }

    def aggregate(self, state: ScoutState) -> dict:
        """Merge batch results and compute all statistics deterministically."""
        request = state["request"]
        plan = state["plan"]
        attempt = state.get("fetch_attempt", 0)
        local_ccy = ADZUNA_COUNTRIES.get(plan.country, ("", "USD"))[1]
        batch_results = [b for b in state.get("batch_results", []) if b is not None]
        _, _, days = search_scope(plan, attempt)
        # Did any search return fewer postings than the API says exist? Results come
        # newest-first, so a truncated sample over-represents recent ads.
        final = [r for r in state.get("fetch_log", []) if r.attempt == attempt and not r.error]
        pages: dict[tuple, int] = {}
        for r in final:
            key = (r.what.lower(), r.where.lower())
            pages[key] = max(pages.get(key, 0), r.page)
        truncated = any((r.total_available or 0) > pages[(r.what.lower(), r.where.lower())] * 50 for r in final)
        market_available = max((r.total_available or 0 for r in final), default=0) or None
        comp = compute_market(
            request=request,
            postings=state.get("analysis_postings", []) or [],
            batch_results=batch_results,
            currency=local_ccy,
            max_days_old=days,
            broadened=attempt > 0,
            reposts_removed=state.get("reposts_removed", 0),
            market_available=market_available,
            sample_truncated=truncated,
        )
        compensation = comp.compensation
        want = (request.currency or "").upper()
        if want and want != local_ccy and compensation.median is not None:
            r = fx.rate(local_ccy, want)
            if r:
                compensation = compensation.model_copy(update={"converted": ConvertedPay(
                    currency=want, rate=round(r, 6),
                    median=fx.convert(compensation.median, local_ccy, want),
                    p25=fx.convert(compensation.p25, local_ccy, want),
                    p75=fx.convert(compensation.p75, local_ccy, want),
                    note=f"Converted from {local_ccy} at 1 {local_ccy} = {r:.4f} {want} ({fx.RATES_AS_OF}).",
                )})
        return {
            "relevant_ids": [p.id for p in comp.relevant],
            "demand": comp.demand,
            "compensation": compensation,
            "skills": comp.skills,
            "facts": comp.facts,
            "top_titles": comp.top_titles,
            "outlook": comp.outlook,
            "outlook_signals": comp.outlook_signals,
            "warnings": comp.warnings,
        }

    # ------------------------------------------------------------------
    # 6. Write the brief (LLM prose, code-owned numbers)
    # ------------------------------------------------------------------
    def write_brief(self, state: ScoutState) -> dict:
        request, facts = state["request"], state.get("facts", [])
        context = {
            "role": request.role, "location": request.location, "seniority": request.seniority,
            "work_mode": request.work_mode,
            "data_sufficient": state.get("sufficient_data", False),
            "facts": [f.model_dump() for f in facts],
            "observed_titles": [{"title": t, "employers_using_it": c} for t, c in state.get("top_titles", [])],
            "skills": [{"skill": s.skill, "postings": s.postings} for s in state.get("skills", [])[:12]],
            "hiring_outlook": {"rating": state.get("outlook"), "signals": state.get("outlook_signals", [])},
        }
        messages = [SystemMessage(prompts.BRIEF_SYSTEM), HumanMessage(json.dumps(context, ensure_ascii=False, indent=2))]
        update: dict[str, Any] = {}
        warnings: list[str] = []
        try:
            draft, model = self.llm.structured(BriefDraft, messages, effort=self.settings.writing_effort)
            models = [model]
        except LLMError as exc:
            draft = _deterministic_draft(state)
            models = []
            warnings.append(f"LLM unavailable for writing; brief text generated from computed facts ({exc}).")
        brief, assembly_warnings = assemble_brief(state, draft, models)
        brief.run_notes.warnings.extend(warnings + assembly_warnings)
        update.update({"brief": brief, "brief_markdown": render_markdown(brief), "models_used": models,
                       "warnings": warnings + assembly_warnings})
        return update

    # ------------------------------------------------------------------
    # 7. Remember preferences (long-term memory)
    # ------------------------------------------------------------------
    def remember_preferences(self, state: ScoutState, runtime: Runtime) -> dict:
        request = state["request"]
        prefs: dict[str, Any] = {"country": request.country}
        if request.currency:
            prefs["currency"] = request.currency
        try:
            save_preferences(runtime.store, state.get("user_id", "anonymous"), prefs)
        except Exception as exc:  # memory is a nice-to-have; never fail the run on it
            return {"warnings": [f"Could not save preferences: {exc}"]}
        return {}


# ======================================================================
# Routing functions (conditional edges)
# ======================================================================


def route_after_assess(state: ScoutState) -> str:
    """Decision 1: is the request clear? -> plan, else pause and ask."""
    return "plan_search" if state["assessment"].is_clear else "clarify"


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan_enabled") else "fetch_postings"


def route_after_review(state: ScoutState) -> str:
    return "plan_search" if state.get("plan_feedback") else "fetch_postings"


def make_route_after_fetch(settings: Settings):
    def route_after_fetch(state: ScoutState) -> str:
        """Decision 2: enough relevant postings? -> analyse, else broaden (at most twice)."""
        if state.get("relevant_count", 0) >= settings.min_relevant_postings:
            return "prepare_analysis"
        attempt = state.get("fetch_attempt", 0)
        # Broadening cannot fix bad credentials or a missing key.
        log_ = [r for r in state.get("fetch_log", []) if r.attempt == attempt]
        fatal = bool(log_) and all(r.error and r.error.split(":")[0] in {"auth", "config"} for r in log_)
        if attempt < settings.max_broaden_retries and not fatal:
            return "broaden_search"
        return "prepare_analysis"

    return route_after_fetch


def make_fan_out(settings: Settings):
    def fan_out(state: ScoutState):
        """Send one `analyse_batch` branch per batch; they run in parallel."""
        postings = state.get("analysis_postings", []) or []
        if not postings:
            return "aggregate"
        size = max(1, settings.batch_size)
        return [
            Send("analyse_batch", {"batch_id": i, "postings": postings[start:start + size], "request": state["request"]})
            for i, start in enumerate(range(0, len(postings), size))
        ]

    return fan_out


# ======================================================================
# Helpers
# ======================================================================


def search_scope(plan: SearchPlan, attempt: int) -> tuple[list[str], str, int]:
    """Titles, location and date range for a fetch attempt (the broadening ladder).

    attempt 0: planned titles, planned location, planned date range
    attempt 1: + broader titles, same location, date range doubled (max 90 days)
    attempt 2: + broader titles, wider location (broader_where / whole country), 90 days
    """
    if attempt <= 0:
        return list(plan.title_variants), plan.where, plan.max_days_old
    titles = list(dict.fromkeys(plan.title_variants + plan.broader_titles))
    if attempt == 1:
        return titles, plan.where, min(90, plan.max_days_old * 2)
    return titles, plan.broader_where, 90


def count_relevant(postings: list[Posting], plan: SearchPlan, attempt: int) -> int:
    titles = plan.title_variants + (plan.broader_titles if attempt >= 1 else [])
    unique, _ = dedupe_postings([p for p in postings if is_title_relevant(p.title, titles, plan.exclude_keywords)])
    return len(unique)


def _broaden_note(attempt: int) -> str:
    if attempt == 0:
        return "First search."
    return (f"Broadened search #{attempt}: earlier searches found too few relevant postings. "
            "Search every listed title, including the broader ones.")


def _normalise_answers(reply: Any, questions: list[str]) -> list[str]:
    """Accept answers as a list, a {'answers': [...]} dict, a {question: answer} dict, or one string."""
    if isinstance(reply, dict):
        if "answers" in reply:
            reply = reply["answers"]
        else:
            return [str(reply.get(q, "") or "").strip() for q in questions]
    if isinstance(reply, (list, tuple)):
        answers = [str(a or "").strip() for a in reply]
        return (answers + [""] * len(questions))[: len(questions)]
    text = str(reply or "").strip()
    # One free-text reply answers all questions together (the LLM untangles it).
    return [text] * len(questions)


def _parse_plan_decision(decision: Any) -> tuple[str, Any]:
    if decision is None:
        return "approve", None
    if isinstance(decision, dict):
        action = str(decision.get("action", "approve")).lower()
        if action == "edit" and isinstance(decision.get("plan"), dict):
            return "edit", decision["plan"]
        if action == "revise" and decision.get("feedback"):
            return "revise", str(decision["feedback"])
        return "approve", None
    text = str(decision).strip()
    if text.lower() in {"", "y", "yes", "ok", "approve", "approved", "go", "looks good", "lgtm"}:
        return "approve", None
    return "revise", text


def _validate_assessment(a: RequestAssessment, *, force: bool, prefs: dict) -> tuple[RequestAssessment, list[str]]:
    """Enforce the rules the prompt states, so routing never depends on the LLM alone."""
    notes: list[str] = []
    p = a.parsed.model_copy()
    if p.country_code not in ADZUNA_COUNTRIES and prefs.get("country") in ADZUNA_COUNTRIES and force:
        p.country_code = prefs["country"]
        notes.append(f"Country taken from saved preferences: {p.country_code}.")
    # Saved preferences are silent defaults: never ask the user about them.
    questions = [q.strip() for q in a.questions
                 if q and q.strip() and not re.search(r"\b(saved|preference|previous(ly)?|last time)\b", q, re.I)
                 ][:MAX_QUESTIONS]
    problems = []
    if not p.role:
        problems.append(("role", "Which job role should I research (e.g. 'Data Analyst')?"))
    if not p.location and p.location_scope != "country":
        problems.append(("location", "Which city or region should I search, and in which country?"))
    if p.country_code not in ADZUNA_COUNTRIES:
        supported = ", ".join(n for n, _ in ADZUNA_COUNTRIES.values())
        problems.append(("country", f"Which country should I search? Covered countries: {supported}."))
    is_clear = a.is_clear and not problems

    if force:
        # Out of questions: proceed with explicit best guesses.
        if not p.role:
            p.role = "the requested role"
            notes.append("Role still unclear after clarification; searched using the request text as given.")
        if p.country_code not in ADZUNA_COUNTRIES:
            p.country_code = "us"
            notes.append("Country still unclear after clarification; defaulted to the United States.")
        if not p.location:
            p.location_scope = "country"
            notes.append("Location still unclear after clarification; searched country-wide.")
        return a.model_copy(update={"parsed": p, "is_clear": True, "questions": []}), notes

    if not is_clear and not questions:
        questions = [q for _, q in problems][:MAX_QUESTIONS] or ["Could you give the exact job role and city?"]
    if is_clear:
        questions = []
    return a.model_copy(update={"parsed": p, "is_clear": is_clear, "questions": questions}), notes


def _heuristic_assessment(text: str, qa_log: list[QAPair], prefs: dict) -> RequestAssessment:
    """Rule-based fallback when the LLM is unavailable: 'role, location[, country]'."""
    combined = " ".join([text] + [qa.answer for qa in qa_log if qa.answer])
    parts = [s.strip() for s in text.split(",") if s.strip()]
    role = parts[0] if parts else None
    location = ", ".join(parts[1:]) or None
    country = prefs.get("country", "unknown")
    lowered = combined.lower()
    for code, (name, _) in ADZUNA_COUNTRIES.items():
        if name.lower() in lowered:
            country = code
    return RequestAssessment(
        parsed=ParsedRequest(role=role, location=location, country_code=country if country in ADZUNA_COUNTRIES else "unknown",
                             location_scope="city" if location else "unknown"),
        is_clear=bool(role and location and country in ADZUNA_COUNTRIES),
        ambiguities=["parsed without the LLM"],
        questions=[],
        assumptions=["Request parsed with simple rules because the LLM was unavailable."],
    )


def _default_plan(request: HiringRequest, settings: Settings) -> SearchPlan:
    return SearchPlan(
        title_variants=[request.role or request.raw_text or "job"],
        broader_titles=[],
        where="" if request.location_scope == "country" else (request.location or ""),
        broader_where="",
        country=request.country or "us",
        max_days_old=30,
        target_postings=settings.default_target_postings,
        rationale="Default plan (LLM unavailable).",
    )


def _clamp_plan(plan: SearchPlan, request: HiringRequest, settings: Settings) -> SearchPlan:
    """Keep the plan inside safe bounds whatever the LLM or the user wrote."""
    def clean(items: list[str], limit: int) -> list[str]:
        out: list[str] = []
        for item in items:
            item = re.sub(r"\s+", " ", str(item or "")).strip()
            if item and item.lower() not in {o.lower() for o in out}:
                out.append(item[:80])
        return out[:limit]

    titles = clean(plan.title_variants, 5) or clean([request.role or request.raw_text or "job"], 1)
    country = (request.country or plan.country or "us").lower()
    if country not in ADZUNA_COUNTRIES:
        country = "us"
    return plan.model_copy(update={
        "title_variants": titles,
        "broader_titles": [t for t in clean(plan.broader_titles, 3) if t.lower() not in {x.lower() for x in titles}],
        "where": (plan.where or "").strip()[:100],
        "broader_where": (plan.broader_where or "").strip()[:100],
        "country": country,
        "max_days_old": max(7, min(int(plan.max_days_old or 30), 90)),
        "target_postings": max(30, min(int(plan.target_postings or settings.default_target_postings), settings.max_postings)),
        "exclude_keywords": clean(plan.exclude_keywords, 8),
    })


_NUM = re.compile(r"\d+(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {n.rstrip("0").rstrip(".") if "." in n else n for n in _NUM.findall((text or "").replace(",", ""))}


def _unverified_numbers(text: str, allowed: set[str]) -> set[str]:
    # Small integers (counts like "top 3") and quartile labels are always allowed.
    return {n for n in _numbers(text) if n not in allowed and not (n.isdigit() and int(n) <= 10)
            and n not in {"25", "50", "75"}}


def _deterministic_draft(state: ScoutState) -> BriefDraft:
    request, facts = state["request"], state.get("facts", [])
    ranked = sorted(facts, key=lambda f: {"High": 0, "Medium": 1, "Low": 2}[f.confidence])
    by_id = {f.fact_id: f for f in facts}
    summary_bits = [by_id[k].text for k in ("demand.volume", "comp.range") if k in by_id]
    titles = state.get("top_titles", [])
    return BriefDraft(
        summary=" ".join(summary_bits) or f"Too few postings were found for {request.role} to describe the market.",
        insights=[{"fact_id": f.fact_id, "statement": f.text} for f in ranked[:6]],
        recommended_title=titles[0][0] if titles else (request.role or "n/a"),
        title_rationale=f"Most common advertised title ({titles[0][1]} employers use it)." if titles else "No postings observed.",
        lead_skills=[s.skill for s in state.get("skills", [])[:5]],
        outlook_reason="Based on: " + "; ".join(state.get("outlook_signals", [])[:3]),
    )


def assemble_brief(state: ScoutState, draft: BriefDraft, models: list[str]) -> tuple[MarketBrief, list[str]]:
    """Combine LLM prose with code-computed numbers, validating every reference."""
    warnings: list[str] = []
    request: HiringRequest = state["request"]
    plan: SearchPlan = state["plan"]
    facts = state.get("facts", [])
    by_id = {f.fact_id: f for f in facts}
    allowed = set().union(*(_numbers(f.text) for f in facts)) if facts else set()
    for signal in state.get("outlook_signals", []):  # signals are computed too
        allowed |= _numbers(signal)
    demand, comp, skills = state["demand"], state["compensation"], state.get("skills", [])
    if comp.converted:
        allowed |= _numbers(f"{comp.converted.median} {comp.converted.p25} {comp.converted.p75}")

    # Insights: must cite a real fact; confidence and count always come from the fact.
    insights: list[Insight] = []
    used: set[str] = set()
    for d in draft.insights:
        fact = by_id.get(d.fact_id)
        if fact is None or fact.fact_id in used:
            continue
        statement = d.statement.strip()
        bad = _unverified_numbers(statement, allowed)
        if bad:
            warnings.append(f"Insight on '{fact.fact_id}' used unverified numbers {sorted(bad)}; replaced with the computed fact.")
            statement = fact.text
        used.add(fact.fact_id)
        insights.append(Insight(dimension=fact.dimension, statement=statement, confidence=fact.confidence,
                                supporting_postings=fact.supporting_postings, fact_id=fact.fact_id,
                                basis=f"{fact.text} ({fact.confidence_reason})"))
    for fact in sorted(facts, key=lambda f: {"High": 0, "Medium": 1, "Low": 2}[f.confidence]):
        if len(insights) >= 3:
            break
        if fact.fact_id not in used:
            used.add(fact.fact_id)
            insights.append(Insight(dimension=fact.dimension, statement=fact.text, confidence=fact.confidence,
                                    supporting_postings=fact.supporting_postings, fact_id=fact.fact_id,
                                    basis=f"{fact.text} ({fact.confidence_reason})"))
    insights = insights[:7]

    summary = draft.summary.strip()
    if _unverified_numbers(summary, allowed):
        warnings.append("Summary contained unverified numbers; replaced with a fact-based summary.")
        summary = _deterministic_draft(state).summary

    # Lead skills: only skills actually observed, in canonical spelling.
    skill_by_key = {canonical_skill_key(s.skill): s.skill for s in skills}
    lead = [skill_by_key[canonical_skill_key(s)] for s in draft.lead_skills if canonical_skill_key(s) in skill_by_key]
    lead = list(dict.fromkeys(lead))[:6] or [s.skill for s in skills[:5]]

    # Salary band = observed middle 50%, only with enough disclosed salaries.
    band = None
    if comp.postings_with_pay >= MIN_SALARIES_FOR_BAND and comp.p25 is not None and comp.p75 is not None:
        band = SalaryBand(
            low=comp.p25, high=comp.p75, currency=comp.currency,
            basis=f"Middle 50% (P25 to P75) of {comp.postings_with_pay} postings that disclose pay; "
                  f"median {money(comp.median, comp.currency)}.",
            converted_low=comp.converted.p25 if comp.converted else None,
            converted_high=comp.converted.p75 if comp.converted else None,
            converted_currency=comp.converted.currency if comp.converted else None,
        )
    rec_notes = []
    if band is None:
        rec_notes.append(f"Only {comp.postings_with_pay} postings disclose pay; a band needs at least {MIN_SALARIES_FOR_BAND}.")
    if comp.converted:
        rec_notes.append(comp.converted.note)

    titles = state.get("top_titles", [])
    rec_title = draft.recommended_title.strip() or (titles[0][0] if titles else request.role or "n/a")

    outlook_reason = draft.outlook_reason.strip()
    if _unverified_numbers(outlook_reason, allowed):
        outlook_reason = "Based on: " + "; ".join(state.get("outlook_signals", [])[:3])

    batch_results = [b for b in state.get("batch_results", []) if b is not None]
    analysis = state.get("analysis_postings", []) or []
    relevant_ids = set(state.get("relevant_ids", []))
    evidence_posts = [p for p in analysis if p.id in relevant_ids][:EVIDENCE_SAMPLE]
    local_ccy = comp.currency
    echo_ccy = request.currency or local_ccy
    notes = RunNotes(
        questions_asked=list(state.get("qa_log", [])),
        plan_review=state.get("plan_review_note"),
        search_plan=plan,
        search_attempts=list(state.get("fetch_log", [])),
        broaden_retries_used=state.get("fetch_attempt", 0),
        postings_fetched=len(state.get("postings", []) or []),
        postings_relevant=demand.relevant_postings,
        postings_analysed=sum(len(b.extractions) for b in batch_results),
        batches=len(batch_results),
        failed_batches=sum(1 for b in batch_results if b.failed),
        sufficient_data=bool(state.get("sufficient_data")),
        assumptions=list(dict.fromkeys(state.get("assumptions", []) + [
            f"Pay is reported as annual {local_ccy}, the currency of the postings."])),
        warnings=list(dict.fromkeys(state.get("warnings", []))),
        models=sorted(set(state.get("models_used", []) + models)),
    )
    brief = MarketBrief(
        request=RequestEcho(
            role=request.role or "n/a",
            location=(request.location or ("All of " + ADZUNA_COUNTRIES.get(plan.country, (plan.country, ""))[0])),
            country=plan.country, seniority=request.seniority, work_mode=request.work_mode, currency=echo_ccy,
        ),
        summary=summary,
        demand=demand,
        compensation=comp,
        skills=skills,
        insights=insights,
        recommendations=Recommendations(job_title=rec_title, title_rationale=draft.title_rationale.strip(),
                                        salary_band=band, lead_skills=lead, notes=rec_notes),
        hiring_outlook=HiringOutlook(rating=state.get("outlook", "Competitive"), reason=outlook_reason,
                                     signals=state.get("outlook_signals", [])),
        run_notes=notes,
        evidence=[EvidenceRef(id=p.id, title=p.title, company=p.company, location=p.location,
                              created=p.created, url=p.url) for p in evidence_posts],
    )
    return brief, warnings

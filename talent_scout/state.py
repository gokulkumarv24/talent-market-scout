"""Typed graph state.

`ScoutState` is the single source of truth that flows through the graph. Fields
written by several nodes, or by parallel `Send` branches, have reducers so that
updates append or merge instead of overwrite.
"""

from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict

from .schemas import (
    BatchResult,
    CompensationStats,
    DemandStats,
    Fact,
    FetchRecord,
    HiringRequest,
    MarketBrief,
    Posting,
    QAPair,
    RequestAssessment,
    SearchPlan,
    SkillStat,
)


def merge_postings(existing: list[Posting] | None, new: list[Posting] | None) -> list[Posting]:
    """Reducer: append new postings, dropping duplicates by id.

    Content duplicates (same ad reposted under new ids) are removed later in
    `prepare_analysis`, where we can see the whole set.
    """
    existing = list(existing or [])
    seen = {p.id for p in existing}
    for posting in new or []:
        if posting.id not in seen:
            existing.append(posting)
            seen.add(posting.id)
    return existing


def replace_or_reset(existing: list | None, new: list | None) -> list:
    """Reducer for batch results: append, but an explicit `None` entry resets the list.

    Lets `prepare_analysis` clear results from an earlier pass, while parallel
    `analyse_batch` branches still append concurrently.
    """
    if new and new[0] is None:
        return [r for r in new[1:] if r is not None]
    return list(existing or []) + list(new or [])


class ScoutState(TypedDict, total=False):
    # --- Intake -------------------------------------------------------------
    user_id: str  # whose long-term preferences to load/save (Store namespace)
    request_text: str  # the raw hiring request as typed by the user
    request: HiringRequest  # normalised request; refined by clarification
    preferences: dict  # long-term preferences loaded from the Store (e.g. currency)

    # --- Clarification (HITL pause #1) ---------------------------------------
    assessment: RequestAssessment  # latest clarity verdict + questions from the LLM
    clarify_rounds: int  # how many times we have paused to ask (capped)
    qa_log: Annotated[list[QAPair], operator.add]  # every question asked and answer given

    # --- Search plan (HITL pause #2, optional) --------------------------------
    review_plan_enabled: bool  # ask the user to approve/edit the plan before fetching
    plan: SearchPlan  # current search plan (may be edited by the user)
    plan_feedback: Optional[str]  # free-text feedback when the user asks for a revised plan
    plan_review_note: Optional[str]  # how the plan was approved/edited, for run notes

    # --- Fetching ------------------------------------------------------------
    fetch_attempt: int  # 0 = first fetch, then 1..2 after each broaden step
    postings: Annotated[list[Posting], merge_postings]  # unique postings across all fetches
    fetch_log: Annotated[list[FetchRecord], operator.add]  # every jobs-API call made
    relevant_count: int  # postings whose title matches the plan (gate metric)

    # --- Analysis --------------------------------------------------------------
    analysis_postings: list[Posting]  # deduped, relevance-filtered, capped set sent to the LLM
    reposts_removed: int  # duplicate ads dropped by content (same title/employer/location)
    sufficient_data: bool  # did we reach the minimum relevant postings?
    batch_results: Annotated[list[Optional[BatchResult]], replace_or_reset]  # one per parallel batch
    relevant_ids: list[str]  # postings the LLM confirmed as relevant (evidence base)
    demand: DemandStats
    compensation: CompensationStats
    skills: list[SkillStat]
    facts: list[Fact]  # computed, citable numbers the brief must use
    top_titles: list[tuple[str, int]]  # most common advertised titles with counts
    outlook: str  # rule-based hiring outlook rating
    outlook_signals: list[str]  # the signals behind the rating

    # --- Output ----------------------------------------------------------------
    brief: MarketBrief
    brief_markdown: str

    # --- Cross-cutting -----------------------------------------------------------
    assumptions: Annotated[list[str], operator.add]  # assumptions made along the way
    warnings: Annotated[list[str], operator.add]  # recoverable problems (API errors, failed batches)
    models_used: Annotated[list[str], operator.add]  # which LLMs actually answered


class BatchInput(TypedDict):
    """Private input for one `analyse_batch` branch, sent via the `Send` API."""

    batch_id: int
    postings: list[Posting]
    request: HiringRequest

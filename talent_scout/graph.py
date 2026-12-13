"""The LangGraph graph.

    START
      -> intake                       load preferences (Store), normalise request
      -> assess_request               LLM: parse + "is the request clear?"
           --(unclear)--> clarify     interrupt(): ask 1-3 questions -> back to assess_request
           --(clear)----> plan_search LLM: title variants, location, date range, target
      -> plan_search
           --(review on)--> review_plan  interrupt(): approve / edit / revise
                               --(revise)--> plan_search
                               --(ok)------> fetch_postings
           --(review off)-> fetch_postings
      -> fetch_postings               model calls the search_jobs tool; dedupe by id
           --(too few, retries left)--> broaden_search -> fetch_postings   (max 2)
           --(enough, or retries used)-> prepare_analysis
      -> prepare_analysis             relevance filter, repost dedupe, cap
           --Send x N--> analyse_batch   (parallel LLM extraction, one per batch)
           --(no postings)--> aggregate
      -> aggregate                    deterministic stats, facts, confidence, outlook
      -> write_brief                  LLM prose (Pydantic) + code-owned numbers -> JSON + Markdown
      -> remember_preferences         save currency/country to the Store
      -> END
"""

from __future__ import annotations

import inspect
from typing import Optional

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import RetryPolicy

from .config import Settings, get_settings
from .jobs_api import AdzunaClient, JobsClient
from .llm import AnthropicLLM, ScoutLLM
from .nodes import (
    ScoutNodes,
    make_fan_out,
    make_route_after_fetch,
    route_after_assess,
    route_after_plan,
    route_after_review,
)
from . import schemas
from .state import ScoutState


def make_checkpointer() -> MemorySaver:
    """MemorySaver whose serializer only revives our own Pydantic state types.

    The checkpoint stores state between a pause and its resume. Allow-listing the
    exact classes avoids LangGraph deserialising arbitrary types from a checkpoint.
    """
    allowed = [
        (schemas.__name__, name)
        for name, obj in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(obj, BaseModel) and obj.__module__ == schemas.__name__
    ]
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def build_graph(
    *,
    llm: Optional[ScoutLLM] = None,
    jobs: Optional[JobsClient] = None,
    settings: Optional[Settings] = None,
    checkpointer: Optional[BaseCheckpointSaver] = None,
    store: Optional[BaseStore] = None,
):
    """Build and compile the agent. Dependencies are injectable for tests."""
    settings = settings or get_settings()
    nodes = ScoutNodes(llm or AnthropicLLM(settings), jobs or AdzunaClient(settings), settings)

    # Node-level retries cover unexpected transient errors that escaped a node's own
    # handling. They never wrap the interrupt nodes, which must not re-run on error.
    transient = RetryPolicy(max_attempts=2, initial_interval=1.0)

    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("assess_request", nodes.assess_request, retry_policy=transient)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan_search", nodes.plan_search, retry_policy=transient)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch_postings", nodes.fetch_postings, retry_policy=transient)
    g.add_node("broaden_search", nodes.broaden_search)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch, retry_policy=transient)
    g.add_node("aggregate", nodes.aggregate)
    g.add_node("write_brief", nodes.write_brief, retry_policy=transient)
    g.add_node("remember_preferences", nodes.remember_preferences)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    # Decision 1: clarify or skip
    g.add_conditional_edges("assess_request", route_after_assess, ["clarify", "plan_search"])
    g.add_edge("clarify", "assess_request")  # re-assess with the answers (handles vague answers)
    # Optional second pause: plan review
    g.add_conditional_edges("plan_search", route_after_plan, ["review_plan", "fetch_postings"])
    g.add_conditional_edges("review_plan", route_after_review, ["plan_search", "fetch_postings"])
    # Decision 2: enough postings or fetch again
    g.add_conditional_edges("fetch_postings", make_route_after_fetch(settings), ["broaden_search", "prepare_analysis"])
    g.add_edge("broaden_search", "fetch_postings")
    # Parallel batch analysis (Send API)
    g.add_conditional_edges("prepare_analysis", make_fan_out(settings), ["analyse_batch", "aggregate"])
    g.add_edge("analyse_batch", "aggregate")
    g.add_edge("aggregate", "write_brief")
    g.add_edge("write_brief", "remember_preferences")
    g.add_edge("remember_preferences", END)

    return g.compile(checkpointer=checkpointer or make_checkpointer(), store=store)

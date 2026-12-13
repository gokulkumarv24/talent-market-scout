"""Drive a graph run across pauses: start, stream progress, detect interrupts, resume.

Shared by the CLI and the Streamlit UI so both behave identically.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from langgraph.types import Command

from .config import Settings, get_settings

EventCallback = Callable[[str, str], None]


@dataclass
class StepResult:
    status: Literal["paused", "done"]
    interrupt: Optional[dict] = None  # payload passed to interrupt(), when paused
    state: dict = field(default_factory=dict)  # full graph state, when done


def describe(node: str, update: Any) -> str:
    """One-line, human-readable progress message for a node update."""
    u = update if isinstance(update, dict) else {}
    if node == "intake":
        prefs = u.get("preferences") or {}
        return "Request received" + (f"; loaded saved preferences {prefs}" if prefs else "")
    if node == "assess_request":
        a = u.get("assessment")
        if a is None:
            return "Assessed the request"
        return "Request is clear" if a.is_clear else f"Request is ambiguous: {'; '.join(a.ambiguities) or 'needs detail'}"
    if node == "clarify":
        return "Answers recorded"
    if node == "plan_search":
        p = u.get("plan")
        return (f"Search plan: {p.title_variants} in '{p.where or 'whole country'}' ({p.country}), "
                f"last {p.max_days_old} days, target {p.target_postings}") if p else "Planned the search"
    if node == "review_plan":
        return f"Plan review: {u.get('plan_review_note', 'done')}"
    if node == "fetch_postings":
        recs = u.get("fetch_log") or []
        calls = ", ".join(f"'{r.what}' p{r.page}" for r in recs)
        return (f"Called search_jobs {len(recs)}x ({calls}); {sum(r.new_unique for r in recs)} new postings; "
                f"{u.get('relevant_count', 0)} relevant so far")
    if node == "broaden_search":
        return "Too few postings: broadening the search (retry %s/2)" % u.get("fetch_attempt")
    if node == "prepare_analysis":
        n = len(u.get("analysis_postings") or [])
        return f"Prepared {n} unique relevant postings ({u.get('reposts_removed', 0)} reposts removed)"
    if node == "analyse_batch":
        br = (u.get("batch_results") or [None])[0]
        if br is None:
            return "Analysed a batch"
        return (f"Batch {br.batch_id}: " + ("FAILED, using title data only" if br.failed
                else f"extracted {len(br.extractions)}/{len(br.posting_ids)} postings"))
    if node == "aggregate":
        return f"Computed market statistics; outlook {u.get('outlook')}"
    if node == "write_brief":
        return "Brief written"
    if node == "remember_preferences":
        return "Saved preferences for next time"
    return node


class ScoutSession:
    """One agent run (one LangGraph thread)."""

    def __init__(self, graph, *, thread_id: Optional[str] = None, settings: Optional[Settings] = None,
                 on_event: Optional[EventCallback] = None):
        self.graph = graph
        self.settings = settings or get_settings()
        self.thread_id = thread_id or uuid.uuid4().hex[:12]
        self.on_event = on_event or (lambda node, msg: None)
        self.events: list[str] = []

    @property
    def config(self) -> dict:
        return {
            "configurable": {"thread_id": self.thread_id},
            "max_concurrency": self.settings.max_parallel_batches,  # caps parallel Send branches
            "recursion_limit": 80,
        }

    def start(self, request_text: str, *, user_id: str = "anonymous", review_plan: bool = False) -> StepResult:
        return self._run({"request_text": request_text, "user_id": user_id, "review_plan_enabled": review_plan})

    def resume(self, value: Any) -> StepResult:
        return self._run(Command(resume=value))

    def _run(self, graph_input: Any) -> StepResult:
        for chunk in self.graph.stream(graph_input, self.config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    continue
                msg = describe(node, update)
                self.events.append(f"{node}: {msg}")
                self.on_event(node, msg)
        snapshot = self.graph.get_state(self.config)
        if snapshot.interrupts:
            return StepResult(status="paused", interrupt=snapshot.interrupts[0].value)
        return StepResult(status="done", state=dict(snapshot.values))


def save_outputs(state: dict, out_dir: Path, events: Optional[list[str]] = None) -> dict[str, Path]:
    """Write brief.json, brief.md, questions.json and postings.json (evidence) to `out_dir`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = state["brief"]
    paths = {
        "json": out_dir / "brief.json",
        "markdown": out_dir / "brief.md",
        "questions": out_dir / "questions.json",
        "postings": out_dir / "postings.json",
    }
    paths["json"].write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    paths["markdown"].write_text(state["brief_markdown"], encoding="utf-8")
    paths["questions"].write_text(json.dumps({
        "request": state.get("request_text"),
        "clarifying_questions": [qa.model_dump() for qa in state.get("qa_log", [])],
        "plan_review": state.get("plan_review_note"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    extractions = {ex.posting_id: ex for b in state.get("batch_results", []) if b for ex in b.extractions}
    relevant = set(state.get("relevant_ids", []))
    evidence = []
    for p in state.get("analysis_postings", []) or []:
        ex = extractions.get(p.id)
        evidence.append({
            "id": p.id, "title": p.title, "company": p.company, "location": p.location, "created": p.created,
            "salary_min": p.salary_min, "salary_max": p.salary_max, "salary_is_predicted": p.salary_is_predicted,
            "url": p.url, "counted_as_relevant": p.id in relevant,
            "llm_extraction": ex.model_dump() if ex else None,
        })
    paths["postings"].write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    if events:
        paths["events"] = out_dir / "run_log.txt"
        paths["events"].write_text("\n".join(events) + "\n", encoding="utf-8")
    return paths

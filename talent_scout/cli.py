"""Command-line interface.

    python -m talent_scout "Data Analyst, Bangalore"
    python -m talent_scout "Engineer, Texas" --review-plan
    python -m talent_scout "Engineer, Texas" --answer "Software engineer, Austin" --out samples/engineer_texas

At a pause the CLI prints the agent's questions and reads your answers from the
terminal; `--answer` (repeatable) supplies them up front for scripted runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from .config import get_settings
from .graph import build_graph
from .memory import FileBackedStore
from .runner import ScoutSession, save_outputs


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "run"


def _ask(prompt: str, scripted: list[str]) -> str:
    if scripted:
        answer = scripted.pop(0)
        print(f"{prompt}{answer}   [scripted]")
        return answer
    if not sys.stdin.isatty():
        print(f"{prompt}(no input available; continuing without an answer)")
        return ""
    return input(prompt)


def _handle_clarification(payload: dict, scripted: list[str]):
    print("\n" + "=" * 70)
    print(f"The agent needs clarification (round {payload.get('round')}):")
    for amb in payload.get("ambiguities", []):
        print(f"  - ambiguous: {amb}")
    questions = payload.get("questions", [])
    answers = []
    for i, q in enumerate(questions, 1):
        print(f"\nQ{i}. {q}")
        answers.append(_ask("    Your answer: ", scripted))
    print("=" * 70 + "\n")
    return answers


def _handle_plan_review(payload: dict, scripted: list[str]):
    plan = payload.get("plan", {})
    print("\n" + "=" * 70)
    print("Proposed search plan:")
    print(json.dumps(plan, indent=2))
    print("\nPress Enter to approve, type feedback to get a revised plan, or paste JSON with the "
          "fields to change (e.g. {\"where\": \"Pune\", \"max_days_old\": 60}).")
    reply = _ask("Decision: ", scripted).strip()
    print("=" * 70 + "\n")
    if reply.startswith("{"):
        try:
            return {"action": "edit", "plan": json.loads(reply)}
        except json.JSONDecodeError:
            print("Could not parse JSON; treating it as feedback.")
    if not reply:
        return "approve"
    return {"action": "revise", "feedback": reply}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="talent_scout", description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="+", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--user-id", default="default", help="Whose saved preferences to use (long-term memory)")
    parser.add_argument("--review-plan", action="store_true", help="Pause to approve/edit the search plan")
    parser.add_argument("--answer", action="append", default=[], help="Scripted answer for a pause (repeatable)")
    parser.add_argument("--out", type=Path, help="Output folder (default: runs/<request>)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows consoles may default to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()
    missing = [name for name, ok in ((settings.llm_key_name, settings.has_llm_key),
                                     ("ADZUNA_APP_ID / ADZUNA_APP_KEY", settings.has_jobs_key)) if not ok]
    if missing:
        print(f"Missing configuration: {', '.join(missing)}. Copy .env.example to .env and fill it in.",
              file=sys.stderr)
        return 2

    request_text = " ".join(args.request)
    store = FileBackedStore(settings.data_dir / "preferences.json")
    graph = build_graph(settings=settings, store=store)
    session = ScoutSession(graph, settings=settings, on_event=lambda node, msg: print(f"  [{node}] {msg}"))
    scripted = list(args.answer)

    print(f"Talent Market Scout: '{request_text}' (thread {session.thread_id})")
    result = session.start(request_text, user_id=args.user_id, review_plan=args.review_plan)
    while result.status == "paused":
        payload = result.interrupt or {}
        if payload.get("type") == "plan_review":
            result = session.resume(_handle_plan_review(payload, scripted))
        else:
            result = session.resume(_handle_clarification(payload, scripted))

    state = result.state
    out_dir = args.out or Path("runs") / _slug(request_text)
    paths = save_outputs(state, out_dir, session.events)
    print("\n" + state["brief_markdown"])
    print("\nSaved:")
    for kind, path in paths.items():
        print(f"  {kind:10s} {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

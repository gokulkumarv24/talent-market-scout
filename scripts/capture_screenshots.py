"""Capture README screenshots by driving the real Streamlit UI through a live run.

    pip install playwright        # uses your installed Microsoft Edge; no browser download
    python scripts/capture_screenshots.py "Engineer, Texas" "Software engineer" "Austin"

Starts `streamlit run app.py`, submits the request with plan review on, answers the
clarifying questions, approves the plan, waits for the brief, and saves PNGs to
docs/screenshots/. Needs the same keys as a normal run (.env).
"""

from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PORT = 8599
VIEW = {"width": 1440, "height": 1000}


def wait_for_port(port: int, timeout: float = 60) -> None:
    end = time.time() + timeout
    while time.time() < end:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.5)
    raise RuntimeError("Streamlit did not start")


def shot(page: Page, name: str, anchor: str | None = None) -> None:
    """Screenshot the viewport, optionally after scrolling `anchor` text to the top."""
    if anchor:
        target = page.get_by_text(anchor, exact=False).first
        target.scroll_into_view_if_needed()
        target.evaluate("el => el.scrollIntoView({block: 'start'})")
        page.mouse.wheel(0, -40)
    page.wait_for_timeout(900)
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path))
    print("saved", path.relative_to(ROOT))


def main(request: str, answers: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(PORT),
         "--server.headless", "true", "--browser.gatherUsageStats", "false"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        wait_for_port(PORT)
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport=VIEW, device_scale_factor=1)
            page.goto(f"http://127.0.0.1:{PORT}", wait_until="networkidle")
            page.get_by_text("Hiring request").first.wait_for(timeout=60_000)
            # Turn on the second pause (plan review) in the sidebar.
            page.get_by_text("Review the search plan before fetching").click()
            page.get_by_label("Hiring request").fill(request)
            shot(page, "01_start")

            page.get_by_role("button", name="Run agent").click()

            # React to whatever the agent shows next: a (possibly repeated) clarification
            # round, the plan review, or the finished brief.
            send = page.get_by_role("button", name="Send answers")
            approve = page.get_by_role("button", name="Approve and fetch")
            done = page.get_by_text("Download brief (JSON)")
            rounds, planned, deadline = 0, False, time.time() + 2400
            answered: set[tuple[str, ...]] = set()  # question sets already answered
            try:
                while not done.is_visible():
                    if time.time() > deadline:
                        raise TimeoutError("the run did not finish in 40 minutes")
                    if approve.is_visible() and not planned:  # the plan form also has text inputs: check it first
                        shot(page, "04_plan_review", "Review the search plan")
                        approve.click()
                        planned = True
                        page.wait_for_timeout(3000)
                        continue
                    clarifying = send.is_visible() and page.get_by_text("The agent needs a bit more detail").is_visible()
                    questions = tuple(page.locator('[data-testid="stForm"] [data-testid="stWidgetLabel"]')
                                      .all_inner_texts()) if clarifying else ()
                    # The submitted form stays on screen while the agent works: only answer
                    # a set of questions we have not answered yet (a genuine new round).
                    if questions and questions not in answered:
                        answered.add(questions)
                        rounds += 1
                        inputs = page.locator('[data-testid="stForm"] input[type="text"]')
                        if rounds == 1:
                            shot(page, "02_clarifying_questions")
                        for i in range(inputs.count()):
                            inputs.nth(i).fill(answers[i] if i < len(answers) else (answers[-1] if answers else ""))
                        page.wait_for_timeout(500)
                        if rounds == 1:
                            shot(page, "03_answers_entered")
                        print(f"answered clarification round {rounds}")
                        send.click()
                        page.wait_for_timeout(3000)
                    else:
                        page.wait_for_timeout(2000)
            except Exception:
                page.screenshot(path=str(OUT / "_debug_failure.png"))
                print("saved docs/screenshots/_debug_failure.png")
                raise
            shot(page, "05_brief_overview")
            for name, anchor in (("06_insights", "Key insights"), ("07_recommendations", "Recommendations"),
                                 ("08_market_data", "Demand and volume"), ("09_compensation_skills", "Compensation (annual"),
                                 ("10_run_notes", "Run notes")):
                shot(page, name, anchor)
            page.get_by_text("Agent steps").first.scroll_into_view_if_needed()
            page.get_by_text("Agent steps").first.click()
            shot(page, "11_agent_steps", "Agent steps")
            browser.close()
    finally:
        server.terminate()


if __name__ == "__main__":
    args = sys.argv[1:] or ["Engineer, Texas", "Software engineer", "Austin"]
    main(args[0], args[1:])

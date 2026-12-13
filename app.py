"""Minimal web UI (Streamlit) for the Talent Market Scout Agent.

    streamlit run app.py

Handles both pauses: clarifying questions and (optionally) search-plan review. Each
browser session gets its own LangGraph thread; the compiled graph, its MemorySaver
checkpointer and the preference Store are shared process-wide.
"""

from __future__ import annotations

import os

import streamlit as st

# On Streamlit Community Cloud, keys come from st.secrets; expose them as env vars
# before the settings module reads the environment.
try:
    for _key in ("NVIDIA_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "FREELLMAPI_KEY",
                 "FREELLMAPI_BASE_URL", "ANTHROPIC_API_KEY", "SCOUT_PROVIDER", "SCOUT_LLM_CHAIN",
                 "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:  # no secrets file locally: .env is used instead
    pass

from talent_scout.config import get_settings  # noqa: E402
from talent_scout.graph import build_graph  # noqa: E402
from talent_scout.memory import FileBackedStore, load_preferences  # noqa: E402
from talent_scout.runner import ScoutSession  # noqa: E402

st.set_page_config(page_title="Talent Market Scout", page_icon=":mag:", layout="wide")
settings = get_settings()


@st.cache_resource
def get_graph_and_store():
    store = FileBackedStore(settings.data_dir / "preferences.json")
    return build_graph(settings=settings, store=store), store


graph, store = get_graph_and_store()
ss = st.session_state
ss.setdefault("session", None)
ss.setdefault("result", None)
ss.setdefault("log", [])

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    user_id = st.text_input("User id (for saved preferences)", value="csm-demo")
    review_plan = st.toggle("Review the search plan before fetching", value=False)
    prefs = load_preferences(store, user_id)
    st.caption(f"Saved preferences: {prefs or 'none yet'}")
    st.divider()
    st.caption("LLM fallback chain (first live route answers):")
    st.caption("  \n".join(f"{i}. `{r}`" for i, r in enumerate(settings.available_routes, 1)) or "none configured")
    st.caption("Jobs data: Adzuna API")
    if not settings.has_llm_key or not settings.has_jobs_key:
        st.error(f"Missing {settings.llm_key_name} and/or ADZUNA_APP_ID / ADZUNA_APP_KEY. See README.")
    if ss.session:
        st.caption(f"Thread: `{ss.session.thread_id}`")
    if st.button("New request", use_container_width=True):
        ss.session, ss.result, ss.log = None, None, []
        st.rerun()

st.title("Talent Market Scout")
st.caption("Turns a hiring request into an evidence-backed market brief from live job postings.")


def run_step(fn, *args, **kwargs):
    """Run the graph until the next pause or the end, streaming progress."""
    with st.status("Agent working...", expanded=True) as status:
        def on_event(node, msg):
            ss.log.append(f"**{node}**: {msg}")
            status.write(f"**{node}**: {msg}")
        ss.session.on_event = on_event
        try:
            ss.result = fn(*args, **kwargs)
        except Exception as exc:  # last-resort guard: show the error, keep the app alive
            status.update(label="Run failed", state="error")
            st.exception(exc)
            return
        label = "Waiting for your input" if ss.result.status == "paused" else "Brief ready"
        status.update(label=label, state="complete", expanded=False)
    st.rerun()


# ---------------------------------------------------------------- start
if ss.session is None:
    with st.form("request"):
        text = st.text_input("Hiring request", placeholder="e.g. Data Analyst, Bangalore  or  Engineer, Texas")
        st.caption("Optional details help: seniority, remote/on-site, currency (e.g. 'Senior Java Developer, "
                   "London, hybrid, in USD').")
        submitted = st.form_submit_button("Run agent", type="primary")
    if submitted and text.strip():
        ss.session = ScoutSession(graph, settings=settings)
        ss.log = []
        run_step(ss.session.start, text.strip(), user_id=user_id, review_plan=review_plan)
    st.stop()

result = ss.result
if ss.log:
    with st.expander("Agent steps", expanded=result is not None and result.status == "paused"):
        st.markdown("\n".join(f"- {line}" for line in ss.log))

# ---------------------------------------------------------------- pauses
if result is not None and result.status == "paused":
    payload = result.interrupt or {}
    if payload.get("type") == "clarification":
        st.subheader("The agent needs a bit more detail")
        for amb in payload.get("ambiguities", []):
            st.caption(f"Ambiguous: {amb}")
        with st.form(f"clarify-{payload.get('round')}"):
            answers = [st.text_input(q, key=f"q{payload.get('round')}-{i}")
                       for i, q in enumerate(payload.get("questions", []))]
            go = st.form_submit_button("Send answers", type="primary")
        if go:
            run_step(ss.session.resume, answers)

    elif payload.get("type") == "plan_review":
        plan = payload["plan"]
        st.subheader("Review the search plan")
        with st.form("plan"):
            titles = st.text_input("Title variants (comma separated)", ", ".join(plan["title_variants"]))
            broader = st.text_input("Broader titles (used only if too few postings)", ", ".join(plan["broader_titles"]))
            c1, c2, c3 = st.columns(3)
            where = c1.text_input("Location", plan["where"])
            broader_where = c2.text_input("Broader location", plan["broader_where"])
            country = c3.text_input("Country code", plan["country"], disabled=True)
            c4, c5 = st.columns(2)
            days = c4.number_input("Max days old", 7, 90, int(plan["max_days_old"]))
            target = c5.number_input("Target postings", 30, settings.max_postings, int(plan["target_postings"]))
            st.caption(plan.get("rationale", ""))
            feedback = st.text_input("Or describe changes for the agent to re-plan")
            a, b, c = st.columns(3)
            approve = a.form_submit_button("Approve and fetch", type="primary")
            apply_edits = b.form_submit_button("Apply my edits")
            replan = c.form_submit_button("Re-plan with feedback")
        if approve:
            run_step(ss.session.resume, "approve")
        elif apply_edits:
            edits = {
                "title_variants": [t.strip() for t in titles.split(",") if t.strip()],
                "broader_titles": [t.strip() for t in broader.split(",") if t.strip()],
                "where": where, "broader_where": broader_where,
                "max_days_old": int(days), "target_postings": int(target),
            }
            run_step(ss.session.resume, {"action": "edit", "plan": edits})
        elif replan and feedback.strip():
            run_step(ss.session.resume, {"action": "revise", "feedback": feedback.strip()})
    st.stop()

# ---------------------------------------------------------------- brief
if result is not None and result.status == "done":
    state = result.state
    brief = state["brief"]
    o = brief.hiring_outlook
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Relevant postings", brief.demand.relevant_postings)
    comp = brief.compensation
    c2.metric(f"Median pay ({comp.currency}/yr)", f"{comp.median:,.0f}" if comp.median else "n/a")
    c3.metric("Disclose pay", f"{round(comp.disclosure_share * 100)}%")
    c4.metric("Hiring outlook", o.rating)
    d1, d2 = st.columns(2)
    d1.download_button("Download brief (JSON)", brief.model_dump_json(indent=2), "brief.json", "application/json")
    d2.download_button("Download brief (Markdown)", state["brief_markdown"], "brief.md", "text/markdown")
    st.markdown(state["brief_markdown"])
    with st.expander("Raw JSON"):
        st.json(brief.model_dump(mode="json"))

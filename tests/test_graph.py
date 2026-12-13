"""End-to-end graph tests with a fake LLM and fake jobs API (no network)."""

from langgraph.store.memory import InMemoryStore

from fakes import FakeJobs, FakeLLM
from talent_scout.jobs_api import JobsAPIError
from talent_scout.memory import FileBackedStore, load_preferences
from talent_scout.schemas import MarketBrief


def test_clear_request_goes_straight_through(make_session):
    session, _ = make_session(FakeLLM(), FakeJobs(per_query=60))
    result = session.start("Data Analyst, Bangalore")
    assert result.status == "done"  # no pause
    state = result.state
    brief: MarketBrief = state["brief"]
    assert state.get("qa_log", []) == []
    assert brief.request.country == "in"
    assert brief.compensation.currency == "INR"
    assert 3 <= len(brief.insights) <= 7
    assert all(i.confidence in {"High", "Medium", "Low"} and i.supporting_postings > 0 for i in brief.insights)
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    assert brief.run_notes.broaden_retries_used == 0
    assert brief.compensation.median is not None and brief.compensation.p25 <= brief.compensation.median <= brief.compensation.p75
    # Adzuna-estimated salaries are not counted as disclosed pay
    assert brief.compensation.excluded_predicted > 0
    md = state["brief_markdown"]
    for heading in ("## Summary", "## Hiring outlook", "## Key insights", "## Recommendations", "## Run notes"):
        assert heading in md


def test_every_insight_traces_to_a_computed_fact(make_session):
    session, _ = make_session(FakeLLM(), FakeJobs(per_query=60))
    state = session.start("Data Analyst, Bangalore").state
    facts = {f.fact_id: f for f in state["facts"]}
    for ins in state["brief"].insights:
        assert ins.fact_id in facts
        assert ins.supporting_postings == facts[ins.fact_id].supporting_postings
        assert ins.confidence == facts[ins.fact_id].confidence


def test_ambiguous_request_pauses_and_resumes_on_same_thread(make_session):
    session, graph = make_session(FakeLLM(), FakeJobs(per_query=60))
    result = session.start("Engineer, Texas")
    assert result.status == "paused"
    payload = result.interrupt
    assert payload["type"] == "clarification"
    assert 1 <= len(payload["questions"]) <= 3
    # state is checkpointed on the thread while paused
    snapshot = graph.get_state(session.config)
    assert snapshot.next == ("clarify",)

    result = session.resume(["Software engineer", "Austin"])
    assert result.status == "done"
    brief = result.state["brief"]
    assert brief.request.role == "Software Engineer"
    qa = brief.run_notes.questions_asked
    assert [q.answer for q in qa] == ["Software engineer", "Austin"]
    assert "Clarifying questions asked" in result.state["brief_markdown"]


def test_vague_answers_are_capped_then_assumptions_recorded(make_session):
    session, _ = make_session(FakeLLM(vague_answers=True), FakeJobs(per_query=60))
    r = session.start("Engineer, Texas")
    rounds = 0
    while r.status == "paused":
        rounds += 1
        r = session.resume("not sure")
    assert rounds == 2  # max_clarify_rounds, never an endless loop
    notes = r.state["brief"].run_notes
    assert len(notes.questions_asked) == 4
    assert any("still unclear" in a for a in notes.assumptions)


def test_too_few_postings_broadens_at_most_twice_then_continues(make_session):
    jobs = FakeJobs(where_counts={"Bangalore": 3, "": 4})  # niche: never reaches 30
    session, _ = make_session(FakeLLM(), jobs)
    state = session.start("Data Analyst, Bangalore").state
    brief = state["brief"]
    assert brief.run_notes.broaden_retries_used == 2
    assert brief.run_notes.sufficient_data is False
    assert "Limited data" in state["brief_markdown"]
    attempts = {r.attempt for r in brief.run_notes.search_attempts}
    assert attempts == {0, 1, 2}
    # retry 2 widened the location to the whole country and the date range to 90 days
    assert any(c["where"] == "" and c["max_days_old"] == 90 for c in jobs.calls)


def test_one_llm_call_per_batch(make_session):
    llm = FakeLLM()
    session, _ = make_session(llm, FakeJobs(per_query=50), batch_size=20)
    state = session.start("Data Analyst, Bangalore").state
    n = len(state["analysis_postings"])
    expected_batches = -(-n // 20)
    assert expected_batches > 1
    assert len([b for b in state["batch_results"] if b]) == expected_batches
    assert llm.calls.count("BatchExtraction") == expected_batches


def test_large_volume_over_200(make_session):
    """More than 200 relevant postings -> batches of <= 50, merged into one brief."""
    llm = FakeLLM()
    jobs = FakeJobs(per_query=130)
    session, _ = make_session(llm, jobs, batch_size=50)

    # Fake model asks for pages 1-3 of each title.
    from fakes import FakeToolModel
    from langchain_core.messages import AIMessage

    class PagingModel(FakeToolModel):
        def invoke(self, messages):
            self.rounds += 1
            if self.rounds == 1:
                calls = [{"name": "search_jobs", "id": f"c{t}{p}", "type": "tool_call",
                          "args": {"what": t, "where": "Bangalore", "page": p}}
                         for t in ("Data Analyst", "Junior Data Analyst") for p in (1, 2, 3)]
                return AIMessage(content="", tool_calls=calls)
            return AIMessage(content="done")

    llm.tool_model = lambda tools: PagingModel()
    state = session.start("Data Analyst, Bangalore").state
    n = len(state["analysis_postings"])
    assert n > 200
    batches = [b for b in state["batch_results"] if b]
    assert len(batches) == -(-n // 50)
    assert state["brief"].run_notes.postings_analysed == n


def test_jobs_api_failure_does_not_crash(make_session):
    jobs = FakeJobs(error=JobsAPIError("auth", "credentials rejected (HTTP 401)"))
    session, _ = make_session(FakeLLM(), jobs)
    state = session.start("Data Analyst, Bangalore").state
    brief = state["brief"]
    assert brief.demand.relevant_postings == 0
    assert brief.run_notes.broaden_retries_used == 0  # broadening can't fix bad credentials
    assert any("auth" in w for w in brief.run_notes.warnings)
    assert brief.recommendations.salary_band is None


def test_rate_limited_api_still_produces_brief(make_session):
    jobs = FakeJobs(error=JobsAPIError("rate_limit", "rate limit hit (HTTP 429)"))
    session, _ = make_session(FakeLLM(), jobs)
    state = session.start("Data Analyst, Bangalore").state
    assert state["brief"].run_notes.broaden_retries_used == 2  # transient: it did try again
    assert state["brief_markdown"]


def test_llm_failure_in_batches_and_writer_falls_back(make_session):
    llm = FakeLLM(fail_schemas=("BatchExtraction", "BriefDraft"))
    session, _ = make_session(llm, FakeJobs(per_query=60))
    state = session.start("Data Analyst, Bangalore").state
    brief = state["brief"]
    assert brief.run_notes.failed_batches == brief.run_notes.batches > 0
    assert brief.demand.relevant_postings > 0  # demand still computed from postings
    assert brief.insights  # deterministic insights from facts
    assert any("generated from computed facts" in w for w in brief.run_notes.warnings)


def test_fabricated_numbers_are_replaced(make_session):
    session, _ = make_session(FakeLLM(fabricate_numbers=True), FakeJobs(per_query=60))
    brief = session.start("Data Analyst, Bangalore").state["brief"]
    assert "437" not in brief.insights[0].statement
    assert "999" not in brief.summary
    assert any("unverified numbers" in w for w in brief.run_notes.warnings)


def test_lead_skills_are_canonical_and_observed(make_session):
    session, _ = make_session(FakeLLM(), FakeJobs(per_query=60))
    brief = session.start("Data Analyst, Bangalore").state["brief"]
    assert "PostgreSQL" in brief.recommendations.lead_skills  # 'postgres' mapped
    assert "Not A Real Skill" not in brief.recommendations.lead_skills
    skills = {s.skill: s for s in brief.skills}
    assert "Postgres" not in skills  # merged into PostgreSQL
    assert skills["PostgreSQL"].postings <= brief.run_notes.postings_analysed


def test_plan_review_pause_approve_edit_revise(make_session):
    llm = FakeLLM()
    session, _ = make_session(llm, FakeJobs(per_query=60))
    r = session.start("Data Analyst, Bangalore", review_plan=True)
    assert r.status == "paused" and r.interrupt["type"] == "plan_review"
    r = session.resume({"action": "revise", "feedback": "add Pune"})
    assert r.status == "paused" and llm.calls.count("SearchPlan") == 2  # re-planned
    r = session.resume({"action": "edit", "plan": {"where": "Pune", "max_days_old": 500}})
    assert r.status == "done"
    plan = r.state["plan"]
    assert plan.where == "Pune" and plan.max_days_old == 90  # clamped
    assert "edited by user" in r.state["brief"].run_notes.plan_review


def test_store_remembers_currency_across_runs(make_session, tmp_path):
    store = FileBackedStore(tmp_path / "prefs.json")
    session, _ = make_session(FakeLLM(), FakeJobs(per_query=60), store=store)
    first = session.start("Data Analyst, Bangalore in USD", user_id="csm-1").state
    assert first["brief"].compensation.converted.currency == "USD"
    assert load_preferences(store, "csm-1")["currency"] == "USD"

    # New process: reload the store from disk, new thread, no currency in the request.
    store2 = FileBackedStore(tmp_path / "prefs.json")
    session2, _ = make_session(FakeLLM(), FakeJobs(per_query=60), store=store2)
    second = session2.start("Data Analyst, Bangalore", user_id="csm-1").state
    assert second["preferences"]["currency"] == "USD"
    assert second["brief"].request.currency == "USD"
    assert second["brief"].compensation.converted is not None
    # other users are unaffected
    assert load_preferences(store2, "someone-else") == {}


def test_empty_request_asks_for_role_and_location(make_session):
    session, _ = make_session(FakeLLM(), FakeJobs(per_query=60))
    r = session.start("   ")
    assert r.status == "paused"
    assert any("role" in q.lower() for q in r.interrupt["questions"])


def test_graph_has_required_structure():
    from talent_scout.graph import build_graph
    from fakes import FakeLLM, FakeJobs

    g = build_graph(llm=FakeLLM(), jobs=FakeJobs(), store=InMemoryStore()).get_graph()
    edges = {(e.source, e.target, e.conditional) for e in g.edges}
    assert ("assess_request", "clarify", True) in edges
    assert ("assess_request", "plan_search", True) in edges
    assert ("fetch_postings", "broaden_search", True) in edges
    assert ("fetch_postings", "prepare_analysis", True) in edges
    assert ("broaden_search", "fetch_postings", False) in edges


def test_malformed_tool_call_does_not_abort_fetching(make_session):
    from langchain_core.messages import AIMessage

    from fakes import FakeToolModel

    class SloppyModel(FakeToolModel):
        def invoke(self, messages):
            self.rounds += 1
            if self.rounds == 1:  # first call has no 'what', second is fine
                return AIMessage(content="", tool_calls=[
                    {"name": "search_jobs", "id": "bad", "type": "tool_call", "args": {"where": "Bangalore"}},
                    {"name": "search_jobs", "id": "ok", "type": "tool_call",
                     "args": {"what": "Data Analyst", "where": "Bangalore"}}])
            return AIMessage(content="done")

    llm = FakeLLM()
    llm.tool_model = lambda tools: SloppyModel()
    session, _ = make_session(llm, FakeJobs(per_query=60))
    state = session.start("Data Analyst, Bangalore").state
    callers = {r.caller for r in state["fetch_log"]}
    assert "model" in callers and state["brief"].demand.relevant_postings > 0


def test_code_tops_up_pages_the_model_did_not_request(make_session):
    """The fake model only asks for page 1; code fetches page 2+ while under target."""
    jobs = FakeJobs(per_query=130)  # 3 pages available per title
    session, _ = make_session(FakeLLM(), jobs)
    state = session.start("Data Analyst, Bangalore").state
    pages = sorted({c["page"] for c in jobs.calls})
    assert 2 in pages  # the model only asked for page 1
    topups = [r for r in state["fetch_log"] if r.page > 1]
    assert topups and all(r.caller == "fallback" for r in topups)
    assert len(state["postings"]) >= 150  # stopped once the target was reached, not before


def test_questions_about_saved_preferences_are_removed():
    from talent_scout.nodes import _validate_assessment
    from talent_scout.schemas import ParsedRequest, RequestAssessment

    a = RequestAssessment(
        parsed=ParsedRequest(role=None, location="Texas", country_code="us"), is_clear=False,
        ambiguities=["engineer is broad"],
        questions=["Which kind of engineer?", "Would you like to search in India instead, matching your saved country preference?"])
    out, _ = _validate_assessment(a, force=False, prefs={"country": "in"})
    assert out.questions == ["Which kind of engineer?"]

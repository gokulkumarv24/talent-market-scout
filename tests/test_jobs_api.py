import json

import httpx
import pytest

from talent_scout.config import Settings
from talent_scout.jobs_api import AdzunaClient, JobsAPIError, parse_adzuna_result
from talent_scout.tools import make_search_jobs_tool

ADZUNA_PAGE = {
    "count": 2,
    "results": [
        {"id": "111", "title": "Data Analyst", "company": {"display_name": "Acme"},
         "location": {"display_name": "Bangalore, Karnataka", "area": ["India", "Karnataka", "Bangalore"]},
         "description": "SQL and Power BI", "created": "2026-12-01T10:00:00Z",
         "salary_min": 600000, "salary_max": 800000, "salary_is_predicted": "0", "redirect_url": "https://x"},
        {"title": "no id: malformed"},
    ],
}


def _settings():
    return Settings(adzuna_app_id="id", adzuna_app_key="key", api_max_attempts=3)


def _client(handler):
    sleeps = []
    client = AdzunaClient(_settings(), http=httpx.Client(transport=httpx.MockTransport(handler)), sleep=sleeps.append)
    return client, sleeps


def test_parses_results_and_skips_malformed():
    client, _ = _client(lambda req: httpx.Response(200, json=ADZUNA_PAGE))
    res = client.search(what="data analyst", where="Bangalore", country="in")
    assert res.total_available == 2
    assert len(res.postings) == 1 and res.skipped_malformed == 1
    p = res.postings[0]
    assert p.company == "Acme" and p.salary_min == 600000 and not p.salary_is_predicted


def test_sends_title_only_query_and_params():
    seen = {}

    def handler(req):
        seen.update(dict(req.url.params))
        seen["path"] = req.url.path
        return httpx.Response(200, json={"count": 0, "results": []})

    client, _ = _client(handler)
    client.search(what="data analyst", where="Bangalore", country="IN", page=2, max_days_old=30)
    assert seen["path"].endswith("/in/search/2")
    assert seen["title_only"] == "data analyst" and seen["where"] == "Bangalore"
    assert seen["results_per_page"] == "50" and seen["max_days_old"] == "30"


def test_rate_limit_is_retried_with_retry_after():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"})
        return httpx.Response(200, json=ADZUNA_PAGE)

    client, sleeps = _client(handler)
    res = client.search(what="x", where="", country="gb")
    assert len(res.postings) == 1 and sleeps == [2.0]


def test_timeouts_retry_then_raise_typed_error():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    client, sleeps = _client(handler)
    with pytest.raises(JobsAPIError) as err:
        client.search(what="x", where="", country="gb")
    assert err.value.kind == "timeout" and len(sleeps) == 2


def test_auth_errors_are_not_retried():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    client, _ = _client(handler)
    with pytest.raises(JobsAPIError) as err:
        client.search(what="x", where="", country="gb")
    assert err.value.kind == "auth" and calls["n"] == 1


def test_missing_keys_is_a_config_error():
    client = AdzunaClient(Settings(adzuna_app_id="", adzuna_app_key=""))
    with pytest.raises(JobsAPIError) as err:
        client.search(what="x", where="", country="gb")
    assert err.value.kind == "config"


def test_tool_returns_summary_to_model_and_postings_as_artifact():
    client, _ = _client(lambda req: httpx.Response(200, json=ADZUNA_PAGE))
    tool = make_search_jobs_tool(client)
    msg = tool.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                       "args": {"what": "data analyst", "where": "Bangalore", "country": "in"}})
    summary = json.loads(msg.content)
    assert summary["returned"] == 1 and "description" not in msg.content
    assert msg.artifact["postings"][0].id == "111"


def test_tool_reports_errors_instead_of_raising():
    client, _ = _client(lambda req: httpx.Response(401))
    tool = make_search_jobs_tool(client)
    msg = tool.invoke({"type": "tool_call", "id": "1", "name": "search_jobs",
                       "args": {"what": "x", "country": "in"}})
    assert json.loads(msg.content)["error"] == "auth"
    bad = tool.invoke({"type": "tool_call", "id": "2", "name": "search_jobs", "args": {"what": "x", "country": "ae"}})
    assert json.loads(bad.content)["error"] == "unsupported_country"


def test_parse_handles_predicted_flag_and_missing_company():
    p = parse_adzuna_result({"id": 5, "title": "T", "salary_is_predicted": 1, "salary_min": "0"}, country="us", query="q")
    assert p.salary_is_predicted and p.salary_min is None and p.company == "Unknown"

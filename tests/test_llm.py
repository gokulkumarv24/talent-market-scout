"""ChainLLM retry / fallback logic, with the chat models replaced by scripted fakes."""

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from talent_scout.config import Settings
from talent_scout.llm import ChainLLM, LLMError

PRIMARY, BACKUP = "nvidia:primary", "groq:backup"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")


class Out(BaseModel):
    value: int


class Scripted:
    """A fake chat model: each invoke pops the next scripted step (value or exception)."""

    def __init__(self, script, log, plain=None):
        self.script, self.log, self.plain = script, log, plain or []

    def with_structured_output(self, schema, **kwargs):
        outer = self

        class R:
            def invoke(self, messages):
                outer.log.append(messages)
                step = outer.script.pop(0)
                if isinstance(step, Exception):
                    raise step
                return step
        return R()

    def invoke(self, messages):  # plain-JSON mode
        return AIMessage(content=self.plain.pop(0))


def _llm(scripts, plain=None, attempts=2):
    llm = ChainLLM(Settings(llm_chain=(PRIMARY, BACKUP), llm_attempts=attempts), sleep=lambda s: None)
    logs = {r: [] for r in scripts}
    chats = {r: Scripted(scripts[r], logs[r], (plain or {}).get(r)) for r in scripts}
    llm._chat = lambda route, effort: chats[route]
    return llm, logs


def test_malformed_output_is_retried_with_feedback():
    llm, logs = _llm({PRIMARY: [OutputParserException("bad json"), Out(value=3)], BACKUP: []})
    out, route = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 3 and route == PRIMARY
    assert "could not be parsed" in logs[PRIMARY][1][-1].content


def test_falls_back_to_next_route_after_repeated_malformed_output():
    llm, _ = _llm({PRIMARY: [OutputParserException("x"), ValueError("y")], BACKUP: [Out(value=7)]})
    out, route = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 7 and route == BACKUP


def test_transient_api_error_switches_route():
    llm, logs = _llm({PRIMARY: [RuntimeError("overloaded")], BACKUP: [{"value": 1}]})
    out, route = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 1 and route == BACKUP and len(logs[PRIMARY]) == 1
    assert PRIMARY in llm.model_names  # transient: still usable next time


def test_retired_model_is_skipped_for_the_rest_of_the_run():
    llm, logs = _llm({PRIMARY: [RuntimeError("[410] Gone: model reached its end of life")],
                      BACKUP: [Out(value=1), Out(value=2)]})
    assert llm.structured(Out, [HumanMessage("a")])[1] == BACKUP
    assert PRIMARY not in llm.model_names
    assert llm.structured(Out, [HumanMessage("b")]) == (Out(value=2), BACKUP)
    assert len(logs[PRIMARY]) == 1  # never called again


def test_local_router_not_running_is_skipped(monkeypatch):
    monkeypatch.setenv("FREELLMAPI_KEY", "k")
    llm = ChainLLM(Settings(llm_chain=("local:auto", BACKUP)), sleep=lambda s: None)
    chats = {"local:auto": Scripted([RuntimeError("APIConnectionError: Connection error.")], []),
             BACKUP: Scripted([Out(value=4)], [])}
    llm._chat = lambda route, effort: chats[route]
    assert llm.structured(Out, [HumanMessage("hi")]) == (Out(value=4), BACKUP)
    assert "local:auto" not in llm.model_names


def test_rate_limit_backs_off_and_retries_same_route():
    slept = []
    llm, _ = _llm({PRIMARY: [RuntimeError("[429] Too Many Requests"), Out(value=9)], BACKUP: []})
    llm._sleep = slept.append
    assert llm.structured(Out, [HumanMessage("hi")]) == (Out(value=9), PRIMARY)
    assert slept == [5.0]


def test_json_mode_when_structured_output_is_rejected():
    llm, _ = _llm({PRIMARY: [RuntimeError("400 Bad Request: response_format not supported")], BACKUP: []},
                  plain={PRIMARY: ["no json here", 'Sure! ```json\n{"value": 5}\n```']}, attempts=3)
    out, route = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 5 and route == PRIMARY


def test_raises_llm_error_when_every_route_fails():
    llm, _ = _llm({PRIMARY: [RuntimeError("a")], BACKUP: [RuntimeError("b")]})
    with pytest.raises(LLMError):
        llm.structured(Out, [HumanMessage("hi")])


def test_empty_unclear_verdict_is_rejected_and_next_route_answers():
    """Live bug: a weak upstream returned {"is_clear": false} with nothing else for a clear request."""
    from talent_scout.schemas import RequestAssessment

    good = {"parsed": {"role": "Data Analyst", "location": "Bangalore", "country_code": "in"}, "is_clear": True}
    llm, _ = _llm({PRIMARY: [{"is_clear": False, "parsed": {}}, {"is_clear": False, "parsed": {}}],
                   BACKUP: [good]})
    out, route = llm.structured(RequestAssessment, [HumanMessage("Data Analyst, Bangalore")])
    assert route == BACKUP and out.is_clear and out.parsed.role == "Data Analyst"

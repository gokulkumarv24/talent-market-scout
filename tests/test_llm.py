"""AnthropicLLM retry / fallback logic, with the chat model replaced by fakes."""

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from talent_scout.config import Settings
from talent_scout.llm import AnthropicLLM, LLMError


class Out(BaseModel):
    value: int


class ScriptedRunnable:
    def __init__(self, script, log):
        self.script, self.log = script, log

    def invoke(self, messages):
        self.log.append(messages)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


class ScriptedChat:
    def __init__(self, script, log):
        self.script, self.log = script, log

    def with_structured_output(self, schema, method):
        assert method == "json_schema"
        return ScriptedRunnable(self.script, self.log)


def _llm(scripts):
    llm = AnthropicLLM(Settings(model="primary", fallback_model="backup", llm_attempts=2))
    logs = {m: [] for m in scripts}
    llm._chat = lambda model, effort: ScriptedChat(scripts[model], logs[model])
    return llm, logs


def test_malformed_output_is_retried_with_feedback():
    llm, logs = _llm({"primary": [OutputParserException("bad json"), Out(value=3)], "backup": []})
    out, model = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 3 and model == "primary"
    assert "could not be parsed" in logs["primary"][1][-1].content


def test_falls_back_to_second_model_after_repeated_malformed_output():
    llm, _ = _llm({"primary": [OutputParserException("x"), ValueError("y")], "backup": [Out(value=7)]})
    out, model = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 7 and model == "backup"


def test_api_error_switches_model_immediately():
    llm, logs = _llm({"primary": [RuntimeError("overloaded")], "backup": [{"value": 1}]})
    out, model = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 1 and model == "backup" and len(logs["primary"]) == 1


def test_raises_llm_error_when_everything_fails():
    llm, _ = _llm({"primary": [RuntimeError("a")], "backup": [RuntimeError("b")]})
    with pytest.raises(LLMError):
        llm.structured(Out, [HumanMessage("hi")])

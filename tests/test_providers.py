"""Provider selection and NVIDIA-specific behaviour (offline)."""

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from talent_scout.config import Settings
from talent_scout.llm import AnthropicLLM, NvidiaLLM, make_llm


class Out(BaseModel):
    value: int


def test_free_nvidia_is_the_default(monkeypatch):
    for var in ("SCOUT_PROVIDER", "NVIDIA_API_KEY", "ANTHROPIC_API_KEY", "SCOUT_MODEL", "SCOUT_FALLBACK_MODEL",
                "SCOUT_BATCH_SIZE", "SCOUT_MAX_PARALLEL_BATCHES"):
        monkeypatch.delenv(var, raising=False)
    s = Settings()
    assert s.provider == "nvidia" and s.llm_key_name == "NVIDIA_API_KEY"
    assert s.model == "meta/llama-3.3-70b-instruct" and s.batch_size == 25
    assert isinstance(make_llm(s), NvidiaLLM)


def test_anthropic_when_selected(monkeypatch):
    monkeypatch.setenv("SCOUT_PROVIDER", "anthropic")
    monkeypatch.delenv("SCOUT_MODEL", raising=False)
    monkeypatch.delenv("SCOUT_BATCH_SIZE", raising=False)
    s = Settings()
    assert s.model == "claude-opus-5-5" and s.batch_size == 50
    assert isinstance(make_llm(s), AnthropicLLM)


class _Chat:
    """Chat model whose native structured output is rejected by the endpoint."""

    def __init__(self, replies):
        self.replies = replies

    def with_structured_output(self, schema):
        chat = self

        class R:
            def invoke(self, messages):
                raise RuntimeError("400: guided_json is not supported for this model")
        return R()

    def invoke(self, messages):
        return AIMessage(content=self.replies.pop(0))


def _nvidia(chat, attempts=3):
    llm = NvidiaLLM(Settings(provider="nvidia", model="m1", fallback_model="m2", llm_attempts=attempts),
                    sleep=lambda s: None)
    llm._chat = lambda model, effort: chat
    return llm


def test_json_mode_fallback_when_structured_output_unsupported():
    llm = _nvidia(_Chat(['Sure! ```json\n{"value": 5}\n```']))
    out, model = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 5 and model == "m1"


def test_json_mode_retries_malformed_reply():
    llm = _nvidia(_Chat(["no json here", '{"value": 2}']))
    out, _ = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 2


def test_rate_limit_backs_off_and_retries_same_model():
    slept = []
    calls = {"n": 0}

    class R:
        def invoke(self, messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("[429] Too Many Requests")
            return Out(value=9)

    class C:
        def with_structured_output(self, schema):
            return R()

    llm = NvidiaLLM(Settings(provider="nvidia", model="m1", fallback_model="m2"), sleep=slept.append)
    llm._chat = lambda model, effort: C()
    out, model = llm.structured(Out, [HumanMessage("hi")])
    assert out.value == 9 and model == "m1" and slept == [5.0]


def test_nvidia_tool_model_payload_is_openai_style():
    import sys
    sys.path.insert(0, "tests")
    from fakes import FakeJobs
    from talent_scout.tools import make_search_jobs_tool

    llm = NvidiaLLM(Settings(provider="nvidia", nvidia_api_key="nvapi-test"))
    bound = llm.tool_model([make_search_jobs_tool(FakeJobs())]).runnable
    assert bound.bound.model == "meta/llama-3.3-70b-instruct"
    tool = bound.kwargs["tools"][0]
    assert tool["type"] == "function" and tool["function"]["name"] == "search_jobs"
    assert set(tool["function"]["parameters"]["required"]) == {"what", "country"}
    assert bound.kwargs.get("tool_choice") in (None, "auto")  # the model decides

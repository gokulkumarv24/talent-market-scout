"""Fallback-chain configuration (offline)."""

import pytest

from talent_scout.config import CLAUDE_CHAIN, FREE_CHAIN, Settings, parse_route
from talent_scout.llm import ChainLLM

KEY_VARS = ("SCOUT_PROVIDER", "SCOUT_LLM_CHAIN", "NVIDIA_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY",
            "OPENROUTER_API_KEY", "FREELLMAPI_KEY", "ANTHROPIC_API_KEY", "SCOUT_BATCH_SIZE",
            "SCOUT_MAX_PARALLEL_BATCHES")


@pytest.fixture
def clean_env(monkeypatch):
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_free_chain_is_the_default_and_skips_missing_keys(clean_env):
    s = Settings()
    assert s.llm_chain == FREE_CHAIN and s.batch_size == 25 and s.max_parallel_batches == 2
    # With no keys at all, only the keyless Kilo gateway is usable.
    assert s.available_routes == ["kilo:nvidia/nemotron-3-ultra-550b-a55b:free"]
    clean_env.setenv("NVIDIA_API_KEY", "nvapi-x")
    s = Settings()
    assert s.available_routes[0] == "nvidia:nvidia/nemotron-3-ultra-550b-a55b"
    clean_env.setenv("FREELLMAPI_KEY", "k")
    assert Settings().available_routes[0] == "local:auto"


def test_claude_chain_when_selected(clean_env):
    clean_env.setenv("SCOUT_PROVIDER", "anthropic")
    clean_env.setenv("ANTHROPIC_API_KEY", "sk-test")
    s = Settings()
    assert s.llm_chain == CLAUDE_CHAIN and s.batch_size == 50
    assert s.available_routes == list(CLAUDE_CHAIN)


def test_custom_chain_and_validation(clean_env):
    clean_env.setenv("SCOUT_LLM_CHAIN", "kilo:openrouter/free, nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b")
    s = Settings()
    assert s.llm_chain == ("kilo:openrouter/free", "nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b")
    assert parse_route("openrouter:openai/gpt-oss-120b:free")[1] == "openai/gpt-oss-120b:free"
    with pytest.raises(ValueError):
        Settings(llm_chain=("nowhere:model",))


def test_tool_model_binds_every_live_route_in_order(clean_env):
    import sys
    sys.path.insert(0, "tests")
    from fakes import FakeJobs
    from talent_scout.tools import make_search_jobs_tool

    clean_env.setenv("NVIDIA_API_KEY", "nvapi-test")
    llm = ChainLLM(Settings(llm_chain=("nvidia:nvidia/nemotron-3-ultra-550b-a55b",
                                       "kilo:nvidia/nemotron-3-ultra-550b-a55b:free")))
    runnable = llm.tool_model([make_search_jobs_tool(FakeJobs())])
    primary, fallback = runnable.runnable, runnable.fallbacks[0]
    assert primary.bound.model == "nvidia/nemotron-3-ultra-550b-a55b"
    assert fallback.bound.model_name == "nvidia/nemotron-3-ultra-550b-a55b:free"
    tool = primary.kwargs["tools"][0]
    assert tool["function"]["name"] == "search_jobs"
    assert set(tool["function"]["parameters"]["required"]) == {"what", "country"}
    assert primary.kwargs.get("tool_choice") in (None, "auto")  # the model decides

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from langgraph.store.memory import InMemoryStore  # noqa: E402

from talent_scout.config import Settings  # noqa: E402
from talent_scout.graph import build_graph  # noqa: E402
from talent_scout.runner import ScoutSession  # noqa: E402


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def make_session(settings):
    def _make(llm, jobs, *, store=None, **overrides):
        s = Settings(**{**settings.__dict__, **overrides}) if overrides else settings
        graph = build_graph(llm=llm, jobs=jobs, settings=s, store=store or InMemoryStore())
        return ScoutSession(graph, settings=s), graph
    return _make


@pytest.fixture(autouse=True)
def _reset_dead_routes():
    """Routes found dead are remembered per process; isolate tests from each other."""
    from talent_scout.llm import ChainLLM

    ChainLLM._dead_routes.clear()
    yield
    ChainLLM._dead_routes.clear()

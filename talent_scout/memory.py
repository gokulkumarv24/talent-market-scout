"""Long-term memory: user preferences in a LangGraph Store, persisted across runs.

Short-term memory (a paused run) lives in the checkpointer, keyed by thread_id.
Long-term memory (preferences like currency) lives in the Store, keyed by user_id,
so it is shared across threads/runs.

The Store is LangGraph's `InMemoryStore`. To survive process restarts (CLI runs)
it is loaded from and saved to a small JSON file. (`langgraph-checkpoint-sqlite`
would be the drop-in alternative; see README for why it is not used here.)
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

log = logging.getLogger(__name__)

PREFS_KEY = "preferences"
# Which request fields we remember: the details a CSM repeats on every request.
# Seniority and work mode are per-role, so they are deliberately not remembered.
REMEMBERED_FIELDS = ("currency", "country")
_lock = threading.Lock()


def prefs_namespace(user_id: str) -> tuple[str, ...]:
    return ("users", user_id or "anonymous")


def load_preferences(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(prefs_namespace(user_id), PREFS_KEY)
    return dict(item.value) if item else {}


def save_preferences(store: BaseStore | None, user_id: str, prefs: dict[str, Any]) -> None:
    if store is None:
        return
    current = load_preferences(store, user_id)
    current.update({k: v for k, v in prefs.items() if v not in (None, "", "any")})
    store.put(prefs_namespace(user_id), PREFS_KEY, current)


class FileBackedStore(InMemoryStore):
    """InMemoryStore that writes its contents to a JSON file after every put/delete."""

    def __init__(self, path: Path):
        super().__init__()
        self.path = Path(path)
        self._loading = True
        self._load()
        self._loading = False

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for row in data:
                super().put(tuple(row["namespace"]), row["key"], row["value"])
        except Exception as exc:  # a corrupt file must not stop the agent
            log.warning("Could not load preference store %s: %s", self.path, exc)

    def _dump(self) -> None:
        rows = [
            {"namespace": list(item.namespace), "key": item.key, "value": item.value}
            for item in self.search((), limit=10_000)
        ]
        with _lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def batch(self, ops):  # every sync read/write goes through batch()
        ops = list(ops)
        result = super().batch(ops)
        if not self._loading and any(type(op).__name__ == "PutOp" for op in ops):
            self._dump()
        return result

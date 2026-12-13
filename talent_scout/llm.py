"""LLM access through an ordered fallback chain of free providers.

`ChainLLM` walks `settings.llm_chain` ("provider:model" routes, see config.PROVIDERS):

* local FreeLLMAPI router -> NVIDIA Nemotron 3 Ultra -> Nemotron 3.5 Super -> Groq ->
  Gemini -> OpenRouter -> keyless Kilo gateway (routes without a key are skipped);
* Claude is available as an alternative chain (SCOUT_PROVIDER=anthropic).

For each route: native structured output -> retry malformed output with the error fed
back -> back off on rate limits -> plain-JSON mode if the schema is rejected -> next route.
Routes that are permanently unusable (retired model, bad key, router not running) are
remembered as dead for the rest of the process, so later calls skip them at once.

`ScoutLLM` is the interface the graph depends on, so tests use a scripted fake.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Protocol, Sequence, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from .config import Provider, Settings, parse_route

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Exceptions that mean "the model answered, but the answer was malformed".
MALFORMED = (OutputParserException, ValidationError, ValueError, KeyError, TypeError)
_RATE_LIMIT = re.compile(r"\b429\b|rate.?limit|too many requests|quota", re.IGNORECASE)
# Errors that will not fix themselves within this run: skip the route from now on.
_DEAD = re.compile(r"\b(401|403|404|410)\b|end of life|no longer available|unauthori[sz]ed|invalid api key",
                   re.IGNORECASE)
# A local router that is not running looks like a connection error: dead for this run.
_LOCAL_DOWN = re.compile(r"connection error|connection refused|connecterror|failed to establish", re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when no route in the chain produced valid output."""


class ScoutLLM(Protocol):
    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        """Return (parsed output, label of the route that produced it)."""

    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        """A chat model with `tools` bound, used for the fetch step's tool calling."""

    @property
    def model_names(self) -> list[str]: ...


class ChainLLM:
    _dead_routes: set[str] = set()
    _limiters: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, settings: Settings, sleep=time.sleep):
        self.settings = settings
        self._sleep = sleep

    # --- routes -------------------------------------------------------------
    @property
    def model_names(self) -> list[str]:
        """Usable routes, in order: configured, and not found dead earlier in this process."""
        return [r for r in self.settings.available_routes if r not in self._dead_routes]

    def _mark_dead(self, route: str, reason: str) -> None:
        with self._lock:
            self._dead_routes.add(route)
        log.warning("Route %s disabled for this run: %s", route, reason[:160])

    def _limiter(self, provider: Provider):
        from langchain_core.rate_limiters import InMemoryRateLimiter

        with self._lock:
            if provider.name not in self._limiters:
                self._limiters[provider.name] = InMemoryRateLimiter(
                    requests_per_second=max(0.02, provider.rpm / 60), check_every_n_seconds=0.1, max_bucket_size=2)
            return self._limiters[provider.name]

    def _chat(self, route: str, effort: str) -> BaseChatModel:
        provider, model = parse_route(route)
        if provider.kind == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(model=model, max_tokens=self.settings.llm_max_tokens,
                                 default_request_timeout=self.settings.llm_timeout_s, max_retries=2,
                                 output_config={"effort": effort})
        if provider.kind == "nvidia":
            import warnings

            from langchain_nvidia_ai_endpoints import ChatNVIDIA

            with warnings.catch_warnings():  # "unknown model" warnings for new catalog ids
                warnings.simplefilter("ignore")
                return ChatNVIDIA(model=model, api_key=provider.key(), temperature=0.1,
                                  max_tokens=self.settings.nvidia_max_tokens, rate_limiter=self._limiter(provider))
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, base_url=provider.url(), api_key=provider.key(), temperature=0.1,
                          timeout=min(self.settings.llm_timeout_s, 180), max_retries=1,
                          rate_limiter=self._limiter(provider))

    def _structured_runnable(self, route: str, chat: BaseChatModel, schema: type[BaseModel]) -> Runnable:
        kind = parse_route(route)[0].kind
        if kind == "anthropic":
            # Anthropic native constrained decoding. Opus 5.5 rejects the forced
            # tool_choice that the default function-calling method relies on.
            return chat.with_structured_output(schema, method="json_schema")
        if kind == "openai":
            # Function calling is the most widely supported structured mode across
            # OpenAI-compatible free providers (and was the fastest in testing).
            return chat.with_structured_output(schema, method="function_calling")
        return chat.with_structured_output(schema)  # NVIDIA guided_json

    # --- structured output ----------------------------------------------------
    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        errors: list[str] = []
        attempts = max(1, self.settings.llm_attempts)
        routes = self.model_names
        if not routes:
            raise LLMError("no LLM route is configured or alive; add a key from .env.example")
        for route in routes:
            if route in self._dead_routes:  # another parallel branch may have just found it dead
                continue
            try:
                chat = self._chat(route, effort)
                runnable = self._structured_runnable(route, chat, schema)
            except Exception as exc:  # client could not even be built (bad config)
                self._mark_dead(route, str(exc))
                errors.append(f"{route}: {exc}")
                continue
            json_mode = False
            convo = list(messages)
            attempt = 0
            while attempt < attempts:
                attempt += 1
                try:
                    result = (self._invoke_json_mode(chat, schema, convo) if json_mode else runnable.invoke(convo))
                    if result is None:
                        raise ValueError("model returned no structured output")
                    if not isinstance(result, schema):
                        result = schema.model_validate(result)
                    return result, route
                except MALFORMED as exc:
                    msg = str(exc)[:500]
                    errors.append(f"{route} attempt {attempt}: malformed output")
                    log.warning("Malformed %s from %s (attempt %d): %s", schema.__name__, route, attempt, msg)
                    convo = list(messages) + [HumanMessage(
                        f"Your previous answer could not be parsed as {schema.__name__}: {msg}\n"
                        "Answer again, strictly following the schema."
                    )]
                except Exception as exc:
                    text = f"{exc.__class__.__name__}: {exc}"
                    local_down = route.startswith("local:") and _LOCAL_DOWN.search(text)
                    if _DEAD.search(text) or local_down:
                        self._mark_dead(route, text)
                        errors.append(f"{route}: {text[:200]}")
                        break
                    if _RATE_LIMIT.search(text) and attempt < attempts:
                        delay = min(60.0, 5.0 * 2 ** (attempt - 1))
                        log.warning("Rate limited by %s; waiting %.0fs", route, delay)
                        errors.append(f"{route}: rate limited, retried")
                        self._sleep(delay)
                        continue
                    if not json_mode and _looks_like_unsupported_format(text):
                        log.warning("%s rejected structured output; switching to plain-JSON mode", route)
                        errors.append(f"{route}: structured output rejected, used JSON mode")
                        json_mode = True
                        attempt -= 1  # the switch itself is not a failed attempt
                        continue
                    errors.append(f"{route}: {text[:200]}")
                    log.warning("LLM call to %s failed: %s", route, text[:300])
                    break  # next route
        raise LLMError("; ".join(errors[-6:]) or "LLM call failed")

    def _invoke_json_mode(self, chat: BaseChatModel, schema: type[T], convo: list[BaseMessage]) -> T:
        """Fallback: put the JSON schema in the prompt and validate the reply with Pydantic."""
        instruction = (
            f"Reply with only a JSON object that validates against this JSON schema for {schema.__name__}. "
            "No prose, no markdown fences.\n" + json.dumps(schema.model_json_schema())
        )
        reply = chat.invoke(list(convo) + [HumanMessage(instruction)])
        text = reply.content if isinstance(reply.content, str) else "".join(
            part.get("text", "") for part in reply.content if isinstance(part, dict))
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("no JSON object in the reply")
        return schema.model_validate_json(match.group(0))

    # --- tool calling ---------------------------------------------------------
    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        """The first live route with tools bound; every later route is a LangChain fallback."""
        bound = []
        for route in self.model_names:
            try:
                bound.append(self._chat(route, self.settings.extraction_effort).bind_tools(tools))
            except Exception as exc:
                self._mark_dead(route, str(exc))
        if not bound:
            raise LLMError("no LLM route available for tool calling")
        return bound[0].with_fallbacks(bound[1:]) if len(bound) > 1 else bound[0]


def _looks_like_unsupported_format(text: str) -> bool:
    """Did the endpoint reject the request itself (schema/format), rather than fail transiently?"""
    text = text.lower()
    return any(k in text for k in ("guided_json", "response_format", "json_schema", "not supported",
                                   "unsupported", "structured output", "400", "422", "bad request",
                                   "badrequest", "invalid request", "tool_choice", "tools are not"))


def make_llm(settings: Settings) -> ChainLLM:
    return ChainLLM(settings)

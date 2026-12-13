"""LLM access: structured output with retries and a fallback model, plus a tool-calling model.

Two providers share one retry/fallback loop (`LangChainLLM`):

* `NvidiaLLM`: free NVIDIA API catalog (build.nvidia.com) via `ChatNVIDIA`; default
  `meta/llama-3.3-70b-instruct`, fallback `qwen/qwen3-next-80b-a3b-instruct`.
* `AnthropicLLM`: Claude via `ChatAnthropic` (paid).

`ScoutLLM` is the small interface the graph depends on, so tests run against a
scripted fake (no network, no cost).
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Protocol, Sequence, TypeVar

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from .config import Settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Exceptions that mean "the model answered, but the answer was malformed".
MALFORMED = (OutputParserException, ValidationError, ValueError, KeyError, TypeError)
_RATE_LIMIT = re.compile(r"\b429\b|rate.?limit|too many requests", re.IGNORECASE)


class LLMError(RuntimeError):
    """Raised when neither the primary nor the fallback model produced valid output."""


class ScoutLLM(Protocol):
    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        """Return (parsed output, name of the model that produced it)."""

    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        """A chat model with `tools` bound, used for the fetch step's tool calling."""

    @property
    def model_names(self) -> list[str]: ...


class LangChainLLM:
    """Shared structured-output loop.

    For each model (primary, then fallback):
      1. call the model's native structured output (constrained decoding);
      2. malformed output -> retry with the validation error fed back to the model;
      3. rate limited -> back off and retry the same model;
      4. any other API error -> switch to the fallback model.
    If native structured output is rejected by the endpoint, the call is retried in
    plain-JSON mode (schema in the prompt, parsed and validated by Pydantic).
    """

    def __init__(self, settings: Settings, sleep=time.sleep):
        self.settings = settings
        self._sleep = sleep

    @property
    def model_names(self) -> list[str]:
        names = [self.settings.model]
        if self.settings.fallback_model and self.settings.fallback_model != self.settings.model:
            names.append(self.settings.fallback_model)
        return names

    # --- provider hooks ------------------------------------------------------
    def _chat(self, model: str, effort: str) -> BaseChatModel:  # pragma: no cover - abstract
        raise NotImplementedError

    def _structured_runnable(self, chat: BaseChatModel, schema: type[BaseModel]) -> Runnable:
        return chat.with_structured_output(schema)

    # --- shared logic --------------------------------------------------------
    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        errors: list[str] = []
        attempts = max(1, self.settings.llm_attempts)
        for model in self.model_names:
            chat = self._chat(model, effort)
            runnable = self._structured_runnable(chat, schema)
            json_mode = False
            convo = list(messages)
            attempt = 0
            while attempt < attempts:
                attempt += 1
                try:
                    result = (self._invoke_json_mode(chat, schema, convo) if json_mode
                              else runnable.invoke(convo))
                    if result is None:
                        raise ValueError("model returned no structured output")
                    if not isinstance(result, schema):
                        result = schema.model_validate(result)
                    return result, model
                except MALFORMED as exc:
                    msg = str(exc)[:500]
                    errors.append(f"{model} attempt {attempt}: malformed output: {msg}")
                    log.warning("Malformed %s from %s (attempt %d): %s", schema.__name__, model, attempt, msg)
                    convo = list(messages) + [HumanMessage(
                        f"Your previous answer could not be parsed as {schema.__name__}: {msg}\n"
                        "Answer again, strictly following the schema."
                    )]
                except Exception as exc:
                    text = f"{exc.__class__.__name__}: {str(exc)[:300]}"
                    if _RATE_LIMIT.search(str(exc)) and attempt < attempts:
                        delay = min(60.0, 5.0 * 2 ** (attempt - 1))
                        log.warning("Rate limited by %s; waiting %.0fs", model, delay)
                        errors.append(f"{model}: rate limited, retried")
                        self._sleep(delay)
                        continue
                    if not json_mode and _looks_like_unsupported_format(exc):
                        log.warning("%s rejected structured output; switching to plain-JSON mode", model)
                        errors.append(f"{model}: native structured output rejected, used JSON mode")
                        json_mode = True
                        attempt -= 1  # the switch itself is not a failed attempt
                        continue
                    errors.append(f"{model}: {text}")
                    log.warning("LLM call to %s failed: %s", model, exc)
                    break  # switch to the fallback model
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

    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        names = self.model_names
        primary = self._chat(names[0], self.settings.extraction_effort).bind_tools(tools)
        if len(names) > 1:
            fallback = self._chat(names[1], self.settings.extraction_effort).bind_tools(tools)
            return primary.with_fallbacks([fallback])
        return primary


def _looks_like_unsupported_format(exc: Exception) -> bool:
    """Did the endpoint reject the request itself (schema/format), rather than fail transiently?"""
    text = f"{exc.__class__.__name__} {exc}".lower()
    return any(k in text for k in ("guided_json", "response_format", "json_schema", "not supported",
                                   "unsupported", "structured output", "400", "422", "bad request",
                                   "badrequest", "invalid request"))


class NvidiaLLM(LangChainLLM):
    """Free NVIDIA API catalog models via `ChatNVIDIA` (OpenAI-compatible endpoint).

    * Structured output: NVIDIA constrained decoding (`guided_json` / json_schema).
    * A client-side rate limiter keeps the free tier's request rate (`SCOUT_NVIDIA_RPM`).
    * No `effort` concept: low temperature instead, for consistent extraction.
    """

    _limiter = None

    def _rate_limiter(self):
        if NvidiaLLM._limiter is None:
            from langchain_core.rate_limiters import InMemoryRateLimiter

            rps = max(0.05, self.settings.nvidia_rpm / 60)
            NvidiaLLM._limiter = InMemoryRateLimiter(requests_per_second=rps, check_every_n_seconds=0.1,
                                                     max_bucket_size=2)
        return NvidiaLLM._limiter

    def _chat(self, model: str, effort: str) -> BaseChatModel:
        import warnings

        from langchain_nvidia_ai_endpoints import ChatNVIDIA

        with warnings.catch_warnings():  # unknown-model warnings for custom ids are fine
            warnings.simplefilter("ignore")
            return ChatNVIDIA(
                model=model,
                api_key=self.settings.nvidia_api_key,
                temperature=0.1,
                max_tokens=self.settings.nvidia_max_tokens,
                rate_limiter=self._rate_limiter(),
            )


class AnthropicLLM(LangChainLLM):
    """Claude via langchain-anthropic (paid).

    Structured output uses `method="json_schema"`: Anthropic's native constrained
    decoding (`output_config.format`). Opus 5.5 rejects forced tool_choice, which the
    default function-calling method relies on.
    """

    def _chat(self, model: str, effort: str) -> BaseChatModel:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            max_tokens=self.settings.llm_max_tokens,
            default_request_timeout=self.settings.llm_timeout_s,
            max_retries=2,  # SDK-level retries for 429/5xx/connection errors
            output_config={"effort": effort},
        )

    def _structured_runnable(self, chat: BaseChatModel, schema: type[BaseModel]) -> Runnable:
        return chat.with_structured_output(schema, method="json_schema")


def make_llm(settings: Settings) -> LangChainLLM:
    """Pick the provider from settings (SCOUT_PROVIDER, or whichever key is set)."""
    if settings.provider == "anthropic":
        return AnthropicLLM(settings)
    return NvidiaLLM(settings)

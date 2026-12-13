"""LLM access: structured output with retries and a fallback model, plus a tool-calling model.

`ScoutLLM` is a small interface so the graph can run against Claude in production and
against a scripted fake in tests (no network, no cost).
"""

from __future__ import annotations

import logging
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


class LLMError(RuntimeError):
    """Raised when neither the primary nor the fallback model produced valid output."""


class ScoutLLM(Protocol):
    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        """Return (parsed output, name of the model that produced it)."""

    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        """A chat model with `tools` bound, used for the fetch step's tool calling."""

    @property
    def model_names(self) -> list[str]: ...


class AnthropicLLM:
    """Claude via langchain-anthropic.

    * Structured output uses `method="json_schema"`: Anthropic's native constrained
      decoding (`output_config.format`). Opus 5.5 rejects forced tool_choice, which
      the default function-calling method relies on.
    * Malformed output is retried with the validation error fed back to the model;
      after `llm_attempts` failures (or an API error) it falls back to the second model.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def model_names(self) -> list[str]:
        names = [self.settings.model]
        if self.settings.fallback_model and self.settings.fallback_model != self.settings.model:
            names.append(self.settings.fallback_model)
        return names

    def _chat(self, model: str, effort: str) -> BaseChatModel:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            max_tokens=self.settings.llm_max_tokens,
            default_request_timeout=self.settings.llm_timeout_s,
            max_retries=2,  # SDK-level retries for 429/5xx/connection errors
            output_config={"effort": effort},
        )

    def structured(self, schema: type[T], messages: Sequence[BaseMessage], *, effort: str = "low") -> tuple[T, str]:
        errors: list[str] = []
        for model in self.model_names:
            runnable = self._chat(model, effort).with_structured_output(schema, method="json_schema")
            convo = list(messages)
            for attempt in range(1, max(1, self.settings.llm_attempts) + 1):
                try:
                    result = runnable.invoke(convo)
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
                except Exception as exc:  # API/network errors: SDK already retried, so switch model
                    errors.append(f"{model}: {exc.__class__.__name__}: {str(exc)[:300]}")
                    log.warning("LLM call to %s failed: %s", model, exc)
                    break
        raise LLMError("; ".join(errors) or "LLM call failed")

    def tool_model(self, tools: Sequence[BaseTool]) -> Runnable:
        primary = self._chat(self.settings.model, self.settings.extraction_effort).bind_tools(tools)
        if len(self.model_names) > 1:
            fallback = self._chat(self.model_names[1], self.settings.extraction_effort).bind_tools(tools)
            return primary.with_fallbacks([fallback])
        return primary

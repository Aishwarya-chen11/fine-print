"""A thin wrapper around Claude. Everything else depends only on `LLM.fill`,
so tests can swap in a fake and never spend a cent."""
from __future__ import annotations

import os
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
MODEL = os.getenv("FINE_PRINT_MODEL", "claude-haiku-5-5")


class LLM(Protocol):
    def fill(self, system: str, user: str, form: type[T]) -> T:
        """Answer by filling in `form`, never with free text."""


class Claude:
    def __init__(self, model: str = MODEL):
        import anthropic

        self._client = anthropic.Anthropic(timeout=30, max_retries=2)
        self._model = model

    def fill(self, system: str, user: str, form: type[T]) -> T:
        reply = self._client.messages.create(
            model=self._model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[{"name": "submit", "description": "Submit the completed form.", "input_schema": form.model_json_schema()}],
            tool_choice={"type": "tool", "name": "submit"},
        )
        block = next(b for b in reply.content if b.type == "tool_use")
        return form.model_validate(block.input)


def from_env() -> LLM | None:
    """No key means search-only mode, which still works."""
    return Claude() if os.getenv("ANTHROPIC_API_KEY") else None

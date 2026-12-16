"""LLM provider interface and JSON helpers."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class LLMProvider(ABC):
    name: str = "llm"
    model: str = ""

    @abstractmethod
    def complete(
        self,
        system: str,
        prompt: str,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Return the model's text reply."""


_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in an LLM reply (tolerates fences and trailing commas)."""
    s = _FENCE.sub("", text.strip()).strip()
    start = next((i for i, ch in enumerate(s) if ch in "{["), None)
    if start is None:
        raise ValueError("no JSON found in model reply")
    end = s.rfind("}" if s[start] == "{" else "]")
    if end <= start:
        raise ValueError("unterminated JSON in model reply")
    blob = s[start : end + 1]
    try:
        return json.loads(blob, strict=False)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", blob), strict=False)

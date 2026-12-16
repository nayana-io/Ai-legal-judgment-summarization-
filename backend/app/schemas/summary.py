"""Structured summary schema (lenient parsing: LLMs, especially small local ones, are not exact)."""
from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Outcome = Literal["allowed", "dismissed", "partly_allowed", "disposed", "remanded", "convicted", "acquitted", "other", "unknown"]
SECTION_FIELDS = ["facts", "legal_issues", "arguments_petitioner", "arguments_respondent", "reasoning"]


def coerce_sources(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, (int, str)):
        value = [value]
    out: list[int] = []
    for v in value:
        if isinstance(v, int) and not isinstance(v, bool):
            out.append(v)
        elif isinstance(v, str):
            out.extend(int(n) for n in re.findall(r"\d+", v))
    return sorted(set(out))


def normalize_outcome(value: Any) -> str:
    s = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    if not s:
        return "unknown"
    if "part" in s:
        return "partly_allowed"
    for key, out in (("dismiss", "dismissed"), ("allow", "allowed"), ("remand", "remanded"), ("remit", "remanded"),
                     ("dispos", "disposed"), ("acquit", "acquitted"), ("convict", "convicted")):
        if key in s:
            return out
    return s if s in ("other", "unknown") else "other"


class EvidenceSpan(BaseModel):
    """The sentence of a cited chunk that best supports an item (absolute offsets into the judgment text)."""

    chunk: int
    start: int
    end: int


class SummaryItem(BaseModel):
    text: str
    sources: list[int] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)  # filled when the summary is served, not stored

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> Any:
        if isinstance(v, str):
            return {"text": v}
        if isinstance(v, dict) and "text" not in v:
            for k in ("statement", "point", "content", "summary", "item"):
                if k in v:
                    return {**v, "text": v[k]}
        return v

    @field_validator("sources", mode="before")
    @classmethod
    def _sources(cls, v: Any) -> list[int]:
        return coerce_sources(v)


class Verdict(BaseModel):
    outcome: Outcome = "unknown"
    text: str = ""
    directions: list[str] = Field(default_factory=list)
    sources: list[int] = Field(default_factory=list)
    evidence: list[EvidenceSpan] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce(cls, v: Any) -> Any:
        if v is None:
            return {}
        if isinstance(v, str):
            return {"text": v, "outcome": normalize_outcome(v)}
        return v

    @field_validator("outcome", mode="before")
    @classmethod
    def _outcome(cls, v: Any) -> str:
        return normalize_outcome(v)

    @field_validator("directions", mode="before")
    @classmethod
    def _directions(cls, v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        return [x if isinstance(x, str) else str(x.get("text", x)) for x in v]

    @field_validator("sources", mode="before")
    @classmethod
    def _sources(cls, v: Any) -> list[int]:
        return coerce_sources(v)


class GlossaryItem(BaseModel):
    term: str
    meaning: str


class StructuredSummary(BaseModel):
    overview: str = ""
    facts: list[SummaryItem] = Field(default_factory=list)
    legal_issues: list[SummaryItem] = Field(default_factory=list)
    arguments_petitioner: list[SummaryItem] = Field(default_factory=list)
    arguments_respondent: list[SummaryItem] = Field(default_factory=list)
    reasoning: list[SummaryItem] = Field(default_factory=list)
    verdict: Verdict = Field(default_factory=Verdict)
    statutes_cited: list[str] = Field(default_factory=list)
    glossary: list[GlossaryItem] = Field(default_factory=list)
    notice: str = ""  # honest note about how this summary was produced

    @model_validator(mode="before")
    @classmethod
    def _nulls(cls, v: Any) -> Any:
        if isinstance(v, dict):
            v = {k: x for k, x in v.items() if x is not None}
        return v

    def all_text(self) -> str:
        parts = [self.overview]
        for f in SECTION_FIELDS:
            parts += [i.text for i in getattr(self, f)]
        parts += [self.verdict.text, *self.verdict.directions]
        return "\n".join(p for p in parts if p)

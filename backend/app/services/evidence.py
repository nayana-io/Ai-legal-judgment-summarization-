"""Evidence spans: the sentence of a cited chunk that best supports a summary item.

Summary items cite whole chunks (traceability). For display we narrow that to the single most similar
sentence so a click lands on the exact supporting text. For extractive summaries this is exact; for
abstractive (LLM) summaries it is the closest sentence, a pointer rather than a guarantee.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

from app.schemas.summary import SECTION_FIELDS, EvidenceSpan, StructuredSummary
from app.services.chunker import split_sentences

_TOKEN = re.compile(r"[A-Za-z0-9]{4,}")
_STOP = {"that", "this", "with", "from", "have", "were", "which", "their", "court", "shall", "been", "also", "such", "into", "under"}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text)} - _STOP


def best_sentence_span(text: str, chunk_text: str, chunk_start: int, min_overlap: float = 0.4) -> tuple[int, int] | None:
    want = _tokens(text)
    if not want:
        return None
    best: tuple[int, int] | None = None
    score = 0.0
    for s, e in split_sentences(chunk_text):
        have = _tokens(chunk_text[s:e])
        if have:
            overlap = len(want & have) / len(want)
            if overlap > score:
                best, score = (s, e), overlap
    if best is None or score < min_overlap:
        return None
    return chunk_start + best[0], chunk_start + best[1]


def _spans(text: str, sources: list[int], chunks: Mapping[int, tuple[str, int]]) -> list[EvidenceSpan]:
    out = []
    for idx in sources[:3]:
        if idx in chunks:
            span = best_sentence_span(text, *chunks[idx])
            if span:
                out.append(EvidenceSpan(chunk=idx, start=span[0], end=span[1]))
    return out


def attach_evidence(summary: StructuredSummary, chunks: Mapping[int, tuple[str, int]]) -> None:
    """``chunks`` maps chunk_index -> (chunk text, absolute char_start)."""
    for f in SECTION_FIELDS:
        for item in getattr(summary, f):
            item.evidence = _spans(item.text, item.sources, chunks)
    summary.verdict.evidence = _spans(summary.verdict.text, summary.verdict.sources, chunks)


def copy_evidence(target: StructuredSummary, source: StructuredSummary) -> None:
    """Translated summaries keep the item structure of the English one, so evidence is copied by position."""
    for f in SECTION_FIELDS:
        for t, s in zip(getattr(target, f), getattr(source, f)):
            t.evidence = s.evidence
    target.verdict.evidence = source.verdict.evidence

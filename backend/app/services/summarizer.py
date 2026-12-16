"""Structured judgment summarisation: map-reduce over chunks with strict JSON, validation and retry.

Pipeline: chunks -> windows -> (map) partial notes -> (reduce) merged summary -> post-processing
(source validation, verdict cross-check, glossary). Without an LLM it falls back to extractive rules.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Chunk, Judgment, LegalReference, SummaryResult
from app.llm import prompts
from app.llm.base import LLMProvider, extract_json
from app.schemas.summary import SECTION_FIELDS, GlossaryItem, StructuredSummary
from app.services.extractive import extractive_summary
from app.services.glossary import glossary_for
from app.services.outcome import detect_outcome

logger = logging.getLogger(__name__)


class SummarizationError(RuntimeError):
    pass


class TranslationUnavailable(RuntimeError):
    pass


_TOKEN = re.compile(r"[A-Za-z0-9]{4,}")
_STOP = {"that", "this", "with", "from", "have", "were", "which", "their", "court", "shall", "been", "also", "such", "into", "under"}


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text)} - _STOP


def _excerpt(chunks: Sequence[Chunk]) -> str:
    out = []
    for c in chunks:
        pages = f"{c.page_start}" if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
        out.append(f"[C{c.chunk_index}] (page {pages})\n{c.text}")
    return "\n\n".join(out)


def _windows(chunks: Sequence[Chunk], max_words: int) -> list[list[Chunk]]:
    windows: list[list[Chunk]] = [[]]
    words = 0
    for c in chunks:
        if windows[-1] and words + c.n_words > max_words:
            windows.append([])
            words = 0
        windows[-1].append(c)
        words += c.n_words
    return windows


class _JsonCaller:
    def __init__(self, llm: LLMProvider, retries: int):
        self.llm, self.retries = llm, retries

    def call(self, prompt: str, system: str = prompts.SYSTEM_ANALYST) -> StructuredSummary:
        error: str | None = None
        for _ in range(self.retries + 1):
            p = prompt if error is None else f"{prompt}\n\nYour previous reply was invalid ({error}). Reply again with ONLY the corrected JSON object."
            raw = self.llm.complete(system, p, json_mode=True)
            try:
                return StructuredSummary.model_validate(extract_json(raw))
            except ValueError as exc:  # JSONDecodeError and pydantic ValidationError both subclass ValueError
                error = str(exc).replace("\n", " ")[:300]
                logger.warning("Invalid JSON from LLM, retrying: %s", error)
        raise SummarizationError(f"LLM did not return valid JSON after {self.retries + 1} attempts: {error}")


def _notes_json(notes: list[StructuredSummary]) -> str:
    return json.dumps([n.model_dump(exclude={"glossary", "notice", "overview"}) for n in notes], ensure_ascii=False)


def _attach_missing_sources(summary: StructuredSummary, chunks: Sequence[Chunk]) -> None:
    """Every item must be traceable: items without valid sources get the best lexically matching chunk."""
    valid = {c.chunk_index for c in chunks}
    chunk_tokens = [(c.chunk_index, _tokens(c.text)) for c in chunks]

    def fix(text: str, sources: list[int]) -> list[int]:
        sources = [s for s in sources if s in valid]
        if sources or not text:
            return sources
        want = _tokens(text)
        if not want:
            return sources
        best, score = None, 0.0
        for idx, toks in chunk_tokens:
            overlap = len(want & toks) / len(want)
            if overlap > score:
                best, score = idx, overlap
        return [best] if best is not None and score >= 0.3 else []

    for f in SECTION_FIELDS:
        for it in getattr(summary, f):
            it.sources = fix(it.text, it.sources)
    summary.verdict.sources = fix(summary.verdict.text, summary.verdict.sources)


def _finalize(summary: StructuredSummary, chunks: Sequence[Chunk], statutes: list[str]) -> StructuredSummary:
    _attach_missing_sources(summary, chunks)
    if summary.verdict.outcome in ("unknown", "other"):
        outcome, _ = detect_outcome(" ".join(c.text for c in chunks[-3:]))
        if outcome != "unknown":
            summary.verdict.outcome = outcome  # type: ignore[assignment]
    known = {s.lower() for s in summary.statutes_cited}
    summary.statutes_cited += [s for s in statutes if s.lower() not in known]
    summary.statutes_cited = summary.statutes_cited[:15]
    return summary


def build_professional_summary(
    chunks: Sequence[Chunk], *, title: str | None, llm: LLMProvider | None, settings: Settings, statutes: list[str]
) -> tuple[StructuredSummary, str]:
    """Return (summary, generator) where generator is 'llm' or 'extractive-heuristic'."""
    if not chunks:
        raise SummarizationError("Judgment has no chunks")
    if llm is None:
        return extractive_summary(chunks, statutes=statutes), "extractive-heuristic"
    caller = _JsonCaller(llm, settings.summary_max_retries)
    windows = _windows(chunks, settings.summary_window_words)
    if len(windows) == 1:
        summary = caller.call(prompts.single_pass_prompt(title, _excerpt(windows[0])))
    else:
        notes = [caller.call(prompts.map_prompt(title, _excerpt(w), i, len(windows))) for i, w in enumerate(windows, 1)]
        while len(notes) > 4:  # hierarchical reduce for very long judgments
            notes = [
                caller.call(prompts.reduce_prompt(title, _notes_json(notes[i : i + 4]), final=False))
                for i in range(0, len(notes), 4)
            ]
        summary = caller.call(prompts.reduce_prompt(title, _notes_json(notes), final=True))
    return _finalize(summary, chunks, statutes), "llm"


def simplify_summary(
    summary: StructuredSummary, chunks: Sequence[Chunk], *, llm: LLMProvider | None, settings: Settings
) -> tuple[StructuredSummary, str]:
    """Plain-language version of a professional summary, with a glossary of legal terms."""
    if llm is None:
        simple = summary.model_copy(deep=True)
        simple.glossary = [GlossaryItem(**g) for g in glossary_for(summary.all_text())]
        simple.notice = (
            "No language model is configured, so the wording is not simplified: these are sentences from the "
            "judgment, with a glossary of legal terms. Configure an LLM (LLM_PROVIDER) for plain-language rewriting."
        )
        return simple, "extractive-heuristic"
    payload = json.dumps(summary.model_dump(exclude={"glossary", "notice"}), ensure_ascii=False)
    simple = _JsonCaller(llm, settings.summary_max_retries).call(prompts.simple_prompt(payload))
    for f in SECTION_FIELDS:  # keep sources if the model dropped them but kept the item count
        old, new = getattr(summary, f), getattr(simple, f)
        if len(old) == len(new):
            for o, n in zip(old, new):
                n.sources = n.sources or o.sources
    simple.verdict.outcome = summary.verdict.outcome
    simple.verdict.sources = simple.verdict.sources or summary.verdict.sources
    simple.statutes_cited = summary.statutes_cited
    _attach_missing_sources(simple, chunks)
    known = {g.term.lower() for g in simple.glossary}
    simple.glossary += [GlossaryItem(**g) for g in glossary_for(simple.all_text()) if g["term"] not in known]
    simple.glossary = simple.glossary[:10]
    return simple, "llm"


def translate_summary(summary: StructuredSummary, translator, target: str) -> StructuredSummary:
    """Translate every free-text field; names, section numbers and sources are left unchanged."""
    data = summary.model_dump()
    slots: list[tuple[object, object]] = []

    def add(container, key) -> None:
        if isinstance(container[key], str) and container[key].strip():
            slots.append((container, key))

    add(data, "overview")
    add(data, "notice")
    for f in SECTION_FIELDS:
        for it in data[f]:
            add(it, "text")
    add(data["verdict"], "text")
    for i in range(len(data["verdict"]["directions"])):
        add(data["verdict"]["directions"], i)
    for g in data["glossary"]:
        add(g, "meaning")
    outs = translator.translate([c[k] for c, k in slots], target)
    for (c, k), out in zip(slots, outs):
        c[k] = out
    return StructuredSummary.model_validate(data)


@dataclass
class SummaryOutcome:
    row: SummaryResult
    cached: bool


def get_or_create_summary(
    db: Session, judgment: Judgment, mode: str, language: str, *, llm, translator, settings: Settings, force: bool = False
) -> SummaryOutcome:
    existing = db.scalar(
        select(SummaryResult).where(
            SummaryResult.judgment_id == judgment.id, SummaryResult.mode == mode, SummaryResult.language == language
        )
    )
    if existing and not force:
        return SummaryOutcome(existing, True)

    if language != "en":
        if translator is None:
            raise TranslationUnavailable(
                "No translation backend is available. Install IndicTransToolkit (requirements-ml.txt) "
                "or configure an LLM and set TRANSLATION_BACKEND=llm."
            )
        base = get_or_create_summary(db, judgment, mode, "en", llm=llm, translator=translator, settings=settings, force=False).row
        content = translate_summary(StructuredSummary.model_validate(base.content), translator, language)
        generator, model = base.generator, f"{base.model or ''}|{translator.name}".strip("|")
    else:
        chunks = list(db.scalars(select(Chunk).where(Chunk.judgment_id == judgment.id).order_by(Chunk.chunk_index)))
        statutes = [
            r.display
            for r in db.scalars(
                select(LegalReference)
                .where(LegalReference.judgment_id == judgment.id, LegalReference.kind != "precedent")
                .order_by(LegalReference.mentions.desc())
                .limit(10)
            )
        ]
        if mode == "professional":
            content, generator = build_professional_summary(chunks, title=judgment.title, llm=llm, settings=settings, statutes=statutes)
        else:
            pro = get_or_create_summary(db, judgment, "professional", "en", llm=llm, translator=translator, settings=settings).row
            content, generator = simplify_summary(StructuredSummary.model_validate(pro.content), chunks, llm=llm, settings=settings)
        model = llm.model if (llm and generator == "llm") else None

    if existing:
        db.delete(existing)
        db.flush()
    if force and language == "en":  # translations of the old English text are stale now
        db.execute(
            delete(SummaryResult).where(
                SummaryResult.judgment_id == judgment.id, SummaryResult.mode == mode, SummaryResult.language != "en"
            )
        )
    row = SummaryResult(
        judgment_id=judgment.id, mode=mode, language=language, content=content.model_dump(),
        generator=generator, model=model, prompt_version=prompts.PROMPT_VERSION,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return SummaryOutcome(row, False)

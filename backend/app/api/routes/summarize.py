from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import LANGUAGES, get_settings
from app.db.models import Chunk, Judgment, SummaryResult
from app.db.session import get_db
from app.schemas.api import ChunkRef, SummarizeIn, SummaryOut
from app.schemas.summary import SECTION_FIELDS, StructuredSummary
from app.services.evidence import attach_evidence, copy_evidence
from app.services.registry import get_llm, get_translator
from app.services.summarizer import get_or_create_summary

router = APIRouter(prefix="/api", tags=["summaries"])


def _source_ids(summary: StructuredSummary) -> set[int]:
    ids: set[int] = set(summary.verdict.sources)
    for f in SECTION_FIELDS:
        for item in getattr(summary, f):
            ids.update(item.sources)
    return ids


@router.post("/summarize", response_model=SummaryOut)
def summarize(body: SummarizeIn, db: Session = Depends(get_db)):
    if body.language not in LANGUAGES:
        raise HTTPException(422, f"Unsupported language '{body.language}'. Choose from: {', '.join(LANGUAGES)}")
    j = db.get(Judgment, body.judgment_id)
    if j is None:
        raise HTTPException(404, "Judgment not found")
    if j.status != "indexed":
        raise HTTPException(409, f"Judgment is not ready (status: {j.status})")
    result = get_or_create_summary(
        db, j, body.mode, body.language, llm=get_llm(), translator=get_translator(), settings=get_settings(), force=body.force
    )
    summary = StructuredSummary.model_validate(result.row.content)
    ids = _source_ids(summary)
    refs: dict[int, ChunkRef] = {}
    chunk_text: dict[int, tuple[str, int]] = {}
    if ids:
        for c in db.scalars(select(Chunk).where(Chunk.judgment_id == j.id, Chunk.chunk_index.in_(ids))):
            refs[c.chunk_index] = ChunkRef(page_start=c.page_start, page_end=c.page_end, char_start=c.char_start, char_end=c.char_end)
            chunk_text[c.chunk_index] = (c.text, c.char_start)
    if result.row.language == "en":
        attach_evidence(summary, chunk_text)
    else:  # translated text cannot be matched to the English source, so reuse the English summary's evidence
        base = db.scalar(select(SummaryResult).where(SummaryResult.judgment_id == j.id, SummaryResult.mode == body.mode, SummaryResult.language == "en"))
        if base is not None:
            english = StructuredSummary.model_validate(base.content)
            attach_evidence(english, chunk_text)
            copy_evidence(summary, english)
    row = result.row
    return SummaryOut(
        judgment_id=j.id, mode=row.mode, language=row.language, generator=row.generator, model=row.model,
        cached=result.cached, created_at=row.created_at, summary=summary, chunk_refs=refs,
    )

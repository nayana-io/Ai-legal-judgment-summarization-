from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.api.routes.judgments import validate_upload
from app.core.config import get_settings
from app.db.models import Judgment
from app.db.session import get_db
from app.schemas.api import FiltersIn, HitOut, JudgmentBrief, SearchIn, SearchOut, SimilarIn, SnippetOut
from app.services import retriever
from app.services.pdf_parser import ParseError
from app.services.registry import get_embedder

router = APIRouter(prefix="/api/search", tags=["search"])


def _filters(f: FiltersIn | None) -> retriever.SearchFilters:
    f = f or FiltersIn()
    return retriever.SearchFilters(f.court, f.year_from, f.year_to, f.statute)


def _out(mode: str, hits: list[retriever.SearchHit]) -> SearchOut:
    return SearchOut(
        mode=mode,
        embedding_model=get_embedder().name,
        results=[
            HitOut(
                judgment=JudgmentBrief.model_validate(h.judgment), score=round(h.score, 4),
                snippets=[SnippetOut(**s.__dict__) for s in h.snippets], matched_statutes=h.matched_statutes,
            )
            for h in hits
        ],
    )


@router.post("", response_model=SearchOut)
def search(body: SearchIn, db: Session = Depends(get_db)):
    """Semantic search by natural-language query (meaning, not keywords)."""
    return _out("text", retriever.search_text(db, body.query, k=body.k, filters=_filters(body.filters), rerank=body.rerank))


@router.post("/similar", response_model=SearchOut)
def similar(body: SimilarIn, db: Session = Depends(get_db)):
    """Cases similar to an ingested judgment."""
    j = db.get(Judgment, body.judgment_id)
    if j is None:
        raise HTTPException(404, "Judgment not found")
    try:
        hits = retriever.search_similar_to_judgment(db, j.id, k=body.k, filters=_filters(body.filters))
    except LookupError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _out("similar", hits)


@router.post("/upload", response_model=SearchOut)
def search_by_upload(file: UploadFile = File(...), k: int = Form(10), db: Session = Depends(get_db)):
    """Cases similar to an uploaded judgment. The upload is analysed in memory and not stored."""
    settings = get_settings()
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    validate_upload(file.filename or "upload", data)
    try:
        hits = retriever.search_by_upload(db, data, file.filename or "upload", settings, k=max(1, min(k, 50)))
    except (ParseError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return _out("upload", hits)

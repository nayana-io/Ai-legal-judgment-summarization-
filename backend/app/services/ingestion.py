"""Ingestion pipeline: register -> parse/OCR -> clean -> metadata -> chunk -> embed -> index -> references.

Idempotent (content-hash dedupe; re-processing replaces chunks, vectors and references) and
resumable (status per judgment; stale 'processing' jobs are re-queued by the worker).
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Chunk, Judgment, LegalReference
from app.db.session import new_session
from app.services.chunker import chunk_document
from app.services.cleaner import clean_pages, join_pages
from app.services.metadata import extract_metadata
from app.services.pdf_parser import ParseError, parse_document
from app.services.registry import get_embedder, get_vector_store
from app.services.statutes import extract_references, normalize_citation

logger = logging.getLogger(__name__)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._\- ]", "_", Path(name).name)[:200] or "upload"


def register_upload(db: Session, data: bytes, filename: str, source_id: str | None = None) -> tuple[Judgment, bool]:
    """Store the file and create a queued Judgment. Returns (judgment, created)."""
    settings = get_settings()
    digest = hashlib.sha256(data).hexdigest()
    existing = db.scalar(select(Judgment).where(Judgment.content_hash == digest))
    if existing:
        changed = False
        if source_id and not existing.source_id:
            existing.source_id, changed = source_id, True
        if existing.status == "failed":
            existing.status, existing.error, changed = "queued", None, True
        if changed:
            db.commit()
        return existing, False
    ext = Path(filename).suffix.lower() or ".txt"
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    path = settings.uploads_dir / f"{digest}{ext}"
    path.write_bytes(data)
    judgment = Judgment(
        content_hash=digest, filename=_safe_name(filename), file_path=str(path),
        source_id=source_id or Path(filename).stem, status="queued",
    )
    db.add(judgment)
    try:
        db.commit()
    except IntegrityError:  # concurrent upload of the same file
        db.rollback()
        return db.scalar(select(Judgment).where(Judgment.content_hash == digest)), False  # type: ignore[return-value]
    db.refresh(judgment)
    return judgment, True


def _run_pipeline(db: Session, j: Judgment, settings: Settings, embedder, store) -> None:
    data = Path(j.file_path or "").read_bytes()
    parsed = parse_document(
        data, j.filename, ocr_enabled=settings.ocr_enabled, ocr_lang=settings.ocr_lang, min_chars=settings.ocr_min_chars
    )
    pages = clean_pages([p.text for p in parsed.pages])
    text, offsets = join_pages(pages)
    if len(text.strip()) < 100:
        raise ParseError("No extractable text. For scanned PDFs, install Tesseract and keep OCR_ENABLED=true.")
    meta = extract_metadata(text)
    specs = chunk_document(text, offsets, max_tokens=settings.chunk_max_tokens, overlap_tokens=settings.chunk_overlap_tokens)
    if not specs:
        raise ParseError("Document produced no chunks")

    store.delete_judgment(j.id)  # replace previous artefacts (idempotent re-processing)
    db.execute(delete(Chunk).where(Chunk.judgment_id == j.id))
    db.execute(delete(LegalReference).where(LegalReference.judgment_id == j.id))
    db.flush()
    rows = [
        Chunk(
            judgment_id=j.id, chunk_index=s.index, text=s.text, section=s.section, para_no=s.para_no,
            page_start=s.page_start, page_end=s.page_end, char_start=s.char_start, char_end=s.char_end, n_words=s.n_words,
        )
        for s in specs
    ]
    db.add_all(rows)
    db.flush()
    vectors = embedder.embed_documents([r.text for r in rows])
    store.upsert([r.id for r in rows], j.id, vectors)

    refs = extract_references(text)
    db.add_all(
        [LegalReference(judgment_id=j.id, kind=s.kind, normalized=s.normalized, display=s.display, act=s.act,
                        section=s.section, mentions=s.mentions, first_char=s.first_char) for s in refs.statutes]
        + [LegalReference(judgment_id=j.id, kind="precedent", normalized=p.normalized, display=p.display,
                          case_name=p.case_name, citation=p.citation, mentions=p.mentions, first_char=p.first_char)
           for p in refs.precedents]
    )
    j.title, j.court, j.case_number, j.decision_date = meta.title, meta.court, meta.case_number, meta.decision_date
    j.bench, j.petitioner, j.respondent = meta.bench, meta.petitioner, meta.respondent
    j.citation = meta.citation
    j.citation_norm = normalize_citation(meta.citation) if meta.citation else None
    j.full_text, j.page_offsets = text, offsets
    j.num_pages, j.num_chunks, j.char_count = len(parsed.pages), len(rows), len(text)
    j.ocr_used = parsed.ocr_pages > 0
    j.embedding_model = embedder.name


def process_judgment(judgment_id: int) -> None:
    """Run the full pipeline for one judgment. Never raises: failures are recorded on the row."""
    settings = get_settings()
    with new_session() as db:
        j = db.get(Judgment, judgment_id)
        if j is None:
            return
        j.status, j.error = "processing", None
        db.commit()
        try:
            _run_pipeline(db, j, settings, get_embedder(), get_vector_store())
            j.status = "indexed"
            db.commit()
            logger.info("Indexed judgment %s (%s chunks)", j.id, j.num_chunks)
        except Exception as exc:  # noqa: BLE001 - record any failure on the job
            db.rollback()
            logger.exception("Ingestion failed for judgment %s", judgment_id)
            j = db.get(Judgment, judgment_id)
            if j is not None:
                j.status, j.error = "failed", f"{type(exc).__name__}: {exc}"[:2000]
                db.commit()


def claim_next_job(db: Session) -> Judgment | None:
    """Claim one queued judgment (row lock with SKIP LOCKED on PostgreSQL, so workers can scale out)."""
    stmt = select(Judgment).where(Judgment.status == "queued").order_by(Judgment.id).limit(1).with_for_update(skip_locked=True)
    j = db.scalars(stmt).first()
    if j is not None:
        j.status = "processing"
        db.commit()
    return j


def requeue_stale(db: Session, minutes: int = 15) -> int:
    cutoff = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(minutes=minutes)
    stale = db.scalars(select(Judgment).where(Judgment.status == "processing", Judgment.updated_at < cutoff)).all()
    for j in stale:
        j.status = "queued"
    db.commit()
    return len(stale)


def reindex_all() -> int:
    """Re-embed every chunk with the currently configured embedding model (after changing models)."""
    embedder, store = get_embedder(), get_vector_store()
    n = 0
    with new_session() as db:
        for j in db.scalars(select(Judgment).where(Judgment.status == "indexed")):
            chunks = list(db.scalars(select(Chunk).where(Chunk.judgment_id == j.id).order_by(Chunk.chunk_index)))
            store.delete_judgment(j.id)
            store.upsert([c.id for c in chunks], j.id, embedder.embed_documents([c.text for c in chunks]))
            j.embedding_model = embedder.name
            n += len(chunks)
        db.commit()
    return n

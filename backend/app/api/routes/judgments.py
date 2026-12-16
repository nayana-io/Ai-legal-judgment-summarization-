from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_indexed_judgment
from app.core.config import get_settings
from app.db.models import Chunk, Judgment
from app.db.session import get_db
from app.schemas.api import ChunkOut, DocumentOut, ExtractOut, JudgmentList, JudgmentOut, UploadOut
from app.services.ingestion import process_judgment, register_upload
from app.services.references import build_reference_view
from app.services.registry import get_vector_store

router = APIRouter(prefix="/api/judgments", tags=["judgments"])
ALLOWED_EXT = {".pdf", ".txt"}


def validate_upload(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, "Only PDF and plain-text (.txt) judgments are supported")
    if not data:
        raise HTTPException(400, "The file is empty")
    if ext == ".pdf" and not data.startswith(b"%PDF-"):
        raise HTTPException(400, "The file does not look like a valid PDF")
    return ext


def _process_many(ids: list[int]) -> None:
    for i in ids:
        process_judgment(i)


@router.post("/upload", response_model=UploadOut, status_code=202)
def upload(background: BackgroundTasks, file: UploadFile = File(...), source_id: str | None = Form(None), db: Session = Depends(get_db)):
    settings = get_settings()
    data = file.file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB")
    validate_upload(file.filename or "upload", data)
    judgment, created = register_upload(db, data, file.filename or "upload", source_id)
    if judgment.status == "queued":
        if settings.ingest_mode == "sync":
            process_judgment(judgment.id)
            db.refresh(judgment)
        elif settings.ingest_mode == "inline":
            background.add_task(process_judgment, judgment.id)
    if judgment.status == "indexed":
        msg = "Uploaded and indexed." if created else f"This file was uploaded before (status: {judgment.status})."
    else:
        msg = "Uploaded. Processing started." if created else f"This file was uploaded before (status: {judgment.status})."
    return UploadOut(judgment=judgment, created=created, message=msg)


@router.post("/load-samples", response_model=JudgmentList)
def load_samples(background: BackgroundTasks, db: Session = Depends(get_db)):
    """Load the bundled synthetic sample judgments (for demos and evaluation)."""
    settings = get_settings()
    if not settings.enable_sample_loader:
        raise HTTPException(403, "Sample loader is disabled")
    files = sorted(p for p in settings.sample_dir.glob("*") if p.suffix.lower() in ALLOWED_EXT)
    if not files:
        raise HTTPException(404, f"No sample files found in {settings.sample_dir}")
    items, to_process = [], []
    for p in files:
        j, _ = register_upload(db, p.read_bytes(), p.name, p.stem)
        items.append(j)
        if j.status == "queued":
            to_process.append(j.id)
    if to_process:
        if settings.ingest_mode == "sync":
            _process_many(to_process)
            for j in items:
                db.refresh(j)
        elif settings.ingest_mode == "inline":
            background.add_task(_process_many, to_process)
    return JudgmentList(items=items, total=len(items))


@router.get("", response_model=JudgmentList)
def list_judgments(
    q: str | None = None, status: str | None = None, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    stmt = select(Judgment)
    if status:
        stmt = stmt.where(Judgment.status == status)
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(Judgment.title.ilike(like), Judgment.court.ilike(like), Judgment.source_id.ilike(like), Judgment.case_number.ilike(like)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(Judgment.id.desc()).limit(limit).offset(offset)).all()
    return JudgmentList(items=rows, total=total)


@router.get("/{judgment_id}", response_model=JudgmentOut)
def get_judgment(judgment_id: int, db: Session = Depends(get_db)):
    j = db.get(Judgment, judgment_id)
    if j is None:
        raise HTTPException(404, "Judgment not found")
    return j


@router.get("/{judgment_id}/document", response_model=DocumentOut)
def get_document(judgment: Judgment = Depends(get_indexed_judgment), db: Session = Depends(get_db)):
    chunks = db.scalars(select(Chunk).where(Chunk.judgment_id == judgment.id).order_by(Chunk.chunk_index)).all()
    return DocumentOut(
        judgment=judgment, text=judgment.full_text or "", page_offsets=judgment.page_offsets or [0],
        chunks=[ChunkOut.model_validate(c) for c in chunks],
    )


@router.get("/{judgment_id}/extract", response_model=ExtractOut)
def extract(judgment: Judgment = Depends(get_indexed_judgment), db: Session = Depends(get_db)):
    """Statutes, sections, constitutional articles and precedents cited, linked to other judgments."""
    view = build_reference_view(db, judgment)
    return ExtractOut(judgment_id=judgment.id, **view)


@router.delete("/{judgment_id}", status_code=204)
def delete_judgment(judgment_id: int, db: Session = Depends(get_db)):
    j = db.get(Judgment, judgment_id)
    if j is None:
        raise HTTPException(404, "Judgment not found")
    get_vector_store().delete_judgment(j.id)
    db.delete(j)
    db.commit()

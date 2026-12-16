"""SQLAlchemy models.

Embeddings are not stored on these tables: they live in the VectorStore
(pgvector table, FAISS file or numpy file), keyed by Chunk.id.
"""
from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Judgment(Base):
    __tablename__ = "judgments"

    id: Mapped[int] = mapped_column(primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    source_id: Mapped[str | None] = mapped_column(String(200), index=True)
    filename: Mapped[str] = mapped_column(String(300))
    file_path: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    error: Mapped[str | None] = mapped_column(Text)

    title: Mapped[str | None] = mapped_column(String(500))
    court: Mapped[str | None] = mapped_column(String(200), index=True)
    case_number: Mapped[str | None] = mapped_column(String(200))
    decision_date: Mapped[date | None] = mapped_column(Date, index=True)
    bench: Mapped[str | None] = mapped_column(Text)
    petitioner: Mapped[str | None] = mapped_column(String(400))
    respondent: Mapped[str | None] = mapped_column(String(400))
    citation: Mapped[str | None] = mapped_column(String(200))
    citation_norm: Mapped[str | None] = mapped_column(String(200), index=True)
    language: Mapped[str] = mapped_column(String(10), default="en")

    num_pages: Mapped[int] = mapped_column(Integer, default=0)
    num_chunks: Mapped[int] = mapped_column(Integer, default=0)
    char_count: Mapped[int] = mapped_column(Integer, default=0)
    ocr_used: Mapped[bool] = mapped_column(Boolean, default=False)
    full_text: Mapped[str | None] = mapped_column(Text)
    page_offsets: Mapped[list | None] = mapped_column(JSON)
    embedding_model: Mapped[str | None] = mapped_column(String(200))

    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now, onupdate=_now)

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="judgment", cascade="all, delete-orphan", order_by="Chunk.chunk_index"
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("judgment_id", "chunk_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    judgment_id: Mapped[int] = mapped_column(ForeignKey("judgments.id", ondelete="CASCADE"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    section: Mapped[str | None] = mapped_column(String(20))
    para_no: Mapped[str | None] = mapped_column(String(10))
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    n_words: Mapped[int] = mapped_column(Integer)

    judgment: Mapped[Judgment] = relationship(back_populates="chunks")


class LegalReference(Base):
    """A statute/section, constitutional article or precedent cited by a judgment."""

    __tablename__ = "legal_references"

    id: Mapped[int] = mapped_column(primary_key=True)
    judgment_id: Mapped[int] = mapped_column(ForeignKey("judgments.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20), index=True)  # statute | constitution | precedent
    normalized: Mapped[str] = mapped_column(String(300), index=True)
    display: Mapped[str] = mapped_column(String(400))
    act: Mapped[str | None] = mapped_column(String(300))
    section: Mapped[str | None] = mapped_column(String(60))
    case_name: Mapped[str | None] = mapped_column(String(400))
    citation: Mapped[str | None] = mapped_column(String(200))
    mentions: Mapped[int] = mapped_column(Integer, default=1)
    first_char: Mapped[int | None] = mapped_column(Integer)


class SummaryResult(Base):
    __tablename__ = "summary_results"
    __table_args__ = (UniqueConstraint("judgment_id", "mode", "language"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    judgment_id: Mapped[int] = mapped_column(ForeignKey("judgments.id", ondelete="CASCADE"), index=True)
    mode: Mapped[str] = mapped_column(String(20))  # professional | simple
    language: Mapped[str] = mapped_column(String(10), default="en")
    content: Mapped[dict] = mapped_column(JSON)
    generator: Mapped[str] = mapped_column(String(60))  # llm | extractive-heuristic
    model: Mapped[str | None] = mapped_column(String(120))
    prompt_version: Mapped[str | None] = mapped_column(String(40))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    suite: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20), default="queued")
    params: Mapped[dict | None] = mapped_column(JSON)
    metrics: Mapped[dict | None] = mapped_column(JSON)
    report_dir: Mapped[str | None] = mapped_column(String(500))
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)

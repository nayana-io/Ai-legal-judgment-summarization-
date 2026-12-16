"""Request/response models. Every response carries the legal disclaimer."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DISCLAIMER
from app.schemas.summary import StructuredSummary


class Disclaimed(BaseModel):
    disclaimer: str = DISCLAIMER


class JudgmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    source_id: str | None = None
    filename: str
    status: str
    error: str | None = None
    title: str | None = None
    court: str | None = None
    case_number: str | None = None
    decision_date: date | None = None
    bench: str | None = None
    petitioner: str | None = None
    respondent: str | None = None
    citation: str | None = None
    language: str = "en"
    num_pages: int = 0
    num_chunks: int = 0
    ocr_used: bool = False
    created_at: datetime | None = None


class JudgmentBrief(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    source_id: str | None = None
    title: str | None = None
    court: str | None = None
    case_number: str | None = None
    decision_date: date | None = None
    citation: str | None = None
    filename: str = ""


class JudgmentList(Disclaimed):
    items: list[JudgmentOut]
    total: int


class UploadOut(Disclaimed):
    judgment: JudgmentOut
    created: bool
    message: str


class ChunkOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    chunk_index: int
    section: str | None = None
    page_start: int
    page_end: int
    char_start: int
    char_end: int


class DocumentOut(Disclaimed):
    judgment: JudgmentOut
    text: str
    page_offsets: list[int]
    chunks: list[ChunkOut]


class SummarizeIn(BaseModel):
    judgment_id: int
    mode: Literal["professional", "simple"] = "professional"
    language: str = "en"
    force: bool = False


class ChunkRef(BaseModel):
    page_start: int
    page_end: int
    char_start: int
    char_end: int


class SummaryOut(Disclaimed):
    judgment_id: int
    mode: str
    language: str
    generator: str
    model: str | None = None
    cached: bool
    created_at: datetime
    summary: StructuredSummary
    chunk_refs: dict[int, ChunkRef]


class FiltersIn(BaseModel):
    court: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    statute: str | None = None


class SearchIn(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    k: int = Field(default=10, ge=1, le=50)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    rerank: bool = False


class SimilarIn(BaseModel):
    judgment_id: int
    k: int = Field(default=10, ge=1, le=50)
    filters: FiltersIn = Field(default_factory=FiltersIn)


class SnippetOut(BaseModel):
    chunk_id: int
    chunk_index: int
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    section: str | None = None
    text: str
    score: float


class HitOut(BaseModel):
    judgment: JudgmentBrief
    score: float
    snippets: list[SnippetOut]
    matched_statutes: list[str]


class SearchOut(Disclaimed):
    mode: str
    embedding_model: str
    results: list[HitOut]


class QAIn(BaseModel):
    judgment_id: int
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=12)
    language: str = "en"


class CitationOut(BaseModel):
    chunk_id: int
    chunk_index: int
    page_start: int
    page_end: int
    quote: str
    char_start: int
    char_end: int
    verified: bool


class RetrievedOut(BaseModel):
    chunk_id: int
    chunk_index: int
    page_start: int
    score: float
    text: str


class QAOut(Disclaimed):
    found: bool
    answer: str
    citations: list[CitationOut]
    mode: str
    retrieved: list[RetrievedOut]


class LinkedJudgment(BaseModel):
    id: int
    title: str | None = None
    court: str | None = None


class StatuteOut(BaseModel):
    display: str
    normalized: str
    kind: str
    act: str | None = None
    section: str | None = None
    mentions: int
    first_char: int | None = None
    other_judgments_count: int
    other_judgments: list[LinkedJudgment]


class PrecedentOut(BaseModel):
    display: str
    case_name: str | None = None
    citation: str | None = None
    mentions: int
    first_char: int | None = None
    linked_judgment: LinkedJudgment | None = None


class ExtractOut(Disclaimed):
    judgment_id: int
    statutes: list[StatuteOut]
    precedents: list[PrecedentOut]


class PredictIn(BaseModel):
    judgment_id: int
    blind: bool = True


class PredictOut(Disclaimed):
    available: bool
    reason: str | None = None
    prediction: dict | None = None


class EvalRunIn(BaseModel):
    suites: list[Literal["summarization", "retrieval", "hallucination"]] = Field(
        default_factory=lambda: ["summarization", "retrieval", "hallucination"]
    )
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    limit: int | None = None
    bertscore: bool = True
    reference_file: str = "reference_summaries.jsonl"
    qrels_file: str = "retrieval_qrels.jsonl"


class EvalRunOut(Disclaimed):
    model_config = ConfigDict(from_attributes=True)
    id: int
    suite: str
    status: str
    params: dict | None = None
    metrics: dict | None = None
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
    charts: list[str] = []

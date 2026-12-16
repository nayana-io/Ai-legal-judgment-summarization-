"""Semantic retrieval of similar cases (chunk search aggregated to judgment level)."""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sqlalchemy import extract, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Judgment, LegalReference
from app.services.chunker import chunk_document
from app.services.cleaner import clean_pages, join_pages
from app.services.pdf_parser import parse_document
from app.services.registry import get_embedder, get_reranker, get_vector_store
from app.services.statutes import extract_references

logger = logging.getLogger(__name__)


@dataclass
class SearchFilters:
    court: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    statute: str | None = None

    def active(self) -> bool:
        return any([self.court, self.year_from, self.year_to, self.statute])


@dataclass
class Snippet:
    chunk_id: int
    chunk_index: int
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    section: str | None
    text: str
    score: float


@dataclass
class SearchHit:
    judgment: Judgment
    score: float
    snippets: list[Snippet] = field(default_factory=list)
    matched_statutes: list[str] = field(default_factory=list)


class CrossEncoderReranker:
    """Optional second-stage reranker (for example BAAI/bge-reranker-base)."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        raw = self._model.predict([(query, p) for p in passages])
        return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]


def build_reranker(settings) -> CrossEncoderReranker | None:
    return CrossEncoderReranker(settings.reranker_model) if settings.reranker_model else None


def allowed_judgment_ids(db: Session, f: SearchFilters | None) -> set[int] | None:
    if f is None or not f.active():
        return None
    q = select(Judgment.id).where(Judgment.status == "indexed")
    if f.court:
        q = q.where(Judgment.court.ilike(f"%{f.court}%"))
    if f.year_from:
        q = q.where(extract("year", Judgment.decision_date) >= f.year_from)
    if f.year_to:
        q = q.where(extract("year", Judgment.decision_date) <= f.year_to)
    if f.statute:
        keys = {r.normalized for r in extract_references(f.statute).statutes}
        sub = select(LegalReference.judgment_id)
        if keys:
            sub = sub.where(LegalReference.normalized.in_(keys))
        else:
            sub = sub.where(LegalReference.display.ilike(f"%{f.statute}%") | LegalReference.act.ilike(f"%{f.statute}%"))
        q = q.where(Judgment.id.in_(sub))
    return set(db.scalars(q))


def search_by_vector(
    db: Session,
    vec: np.ndarray,
    *,
    k: int = 10,
    filters: SearchFilters | None = None,
    exclude_judgment_id: int | None = None,
    query_text: str | None = None,
    query_statutes: set[str] | None = None,
    rerank: bool = False,
) -> list[SearchHit]:
    store = get_vector_store()
    allowed = allowed_judgment_ids(db, filters)
    if allowed is not None and not allowed:
        return []
    raw = store.search(vec, max(k * 15, 60), allowed, exclude_judgment_id)
    if not raw:
        return []
    groups: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for cid, jid, score in raw:
        groups[jid].append((cid, score))
    scores: dict[int, float] = {}
    for jid, lst in groups.items():
        lst.sort(key=lambda x: -x[1])
        top = [s for _, s in lst[:3]]
        scores[jid] = 0.7 * top[0] + 0.3 * (sum(top) / len(top))

    keys = set(query_statutes or ())
    if query_text and not keys:
        keys = {r.normalized for r in extract_references(query_text).statutes}
    matched: dict[int, list[str]] = {}
    if keys:  # statute-aware boost: exact section numbers are weak spots of dense embeddings
        rows = db.execute(
            select(LegalReference.judgment_id, LegalReference.normalized).where(
                LegalReference.judgment_id.in_(list(groups)), LegalReference.normalized.in_(keys), LegalReference.kind != "precedent"
            )
        ).all()
        for jid, norm in rows:
            matched.setdefault(jid, []).append(norm)
        for jid, ms in matched.items():
            scores[jid] += min(0.15, 0.05 * len(ms))

    reranker = get_reranker() if (rerank and query_text) else None
    ranked = sorted(scores, key=lambda j: -scores[j])[: k * 2 if reranker else k]
    chunk_ids = [cid for jid in ranked for cid, _ in groups[jid][:2]]
    chunks = {c.id: c for c in db.scalars(select(Chunk).where(Chunk.id.in_(chunk_ids)))}
    if reranker and ranked:
        best = [chunks[groups[j][0][0]].text if groups[j][0][0] in chunks else "" for j in ranked]
        for jid, ce in zip(ranked, reranker.score(query_text or "", best)):
            scores[jid] = 0.5 * scores[jid] + 0.5 * ce
        ranked = sorted(ranked, key=lambda j: -scores[j])[:k]
    judgments = {j.id: j for j in db.scalars(select(Judgment).where(Judgment.id.in_(ranked)))}
    hits = []
    for jid in ranked:
        j = judgments.get(jid)
        if j is None:
            continue
        snippets = [
            Snippet(c.id, c.chunk_index, c.page_start, c.page_end, c.char_start, c.char_end, c.section, c.text[:800], sc)
            for cid, sc in groups[jid][:2]
            if (c := chunks.get(cid)) is not None
        ]
        hits.append(SearchHit(j, scores[jid], snippets, sorted(set(matched.get(jid, [])))))
    return hits


def search_text(db: Session, query: str, *, k: int = 10, filters: SearchFilters | None = None, rerank: bool = False) -> list[SearchHit]:
    vec = get_embedder().embed_query(query)
    return search_by_vector(db, vec, k=k, filters=filters, query_text=query, rerank=rerank)


def _mean_unit(vectors: np.ndarray) -> np.ndarray:
    v = vectors.mean(axis=0)
    n = float(np.linalg.norm(v))
    return v / n if n else v


def search_similar_to_judgment(db: Session, judgment_id: int, *, k: int = 10, filters: SearchFilters | None = None) -> list[SearchHit]:
    vectors = get_vector_store().get_judgment_vectors(judgment_id)
    if len(vectors) == 0:
        raise LookupError("Judgment is not indexed yet")
    own = {
        r for (r,) in db.execute(
            select(LegalReference.normalized).where(LegalReference.judgment_id == judgment_id, LegalReference.kind != "precedent")
        ).all()
    }
    return search_by_vector(db, _mean_unit(vectors), k=k, filters=filters, exclude_judgment_id=judgment_id, query_statutes=own)


def search_by_upload(db: Session, data: bytes, filename: str, settings, *, k: int = 10, filters: SearchFilters | None = None) -> list[SearchHit]:
    """Find cases similar to an uploaded judgment without storing it."""
    parsed = parse_document(data, filename, ocr_enabled=settings.ocr_enabled, ocr_lang=settings.ocr_lang, min_chars=settings.ocr_min_chars)
    text, offsets = join_pages(clean_pages([p.text for p in parsed.pages]))
    specs = chunk_document(text, offsets, max_tokens=settings.chunk_max_tokens, overlap_tokens=settings.chunk_overlap_tokens)
    if not specs:
        raise ValueError("The uploaded document has no readable text")
    sample = [s for s in specs if s.section in ("FACTS", "ISSUES")][:8] or specs[:8]
    vec = _mean_unit(get_embedder().embed_documents([s.text for s in sample]))
    keys = {r.normalized for r in extract_references(text).statutes}
    return search_by_vector(db, vec, k=k, filters=filters, query_statutes=keys)

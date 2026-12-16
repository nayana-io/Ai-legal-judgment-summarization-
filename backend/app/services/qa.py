"""Question answering over one judgment (RAG): retrieve chunks, answer, verify every citation.

Guarantees: (1) the answer may only use retrieved passages, (2) each citation quote is located in the
source chunk and returned *from the source text* with exact character offsets, (3) when nothing
verifiable supports an answer the reply is "Not found in the judgment".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Judgment
from app.llm import prompts
from app.llm.base import LLMProvider, extract_json
from app.services.chunker import split_sentences
from app.services.outcome import detect_outcome

NOT_FOUND = "Not found in the judgment"
_STOP = {"what", "which", "when", "where", "does", "that", "this", "with", "from", "have", "were", "about", "court", "case", "judgment", "there", "their", "said", "whether", "into", "under"}
_OUTCOME_Q = re.compile(r"\b(?:outcome|decision|decided|result|verdict|final\s+order|ruling|disposed|relief|held)\b", re.I)


@dataclass
class Citation:
    chunk_id: int
    chunk_index: int
    page_start: int
    page_end: int
    quote: str
    char_start: int
    char_end: int
    verified: bool = True


@dataclass
class Retrieved:
    chunk_id: int
    chunk_index: int
    page_start: int
    score: float
    text: str


@dataclass
class QAResult:
    found: bool
    answer: str
    citations: list[Citation] = field(default_factory=list)
    mode: str = "llm"
    retrieved: list[Retrieved] = field(default_factory=list)


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{4,}", text.lower())} - _STOP


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    table = {"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'", "\u2013": "-", "\u2014": "-"}
    out, idx, prev_space = [], [], False
    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
            prev_space = True
        else:
            out.append(table.get(ch, ch).lower())
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def locate_quote(quote: str, chunk_text: str) -> tuple[int, int] | None:
    """Find ``quote`` inside ``chunk_text`` (whitespace/case/quote-insensitive); offsets are local to the chunk."""
    q = quote.strip().strip("\"'\u201c\u201d\u2018\u2019 ")
    segments = [s.strip() for s in re.split(r"\.\.\.|\u2026", q) if len(s.strip()) >= 12]
    if not segments:
        return None
    norm_text, idx = _norm_with_map(chunk_text)
    seg = _norm_with_map(segments[0])[0].strip()
    pos = norm_text.find(seg)
    if pos >= 0:
        return idx[pos], idx[pos + len(seg) - 1] + 1
    m = SequenceMatcher(None, norm_text, seg, autojunk=False).find_longest_match(0, len(norm_text), 0, len(seg))
    if m.size >= max(12, 0.9 * len(seg)):
        return idx[m.a], idx[m.a + m.size - 1] + 1
    return None


def _citation(chunk: Chunk, start: int, end: int) -> Citation:
    return Citation(chunk.id, chunk.chunk_index, chunk.page_start, chunk.page_end, chunk.text[start:end],
                    chunk.char_start + start, chunk.char_start + end)


def _extractive(question: str, top: list[Chunk], last_chunks: list[Chunk]) -> tuple[bool, str, list[Citation]]:
    if _OUTCOME_Q.search(question):
        outcome, sentence = detect_outcome(" ".join(c.text for c in last_chunks))
        if sentence:
            for c in reversed(last_chunks):
                loc = locate_quote(sentence, c.text)
                if loc:
                    return True, sentence, [_citation(c, *loc)]
    qtok = _content_tokens(question)
    scored = []
    for c in top:
        for s, e in split_sentences(c.text):
            toks = _content_tokens(c.text[s:e])
            if qtok and toks:
                scored.append((len(qtok & toks) / len(qtok), c, s, e))
    scored.sort(key=lambda x: -x[0])
    best = [x for x in scored[:2] if x[0] >= 0.34]
    if not best:
        return False, NOT_FOUND, []
    answer = " ".join(re.sub(r"\s+", " ", c.text[s:e]).strip() for _, c, s, e in best)
    return True, answer, [_citation(c, s, e) for _, c, s, e in best]


def answer_question(
    db: Session, judgment: Judgment, question: str, *, top_k: int, embedder, store, llm: LLMProvider | None
) -> QAResult:
    qvec = embedder.embed_query(question)
    raw = store.search(qvec, max(top_k * 3, 12), {judgment.id})
    rows = {c.id: c for c in db.scalars(select(Chunk).where(Chunk.id.in_([r[0] for r in raw])))} if raw else {}
    qtok = _content_tokens(question)
    scored = []
    for cid, _jid, sim in raw:
        c = rows.get(cid)
        if c is not None:
            lex = len(qtok & _content_tokens(c.text)) / max(1, len(qtok))
            scored.append((0.75 * sim + 0.25 * lex, c))
    scored.sort(key=lambda x: -x[0])
    top = scored[:top_k]
    if not top:
        return QAResult(False, NOT_FOUND, mode="llm" if llm else "extractive")
    retrieved = [Retrieved(c.id, c.chunk_index, c.page_start, float(s), c.text[:600]) for s, c in top]
    chunks = [c for _, c in top]

    if llm is None:
        last = list(db.scalars(select(Chunk).where(Chunk.judgment_id == judgment.id).order_by(Chunk.chunk_index.desc()).limit(3)))[::-1]
        found, answer, cites = _extractive(question, chunks, last)
        return QAResult(found, answer, cites, "extractive", retrieved)

    context = "\n\n".join(f"[C{c.chunk_index}] (page {c.page_start})\n{c.text}" for c in chunks)
    data = None
    for _ in range(2):
        try:
            data = extract_json(llm.complete(prompts.QA_SYSTEM, prompts.qa_prompt(question, context), json_mode=True))
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        return QAResult(False, NOT_FOUND, mode="llm", retrieved=retrieved)
    by_index = {c.chunk_index: c for c in chunks}
    citations: list[Citation] = []
    for ct in data.get("citations") or []:
        try:
            chunk = by_index.get(int(re.sub(r"\D", "", str(ct.get("chunk", "")))))
        except ValueError:
            continue
        loc = locate_quote(str(ct.get("quote", "")), chunk.text) if chunk else None
        if chunk and loc:
            citations.append(_citation(chunk, *loc))
    answer = str(data.get("answer", "")).strip()
    if not data.get("found") or not citations or not answer or answer.lower().startswith("not found"):
        return QAResult(False, NOT_FOUND, [], "llm", retrieved)
    return QAResult(True, answer, citations, "llm", retrieved)

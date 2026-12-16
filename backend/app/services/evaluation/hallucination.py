"""Hallucination check: is every sentence of a summary supported by the source judgment?

Two layers:
1. Entity/number consistency (always on): numbers, years and section references in a summary sentence
   must appear in the source. This catches the most damaging legal errors (wrong section, amount, date).
2. Support test: NLI entailment if HALLUCINATION_NLI_MODEL is set (recommended for abstractive text),
   otherwise lexical coverage of the sentence's content words by the best matching chunk(s).
Embedding similarity to the closest chunk is always reported for inspection.
"""
from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field

import numpy as np

from app.schemas.summary import SECTION_FIELDS, StructuredSummary
from app.services.chunker import split_sentences

_WORD = re.compile(r"[a-z0-9]{4,}")
_STOP = {"that", "this", "with", "from", "have", "were", "which", "their", "court", "shall", "been", "also", "such", "into", "under", "held", "case"}
_NUMBER = re.compile(r"\d[\d,\.]*\d|\d")
_SECREF = re.compile(r"\b(?:section|sec\.|article|rule)\s+(\d+[a-z]?)", re.I)


@dataclass
class SentenceCheck:
    sentence: str
    supported: bool
    coverage: float
    similarity: float
    best_chunk: int | None
    missing_entities: list[str] = field(default_factory=list)
    entailment: float | None = None


def summary_sentences(summary: StructuredSummary) -> list[str]:
    texts = [summary.overview] + [i.text for f in SECTION_FIELDS for i in getattr(summary, f)] + [summary.verdict.text, *summary.verdict.directions]
    out = []
    for t in texts:
        out += [t[s:e].strip() for s, e in split_sentences(t) if len(t[s:e].strip()) > 15]
    return out


def _content(text: str) -> set[str]:
    return set(_WORD.findall(text.lower())) - _STOP


def _entities(sentence: str) -> set[str]:
    ents = {n.replace(",", "") for n in _NUMBER.findall(sentence) if len(n.replace(",", "")) >= 2}
    ents |= {f"section:{m.lower()}" for m in _SECREF.findall(sentence)}
    return ents


def _source_has(entity: str, source_digits: str, source_lower: str) -> bool:
    if entity.startswith("section:"):
        num = re.escape(entity.split(":", 1)[1])
        return re.search(rf"\b(?:section|sec\.|article|rule|s\.|ss\.)\s*{num}\b", source_lower) is not None or re.search(rf"\b{num}\b", source_lower) is not None
    return entity in source_digits


class NliScorer:
    def __init__(self, model_name: str):
        self.model_name, self._model, self._lock = model_name, None, threading.Lock()

    def entailment(self, premise: str, hypothesis: str) -> float:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
        logits = np.asarray(self._model.predict([(premise, hypothesis)])[0], dtype=np.float64)
        exp = np.exp(logits - logits.max())
        # cross-encoder/nli-* models output [contradiction, entailment, neutral]
        return float((exp / exp.sum())[1])


class HallucinationChecker:
    def __init__(self, embedder, nli: NliScorer | None = None, lexical_threshold: float = 0.55, nli_threshold: float = 0.5):
        self.embedder, self.nli = embedder, nli
        self.lexical_threshold, self.nli_threshold = lexical_threshold, nli_threshold

    def check(self, sentences: list[str], chunks: list[tuple[int, str]]) -> list[SentenceCheck]:
        """``chunks`` is a list of (chunk_index, text) in document order."""
        if not sentences or not chunks:
            return []
        source = "\n".join(t for _, t in chunks)
        src_lower, src_digits = source.lower(), re.sub(r"(?<=\d),(?=\d)", "", source)
        chunk_vecs = self.embedder.embed_documents([t for _, t in chunks])
        sent_vecs = self.embedder.embed_documents(sentences)
        sims = sent_vecs @ chunk_vecs.T
        token_sets = [_content(t) for _, t in chunks]
        results = []
        for i, sent in enumerate(sentences):
            want = _content(sent)
            cov = 0.0
            for j in range(len(chunks)):
                union = token_sets[j] | (token_sets[j + 1] if j + 1 < len(chunks) else set())
                if want:
                    cov = max(cov, len(want & union) / len(want))
            best_sim_idx = int(np.argmax(sims[i]))
            missing = sorted(e for e in _entities(sent) if not _source_has(e, src_digits, src_lower))
            entail = None
            if self.nli is not None:
                top = np.argsort(-sims[i])[:2]
                premise = " ".join(chunks[int(t)][1] for t in sorted(top))[:1800]
                entail = self.nli.entailment(premise, sent)
                supported = entail >= self.nli_threshold
            else:
                supported = cov >= self.lexical_threshold
            results.append(SentenceCheck(sent, supported and not missing, round(cov, 3), round(float(sims[i][best_sim_idx]), 3),
                                         chunks[best_sim_idx][0], missing, None if entail is None else round(entail, 3)))
        return results

    @staticmethod
    def ratio(checks: list[SentenceCheck]) -> float:
        return sum(c.supported for c in checks) / len(checks) if checks else 0.0

    @staticmethod
    def to_dicts(checks: list[SentenceCheck]) -> list[dict]:
        return [asdict(c) for c in checks]

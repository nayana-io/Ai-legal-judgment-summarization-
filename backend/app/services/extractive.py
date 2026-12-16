"""Extractive (no-LLM) structured summary: picks real sentences from the judgment using section
labels and legal cue phrases. Used when LLM_PROVIDER=none; every item cites its source chunk."""
from __future__ import annotations

import re

from app.schemas.summary import StructuredSummary, SummaryItem, Verdict
from app.services.chunker import split_sentences
from app.services.outcome import detect_outcome
from app.services.sections import is_heading

_PET = re.compile(
    r"(?:counsel|advocate)s?\s+(?:appearing\s+)?(?:for|on\s+behalf\s+of)\s+(?:the\s+)?(?:appellant|petitioner|complainant|plaintiff|applicant)s?"
    r"|\b(?:appellant|petitioner|complainant|plaintiff|applicant)s?\s+(?:contend|submit|argue|urge|assert|plead|state)",
    re.I,
)
_RES = re.compile(
    r"(?:counsel|advocate)s?\s+(?:appearing\s+)?(?:for|on\s+behalf\s+of)\s+(?:the\s+)?(?:respondent|defendant|accused|state|opposite\s+part(?:y|ies)|insurer|company)s?"
    r"|\b(?:respondent|defendant|accused|state|opposite\s+part(?:y|ies))s?\s+(?:contend|submit|argue|urge|assert|plead|state)",
    re.I,
)
_REASON = re.compile(
    r"\b(?:we\s+are\s+of\s+the\s+(?:considered\s+)?(?:view|opinion)|in\s+our\s+(?:view|opinion)|we\s+(?:find|hold)|it\s+is\s+(?:well\s+)?settled|"
    r"this\s+court\s+(?:finds|holds)|the\s+court\s+(?:finds|holds)|therefore|accordingly|in\s+view\s+of\s+the\s+above|having\s+regard\s+to|"
    r"in\s+the\s+light\s+of)\b",
    re.I,
)
_DIRECTION = re.compile(r"\b(?:direct(?:ed|s)?|ordered|shall\s+pay|shall\s+be\s+paid|within\s+\w+\s+(?:weeks|months|days))\b", re.I)
_LEADING_NO = re.compile(r"^\(?\d{1,3}[\.\)]\s+")


def _clean(s: str) -> str:
    """Collapse whitespace and drop a leading paragraph number such as '12. '."""
    return _LEADING_NO.sub("", re.sub(r"\s+", " ", s).strip())


def extractive_summary(chunks, *, statutes: list[str] | None = None) -> StructuredSummary:
    sents: list[tuple[int, str, str | None]] = []
    for c in chunks:
        for s, e in split_sentences(c.text):
            sent = _clean(c.text[s:e])
            if len(sent) >= 35 and not is_heading(sent):
                sents.append((c.chunk_index, sent[:420], c.section))
    item = lambda picked: [SummaryItem(text=t, sources=[ci]) for ci, t, _ in picked]  # noqa: E731

    facts = [x for x in sents if x[2] == "FACTS"][:6] or sents[:5]
    issues = [x for x in sents if re.search(r"\bwhether\b", x[1], re.I)][:5]
    pet = [x for x in sents if _PET.search(x[1]) and not _RES.search(x[1])][:4]
    res = [x for x in sents if _RES.search(x[1]) and not _PET.search(x[1])][:4]
    reasoning_pool = sorted((x for x in sents if _REASON.search(x[1])), key=lambda x: x[2] != "REASONING")[:6]
    reasoning = sorted(reasoning_pool, key=lambda x: sents.index(x))

    full_tail = " ".join(t for _, t, _ in sents[-14:])
    outcome, op_sentence = detect_outcome(" ".join(c.text for c in chunks[-3:]))
    tail_sents = sents[-8:]
    op_item = next((x for x in reversed(sents) if op_sentence and x[1][:60] in op_sentence), None)
    verdict_pick = op_item or (tail_sents[-1] if tail_sents else None)
    directions = [t for _, t, _ in tail_sents if _DIRECTION.search(t)][:4]
    verdict = Verdict(
        outcome=outcome,
        text=verdict_pick[1] if verdict_pick else "",
        directions=directions,
        sources=[verdict_pick[0]] if verdict_pick else [],
    )
    overview = " ".join(x for x in ([facts[0][1]] if facts else []) + ([verdict.text] if verdict.text else []))
    _ = full_tail
    return StructuredSummary(
        overview=overview,
        facts=item(facts),
        legal_issues=item(issues),
        arguments_petitioner=item(pet),
        arguments_respondent=item(res),
        reasoning=item(reasoning),
        verdict=verdict,
        statutes_cited=statutes or [],
        notice=(
            "Generated without a language model: each point is a sentence taken from the judgment, selected by "
            "rules. Configure an LLM (LLM_PROVIDER) for abstractive summaries."
        ),
    )

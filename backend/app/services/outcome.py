"""Rule-based detection of the operative outcome from the closing part of a judgment.

Used as a fallback when no LLM is configured and as a cross-check of the LLM's verdict. This is not
the ML outcome *predictor*: it reads the decision that is already written in the text.

Rules that matter in practice:
* only present-tense / passive operative wording counts ("the appeal is dismissed", "we allow this
  appeal"); narrative such as "the High Court dismissed the appeal" or "was dismissed" is ignored;
* the proceeding before the court wins over lower proceedings mentioned in the same paragraph
  ("the revision petition is allowed ... the eviction petition is dismissed" -> allowed).
"""
from __future__ import annotations

import re

_SUBJECT_WORDS = r"appeals?|petitions?|writ\s+petitions?|applications?|revisions?|suits?|claims?|complaints?|s\.?l\.?p\.?s?|references?"


def _subject(name: str) -> str:
    return f"(?P<{name}>{_SUBJECT_WORDS})"

_AUX = r"(?:\s+(?:is|are|stands?|be|shall\s+be|accordingly|hereby|stand))+"
_TIER1 = [
    ("partly_allowed", re.compile(r"\b(?:partly|partially)\s+allowed\b|\ballowed\s+in\s+part\b|\ballowed\s+(?:partly|partially)\b", re.I)),
    ("dismissed", re.compile(rf"\b{_subject('subj')}{_AUX}\s+(?:stands?\s+)?dismissed\b|\bdismiss(?:es)?\s+(?:the|this|these)\s+{_subject('subj2')}", re.I)),
    ("allowed", re.compile(rf"\b{_subject('subj')}{_AUX}\s+allowed\b|\ballow(?:s)?\s+(?:the|this|these)\s+{_subject('subj2')}", re.I)),
]
_TIER2 = [
    ("remanded", re.compile(r"\bremand(?:s)?\s+(?:the\s+)?(?:matter|case|back)\b|\b(?:matter|case)\s+is\s+(?:hereby\s+)?(?:remanded|remitted)\b|\bremitted\s+to\b", re.I)),
    ("disposed", re.compile(r"\b(?:disposed\s+of|stands\s+disposed)\b", re.I)),
]
_TIER3 = [
    ("acquitted", re.compile(r"\bacquit(?:ted|s)\b|\bacquittal\s+is\s+(?:upheld|confirmed)\b", re.I)),
    ("convicted", re.compile(r"\bconviction\s+(?:is\s+|stands\s+)?(?:upheld|confirmed|maintained)\b|\bconvicted\b", re.I)),
]
_LOWER_SUBJECTS = {"suit", "suits", "claim", "claims", "complaint", "complaints"}
_LOWER_MODIFIERS = {"eviction", "original", "ejectment", "execution"}


def _is_lower_proceeding(tail: str, m: re.Match) -> bool:
    groups = m.groupdict()
    name = "subj" if groups.get("subj") else "subj2" if groups.get("subj2") else None
    if name is None:
        return False
    if groups[name].lower() in _LOWER_SUBJECTS:
        return True
    prev = re.search(r"(\w+)\W*$", tail[: m.start(name)])
    return bool(prev and prev.group(1).lower() in _LOWER_MODIFIERS)


def detect_outcome(text: str, tail_chars: int = 3000) -> tuple[str, str | None]:
    """Return (outcome, sentence) from the last ``tail_chars`` characters; ('unknown', None) if unclear.

    Tiers: (1) allowed / dismissed / partly allowed, (2) remanded / disposed, (3) acquitted / convicted.
    A lower tier is only used when a higher one finds nothing ("allowed ... and the matter is remanded"
    is an allowed appeal; "all pending applications stand disposed of" does not make the case 'disposed').
    """
    tail = text[-tail_chars:]
    found: tuple[int, str] | None = None
    for tier_no, tier in enumerate((_TIER1, _TIER2, _TIER3)):
        cands = [(m.start(), label, tier_no == 0 and _is_lower_proceeding(tail, m)) for label, rx in tier for m in rx.finditer(tail)]
        if cands:
            main = [c for c in cands if not c[2]] or cands
            pos, label, _ = max(main, key=lambda c: c[0])
            found = (pos, label)
            break
    if found is None:
        return "unknown", None
    pos, label = found
    left = max(tail.rfind(". ", 0, pos), tail.rfind("\n", 0, pos))
    right_candidates = [i for i in (tail.find(". ", pos), tail.find("\n", pos)) if i != -1]
    right = min(right_candidates) if right_candidates else len(tail)
    sentence = re.sub(r"\s+", " ", tail[left + 1 : right + 1]).strip()
    return label, sentence or None

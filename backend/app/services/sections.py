"""Heading detection and section classification for Indian court judgments."""
from __future__ import annotations

import re

_NUM_PREFIX = re.compile(r"^\s*(?:\(?[IVXLC]{1,6}[\.\)]|\(?[A-Z][\.\)]|\(?\d{1,2}[\.\)])\s+")

# Order matters: the first matching label wins.
_SECTION_PATTERNS: list[tuple[str, str]] = [
    ("ARGUMENTS", r"(?:rival\s+)?(?:submissions?|contentions?|arguments?)"),
    ("ISSUES", r"issues?|points?\s+for\s+(?:determination|consideration)|questions?\s+(?:of\s+law|for\s+(?:consideration|determination))|substantial\s+questions?\s+of\s+law"),
    ("FACTS", r"(?:brief\s+|relevant\s+|material\s+)?(?:facts?|background)|factual\s+(?:background|matrix|backdrop)|prosecution\s+case|case\s+of\s+the\s+(?:prosecution|petitioner|appellant|complainant)"),
    ("REASONING", r"analysis|discussion|reasoning|reasons?|findings?|considerations?|our\s+(?:analysis|view|findings|opinion)|opinion\s+of\s+the\s+court|court'?s?\s+(?:analysis|reasoning)"),
    ("ORDER", r"conclusions?|order|result|directions?|operative\s+(?:part|portion|order)|relief|disposal|final\s+order|in\s+the\s+result|decision|held"),
]
_COMPILED = [(label, re.compile(rf"^(?:{pat})\b", re.I)) for label, pat in _SECTION_PATTERNS]

SECTION_LABELS = ["FACTS", "ISSUES", "ARGUMENTS", "REASONING", "ORDER"]


def _core(line: str) -> str:
    s = _NUM_PREFIX.sub("", line.strip(), count=1)
    return s.strip(" :-–—.").strip()


def classify_heading(line: str) -> str | None:
    """Return the canonical section label for a heading line, or None if unknown."""
    core = _core(line)
    if not core or len(core.split()) > 8:
        return None
    for label, rx in _COMPILED:
        if rx.match(core):
            return label
    return None


def is_heading(line: str) -> bool:
    """Heuristic: short single line that is mostly upper-case or a known section title."""
    s = line.strip()
    if not s or "\n" in s or len(s) > 90:
        return False
    core = _core(s)
    words = core.split()
    if len(core) < 3 or len(words) > 12:
        return False
    letters = [c for c in core if c.isalpha()]
    if len(letters) < 3:
        return False
    upper_ratio = sum(c.isupper() for c in letters) / len(letters)
    if upper_ratio >= 0.85:
        return True
    return classify_heading(s) is not None and len(words) <= 8 and not s.endswith(".")

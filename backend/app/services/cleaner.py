"""Text cleaning: unicode fixes, header/footer removal, de-hyphenation and paragraph reflow."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from app.services.sections import is_heading

_REPLACEMENTS = {
    "\ufb01": "fi", "\ufb02": "fl", "\ufb00": "ff", "\ufb03": "ffi", "\ufb04": "ffl",
    "\u00ad": "", "\u200b": "", "\ufeff": "", "\u00a0": " ", "\u2009": " ", "\u202f": " ",
}
_PAGE_NO = re.compile(r"^\s*(?:[-–—]\s*)?(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*(?:[-–—])?\s*$", re.I)
_PARA_START = re.compile(r"^(?:\(?\d{1,3}[\.\)]|\([a-zA-Z]{1,4}\))\s+\S")
_ENDS_SENTENCE = (".", "?", "!", ":", ";", '"', "”", "’")


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for src, dst in _REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text)


def _key(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def strip_headers_footers(pages: list[str]) -> list[str]:
    """Remove lines that repeat at the top/bottom of many pages (running headers, footers, watermarks)."""
    n = len(pages)
    if n < 2:
        return pages
    counts: Counter[str] = Counter()
    edge_lines: list[list[tuple[int, str]]] = []
    for text in pages:
        lines = text.split("\n")
        nonempty = [i for i, line in enumerate(lines) if line.strip()]
        k = 3 if len(nonempty) >= 12 else 2 if len(nonempty) >= 6 else 0  # never strip a page down to nothing
        edge_idx = sorted(set(nonempty[:k] + nonempty[-k:])) if k else []
        keys = [(i, _key(lines[i])) for i in edge_idx]
        edge_lines.append(keys)
        counts.update({k for _, k in keys})
    threshold = n if n <= 3 else max(3, math.ceil(0.4 * n))  # short documents: the line must be on every page
    repeated = {k for k, c in counts.items() if c >= threshold and re.sub(r"[#\s]", "", k)}
    out = []
    for text, keys in zip(pages, edge_lines):
        lines = text.split("\n")
        drop = {i for i, k in keys if k in repeated}
        out.append("\n".join(line for i, line in enumerate(lines) if i not in drop))
    return out


def dehyphenate(text: str) -> str:
    return re.sub(r"(\w)-\n\s*([a-z])", r"\1\2", text)


def reflow(text: str) -> str:
    """Join hard-wrapped lines into paragraphs separated by blank lines."""
    lines = [ln.strip() for ln in text.split("\n")]
    max_len = max((len(ln) for ln in lines), default=0)
    paras: list[list[str]] = [[]]
    for s in lines:
        if not s:
            if paras[-1]:
                paras.append([])
            continue
        if paras[-1]:
            prev = paras[-1][-1]
            short_end = prev.endswith(_ENDS_SENTENCE) and len(prev) < 0.7 * max_len
            if _PARA_START.match(s) or is_heading(s) or is_heading(prev) or short_end:
                paras.append([])
        paras[-1].append(s)
    return "\n\n".join(" ".join(p) for p in paras if p)


def clean_pages(pages: list[str]) -> list[str]:
    """Clean raw per-page text; page boundaries are preserved (one string per input page)."""
    pages = [normalize_unicode(p) for p in pages]
    pages = strip_headers_footers(pages)
    cleaned = []
    for p in pages:
        lines = [ln for ln in p.split("\n") if not _PAGE_NO.match(ln)]
        cleaned.append(reflow(dehyphenate("\n".join(lines))).strip())
    return cleaned


def join_pages(pages: list[str]) -> tuple[str, list[int]]:
    """Concatenate pages with a blank line between them; return text and start offset of each page."""
    offsets: list[int] = []
    pos = 0
    for p in pages:
        offsets.append(pos)
        pos += len(p) + 2
    return "\n\n".join(pages), offsets

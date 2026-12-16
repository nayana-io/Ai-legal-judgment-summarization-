"""Section-aware chunking with exact character offsets and page numbers.

Guarantee: for every chunk, ``chunk.text == full_text[chunk.char_start:chunk.char_end]``.
That makes citations exact: the UI can highlight a cited passage using the offsets alone.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

from app.services.sections import classify_heading, is_heading

WORDS_PER_TOKEN = 0.75  # rough conversion used to size chunks without loading a tokenizer

_PARA = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|\Z))+")
_PARA_NO = re.compile(r"^\(?(\d{1,3})[\.\)]\s")
_WORD = re.compile(r"\S+")
_SENT_END = re.compile(r"""([.?!\u0964])(["'\u201d\u2019)\]]*)(\s+)""")
_NEXT_OK = set("(\u201c\"'\u2018[")
_ABBREV = {
    "mr", "mrs", "ms", "dr", "sri", "shri", "smt", "no", "nos", "vs", "v", "ors", "anr", "co", "ltd",
    "pvt", "hon", "hon'ble", "sec", "secs", "ss", "art", "arts", "para", "paras", "cl", "viz", "etc",
    "ex", "j", "jj", "cj", "ld", "dt", "st", "rs", "inr", "ibid", "cf", "cr", "pp", "vol", "ch", "corp",
    "inc", "u/s", "i.e", "e.g", "s", "m/s", "prof", "sr", "jr", "addl", "dy", "asst",
}


@dataclass
class ChunkSpec:
    index: int
    text: str
    char_start: int
    char_end: int
    page_start: int
    page_end: int
    section: str | None
    para_no: str | None
    n_words: int


@dataclass
class _Unit:
    start: int
    end: int
    words: int
    section: str | None
    para_no: str | None
    heading: bool


def paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    for m in _PARA.finditer(text):
        seg = m.group(0)
        start = m.start() + (len(seg) - len(seg.lstrip()))
        end = m.start() + len(seg.rstrip())
        if end > start:
            spans.append((start, end))
    return spans


def split_sentences(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Split ``text[start:end]`` into sentence spans (absolute offsets), aware of legal abbreviations."""
    end = len(text) if end is None else end
    seg = text[start:end]
    spans: list[tuple[int, int]] = []
    last = 0
    for m in _SENT_END.finditer(seg):
        punct = m.group(1)
        nxt_pos = m.end(3)
        if nxt_pos >= len(seg):
            continue
        nxt = seg[nxt_pos]
        if punct != "\u0964" and not (nxt.isupper() or nxt.isdigit() or nxt in _NEXT_OK):
            continue
        if punct == ".":
            before = seg[last : m.start(1)]
            tok_m = re.search(r"(\S+)$", before)
            tok = tok_m.group(1) if tok_m else ""
            bare = tok.strip("()[]\"'\u201c\u201d\u2018\u2019").lower()
            if bare in _ABBREV:
                continue
            if re.fullmatch(r"(?:[A-Za-z]\.)*[A-Za-z]", tok.strip("()[]\"'")):
                continue  # initials such as "K." or "S.C.C"
            if before.strip() == tok and len(tok) <= 4:
                continue  # leading paragraph number such as "12." or "(iv)."
        spans.append((start + last, start + m.end(2)))
        last = m.end(3)
    if last < len(seg):
        spans.append((start + last, end))
    return [(s, e) for s, e in spans if e > s]


def count_words(text: str, start: int = 0, end: int | None = None) -> int:
    return len(_WORD.findall(text, start, len(text) if end is None else end))


def _hard_split(text: str, s: int, e: int, max_words: int) -> list[tuple[int, int]]:
    words = list(_WORD.finditer(text, s, e))
    if len(words) <= max_words:
        return [(s, e)]
    return [
        (words[i].start(), words[min(i + max_words, len(words)) - 1].end())
        for i in range(0, len(words), max_words)
    ]


def chunk_document(
    text: str,
    page_offsets: list[int] | None = None,
    *,
    max_tokens: int = 450,
    overlap_tokens: int = 50,
) -> list[ChunkSpec]:
    max_words = max(40, int(max_tokens * WORDS_PER_TOKEN))
    overlap_words = max(0, int(overlap_tokens * WORDS_PER_TOKEN))
    offsets = page_offsets or [0]

    def page_of(pos: int) -> int:
        return max(1, bisect_right(offsets, pos))

    units: list[_Unit] = []
    section: str | None = None
    for ps, pe in paragraph_spans(text):
        ptxt = text[ps:pe]
        if "\n" not in ptxt and is_heading(ptxt):
            label = classify_heading(ptxt)
            if label == "ORDER" and ps < 0.15 * len(text):
                label = None  # a leading "ORDER"/"JUDGMENT" title is not the operative part
            if label:
                section = label
            units.append(_Unit(ps, pe, count_words(text, ps, pe), section, None, True))
            continue
        pm = _PARA_NO.match(ptxt)
        para_no = pm.group(1) if pm else None
        for s, e in split_sentences(text, ps, pe):
            for s2, e2 in _hard_split(text, s, e, max_words):
                units.append(_Unit(s2, e2, count_words(text, s2, e2), section, para_no, False))

    chunks: list[ChunkSpec] = []

    def flush(cur: list[_Unit]) -> None:
        if not cur:
            return
        start, end = cur[0].start, cur[-1].end
        body = [u for u in cur if not u.heading] or cur
        chunks.append(
            ChunkSpec(
                index=len(chunks),
                text=text[start:end],
                char_start=start,
                char_end=end,
                page_start=page_of(start),
                page_end=page_of(end - 1),
                section=body[0].section,
                para_no=next((u.para_no for u in body if u.para_no), None),
                n_words=sum(u.words for u in cur),
            )
        )

    cur: list[_Unit] = []
    cur_words = 0
    for u in units:
        if cur and u.section != cur[-1].section:
            flush(cur)  # sections never share a chunk, and never overlap
            cur, cur_words = [], 0
        elif cur and cur_words + u.words > max_words:
            carry: list[_Unit] = []
            while len(cur) > 1 and cur[-1].heading:  # never end a chunk on a dangling heading
                carry.insert(0, cur.pop())
            flush(cur)
            if carry:
                cur = carry
            else:
                tail: list[_Unit] = []
                tail_words = 0
                for t in reversed(cur):
                    if t.heading or tail_words + t.words > overlap_words:
                        break
                    tail.insert(0, t)
                    tail_words += t.words
                cur = tail
            cur_words = sum(c.words for c in cur)
            if cur_words + u.words > max_words:  # overlap would overflow the chunk: drop it
                cur, cur_words = [], 0
        cur.append(u)
        cur_words += u.words
    flush(cur)
    return chunks

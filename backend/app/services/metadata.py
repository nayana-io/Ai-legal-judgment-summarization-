"""Best-effort extraction of case metadata (court, case number, date, bench, parties).

All fields are heuristics over the first page(s); any of them can be None.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from app.services.statutes import extract_precedents

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"],
        start=1,
    )
}
_MONTH_RX = "|".join(_MONTHS) + "|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
_DATE_DMY = re.compile(rf"(\d{{1,2}})(?:st|nd|rd|th)?[\s,\-\.]*(?:day\s+of\s+)?({_MONTH_RX})[a-z]*[\s,\-\.]*(\d{{4}})", re.I)
_DATE_MDY = re.compile(rf"\b({_MONTH_RX})[a-z]*\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})\b")
_DATE_CUE = re.compile(
    r"(?:\bdated\b|date\s+of\s+(?:judg(?:e)?ment|decision|order|pronouncement)|decided\s+on|pronounced\s+on|"
    r"judg(?:e)?ment\s+(?:delivered|pronounced)\s+on|order\s+dated)",
    re.I,
)
_CASE_NO = re.compile(r"\bNo(?:s)?\b\.?.{0,40}?(?:\bOF\b|/)\s*(?:19|20)\d{2}", re.I)
_VERSUS = re.compile(r"^\s*(?:versus|vs\.?|v/s\.?|v\.?)\s*$", re.I)
_ROLE = re.compile(
    r"(?:\.{2,}|\u2026|-{2,}|,)?\s*(?:\(?\d+\)?\s*)?"
    r"(?:Appellant|Petitioner|Respondent|Complainant|Accused|Defendant|Plaintiff|Applicant|Opposite\s+Part(?:y|ies)|Revisionist|Non-?applicant|Informant)s?(?:\s*\(s\))?.*$",
    re.I,
)
_COURT_PATTERNS = [
    r"SUPREME COURT OF INDIA",
    r"HIGH COURT OF [A-Z][A-Z &,\-]*?(?: AT [A-Z][A-Z ]*)?\s*$",
    r"HIGH COURT (?:AT|FOR) [A-Z ]+\s*$",
    r"NATIONAL CONSUMER DISPUTES REDRESSAL COMMISSION",
    r"(?:STATE|DISTRICT) CONSUMER DISPUTES REDRESSAL COMMISSION[A-Z ,\-]*",
    r"NATIONAL COMPANY LAW (?:APPELLATE )?TRIBUNAL[A-Z ,\-]*",
    r"INCOME TAX APPELLATE TRIBUNAL[A-Z ,\-]*",
    r"(?:PRINCIPAL )?(?:DISTRICT|SESSIONS|FAMILY|CITY CIVIL|CIVIL|MOTOR ACCIDENT CLAIMS)(?: AND SESSIONS)? (?:COURT|TRIBUNAL)[A-Z ,\-]*",
]
_SMALL = {"of", "at", "for", "and", "the", "in", "to"}


@dataclass
class Metadata:
    title: str | None = None
    court: str | None = None
    case_number: str | None = None
    decision_date: date | None = None
    bench: str | None = None
    petitioner: str | None = None
    respondent: str | None = None
    citation: str | None = None


def smart_title(s: str) -> str:
    """Title-case ALL-CAPS text while keeping initials (A. B.) and parenthesised codes intact."""
    if not s or not s.isupper():
        return s
    out = []
    for i, tok in enumerate(s.split()):
        if tok.startswith("(") or re.fullmatch(r"[A-Za-z]\.?", tok):
            out.append(tok.upper())
        elif i > 0 and tok.lower() in _SMALL:
            out.append(tok.lower())
        else:
            out.append(tok.capitalize())
    return " ".join(out)


def parse_date(s: str) -> date | None:
    for rx, order in ((_DATE_DMY, "dmy"), (_DATE_MDY, "mdy"), (_DATE_NUM, "num")):
        m = rx.search(s)
        if not m:
            continue
        try:
            if order == "dmy":
                d, mon, y = int(m.group(1)), _MONTHS_LOOKUP(m.group(2)), int(m.group(3))
            elif order == "mdy":
                mon, d, y = _MONTHS_LOOKUP(m.group(1)), int(m.group(2)), int(m.group(3))
            else:
                d, mon, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return date(y, mon, d)
        except (ValueError, KeyError):
            continue
    return None


def _MONTHS_LOOKUP(name: str) -> int:
    key = name.lower()
    for full, idx in _MONTHS.items():
        if full.startswith(key[:3]):
            return idx
    raise KeyError(name)


def _find_date(head_lines: list[str], tail: str) -> date | None:
    for i, line in enumerate(head_lines):
        if _DATE_CUE.search(line):
            d = parse_date(line) or (parse_date(head_lines[i + 1]) if i + 1 < len(head_lines) else None)
            if d:
                return d
    d = parse_date("\n".join(head_lines))
    if d:
        return d
    found = None
    for m in list(_DATE_DMY.finditer(tail)) + list(_DATE_NUM.finditer(tail)):
        found = parse_date(m.group(0)) or found
    return found


def _find_court(lines: list[str]) -> str | None:
    for line in lines:
        mixed = re.fullmatch(r"\s*([A-Z][A-Za-z ]{2,30} High Court)\s*", line)
        if mixed:
            return mixed.group(1).strip()
        up = re.sub(r"\s+", " ", line.upper()).strip()
        for pat in _COURT_PATTERNS:
            m = re.search(pat, up)
            if m:
                return smart_title(m.group(0).strip(" ,.-"))
    return None


def _find_case_number(lines: list[str]) -> str | None:
    for line in lines[:45]:
        s = re.sub(r"\s+", " ", line).strip()
        if 0 < len(s) <= 120 and _CASE_NO.search(s):
            s = re.sub(r"\s*\(?\s*arising\b.*$", "", s, flags=re.I).strip(" .:-")
            return smart_title(s)
    return None


def _find_bench(lines: list[str]) -> str | None:
    found = []
    for line in lines[:50]:
        s = re.sub(r"\s+", " ", line).strip()
        if re.search(r"\bjustices?\b", s, re.I) and len(s) < 140:
            s = re.sub(r"^(?:coram|before|bench)\s*:?\s*", "", s, flags=re.I)
            found.append(smart_title(s.strip(" ,;:")))
        if len(found) == 3:
            break
    return "; ".join(found) if found else None


def _block(lines: list[str], idx: int, step: int, limit: int = 4) -> str:
    i = idx + step
    while 0 <= i < len(lines) and not lines[i].strip():
        i += step
    block = []
    while 0 <= i < len(lines) and lines[i].strip() and len(block) < limit:
        block.append(lines[i].strip())
        i += step
    if step < 0:
        block.reverse()
    text = " ".join(block)
    text = _ROLE.sub("", text)
    text = re.sub(r"^\(?\d+[\.\)]\s*", "", text)
    return smart_title(re.sub(r"\s+", " ", text).strip(" .,:-\u2026"))


def _find_parties(lines: list[str]) -> tuple[str | None, str | None]:
    window = lines[:60]
    for i, line in enumerate(window):
        is_versus = bool(_VERSUS.match(line))
        if not is_versus and re.fullmatch(r"\s*AND\s*:?\s*", line):
            is_versus = any("BETWEEN" in prev.upper() for prev in window[max(0, i - 8) : i])
        if is_versus:
            pet, res = _block(window, i, -1), _block(window, i, +1)
            if pet and res:
                return pet, res
    for line in window[:4]:
        m = re.match(r"^(?P<a>.{3,120}?)\s+(?:vs\.?|v\.|versus)\s+(?P<b>.{3,120}?)(?:\s+on\s+\d{1,2}\s+\w+,?\s+\d{4})?\s*$", line.strip(), re.I)
        if m:
            return smart_title(m.group("a")), smart_title(m.group("b"))
    return None, None


def extract_metadata(text: str) -> Metadata:
    head = text[:4500]
    lines = head.split("\n")
    pet, res = _find_parties(lines)
    precedents = extract_precedents(text[:1500])
    return Metadata(
        title=f"{pet} v. {res}" if pet and res else None,
        court=_find_court(lines[:45]),
        case_number=_find_case_number(lines),
        decision_date=_find_date(lines[:70], text[-2500:]),
        bench=_find_bench(lines),
        petitioner=pet,
        respondent=res,
        citation=precedents[0][0] if precedents else None,
    )

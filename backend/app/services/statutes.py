"""Extraction and normalisation of statutes, sections, constitutional articles and precedents.

Rule-based (regex) so it is fast, deterministic and testable; an optional spaCy pass can add
extra LAW entities. Results are normalised so that "Sec. 302 I.P.C." and "Section 302 of the
Indian Penal Code, 1860" count as the same reference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# (alias regex, canonical name or None when the abbreviation is ambiguous, short label)
_ABBREVIATIONS: list[tuple[str, str | None, str | None]] = [
    (r"S\.?\s?C\.?\s?/\s?S\.?\s?T\.?(?:\s*\(Prevention of Atrocities\))?\s+Act", "Scheduled Castes and Scheduled Tribes (Prevention of Atrocities) Act, 1989", "SC/ST Act"),
    (r"B\.?\s?N\.?\s?S\.?\s?S\.?", "Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS"),
    (r"B\.?\s?N\.?\s?S\.?", "Bharatiya Nyaya Sanhita, 2023", "BNS"),
    (r"B\.?\s?S\.?\s?A\.?", "Bharatiya Sakshya Adhiniyam, 2023", "BSA"),
    (r"I\.?\s?P\.?\s?C\.?", "Indian Penal Code, 1860", "IPC"),
    (r"C[rR]\.?\s?P\.?\s?C\.?", "Code of Criminal Procedure, 1973", "CrPC"),
    (r"C\.?\s?P\.?\s?C\.?", "Code of Civil Procedure, 1908", "CPC"),
    (r"N\.?\s?I\.?\s+Act", "Negotiable Instruments Act, 1881", "NI Act"),
    (r"NDPS(?:\s+Act)?", "Narcotic Drugs and Psychotropic Substances Act, 1985", "NDPS Act"),
    (r"POCSO(?:\s+Act)?", "Protection of Children from Sexual Offences Act, 2012", "POCSO Act"),
    (r"P\.?\s?C\.?\s+Act", "Prevention of Corruption Act, 1988", "PC Act"),
    (r"R\.?\s?T\.?\s?I\.?\s+Act", "Right to Information Act, 2005", "RTI Act"),
    (r"M\.?\s?V\.?\s+Act", "Motor Vehicles Act, 1988", "MV Act"),
    (r"UAPA", "Unlawful Activities (Prevention) Act, 1967", "UAPA"),
    (r"SARFAESI(?:\s+Act)?", "Securitisation and Reconstruction of Financial Assets and Enforcement of Security Interest Act, 2002", "SARFAESI Act"),
    (r"I\.?\s?T\.?\s+Act", None, None),  # Information Technology Act or Income-tax Act: ambiguous, keep as written
]
_ABBR_RX = [(re.compile(a + r"(?![A-Za-z])"), c, s) for a, c, s in _ABBREVIATIONS]

# lower-case long names (no "the", no year) -> (canonical name with year, short label)
_LONG_NAMES: dict[str, tuple[str, str]] = {
    "indian penal code": ("Indian Penal Code, 1860", "IPC"),
    "code of criminal procedure": ("Code of Criminal Procedure, 1973", "CrPC"),
    "code of civil procedure": ("Code of Civil Procedure, 1908", "CPC"),
    "negotiable instruments act": ("Negotiable Instruments Act, 1881", "NI Act"),
    "indian evidence act": ("Indian Evidence Act, 1872", "Evidence Act"),
    "evidence act": ("Indian Evidence Act, 1872", "Evidence Act"),
    "indian contract act": ("Indian Contract Act, 1872", "Contract Act"),
    "transfer of property act": ("Transfer of Property Act, 1882", "TP Act"),
    "limitation act": ("Limitation Act, 1963", "Limitation Act"),
    "specific relief act": ("Specific Relief Act, 1963", "Specific Relief Act"),
    "motor vehicles act": ("Motor Vehicles Act, 1988", "MV Act"),
    "arbitration and conciliation act": ("Arbitration and Conciliation Act, 1996", "Arbitration Act"),
    "hindu marriage act": ("Hindu Marriage Act, 1955", "HM Act"),
    "protection of women from domestic violence act": ("Protection of Women from Domestic Violence Act, 2005", "DV Act"),
    "dowry prohibition act": ("Dowry Prohibition Act, 1961", "Dowry Prohibition Act"),
    "prevention of corruption act": ("Prevention of Corruption Act, 1988", "PC Act"),
    "narcotic drugs and psychotropic substances act": ("Narcotic Drugs and Psychotropic Substances Act, 1985", "NDPS Act"),
    "protection of children from sexual offences act": ("Protection of Children from Sexual Offences Act, 2012", "POCSO Act"),
    "information technology act": ("Information Technology Act, 2000", "IT Act (Information Technology)"),
    "right to information act": ("Right to Information Act, 2005", "RTI Act"),
    "industrial disputes act": ("Industrial Disputes Act, 1947", "ID Act"),
    "income tax act": ("Income-tax Act, 1961", "Income-tax Act"),
    "income-tax act": ("Income-tax Act, 1961", "Income-tax Act"),
    "representation of the people act": ("Representation of the People Act, 1951", "RP Act"),
    "bharatiya nyaya sanhita": ("Bharatiya Nyaya Sanhita, 2023", "BNS"),
    "bharatiya nagarik suraksha sanhita": ("Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS"),
    "bharatiya sakshya adhiniyam": ("Bharatiya Sakshya Adhiniyam, 2023", "BSA"),
}

_SEC = r"\d+[A-Za-z]{0,2}(?:\s?\(\s?\w{1,4}\s?\))*"
_NUMS = rf"{_SEC}(?:\s*(?:,|/|and|&|to|or)\s*{_SEC})*"
_SEC_ITEM = re.compile(_SEC)
_SECTION_RE = re.compile(rf"\b(?P<kw>Sections?|Secs?\.?|Ss\.|S\.|u/s\.?|U/s\.?|U/S\.?)\s*(?P<nums>{_NUMS})", re.I)
_ARTICLE_RE = re.compile(rf"\b(?P<kw>Articles?|Arts?\.)\s*(?P<nums>{_NUMS})", re.I)
_ORDER_RULE_RE = re.compile(r"\bOrder\s+(?P<order>[IVXLC]+|\d{1,2})\s+Rules?\s+(?P<rule>\d{1,3}[A-Za-z]?)(?:\s*\(\w+\))?", re.I)
_LINK = re.compile(r"(?:\s*,)?\s*(?:of|under|in|to|r/w|read\s+with|and|&)?\s*(?:the\s+)?(?:said\s+)?", re.I)
_LONG = re.compile(
    r"(?P<name>Code\s+of\s+(?:Criminal|Civil)\s+Procedure\b"
    r"|(?:(?:[A-Z][\w\.&'\u2019\-]*|\([A-Za-z ]+\)|of|and|the|for|on|to|in)\s+){0,10}?(?:Act|Code|Sanhita|Adhiniyam|Ordinance)\b)"
    r"(?:,?\s*(?:of\s+)?(?P<year>(?:19|20)\d{2})\b)?"
)
_CHAIN_GAP = re.compile(r"\s*(?:,|and|&|or|r/w|read\s+with|read\s+along\s+with|along\s+with|alongwith|as\s+well\s+as)?\s*")


@dataclass
class _ActHit:
    canonical: str | None
    short: str | None
    consumed: int  # characters consumed from the tail (link words + act)
    generic: bool = False  # "the Act" / "the Code"
    raw: str = ""


@dataclass
class StatuteMention:
    kind: str  # statute | constitution
    act: str | None
    short: str | None
    section: str
    normalized: str
    display: str
    start: int
    end: int
    raw: str


@dataclass
class StatuteRef:
    kind: str
    normalized: str
    display: str
    act: str | None
    section: str | None
    mentions: int
    first_char: int


@dataclass
class PrecedentRef:
    normalized: str  # normalised reporter citation
    citation: str
    case_name: str | None
    display: str
    mentions: int
    first_char: int


@dataclass
class References:
    statutes: list[StatuteRef]
    precedents: list[PrecedentRef]


def _base_section(section: str) -> str:
    m = re.match(r"\d+[A-Za-z]{0,2}", section)
    return m.group(0).upper() if m else section


def _clean_name(raw: str) -> str:
    name = re.sub(r"\s+", " ", raw).strip(" ,.")
    return re.sub(r"^(?:the)\s+", "", name, flags=re.I)


def _canonical_long(name: str, year: str | None) -> tuple[str, str]:
    cleaned = _clean_name(name)
    key = re.sub(r"\s+", " ", cleaned.lower())
    known = _LONG_NAMES.get(key)
    if known:
        return known
    full = f"{cleaned}, {year}" if year else cleaned
    return full, cleaned


def _match_act(tail: str) -> _ActHit | None:
    link = _LINK.match(tail)
    pos = link.end() if link else 0
    rest = tail[pos:]
    for rx, canonical, short in _ABBR_RX:
        m = rx.match(rest)
        if m:
            return _ActHit(canonical, short or m.group(0).strip(), pos + m.end(), raw=m.group(0))
    m = _LONG.match(rest)
    if m:
        name = _clean_name(m.group("name"))
        if name.lower() in {"act", "code", "ordinance"}:
            return _ActHit(None, None, pos + m.end(), generic=True, raw=name)
        canonical, short = _canonical_long(name, m.group("year"))
        return _ActHit(canonical, short, pos + m.end(), raw=m.group(0))
    return None


def _make_statute(section: str, act: _ActHit | None, start: int, end: int, raw: str) -> StatuteMention:
    base = _base_section(section)
    if act and (act.canonical or act.short):
        label = act.short or act.canonical or ""
        return StatuteMention("statute", act.canonical, act.short, section, f"Section {base} {label}",
                              f"Section {section} {label}", start, end, raw)
    label = act.raw.strip() if act and act.raw else "(Act not stated)"
    return StatuteMention("statute", None, None, section, f"Section {base} {label}",
                          f"Section {section} {label}", start, end, raw)


def extract_statutes(text: str) -> list[StatuteMention]:
    """Find every section / article / order-rule reference and resolve the Act it belongs to."""
    hits: list[dict] = []
    for m in _SECTION_RE.finditer(text):
        tail = text[m.end() : m.end() + 200]
        act = _match_act(tail)
        end = m.end() + (act.consumed if act else 0)
        hits.append({"start": m.start(), "sec_end": m.end(), "end": end, "secs": _SEC_ITEM.findall(m.group("nums")), "act": act})

    # "Sections 120B, 420 read with Section 34 IPC": earlier sections inherit the later act.
    for i in range(len(hits) - 2, -1, -1):
        if hits[i]["act"] is None and hits[i + 1]["act"] is not None:
            gap = text[hits[i]["sec_end"] : hits[i + 1]["start"]]
            if len(gap) < 40 and _CHAIN_GAP.fullmatch(gap):
                hits[i]["act"] = hits[i + 1]["act"]

    mentions: list[StatuteMention] = []
    last_named: _ActHit | None = None
    for h in hits:
        act: _ActHit | None = h["act"]
        if act and act.generic:
            if last_named and (act.raw.lower() != "code" or (last_named.canonical or "").endswith(("Code", "Sanhita"))):
                act = last_named
            else:
                act = None
        elif act:
            last_named = act
        raw = text[h["start"] : h["end"]][:120]
        for sec in h["secs"]:
            mentions.append(_make_statute(sec, act, h["start"], h["end"], raw))

    for m in _ARTICLE_RE.finditer(text):
        tail = text[m.end() : m.end() + 80]
        if re.match(r"\s*(?:,\s*)?(?:of|to|under)\s+(?:the\s+)?(?:Indian\s+)?Constitution", tail, re.I):
            pass
        elif re.match(r"\s*(?:,\s*)?of\s+the\s+(?!Constitution)[A-Z]", tail):
            continue  # an article of some other instrument
        for sec in _SEC_ITEM.findall(m.group("nums")):
            base = _base_section(sec)
            mentions.append(StatuteMention("constitution", "Constitution of India", "Constitution", sec,
                                           f"Article {base} Constitution", f"Article {sec}, Constitution of India",
                                           m.start(), m.end(), m.group(0)))

    for m in _ORDER_RULE_RE.finditer(text):
        tail = text[m.end() : m.end() + 60]
        act = _match_act(tail)
        if act is None or act.generic:
            act = _ActHit("Code of Civil Procedure, 1908", "CPC", 0)
        order, rule = m.group("order").upper(), m.group("rule").upper()
        short = act.short or act.canonical or "CPC"
        mentions.append(StatuteMention("statute", act.canonical, act.short, f"O.{order} R.{rule}",
                                       f"Order {order} Rule {rule} {short}", f"Order {order} Rule {rule} {short}",
                                       m.start(), m.end(), m.group(0)))
    mentions.sort(key=lambda x: x.start)
    return mentions


# --- precedents ---------------------------------------------------------------------------
_YEAR = r"(?:19|20)\d{2}"
_CITATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AIR", re.compile(rf"\bAIR\s+{_YEAR}\s+[A-Z][A-Za-z]{{1,5}}\s+\d{{1,5}}\b")),
    ("SCC OnLine", re.compile(rf"\b{_YEAR}\s+SCC\s+On[Ll]ine\s+[A-Za-z]{{1,10}}\s+\d{{1,6}}\b")),
    ("SCC", re.compile(rf"[\(\[]?{_YEAR}[\)\]]?\s*(?:\(\d{{1,2}}\)\s*|\d{{1,2}}\s+)?S\.?C\.?C\.?\s+\d{{1,5}}\b")),
    ("SCR", re.compile(rf"[\(\[]?{_YEAR}[\)\]]?\s*(?:\(\d{{1,2}}\)\s*|\d{{1,2}}\s+)?S\.?C\.?R\.?\s+\d{{1,5}}\b")),
    ("SCALE", re.compile(rf"[\(\[]?{_YEAR}[\)\]]?\s*(?:\(\d{{1,2}}\)\s*|\d{{1,2}}\s+)?SCALE\s+\d{{1,4}}\b")),
    ("ILR", re.compile(rf"\bILR\s+{_YEAR}\s+[A-Za-z]{{2,6}}\s+\d{{1,5}}\b")),
    ("Cri LJ", re.compile(rf"\b{_YEAR}\s+Cri\.?\s*L\.?\s*J\.?\s+\d{{1,5}}\b")),
    ("MANU", re.compile(rf"\bMANU/[A-Z]{{2,5}}/\d{{3,5}}/{_YEAR}\b")),
    ("INSC", re.compile(r"\b20\d{2}\s+INSC\s+\d{1,5}\b")),
    ("Neutral", re.compile(r"\b20\d{2}:[A-Z]{2,6}(?:-[A-Z]{1,3})?:\d{1,6}\b")),
]
_NAME_TOKEN = r"[A-Z][\w\.&'\u2019/\-]*"
_CASE_NAME = re.compile(
    rf"(?P<a>{_NAME_TOKEN}(?:\s+(?:{_NAME_TOKEN}|of|and|the|for|M/s\.?|\(\w+\)|[a-z]{{1,3}}\.?)){{0,8}})"
    rf"\s+(?:v\.?|vs\.?|versus)\s+"
    rf"(?P<b>{_NAME_TOKEN}(?:\s+(?:{_NAME_TOKEN}|of|and|the|for|Ors\.?|Anr\.?|\(\w+\)|[a-z]{{1,3}}\.?)){{0,9}})"
    rf"[\s,\(\[]*$"
)
_LEADING_STOP = {"in", "see", "also", "vide", "reliance", "relying", "following", "held", "as", "on", "per", "and",
                 "but", "thus", "hence", "cf", "citing", "referring", "this", "that", "it", "court", "of", "case"}


def normalize_citation(citation: str) -> str:
    c = citation.upper()
    c = re.sub(r"[\[\]\(\),\.]", " ", c)
    return re.sub(r"\s+", " ", c).strip()


def _case_name_before(text: str, start: int) -> str | None:
    window = text[max(0, start - 220) : start]
    best = None
    for m in _CASE_NAME.finditer(window):
        best = m
        break
    if not best:
        return None
    a_tokens = best.group("a").split()
    while len(a_tokens) > 1 and a_tokens[0].lower().strip(".,") in _LEADING_STOP:
        a_tokens.pop(0)
    name = f"{' '.join(a_tokens)} v. {best.group('b').strip()}"
    return re.sub(r"\s+", " ", name).strip(" ,.")


def extract_precedents(text: str) -> list[tuple[str, str | None, int]]:
    """Return (citation, case_name, position) for each reporter citation found."""
    found: dict[int, tuple[str, str | None, int]] = {}
    for _label, rx in _CITATION_PATTERNS:
        for m in rx.finditer(text):
            # skip overlaps with an already accepted (longer/earlier-listed) citation
            if any(abs(m.start() - s) < 4 for s in found):
                continue
            found[m.start()] = (m.group(0).strip(), _case_name_before(text, m.start()), m.start())
    return [found[k] for k in sorted(found)]


def spacy_law_entities(text: str) -> list[str]:
    """Optional: LAW entities from spaCy (requires `pip install spacy` and en_core_web_sm)."""
    try:
        import spacy

        nlp = spacy.load("en_core_web_sm", disable=["tagger", "parser", "lemmatizer"])
    except Exception:
        return []
    nlp.max_length = max(nlp.max_length, len(text) + 1000)
    return sorted({e.text.strip() for e in nlp(text).ents if e.label_ == "LAW" and len(e.text) > 3})


def extract_references(text: str, *, use_spacy: bool = False) -> References:
    stat_groups: dict[str, StatuteRef] = {}
    for m in extract_statutes(text):
        ref = stat_groups.get(m.normalized)
        if ref:
            ref.mentions += 1
        else:
            stat_groups[m.normalized] = StatuteRef(m.kind, m.normalized, m.display, m.act, m.section, 1, m.start)
    if use_spacy:
        for ent in spacy_law_entities(text):
            key = f"Law: {ent}"
            if key not in stat_groups and not any(ent.lower() in r.display.lower() for r in stat_groups.values()):
                stat_groups[key] = StatuteRef("statute", key, ent, ent, None, text.count(ent), text.find(ent))

    prec_groups: dict[str, PrecedentRef] = {}
    for citation, name, pos in extract_precedents(text):
        norm = normalize_citation(citation)
        ref = prec_groups.get(norm)
        if ref:
            ref.mentions += 1
            if not ref.case_name and name:
                ref.case_name = name
                ref.display = f"{name}, {citation}"
        else:
            prec_groups[norm] = PrecedentRef(norm, citation, name, f"{name}, {citation}" if name else citation, 1, pos)
    return References(sorted(stat_groups.values(), key=lambda r: r.first_char), sorted(prec_groups.values(), key=lambda r: r.first_char))

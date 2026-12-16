"""Cited statutes / precedents of a judgment, linked to other judgments in the repository."""
from __future__ import annotations

import re

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Judgment, LegalReference

_NOISE = {"v", "vs", "versus", "and", "the", "of", "ors", "anr", "m", "s", "others", "another"}


def _name_tokens(name: str) -> set[str]:
    return {t for t in re.sub(r"[^a-z0-9 ]", " ", name.lower()).split() if t not in _NOISE}


def find_linked_judgment(db: Session, ref: LegalReference) -> Judgment | None:
    """Match a cited precedent to an ingested judgment by reporter citation, then by case name."""
    if ref.normalized:
        hit = db.scalar(select(Judgment).where(Judgment.citation_norm == ref.normalized, Judgment.status == "indexed"))
        if hit:
            return hit
    if ref.case_name and " v. " in ref.case_name:
        want = _name_tokens(ref.case_name)
        first = max(_name_tokens(ref.case_name.split(" v. ")[0]) or {""}, key=len)
        if len(first) >= 4 and want:
            for cand in db.scalars(select(Judgment).where(Judgment.title.ilike(f"%{first}%"), Judgment.status == "indexed").limit(50)):
                have = _name_tokens(cand.title or "")
                if have and len(want & have) / len(want | have) >= 0.8:
                    return cand
    return None


def build_reference_view(db: Session, judgment: Judgment) -> dict:
    refs = db.scalars(
        select(LegalReference)
        .where(LegalReference.judgment_id == judgment.id)
        .order_by(LegalReference.mentions.desc(), LegalReference.first_char)
    ).all()
    statutes, precedents = [], []
    for r in refs:
        if r.kind == "precedent":
            linked = find_linked_judgment(db, r)
            precedents.append(
                {"display": r.display, "case_name": r.case_name, "citation": r.citation, "mentions": r.mentions,
                 "first_char": r.first_char,
                 "linked_judgment": {"id": linked.id, "title": linked.title, "court": linked.court} if linked and linked.id != judgment.id else None}
            )
        else:
            others = db.execute(
                select(Judgment.id, Judgment.title, Judgment.court)
                .join(LegalReference, LegalReference.judgment_id == Judgment.id)
                .where(LegalReference.normalized == r.normalized, Judgment.id != judgment.id, Judgment.status == "indexed")
                .limit(5)
            ).all()
            total = db.scalar(
                select(func.count(func.distinct(LegalReference.judgment_id))).where(
                    LegalReference.normalized == r.normalized, LegalReference.judgment_id != judgment.id
                )
            ) or 0
            statutes.append(
                {"display": r.display, "normalized": r.normalized, "kind": r.kind, "act": r.act, "section": r.section,
                 "mentions": r.mentions, "first_char": r.first_char, "other_judgments_count": int(total),
                 "other_judgments": [{"id": i, "title": t, "court": c} for i, t, c in others]}
            )
    return {"statutes": statutes, "precedents": precedents}

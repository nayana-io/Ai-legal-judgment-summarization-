"""Shared API dependencies and helpers."""
from __future__ import annotations

from fastapi import Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.models import Judgment
from app.db.session import get_db


def get_indexed_judgment(judgment_id: int, db: Session = Depends(get_db)) -> Judgment:
    j = db.get(Judgment, judgment_id)
    if j is None:
        raise HTTPException(404, f"Judgment {judgment_id} not found")
    if j.status != "indexed":
        raise HTTPException(409, f"Judgment {judgment_id} is not ready (status: {j.status}{': ' + j.error if j.error else ''})")
    return j

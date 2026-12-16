from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.config import LANGUAGES
from app.db.models import Judgment
from app.db.session import get_db
from app.schemas.api import CitationOut, PredictIn, PredictOut, QAIn, QAOut, RetrievedOut
from app.services.qa import answer_question
from app.services.registry import get_embedder, get_llm, get_predictor, get_translator, get_vector_store

router = APIRouter(prefix="/api", tags=["qa"])


def _ready(db: Session, judgment_id: int) -> Judgment:
    j = db.get(Judgment, judgment_id)
    if j is None:
        raise HTTPException(404, "Judgment not found")
    if j.status != "indexed":
        raise HTTPException(409, f"Judgment is not ready (status: {j.status})")
    return j


@router.post("/qa", response_model=QAOut)
def ask(body: QAIn, db: Session = Depends(get_db)):
    """Answer a question about one judgment; every answer cites exact passages or says 'Not found in the judgment'."""
    if body.language not in LANGUAGES:
        raise HTTPException(422, f"Unsupported language '{body.language}'")
    j = _ready(db, body.judgment_id)
    res = answer_question(db, j, body.question, top_k=body.top_k, embedder=get_embedder(), store=get_vector_store(), llm=get_llm())
    answer = res.answer
    if body.language != "en" and res.found:
        translator = get_translator()
        if translator is None:
            raise HTTPException(501, "No translation backend is configured for this deployment")
        answer = translator.translate([answer], body.language)[0]  # quotes stay in the original language
    return QAOut(
        found=res.found, answer=answer, mode=res.mode,
        citations=[CitationOut(**c.__dict__) for c in res.citations],
        retrieved=[RetrievedOut(**r.__dict__) for r in res.retrieved],
    )


@router.post("/predict", response_model=PredictOut)
def predict(body: PredictIn, db: Session = Depends(get_db)):
    """Optional, experimental outcome prediction (allowed / dismissed) with an explanation."""
    j = _ready(db, body.judgment_id)
    predictor = get_predictor()
    if predictor is None:
        return PredictOut(available=False, reason="Outcome prediction is not enabled. Fine-tune a model with ml/finetune_outcome.py and set PREDICTOR_ENABLED / PREDICTOR_MODEL_PATH.")
    return PredictOut(available=True, prediction=predictor.predict(j.full_text or "", blind=body.blind))

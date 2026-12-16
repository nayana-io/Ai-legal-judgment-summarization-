from __future__ import annotations

from fastapi import APIRouter

from app.core.config import DISCLAIMER, LANGUAGES, get_settings
from app.services.registry import get_embedder, get_llm, get_predictor, get_translator

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "disclaimer": DISCLAIMER}


@router.get("/api/config")
def config() -> dict:
    """What this deployment can do (the UI uses it to enable or hide features)."""
    s = get_settings()
    embedder = get_embedder()
    try:
        llm = get_llm()
        llm_info = {"provider": llm.name, "model": llm.model} if llm else {"provider": "none", "model": None}
    except RuntimeError as exc:
        llm_info = {"provider": s.llm_provider, "model": s.llm_model, "error": str(exc)}
    try:
        translator = get_translator()
        translation = translator.name if translator else None
    except RuntimeError:
        translation = None
    return {
        "app": s.app_name,
        "llm": llm_info,
        "embedding": {"kind": embedder.kind, "model": embedder.name, "semantic": embedder.kind != "hashing"},
        "vector_backend": s.vector_backend,
        "translation_backend": translation,
        "languages": [{"code": c, "name": v["name"]} for c, v in LANGUAGES.items()],
        "prediction_enabled": get_predictor() is not None,
        "ingest_mode": s.ingest_mode,
        "sample_loader": s.enable_sample_loader,
        "disclaimer": DISCLAIMER,
    }

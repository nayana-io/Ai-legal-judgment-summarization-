"""Process-wide singletons (models are loaded lazily and cached)."""
from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.db.session import get_engine


@lru_cache
def get_embedder():
    from app.services.embeddings import build_embedder

    return build_embedder(get_settings())


@lru_cache
def get_vector_store():
    from app.services.vector_store import build_vector_store

    return build_vector_store(get_settings(), get_embedder(), get_engine())


@lru_cache
def get_llm():
    from app.llm.providers import build_llm

    return build_llm(get_settings())


@lru_cache
def get_translator():
    from app.services.translator import build_translator

    return build_translator(get_settings(), get_llm())


@lru_cache
def get_predictor():
    from app.services.predictor import build_predictor

    return build_predictor(get_settings())


@lru_cache
def get_reranker():
    from app.services.retriever import build_reranker

    return build_reranker(get_settings())


def reset_services() -> None:
    """Clear every cache (used by tests and after configuration changes)."""
    for fn in (get_embedder, get_vector_store, get_llm, get_translator, get_predictor, get_reranker, get_settings, get_engine):
        fn.cache_clear()

"""Application configuration, loaded from environment variables or a .env file."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DISCLAIMER = (
    "For informational purposes only. This is not legal advice. "
    "Outputs are machine-generated and can be incomplete or wrong; "
    "read the original judgment and consult a qualified lawyer before relying on them."
)

# Languages offered for translation. `indictrans` holds the FLORES-200 code used by IndicTrans2.
LANGUAGES: dict[str, dict[str, str]] = {
    "en": {"name": "English", "indictrans": "eng_Latn", "tesseract": "eng"},
    "hi": {"name": "Hindi", "indictrans": "hin_Deva", "tesseract": "hin"},
    "kn": {"name": "Kannada", "indictrans": "kan_Knda", "tesseract": "kan"},
    "ta": {"name": "Tamil", "indictrans": "tam_Taml", "tesseract": "tam"},
    "te": {"name": "Telugu", "indictrans": "tel_Telu", "tesseract": "tel"},
    "mr": {"name": "Marathi", "indictrans": "mar_Deva", "tesseract": "mar"},
    "bn": {"name": "Bengali", "indictrans": "ben_Beng", "tesseract": "ben"},
    "gu": {"name": "Gujarati", "indictrans": "guj_Gujr", "tesseract": "guj"},
    "ml": {"name": "Malayalam", "indictrans": "mal_Mlym", "tesseract": "mal"},
    "pa": {"name": "Punjabi", "indictrans": "pan_Guru", "tesseract": "pan"},
}

_BACKEND_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DATA_ROOT = _BACKEND_ROOT / "data" if (_BACKEND_ROOT / "data" / "sample").is_dir() else _REPO_ROOT / "data"
_ON_VERCEL = bool(os.environ.get("VERCEL"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "NyayaSaar"
    environment: str = "dev"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000"
    rate_limit_per_minute: int = 120  # per client IP for expensive POST endpoints; 0 disables

    # --- storage -----------------------------------------------------------------
    database_url: str = (
        "sqlite:////tmp/nyayasaar/nyayasaar.db" if _ON_VERCEL else "sqlite:///./var/nyayasaar.db"
    )
    data_dir: Path = Path("/tmp/nyayasaar") if _ON_VERCEL else Path("./var")  # uploads, vector files, reports
    sample_dir: Path = _DATA_ROOT / "sample"
    eval_dir: Path = _DATA_ROOT / "eval"
    auto_create_tables: bool = True
    enable_sample_loader: bool = True

    # --- ingestion ---------------------------------------------------------------
    ingest_mode: str = "sync" if _ON_VERCEL else "inline"  # inline (BackgroundTasks) | sync | worker (python -m app.worker)
    max_upload_mb: int = 50
    ocr_enabled: bool = True
    ocr_lang: str = "eng"  # e.g. "eng+hin" if the language packs are installed
    ocr_min_chars: int = 40  # pages with less text than this are sent to OCR
    chunk_max_tokens: int = 450  # keep below the 512-token limit of most encoders
    chunk_overlap_tokens: int = 50

    # --- embeddings / vector store -------------------------------------------------
    embedding_backend: str = "auto"  # auto | sentence-transformers | hashing
    embedding_model: str = "intfloat/multilingual-e5-base"
    embedding_device: str | None = None
    embedding_batch_size: int = 32
    vector_backend: str = "auto"  # auto | numpy | faiss | pgvector
    reranker_model: str = ""  # e.g. BAAI/bge-reranker-base; empty disables

    # --- LLM ---------------------------------------------------------------------
    llm_provider: str = "none"  # none | anthropic | openai | ollama
    llm_model: str = ""
    llm_api_key: str = ""
    llm_base_url: str = ""
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2500
    llm_timeout_s: int = 180
    llm_num_ctx: int = 8192  # Ollama context window
    summary_window_words: int = 2500  # words of judgment text per map step
    summary_max_retries: int = 2

    # --- translation -------------------------------------------------------------
    translation_backend: str = "auto"  # auto | indictrans2 | llm | none
    indictrans_model: str = "ai4bharat/indictrans2-en-indic-dist-200M"

    # --- outcome prediction (optional) -------------------------------------------
    predictor_enabled: bool = False
    predictor_model_path: str = ""  # fine-tuned InLegalBERT checkpoint directory
    predictor_max_windows: int = 4

    # --- evaluation ----------------------------------------------------------------
    bertscore_model: str = "distilbert-base-uncased"
    hallucination_nli_model: str = ""  # e.g. cross-encoder/nli-deberta-v3-base

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_database_url(cls, value: str) -> str:
        if isinstance(value, str):
            if value.startswith("postgres://"):
                return "postgresql+psycopg://" + value[len("postgres://") :]
            if value.startswith("postgresql://"):
                return "postgresql+psycopg://" + value[len("postgresql://") :]
        return value

    # --- derived -------------------------------------------------------------------
    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def vectors_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    @property
    def cors_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        for env_key in ("VERCEL_URL", "VERCEL_BRANCH_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
            host = os.environ.get(env_key, "").strip()
            if host:
                origin = host if host.startswith(("http://", "https://")) else f"https://{host}"
                if origin not in origins:
                    origins.append(origin)
        return origins


@lru_cache
def get_settings() -> Settings:
    return Settings()

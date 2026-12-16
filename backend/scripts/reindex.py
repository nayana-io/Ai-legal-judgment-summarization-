"""Re-embed every chunk with the configured embedding model (run after changing EMBEDDING_MODEL)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.logging import setup_logging  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.services.ingestion import reindex_all  # noqa: E402

if __name__ == "__main__":
    setup_logging(get_settings().log_level)
    print(f"Re-embedded {reindex_all()} chunks")

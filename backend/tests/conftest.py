import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.llm.base import LLMProvider  # noqa: E402


class ScriptedLLM(LLMProvider):
    """Test double: returns scripted replies (strings or callables) and records prompts."""

    name = "fake"
    model = "fake-1"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, system, prompt, **kw):
        self.prompts.append(prompt)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return r(prompt) if callable(r) else r


def make_chunks(texts, section=None):
    return [
        SimpleNamespace(id=i + 1, chunk_index=i, text=t, n_words=len(t.split()), page_start=1, page_end=1,
                        section=section, char_start=0, char_end=len(t))
        for i, t in enumerate(texts)
    ]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "var"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("VECTOR_BACKEND", "numpy")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("TRANSLATION_BACKEND", "none")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("INGEST_MODE", "inline")
    from app.services.registry import reset_services

    reset_services()
    yield tmp_path
    reset_services()


@pytest.fixture()
def client(env):
    from app.main import create_app

    with TestClient(create_app()) as c:
        yield c

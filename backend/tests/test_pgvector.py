"""PostgreSQL + pgvector tests. Skipped unless TEST_PG_URL is set, for example:

    TEST_PG_URL=postgresql+psycopg://nyayasaar:nyayasaar@localhost:5432/nyayasaar_test pytest tests/test_pgvector.py
"""
import os

import pytest

PG_URL = os.environ.get("TEST_PG_URL")
pytestmark = pytest.mark.skipif(not PG_URL, reason="TEST_PG_URL not set")

DOCS = [
    "dishonour of cheque under section 138 negotiable instruments act",
    "anticipatory bail under section 438 criminal procedure",
    "motor accident compensation claim tribunal multiplier",
    "cheque bounced insufficient funds statutory notice",
]


def test_pgvector_store_contract():
    from sqlalchemy import create_engine, text

    from app.services.embeddings import HashingEmbedder
    from app.services.vector_store import PgVectorStore

    engine = create_engine(PG_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS chunk_vectors_test"))
    emb = HashingEmbedder(256)
    v = emb.embed_documents(DOCS)
    s = PgVectorStore(engine, "chunk_vectors_test", 256)
    s.upsert([1, 2], 10, v[:2])
    s.upsert([3, 4], 20, v[2:])
    q = emb.embed_query("cheque dishonoured insufficient funds notice")
    top = s.search(q, 3)
    assert top[0][0] == 4 and top[0][1] == 20 and 0.4 < top[0][2] < 0.6
    assert {h[1] for h in s.search(q, 5, judgment_ids={10})} == {10}
    assert s.search(q, 5, judgment_ids=set()) == []
    assert all(h[1] != 20 for h in s.search(q, 5, exclude_judgment_id=20))
    assert s.get_judgment_vectors(20).shape == (2, 256)
    s.upsert([4], 20, v[3:4])
    assert s.count() == 4
    s.delete_judgment(10)
    assert s.count() == 2
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE chunk_vectors_test"))


def test_full_app_on_postgres(tmp_path, monkeypatch):
    """Alembic-free smoke test: ingest samples into PostgreSQL, search via pgvector, claim jobs with SKIP LOCKED."""
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine, text

    engine = create_engine(PG_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
    monkeypatch.setenv("DATABASE_URL", PG_URL)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    from app.services.registry import reset_services

    reset_services()
    from app.main import create_app

    with TestClient(create_app()) as c:
        assert c.post("/api/judgments/load-samples").status_code == 200
        items = c.get("/api/judgments?limit=100").json()["items"]
        assert len(items) == 15 and all(i["status"] == "indexed" for i in items), [i["error"] for i in items if i["error"]]
        r = c.post("/api/search", json={"query": "dishonour of cheque for insufficient funds and statutory notice", "k": 3}).json()
        assert all(h["judgment"]["source_id"].startswith("cheque_") for h in r["results"])
        r = c.post("/api/search", json={"query": "cheque", "k": 5, "filters": {"statute": "Section 138 NI Act"}}).json()
        assert {h["judgment"]["source_id"] for h in r["results"]} == {"cheque_01", "cheque_02", "cheque_03"}
        sim = c.post("/api/search/similar", json={"judgment_id": items[0]["id"], "k": 2}).json()
        assert len(sim["results"]) == 2
        assert c.delete(f"/api/judgments/{items[0]['id']}").status_code == 204
    reset_services()

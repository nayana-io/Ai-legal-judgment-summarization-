import importlib.util
import json
import re
import sys

import pytest
from conftest import ScriptedLLM

EXPECTED = {"01": "dismissed", "02": "allowed", "03": "partly_allowed"}
TOPICS = ["cheque", "bail", "service", "tenancy", "motor"]


@pytest.fixture()
def loaded(client):
    r = client.post("/api/judgments/load-samples")
    assert r.status_code == 200, r.text
    items = client.get("/api/judgments?limit=100").json()["items"]
    return {i["source_id"]: i for i in items}


def test_samples_ingest_end_to_end(loaded):
    assert len(loaded) == 15
    bad = {k: (v["status"], v["error"]) for k, v in loaded.items() if v["status"] != "indexed"}
    assert not bad, bad
    pdfs = [k for k, v in loaded.items() if v["filename"].endswith(".pdf")]
    assert sorted(pdfs) == ["bail_02", "cheque_01", "motor_03"]
    j = loaded["cheque_02"]
    assert j["court"] and j["case_number"] and j["decision_date"] and j["petitioner"] and j["num_chunks"] >= 2


def test_pdf_pipeline_removes_running_headers(client, loaded):
    doc = client.get(f"/api/judgments/{loaded['cheque_01']['id']}/document").json()
    assert "SYNTHETIC SAMPLE - NOT A REAL JUDGMENT" not in doc["text"].replace("[SYNTHETIC SAMPLE FOR SOFTWARE TESTING - NOT A REAL JUDGMENT]", "")
    assert "Page 1 of" not in doc["text"] and len(doc["page_offsets"]) >= 2
    for c in doc["chunks"]:
        assert doc["text"][c["char_start"] : c["char_end"]].strip()


def test_every_sample_gets_the_right_verdict_without_an_llm(client, loaded):
    for sid, j in loaded.items():
        r = client.post("/api/summarize", json={"judgment_id": j["id"]})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["generator"] == "extractive-heuristic" and body["disclaimer"]
        assert body["summary"]["verdict"]["outcome"] == EXPECTED[sid.split("_")[1]], sid
        assert body["summary"]["facts"] and body["summary"]["legal_issues"]
        refs = body["chunk_refs"]
        for item in body["summary"]["facts"]:
            assert all(str(s) in refs for s in item["sources"])


def test_summary_is_cached_and_forceable(client, loaded):
    jid = loaded["bail_01"]["id"]
    assert client.post("/api/summarize", json={"judgment_id": jid}).json()["cached"] is False
    assert client.post("/api/summarize", json={"judgment_id": jid}).json()["cached"] is True
    assert client.post("/api/summarize", json={"judgment_id": jid, "force": True}).json()["cached"] is False
    simple = client.post("/api/summarize", json={"judgment_id": jid, "mode": "simple"}).json()
    assert simple["mode"] == "simple" and simple["summary"]["glossary"] and "not simplified" in simple["summary"]["notice"]


def test_translation_unavailable_is_a_clear_501(client, loaded):
    r = client.post("/api/summarize", json={"judgment_id": loaded["bail_01"]["id"], "language": "hi"})
    assert r.status_code == 501 and "translation" in r.json()["detail"].lower()
    assert client.post("/api/summarize", json={"judgment_id": loaded["bail_01"]["id"], "language": "xx"}).status_code == 422


def test_semantic_search_ranks_the_right_topic(client, loaded):
    r = client.post("/api/search", json={"query": "dishonour of cheque for insufficient funds and statutory notice", "k": 3})
    top = [h["judgment"]["source_id"] for h in r.json()["results"]]
    assert all(s.startswith("cheque_") for s in top), top
    hit = r.json()["results"][0]
    assert hit["snippets"] and hit["score"] > 0
    r = client.post("/api/search", json={"query": "landlord eviction of tenant for bona fide requirement", "k": 3})
    assert all(h["judgment"]["source_id"].startswith("tenancy_") for h in r.json()["results"])


def test_search_filters_and_statute_boost(client, loaded):
    r = client.post("/api/search", json={"query": "complaint of dishonoured cheque", "k": 10, "filters": {"statute": "Section 138 NI Act"}})
    ids = {h["judgment"]["source_id"] for h in r.json()["results"]}
    assert ids == {"cheque_01", "cheque_02", "cheque_03"}
    r = client.post("/api/search", json={"query": "Section 438 anticipatory bail petition", "k": 5})
    top = r.json()["results"][0]
    assert top["judgment"]["source_id"].startswith("bail_")
    r = client.post("/api/search", json={"query": "anything about the law", "k": 5, "filters": {"year_from": 2100}})
    assert r.json()["results"] == []


def test_similar_cases_exclude_self_and_match_topic(client, loaded):
    r = client.post("/api/search/similar", json={"judgment_id": loaded["motor_01"]["id"], "k": 2})
    got = [h["judgment"]["source_id"] for h in r.json()["results"]]
    assert sorted(got) == ["motor_02", "motor_03"]


def test_search_by_uploaded_case_is_not_stored(client, loaded):
    text = (client.get(f"/api/judgments/{loaded['tenancy_02']['id']}/document").json()["text"]).encode()
    before = client.get("/api/judgments").json()["total"]
    r = client.post("/api/search/upload", files={"file": ("query_case.txt", text, "text/plain")}, data={"k": "3"})
    assert r.status_code == 200 and r.json()["mode"] == "upload"
    assert all(h["judgment"]["source_id"].startswith("tenancy_") for h in r.json()["results"])
    assert client.get("/api/judgments").json()["total"] == before


def test_statute_and_precedent_extraction_with_links(client, loaded):
    r = client.get(f"/api/judgments/{loaded['cheque_01']['id']}/extract")
    body = r.json()
    names = {s["display"]: s for s in body["statutes"]}
    assert any("138" in d and "NI Act" in d for d in names)
    s138 = next(s for d, s in names.items() if "138" in d)
    assert s138["other_judgments_count"] == 2 and len(s138["other_judgments"]) == 2
    assert any(p["case_name"] == "Rangappa v. Sri Mohan" for p in body["precedents"])


def test_qa_extractive_is_grounded_and_refuses(client, loaded):
    jid = loaded["service_02"]["id"]
    doc = client.get(f"/api/judgments/{jid}/document").json()["text"]
    r = client.post("/api/qa", json={"judgment_id": jid, "question": "What was the final order of the court?"}).json()
    assert r["found"] and r["mode"] == "extractive" and "allowed" in r["answer"].lower()
    for c in r["citations"]:
        assert doc[c["char_start"] : c["char_end"]] == c["quote"] and c["verified"]
    r = client.post("/api/qa", json={"judgment_id": jid, "question": "What is the capital of France?"}).json()
    assert r["found"] is False and r["answer"] == "Not found in the judgment" and r["citations"] == []


def test_qa_with_llm_verifies_citations(client, loaded, monkeypatch):
    jid = loaded["bail_03"]["id"]
    doc = client.get(f"/api/judgments/{jid}/document").json()["text"]
    quote = "Bail is granted subject to the petitioner depositing"
    assert quote in doc

    def good(prompt):
        idx = int(re.findall(r"\[C(\d+)\]", prompt)[0])
        return json.dumps({"found": True, "answer": "Bail was granted on conditions.", "citations": [{"chunk": idx, "quote": quote}]})

    import app.api.routes.qa as qa_routes

    monkeypatch.setattr(qa_routes, "get_llm", lambda: ScriptedLLM([good]))
    body = client.post("/api/qa", json={"judgment_id": jid, "question": "What conditions were imposed for bail?", "top_k": 12}).json()
    # the chunk cited by the (scripted) model is the top-ranked one; the quote only verifies if it is really in that chunk
    if body["found"]:
        c = body["citations"][0]
        assert doc[c["char_start"] : c["char_end"]] == c["quote"]
    fabricated = lambda p: json.dumps({"found": True, "answer": "The court awarded a billion rupees.", "citations": [{"chunk": int(re.findall(r"\[C(\d+)\]", p)[0]), "quote": "the court awarded a billion rupees to everyone"}]})
    monkeypatch.setattr(qa_routes, "get_llm", lambda: ScriptedLLM([fabricated]))
    body = client.post("/api/qa", json={"judgment_id": jid, "question": "How much was awarded?"}).json()
    assert body["found"] is False and body["answer"] == "Not found in the judgment"


def test_llm_summary_pipeline_over_api(client, loaded, monkeypatch):
    def reply(prompt):
        if "plain language" in prompt:
            data = json.loads(prompt.split("SUMMARY\n", 1)[1].split("\n\nReturn JSON", 1)[0])
            data["overview"] = "Simple: " + data["overview"]
            data["glossary"] = [{"term": "appeal", "meaning": "A request to a higher court."}]
            return json.dumps(data)
        ids = [int(x) for x in re.findall(r"\[C(\d+)\]", prompt)]
        return json.dumps({"overview": "The court decided the matter.", "facts": [{"text": "A fact.", "sources": ids[:1]}],
                           "reasoning": [{"text": "A reason.", "sources": ids[-2:]}],
                           "verdict": {"outcome": "dismissed", "text": "Dismissed.", "sources": ids[-1:]}})

    import app.api.routes.summarize as sr

    llm = ScriptedLLM([reply])
    monkeypatch.setattr(sr, "get_llm", lambda: llm)
    monkeypatch.setattr(sr, "get_translator", lambda: type("T", (), {"name": "fake", "translate": lambda self, t, g: [f"[{g}] {x}" for x in t]})())
    jid = loaded["service_01"]["id"]
    pro = client.post("/api/summarize", json={"judgment_id": jid}).json()
    assert pro["generator"] == "llm" and pro["model"] == "fake-1" and pro["summary"]["facts"][0]["sources"]
    simple = client.post("/api/summarize", json={"judgment_id": jid, "mode": "simple"}).json()
    assert simple["summary"]["overview"].startswith("Simple:") and simple["summary"]["glossary"][0]["term"] == "appeal"
    hi = client.post("/api/summarize", json={"judgment_id": jid, "language": "hi"}).json()
    assert hi["summary"]["overview"].startswith("[hi]") and hi["language"] == "hi"
    assert hi["summary"]["verdict"]["outcome"] == "dismissed"


def test_upload_validation_and_dedupe(client):
    assert client.post("/api/judgments/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 415
    assert client.post("/api/judgments/upload", files={"file": ("x.pdf", b"not really a pdf", "application/pdf")}).status_code == 400
    assert client.post("/api/judgments/upload", files={"file": ("x.txt", b"", "text/plain")}).status_code == 400
    body = ("IN THE HIGH COURT OF KARNATAKA\n\nFACTS\n\n1. The appellant filed an appeal about a long running dispute over a boundary wall. " * 4).encode()
    a = client.post("/api/judgments/upload", files={"file": ("one.txt", body, "text/plain")}).json()
    b = client.post("/api/judgments/upload", files={"file": ("copy.txt", body, "text/plain")}).json()
    assert a["created"] is True and b["created"] is False and a["judgment"]["id"] == b["judgment"]["id"]
    assert client.get(f"/api/judgments/{a['judgment']['id']}").json()["status"] == "indexed"


def test_failed_ingestion_is_reported(client):
    r = client.post("/api/judgments/upload", files={"file": ("tiny.txt", b"too short to be a judgment", "text/plain")})
    jid = r.json()["judgment"]["id"]
    j = client.get(f"/api/judgments/{jid}").json()
    assert j["status"] == "failed" and "No extractable text" in j["error"]
    assert client.post("/api/summarize", json={"judgment_id": jid}).status_code == 409


def test_delete_removes_judgment_and_vectors(client, loaded):
    jid = loaded["cheque_03"]["id"]
    assert client.delete(f"/api/judgments/{jid}").status_code == 204
    assert client.get(f"/api/judgments/{jid}").status_code == 404
    r = client.post("/api/search", json={"query": "dishonour of cheque statutory notice", "k": 10})
    assert "cheque_03" not in [h["judgment"]["source_id"] for h in r.json()["results"]]


def test_predict_is_disabled_by_default_and_config_reports_it(client, loaded):
    r = client.post("/api/predict", json={"judgment_id": loaded["cheque_01"]["id"]}).json()
    assert r["available"] is False and "finetune_outcome" in r["reason"]
    cfg = client.get("/api/config").json()
    assert cfg["prediction_enabled"] is False and cfg["embedding"]["semantic"] is False and cfg["llm"]["provider"] == "none"
    assert {"code": "kn", "name": "Kannada"} in cfg["languages"]


def test_disclaimer_everywhere(client, loaded):
    assert client.get("/health").json()["disclaimer"]
    r = client.get("/api/judgments")
    assert r.json()["disclaimer"] and "not legal advice" in r.headers["x-disclaimer"]
    assert "not legal advice" in client.get("/api/config").json()["disclaimer"]


def test_evaluation_run_produces_report(client, loaded):
    r = client.post("/api/eval/run", json={"bertscore": False})
    assert r.status_code == 202
    run = client.get(f"/api/eval/runs/{r.json()['id']}").json()
    assert run["status"] == "done", run
    m = run["metrics"]
    assert m["summarization"]["n"] == 15 and m["summarization"]["rouge"]["rougeL"]["f1"] > 0.05
    assert m["retrieval"]["n_queries"] == 9 and m["retrieval"]["mean"]["precision@3"] > 0.6 and m["retrieval"]["mean"]["mrr"] > 0.8
    assert 0.0 <= m["hallucination"]["supported_ratio"] <= 1.0 and m["hallucination"]["sentences"] > 20
    md = client.get(f"/api/eval/runs/{run['id']}/report").text
    assert "Retrieval relevance" in md and "Hallucination check" in md and "not legal advice" in md
    if importlib.util.find_spec("matplotlib"):
        assert "retrieval.png" in run["charts"] and client.get(f"/api/eval/runs/{run['id']}/charts/retrieval.png").status_code == 200


def test_worker_mode_leaves_jobs_queued_until_worker_runs(env, monkeypatch):
    monkeypatch.setenv("INGEST_MODE", "worker")
    from app.services.registry import reset_services

    reset_services()
    from fastapi.testclient import TestClient

    from app.main import create_app

    body = ("IN THE HIGH COURT OF KARNATAKA\n\nFACTS\n\n1. The appellant filed an appeal about a long running dispute over a boundary wall. " * 4).encode()
    with TestClient(create_app()) as c:
        jid = c.post("/api/judgments/upload", files={"file": ("w.txt", body, "text/plain")}).json()["judgment"]["id"]
        assert c.get(f"/api/judgments/{jid}").json()["status"] == "queued"
        import app.worker as worker

        monkeypatch.setattr(sys, "argv", ["worker", "--once"])
        worker.main()
        assert c.get(f"/api/judgments/{jid}").json()["status"] == "indexed"


def test_summary_items_carry_sentence_level_evidence(client, loaded):
    jid = loaded["cheque_02"]["id"]
    doc = client.get(f"/api/judgments/{jid}/document").json()["text"]
    body = client.post("/api/summarize", json={"judgment_id": jid}).json()
    checked = 0
    for item in body["summary"]["facts"] + body["summary"]["reasoning"]:
        assert item["evidence"], item
        ev = item["evidence"][0]
        passage = re.sub(r"\s+", " ", doc[ev["start"] : ev["end"]])
        assert item["text"][:40] in passage  # extractive items point at exactly their own sentence
        assert ev["chunk"] in item["sources"] and len(passage) < 600  # a sentence, not the whole chunk
        checked += 1
    assert checked >= 4
    assert not re.match(r"^\d+\.", body["summary"]["facts"][0]["text"])  # paragraph numbers are stripped
    assert body["summary"]["verdict"]["evidence"]

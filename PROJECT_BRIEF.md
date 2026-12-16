# Project brief for AI coding assistants (Trae, Cursor, Claude Code ...)

Read this first. It describes what exists, how it is organised, and the rules to follow when changing it.

## What this project is

NyayaSaar: summarise Indian court judgments into structured, source-traceable summaries (professional and plain-language,
optionally translated), find similar cases by meaning, extract cited statutes and precedents, and answer questions about a
judgment with verified citations. Pretrained models only; the one optional training job is `ml/finetune_outcome.py`.
Output is informational, never legal advice: keep the disclaimer in every page and every API response.

## Stack

Python 3.11+, FastAPI, Pydantic v2, SQLAlchemy 2, Alembic, PostgreSQL + pgvector (FAISS and numpy fallbacks behind
`VectorStore`), PyMuPDF + Tesseract, sentence-transformers (E5/BGE) with a hashing fallback, LLM via `LLMProvider`
(Anthropic, OpenAI-compatible, Ollama, or none), IndicTrans2 for translation, Next.js 14 App Router + TypeScript + Tailwind.

## Map

```
backend/app/
  core/config.py            all settings (env vars); DISCLAIMER; LANGUAGES
  db/models.py              Judgment, Chunk, LegalReference, SummaryResult, EvalRun
  services/
    pdf_parser.py cleaner.py sections.py metadata.py chunker.py     ingestion building blocks
    ingestion.py            register_upload, process_judgment, worker helpers, reindex_all
    embeddings.py vector_store.py registry.py                       models and indexes (lazy singletons)
    summarizer.py extractive.py outcome.py glossary.py evidence.py  summaries
    retriever.py qa.py statutes.py references.py                    search, Q&A, legal references
    translator.py predictor.py
    evaluation/             metrics.py hallucination.py report.py runner.py
  llm/                      base.py providers.py prompts.py
  api/routes/               one router per feature
  worker.py                 python -m app.worker
backend/tests/              pytest (conftest.py has ScriptedLLM and fixtures)
frontend/app, components, lib   pages, UI parts, typed API client
```

## Invariants: do not break these

1. `chunk.text == judgment.full_text[chunk.char_start:chunk.char_end]` (tests enforce it). Never normalise text after chunking.
2. Q&A returns the source's own text for quotes, with absolute offsets. If nothing verifies: `Not found in the judgment`.
3. Summary items carry valid chunk ids in `sources`. Anything that does not is dropped or repaired in `_finalize`.
4. Every JSON response includes `disclaimer`; the middleware adds `X-Disclaimer`.
5. Models load lazily and are cached in `services/registry.py`. Nothing heavy at import time.
6. One vector index per embedding model; switching models needs `scripts/reindex.py`.
7. No secrets in code. New settings go in `core/config.py` and `.env.example`.
8. The UI must say when it runs in demo mode (hashing embeddings, no LLM) and must not present rule-based output as model-written.

## Commands

```bash
cd backend && pip install -r requirements-dev.txt && pytest -q
uvicorn app.main:app --reload --port 8000
python scripts/ingest_folder.py ../data/sample
python scripts/run_evaluation.py --no-bertscore
cd ../frontend && npm install && npm run dev        # typecheck: npm run typecheck
TEST_PG_URL=postgresql+psycopg://user:pass@localhost/db pytest tests/test_pgvector.py
```

## Conventions

Type hints and short docstrings on public functions; `logging`, never `print`, in app code; parameterised SQL only; new
endpoints get Pydantic request and response models (responses inherit `Disclaimed`) and a test in `tests/test_api.py`;
new behaviour in services gets a unit test with `ScriptedLLM` rather than a network call. Frontend: sentence-case copy,
no new dependencies without a reason, keep the citation-to-passage interaction intact.

## Not yet verified (check first when you have the resources)

Real sentence-transformers embeddings, the reranker, NLI hallucination model, BERTScore, IndicTrans2, spaCy, the three LLM
providers against live servers, predictor training and inference, Docker builds. The prompts in `llm/prompts.py` have never run
against a real model.

## Good next tasks

1. Run with a real LLM and embedding model on 50+ real judgments; fix extractor and prompt issues you find, and add them as tests.
2. Build a real evaluation set (`docs/EVALUATION.md`) and compare rule-based vs LLM, lexical vs semantic.
3. Add authentication and per-user libraries.
4. Add a `/api/judgments/{id}/export` (summary as PDF or DOCX) and a bilingual side-by-side view.
5. Stream long summaries to the UI (server-sent events) and show map-reduce progress.

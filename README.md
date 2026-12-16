# NyayaSaar (न्यायसार)

AI-powered legal judgment summarisation, similar-case retrieval and grounded question answering for Indian courts.

> For informational purposes only. This is not legal advice. Every summary, answer and search result is produced by
> software and can be incomplete or wrong. Always read the original judgment.

This is the working baseline for the project *"AI-Powered Legal Judgment Summarization and Similar Case Retrieval
System Using Domain-Specific Language Models and Retrieval-Augmented Generation"*. It uses **pretrained models
only**; the single optional training job is the outcome predictor (`ml/`).

**What it does**

* Upload a PDF or text judgment (scanned PDFs are read with OCR) and get a **structured summary**: facts, legal issues,
  arguments of both sides, the court's reasoning and the verdict. Every item carries page tags; clicking one scrolls the
  reader to the supporting sentence and highlights it.
* **Plain-language mode** for non-lawyers (with a glossary of legal terms) and **translation** into Hindi, Kannada, Tamil,
  Telugu, Marathi, Bengali, Gujarati, Malayalam and Punjabi.
* **Semantic search** for similar cases from a natural-language description, from an ingested judgment, or from an
  uploaded one, with filters (court, year, statute) and a boost for cases that cite the same sections.
* **Statute, section, article and precedent extraction**, normalised (`Sec. 302 I.P.C.` and `Section 302 of the Indian
  Penal Code, 1860` are the same reference) and linked to other judgments in the library.
* **Question answering** over one judgment. Each answer quotes the passage it came from (verified word for word, with
  exact character offsets) or says **"Not found in the judgment"**.
* **Optional outcome prediction** (allowed / dismissed) with occlusion-based explanations.
* **Evaluation framework**: ROUGE and BERTScore, precision@k, recall@k, MRR, nDCG, and a hallucination check of summary
  sentences against the source. Reports as JSON, Markdown and charts, plus a dashboard.
* Disclaimers on every page and in every API response (`disclaimer` field and `X-Disclaimer` header).

## Quick start

You can run it in three ways. All of them work with no API keys.

### A. Laptop, demo mode (5 minutes, nothing to download)

```bash
cd backend
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000                  # API docs at http://localhost:8000/docs
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                                                # http://localhost:3000
```

Open http://localhost:3000 and press **Load the sample judgments**.

Demo mode means: the search matches **words, not meaning**, and summaries are built by **rules** from sentences already in
the judgment. The home page tells you so. Switch the real components on with B and C below.

### B. Laptop, real models

```bash
cd backend
pip install -r requirements-ml.txt        # torch, sentence-transformers, IndicTransToolkit, FAISS, ROUGE, BERTScore ...
cp ../.env.example ../.env                # then edit
```

Edit `.env`:

* **Summaries, plain language, Q&A**: set `LLM_PROVIDER` (`anthropic`, `openai` for any OpenAI-compatible API such as
  Gemini or Groq, or `ollama` for a free local model), plus `LLM_MODEL` and `LLM_API_KEY`.
* **Semantic search**: leave `EMBEDDING_BACKEND=auto`. The default `intfloat/multilingual-e5-base` handles English and Indian
  languages; `BAAI/bge-m3` is a stronger, heavier option. After changing the model run `python scripts/reindex.py`.
* **Translation**: automatic once `IndicTransToolkit` is installed (IndicTrans2), or set `TRANSLATION_BACKEND=llm`.
* **Scanned PDFs**: install the Tesseract program (Windows: the UB Mannheim installer; macOS: `brew install tesseract`;
  Ubuntu: `sudo apt install tesseract-ocr tesseract-ocr-hin`) and set `OCR_LANG=eng+hin` if you need Hindi.

### C. Docker (PostgreSQL + pgvector, worker, web)

```bash
cp .env.example .env
docker compose up --build                  # http://localhost:3000
# optional free local LLM:
docker compose --profile ollama up -d ollama && docker compose exec ollama ollama pull llama3.1:8b
# then in .env: LLM_PROVIDER=ollama  LLM_MODEL=llama3.1:8b  LLM_BASE_URL=http://ollama:11434
```

Set `INSTALL_ML=false` in `.env` for a small image (demo mode).

## Try the evaluation

```bash
cd backend
python scripts/ingest_folder.py ../data/sample
python scripts/run_evaluation.py --no-bertscore
```

The bundled data in `data/` is **synthetic** (every file says so on its first line). It proves the pipeline works end to end.
It tells you nothing about accuracy on real judgments. See `docs/EVALUATION.md` and `docs/DATA.md` for how to build a real
evaluation set.

## How the requirements map to the code

| Expected outcome | Where it lives |
|---|---|
| Web app with structured summary | `frontend/app/judgments/[id]`, `components/SummaryPanel.tsx`; `POST /api/summarize` |
| Plain-language mode, translation | `mode=simple`, `language=hi\|kn\|ta\|...`; `services/summarizer.py`, `services/translator.py` |
| Semantic search (text, case, upload) | `services/retriever.py`; `POST /api/search`, `/api/search/similar`, `/api/search/upload` |
| Statutes, sections, precedents + links | `services/statutes.py`, `services/references.py`; `GET /api/judgments/{id}/extract` |
| Q&A with exact citations | `services/qa.py`; `POST /api/qa` |
| Outcome prediction (optional) | `ml/finetune_outcome.py`, `services/predictor.py`; `POST /api/predict` |
| ROUGE, BERTScore, P@k, R@k, hallucination | `services/evaluation/`; `/api/eval/*`, `scripts/run_evaluation.py` |
| Disclaimers | `app/layout.tsx`, `core/config.py` (`DISCLAIMER`), middleware in `main.py` |
| Scalable ingest, clean, chunk, embed, index | `services/ingestion.py`, `app/worker.py`, `services/vector_store.py` (pgvector / FAISS / numpy) |

## API at a glance

Interactive docs: http://localhost:8000/docs

| Method and path | Purpose |
|---|---|
| `POST /api/judgments/upload` | Upload a PDF or `.txt`; returns immediately, processing runs in the background or the worker |
| `POST /api/judgments/load-samples` | Load the bundled synthetic judgments |
| `GET /api/judgments`, `GET /api/judgments/{id}` | List, filter and inspect |
| `GET /api/judgments/{id}/document` | Cleaned text, page offsets and chunk offsets (for the reader) |
| `POST /api/summarize` | `{judgment_id, mode: professional\|simple, language, force}` |
| `POST /api/search` | `{query, k, filters: {court, year_from, year_to, statute}}` |
| `POST /api/search/similar`, `POST /api/search/upload` | Similar to an ingested case, or to an uploaded file (not stored) |
| `GET /api/judgments/{id}/extract` | Statutes, articles and precedents with links |
| `POST /api/qa` | `{judgment_id, question, language}` with verified citations |
| `POST /api/predict` | Optional outcome prediction |
| `POST /api/eval/run`, `GET /api/eval/runs/{id}` | Run and read evaluations |
| `GET /api/config` | What this deployment can do |

## Tests

```bash
cd backend
pip install -r requirements-dev.txt
pytest                                    # 69 tests; the PostgreSQL ones need TEST_PG_URL (see tests/test_pgvector.py)
cd ../frontend && npm run typecheck && npm run build
```

## What has and has not been verified

The code was generated and run in a sandbox without a GPU, Docker, model downloads or API keys. Be clear about this in your
report.

**Run and passing:** the 69-test backend suite (SQLite, numpy and FAISS stores, real Tesseract OCR); the pgvector store and
the full app on a real PostgreSQL 16 with pgvector 0.6; Alembic migrations on SQLite and PostgreSQL; the worker with
`SKIP LOCKED`; the frontend type-check and production build; the whole UI driven in headless Chromium (upload, citation
jump and highlight, plain-language mode, Q&A and refusal, laws and cases, similar cases, search, evaluation, phone width).

**Written but never executed against the real thing:** sentence-transformers / E5 / BGE embeddings, the cross-encoder
reranker, the NLI hallucination model, BERTScore model download, IndicTrans2, the spaCy pass, InLegalBERT fine-tuning and the
predictor, the three LLM providers (tested only with scripted stand-ins, never a live server), and the Docker builds.
The LLM prompts in `app/llm/prompts.py` have therefore never seen a real model: expect to tune them. Check the first real
summaries by hand.

## Known limitations

* Metadata (court, case number, date, bench, parties) and statute extraction are rule-based heuristics tuned on common
  layouts; check them on your own corpus.
* Summary items cite chunks (about 300 words). The sentence-level highlight is exact for rule-based summaries and the
  closest sentence for model-written ones, so treat it as a pointer.
* The hallucination check without an NLI model measures lexical coverage plus number and section consistency. It is
  strict about invented numbers and sections but lenient about paraphrase. Set `HALLUCINATION_NLI_MODEL` for abstractive text.
* No user accounts or authentication: anyone who can reach the API can upload and delete. Add auth before exposing it.
* The rate limiter is in memory (per process).
* OCR quality on poor scans, and on Indian-language scans, depends on Tesseract and its language packs.

## Layout

```
backend/    FastAPI app (app/), Alembic migrations, scripts/, tests/
frontend/   Next.js 14 (App Router), TypeScript, Tailwind
ml/         Outcome-predictor fine-tuning (optional)
data/       Synthetic sample judgments and evaluation files
docs/       Implementation plan, architecture, data and evaluation guides
PROJECT_BRIEF.md   Hand-over brief for continuing in an AI coding IDE such as Trae
```

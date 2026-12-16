# Implementation plan

## Decisions that shape everything

| Decision | Why |
|---|---|
| Pretrained models only; train nothing except the optional outcome predictor | The problem is an integration and evaluation problem. Training a legal LM needs compute and data a course project does not have. |
| One `LLMProvider` interface (Anthropic, OpenAI-compatible, Ollama) plus a rule-based fallback | Works with any budget, including none, and never blocks the demo on an API key. |
| One `VectorStore` interface: pgvector (production), FAISS and numpy (laptop) | Same code from a laptop to a server; a separate index per embedding model so vectors never mix. |
| Chunks are exact slices of the cleaned text (`text[char_start:char_end]`) with page numbers | Makes every citation checkable and every highlight exact. This is the foundation of "traceable to the source". |
| Every LLM answer is verified after the fact (quote must be found in the cited chunk) | A model that is allowed to say anything will eventually invent a quote. We return the source's own text instead. |
| Evidence first, honesty always: demo mode is announced in the UI | A silent fallback would let a lexical search pass for a semantic one. |

## Phases and status

| Phase | Scope | Status |
|---|---|---|
| 1 Foundation | Repo, config, DB models, Alembic, FastAPI, Next.js shell with disclaimer, Docker | Done |
| 2 Ingestion | PDF/OCR, cleaning (headers, footers, hyphenation, reflow), metadata, section-aware chunking, embeddings, indexing, worker, batch CLI | Done, idempotent and resumable |
| 3 Summarisation | Map-reduce with strict JSON and retry, source validation, verdict cross-check, plain-language mode, rule-based fallback | Done; real-LLM output unverified |
| 4 Search | Query, similar-case and upload search; filters; statute boost; optional reranker | Done; semantic quality needs the ML install |
| 5 Extraction and Q&A | Statutes, articles, order-rules, precedents, linking; grounded Q&A with verified citations and refusal | Done |
| 6 Translation | IndicTrans2 and LLM translators, sentence-level batching, cached per summary | Wired; not run with real models |
| 7 Evaluation | ROUGE, BERTScore, P@k, R@k, MRR, nDCG, hallucination check, reports, dashboard | Done; needs real labelled data |
| 8 Outcome prediction | Fine-tuning script, windowed inference, blind prediction, occlusion explanations | Code only; model not trained |
| 9 Hardening | Tests, rate limit, docs | Partly done (see next steps) |

## Next steps, in order

1. **Turn on the real models.** `pip install -r backend/requirements-ml.txt`, choose an LLM, run `scripts/reindex.py`.
   Re-run the evaluation and compare with the demo-mode numbers. (A day.)
2. **Get real judgments.** Collect 100 to 500 public judgments (see `DATA.md`), ingest them, and fix what the metadata and
   statute extractors get wrong on your corpus. Add those cases to the tests. (Two to three days.)
3. **Build a real evaluation set.** Use headnotes or published summaries as references; label relevance for 30 to 50
   queries. Report ROUGE, BERTScore, P@k, R@k, hallucination ratio, and compare rule-based vs LLM vs LLM with a better
   embedding model. This comparison is the core of your report. (Three days.)
4. **Tune the prompts** in `app/llm/prompts.py` against 10 real judgments; read every output.
5. **Fine-tune the predictor** on ILDC if you want the optional module; report document-level accuracy honestly.
6. **Harden**: authentication, per-user libraries, upload virus scanning, request logging and metrics, load test with
   10k+ chunks (switch pgvector to HNSW-only queries beyond 20k vectors, see `vector_store.py`).
7. **Extend languages**: add Tesseract language packs and test OCR on Indian-language judgments; test translation quality
   with a bilingual reviewer.

## Risks

| Risk | Mitigation |
|---|---|
| LLM returns malformed JSON | Lenient schema, retry with the error fed back, fallback to rules only for the no-LLM path |
| LLM invents facts | Source validation, verdict cross-check, hallucination check in the evaluation, page tags to verify |
| Scanned or badly laid-out PDFs | OCR fallback; header/footer detection never strips a page to nothing; failures are visible per judgment |
| Embeddings change after a model swap | One index per model; `reindex.py` |
| Legal misuse of outputs | Disclaimers everywhere; Q&A refuses rather than guesses; prediction is blind, flagged experimental |
| Data licensing | Only use data you may use; bundled samples are synthetic (`DATA.md`) |

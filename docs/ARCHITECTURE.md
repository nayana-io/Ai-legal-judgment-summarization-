# Architecture

```mermaid
flowchart LR
  subgraph Browser
    UI[Next.js app<br/>library, reader, search, evaluation]
  end
  subgraph API[FastAPI]
    R[Routers]
    SUM[Summariser<br/>map-reduce + validation]
    QA[Q&A<br/>retrieve, answer, verify]
    RET[Retriever<br/>chunk search to case ranking]
    EXT[Statute and precedent extractor]
    EVAL[Evaluation runner]
  end
  subgraph Worker[Ingestion worker]
    P[Parse and OCR] --> C[Clean] --> M[Metadata] --> K[Chunk] --> E[Embed] --> I[Index]
  end
  DB[(PostgreSQL<br/>judgments, chunks, references,<br/>summaries, eval runs)]
  VS[(Vector store<br/>pgvector / FAISS / numpy)]
  LLM[[LLM provider<br/>Anthropic / OpenAI-compatible / Ollama / none]]
  TR[[IndicTrans2 or LLM translator]]
  UI --> R
  R --> SUM & QA & RET & EXT & EVAL
  R -- upload --> DB
  DB -- queued jobs, SKIP LOCKED --> Worker
  Worker --> DB & VS
  RET & QA --> VS
  SUM & QA --> LLM
  SUM --> TR
```

## The citation guarantee

1. After cleaning, a judgment is one string, `full_text`, plus `page_offsets` (the start offset of each page).
2. The chunker splits it on paragraphs and sentences and **never rewrites text**: for every chunk,
   `chunk.text == full_text[char_start:char_end]`. Page numbers come from the offsets. A unit test enforces this.
3. Summary items cite chunk indexes. The API narrows each citation to the most similar sentence
   (`services/evidence.py`) and returns absolute offsets; the reader highlights `text[start:end]`.
4. Q&A citations are stricter. The model must return a quote and a chunk id. `services/qa.py` looks for the quote in that
   chunk (ignoring case, whitespace and curly quotes; tolerating a 10% edge difference), and returns **the source's own
   text and offsets**, never the model's wording. If no citation verifies, or the model says it is not in the text, the
   answer is `Not found in the judgment`.

## Ingestion

`register_upload` stores the file under its SHA-256 (duplicates return the existing judgment) and queues it.
`process_judgment` then runs parse, OCR for pages with almost no text, cleaning, metadata, chunking, embedding, indexing and
reference extraction, and marks the judgment `indexed` or `failed` with the error. Re-processing replaces chunks, vectors
and references (idempotent). The worker claims jobs with `SELECT ... FOR UPDATE SKIP LOCKED`, so several workers can run;
jobs stuck in `processing` for 15 minutes are re-queued (resumable).

Cleaning details that matter on real PDFs: repeated first/last lines across pages are removed (a page is never stripped
to nothing; a 2 or 3 page document needs the line on every page); lone page numbers go; hyphenated line breaks are joined;
hard-wrapped lines are re-flowed into paragraphs using numbered-paragraph, heading and short-line cues.

## Summarisation

* Up to `SUMMARY_WINDOW_WORDS` of text: one prompt. Longer: **map** (notes per window), **hierarchical reduce** (groups of 4),
  **final reduce** (overview and verdict).
* Output is strict JSON validated by Pydantic. Parsing is lenient (strings accepted as items, `"C12"` accepted as source 12),
  and an invalid reply is retried with the error message, up to `SUMMARY_MAX_RETRIES` times.
* Post-processing: invalid chunk ids are dropped; an item without sources gets the best lexically matching chunk; if the
  model's outcome is `unknown`, a rule-based detector reads the operative paragraph; the Acts found by the statute
  extractor are merged into `statutes_cited`.
* Plain-language mode rewrites the professional summary (so the content is fixed first), keeps sources and the outcome, and
  adds a glossary (model terms plus a built-in glossary).
* Without an LLM, `extractive.py` picks real sentences by section label and legal cue phrases ("whether...", "learned counsel
  for the petitioner submitted...", "we are of the view..."), and the summary says so in its `notice`.

## Retrieval

Chunks are embedded; a query retrieves `max(15k, 60)` chunks; chunks are grouped by judgment and scored
`0.7 * best + 0.3 * mean(top 3)`. Judgments that cite the same sections as the query get up to `+0.15`, because dense models are
weak on exact section numbers. An optional cross-encoder reranks the top `2k`. Similar-case search averages a judgment's chunk
vectors; upload search embeds the facts and issues chunks of the uploaded file without storing it.
pgvector uses exact scans for small corpora and filtered queries (an HNSW index post-filters and can miss rows) and HNSW
above 20,000 vectors.

## Evaluation

| Metric | How |
|---|---|
| ROUGE-1/2/L | `rouge-score` (stemming) against reference summaries; a built-in fallback is used if it is not installed |
| BERTScore | `bert-score` with a configurable model (default `distilbert-base-uncased`) |
| precision@k, recall@k, MRR, nDCG@k | Pure functions over a ranked list and a set of relevant ids, averaged over labelled queries |
| Hallucination | Each summary sentence: numbers, years and section references must occur in the source; support is NLI entailment if `HALLUCINATION_NLI_MODEL` is set, else lexical coverage by the best chunk (or adjacent pair) |

## Security and privacy notes

Upload validation (extension, `%PDF-` header, size limit), parameterised SQL everywhere (the pgvector table name is
validated), CORS limited to configured origins, in-memory rate limiting for expensive endpoints, no secrets in code (`.env`).
There is no authentication; uploads are visible to everyone who can reach the API.

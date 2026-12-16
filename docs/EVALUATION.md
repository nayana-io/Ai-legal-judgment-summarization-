# Evaluation guide

Run from the web app (**Evaluation** page), the API (`POST /api/eval/run`) or the command line:

```bash
cd backend
python scripts/run_evaluation.py                       # all suites
python scripts/run_evaluation.py --suites retrieval --k 1 3 5 10
python scripts/run_evaluation.py --no-bertscore        # BERTScore downloads a model on first use
```

Each run writes `var/reports/run_<id>/`: `metrics.json`, `report.md` and `rouge.png`, `retrieval.png`, `hallucination.png`.

## Input files (`data/eval/`, or set `EVAL_DIR`)

`reference_summaries.jsonl`: one JSON object per line, `source_id` is the file name without extension used at ingestion:

```json
{"source_id": "cheque_01", "reference": "The complainant filed a complaint under Section 138 ..."}
```

`retrieval_qrels.jsonl`: a query and the `source_id`s that are relevant to it:

```json
{"qid": "q01", "query": "dishonour of cheque for insufficient funds", "relevant": ["cheque_01", "cheque_02", "cheque_03"]}
```

## What each metric tells you

* **ROUGE-1/2/L** measure word overlap with a reference. They reward copying; a long extractive summary has high recall and
  low precision (look at all three numbers, not only F1). Compare systems on the same references.
* **BERTScore** compares meaning with contextual embeddings and tolerates paraphrase better. It truncates long texts at the
  model's maximum length, so for long summaries compare section by section or with a long-context model.
* **precision@k, recall@k, nDCG@k, MRR** are computed over your relevance labels only. An unlabelled but relevant case
  counts as a miss, so label generously, or label by topic.
* **Hallucination ratio** is the share of summary sentences judged supported by the source.
  Entity layer: numbers, years and `Section N` / `Article N` mentioned in a sentence must occur in the judgment.
  Support layer: NLI entailment (set `HALLUCINATION_NLI_MODEL=cross-encoder/nli-deberta-v3-base`) or, without it,
  lexical coverage of the sentence's content words by the best chunk or adjacent pair.
  A rule-based (extractive) summary scores close to 100% by construction, because its sentences are copied from the
  source. The check earns its keep on model-written summaries.

## Building a real evaluation set

1. **References.** Use published headnotes or an existing summary dataset (see `DATA.md`). Check that references describe
   the same document you ingest.
2. **Retrieval labels.** 30 to 50 queries written the way a user would write them (facts, legal question, statute). For each,
   list every ingested judgment that is truly relevant. Cheaper options: label by legal topic, or treat "case A cites case B"
   as B being relevant to A (noisy but scalable).
3. **Compare systems on the same inputs.** At minimum: rule-based vs LLM summaries; lexical vs semantic embedding; with and
   without the statute boost. State the corpus size, the models and the settings with every table.
4. **Read samples by hand.** Pull 10 summaries and check every sentence against the source. Metrics support this; they do not replace it.

## Pitfalls

* Numbers from the bundled synthetic data are not results.
* ROUGE differences of a point or two between systems are noise on small sets; report the number of documents and, if you
  can, a confidence interval or per-document scores (`metrics.json` has per-query retrieval scores).
* Do not tune prompts on the same documents you report on.

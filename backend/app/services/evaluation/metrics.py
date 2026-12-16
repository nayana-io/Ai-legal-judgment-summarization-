"""Evaluation metrics: ROUGE, BERTScore (optional), and retrieval precision/recall/MRR/nDCG."""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean

logger = logging.getLogger(__name__)


# --- ROUGE ----------------------------------------------------------------------------
def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def _prf(overlap: int, n_ref: int, n_cand: int) -> tuple[float, float, float]:
    p = overlap / n_cand if n_cand else 0.0
    r = overlap / n_ref if n_ref else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _rouge_n(ref: list[str], cand: list[str], n: int) -> tuple[float, float, float]:
    from collections import Counter

    rg = Counter(tuple(ref[i : i + n]) for i in range(len(ref) - n + 1))
    cg = Counter(tuple(cand[i : i + n]) for i in range(len(cand) - n + 1))
    return _prf(sum((rg & cg).values()), sum(rg.values()), sum(cg.values()))


def _lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def rouge_scores(refs: Sequence[str], cands: Sequence[str]) -> dict:
    """Mean ROUGE-1/2/L precision, recall and F1. Uses `rouge-score` when installed, else a built-in version."""
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        rows = [scorer.score(r, c) for r, c in zip(refs, cands)]
        impl = "rouge-score"
        per = {k: [(x[k].precision, x[k].recall, x[k].fmeasure) for x in rows] for k in ("rouge1", "rouge2", "rougeL")}
    except ImportError:
        impl = "builtin (install rouge-score for the reference implementation)"
        per = {"rouge1": [], "rouge2": [], "rougeL": []}
        for r, c in zip(refs, cands):
            rt, ct = _toks(r), _toks(c)
            per["rouge1"].append(_rouge_n(rt, ct, 1))
            per["rouge2"].append(_rouge_n(rt, ct, 2))
            per["rougeL"].append(_prf(_lcs(rt, ct), len(rt), len(ct)))
    out: dict = {"implementation": impl, "n": len(refs)}
    for k, vals in per.items():
        out[k] = {"precision": mean(v[0] for v in vals), "recall": mean(v[1] for v in vals), "f1": mean(v[2] for v in vals)} if vals else {}
    return out


def bertscore(refs: Sequence[str], cands: Sequence[str], model_type: str = "distilbert-base-uncased", num_layers: int | None = None) -> dict:
    try:
        from bert_score import score

        p, r, f = score(list(cands), list(refs), model_type=model_type, num_layers=num_layers, lang="en", verbose=False)
        return {"available": True, "model": model_type, "precision": float(p.mean()), "recall": float(r.mean()), "f1": float(f.mean())}
    except Exception as exc:  # missing package, no network for the model download, ...
        logger.warning("BERTScore unavailable: %s", exc)
        return {"available": False, "model": model_type, "error": f"{type(exc).__name__}: {exc}"[:300]}


# --- retrieval --------------------------------------------------------------------------
def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / k if k else 0.0


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_retrieval(
    runs: Mapping[str, Sequence[str]], qrels: Mapping[str, Iterable[str]], ks: Sequence[int] = (1, 3, 5, 10)
) -> dict:
    """Mean precision@k, recall@k, nDCG@k and MRR over queries that have at least one relevant document."""
    per_query = {}
    for qid, ranked in runs.items():
        rel = set(qrels.get(qid, ()))
        if not rel:
            continue
        row = {"mrr": reciprocal_rank(ranked, rel)}
        for k in ks:
            row[f"precision@{k}"] = precision_at_k(ranked, rel, k)
            row[f"recall@{k}"] = recall_at_k(ranked, rel, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
        per_query[qid] = row
    keys = ["mrr"] + [f"{m}@{k}" for k in ks for m in ("precision", "recall", "ndcg")]
    means = {key: mean(r[key] for r in per_query.values()) for key in keys} if per_query else {}
    return {"n_queries": len(per_query), "mean": means, "per_query": per_query}

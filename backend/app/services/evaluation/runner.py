"""Run evaluation suites against the ingested repository and write a report."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select

from app.core.config import get_settings
from app.db.models import Chunk, EvalRun, Judgment
from app.db.session import new_session
from app.schemas.summary import StructuredSummary
from app.services.evaluation.hallucination import HallucinationChecker, NliScorer, summary_sentences
from app.services.evaluation.metrics import bertscore, evaluate_retrieval, rouge_scores
from app.services.evaluation.report import write_report
from app.services.registry import get_embedder, get_llm, get_translator
from app.services.retriever import search_text
from app.services.summarizer import get_or_create_summary

logger = logging.getLogger(__name__)
ALL_SUITES = ["summarization", "retrieval", "hallucination"]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def execute_run(run_id: int) -> None:
    """Execute an EvalRun (called from a background task or the CLI). Failures are stored on the run."""
    settings = get_settings()
    with new_session() as db:
        run = db.get(EvalRun, run_id)
        if run is None:
            return
        run.status = "running"
        db.commit()
        try:
            params = run.params or {}
            suites = params.get("suites") or ALL_SUITES
            ks = params.get("k_values") or [1, 3, 5, 10]
            limit = params.get("limit")
            metrics: dict = {}
            llm, translator, embedder = get_llm(), get_translator(), get_embedder()

            summaries: dict[str, tuple[Judgment, StructuredSummary]] = {}
            refs: dict[str, str] = {}
            if "summarization" in suites or "hallucination" in suites:
                ref_rows = _read_jsonl(settings.eval_dir / params.get("reference_file", "reference_summaries.jsonl"))
                if limit:
                    ref_rows = ref_rows[: int(limit)]
                for row in ref_rows:
                    j = db.scalar(select(Judgment).where(Judgment.source_id == row["source_id"], Judgment.status == "indexed"))
                    if j is None:
                        continue
                    res = get_or_create_summary(db, j, "professional", "en", llm=llm, translator=translator, settings=settings)
                    summaries[row["source_id"]] = (j, StructuredSummary.model_validate(res.row.content))
                    refs[row["source_id"]] = row["reference"]
                if not summaries:
                    raise RuntimeError("No evaluation documents are ingested (match reference file source_id to ingested judgments).")

            if "summarization" in suites:
                ids = list(summaries)
                cands = [summaries[i][1].all_text() for i in ids]
                rs = [refs[i] for i in ids]
                metrics["summarization"] = {
                    "n": len(ids),
                    "rouge": rouge_scores(rs, cands),
                    "bertscore": bertscore(rs, cands, settings.bertscore_model) if params.get("bertscore", True) else {"available": False, "error": "not requested"},
                }

            if "hallucination" in suites:
                nli = NliScorer(settings.hallucination_nli_model) if settings.hallucination_nli_model else None
                checker = HallucinationChecker(embedder, nli)
                total = supported = 0
                bad = []
                for sid, (j, summ) in summaries.items():
                    chunks = [(c.chunk_index, c.text) for c in db.scalars(select(Chunk).where(Chunk.judgment_id == j.id).order_by(Chunk.chunk_index))]
                    checks = checker.check(summary_sentences(summ), chunks)
                    total += len(checks)
                    supported += sum(c.supported for c in checks)
                    bad += [{"source_id": sid, "sentence": c.sentence, "missing_entities": c.missing_entities} for c in checks if not c.supported]
                metrics["hallucination"] = {
                    "method": f"NLI ({settings.hallucination_nli_model}) + entity check" if nli else "lexical coverage + entity check",
                    "sentences": total,
                    "supported_ratio": supported / total if total else 0.0,
                    "unsupported_examples": bad[:15],
                }

            if "retrieval" in suites:
                qrows = _read_jsonl(settings.eval_dir / params.get("qrels_file", "retrieval_qrels.jsonl"))
                if limit:
                    qrows = qrows[: int(limit)]
                runs_, qrels = {}, {}
                for q in qrows:
                    hits = search_text(db, q["query"], k=max(ks))
                    runs_[q["qid"]] = [h.judgment.source_id or str(h.judgment.id) for h in hits]
                    qrels[q["qid"]] = set(q["relevant"])
                metrics["retrieval"] = evaluate_retrieval(runs_, qrels, ks)
                metrics["retrieval"]["embedding_model"] = embedder.name

            report_dir = settings.reports_dir / f"run_{run.id}"
            write_report(report_dir, metrics, params)
            run.metrics, run.report_dir, run.status = metrics, str(report_dir), "done"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Evaluation run %s failed", run_id)
            db.rollback()
            run = db.get(EvalRun, run_id)
            run.status, run.error = "failed", f"{type(exc).__name__}: {exc}"[:2000]
        run.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()

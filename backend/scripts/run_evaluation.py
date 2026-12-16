"""Run the evaluation suites from the command line and write reports to var/reports/run_<id>/.

    python scripts/run_evaluation.py                      # summarization + retrieval + hallucination
    python scripts/run_evaluation.py --suites retrieval   # only retrieval metrics
    python scripts/run_evaluation.py --no-bertscore       # skip BERTScore (needs a model download)

Reference summaries / relevance judgments are read from data/eval/*.jsonl (see docs/EVALUATION.md).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.db.models import Base, EvalRun  # noqa: E402
from app.db.session import get_engine, new_session  # noqa: E402
from app.services.evaluation.runner import execute_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suites", nargs="+", default=["summarization", "retrieval", "hallucination"],
                    choices=["summarization", "retrieval", "hallucination"])
    ap.add_argument("--k", nargs="+", type=int, default=[1, 3, 5, 10])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-bertscore", action="store_true")
    ap.add_argument("--reference-file", default="reference_summaries.jsonl")
    ap.add_argument("--qrels-file", default="retrieval_qrels.jsonl")
    a = ap.parse_args()
    setup_logging(get_settings().log_level)
    Base.metadata.create_all(get_engine())
    params = {"suites": a.suites, "k_values": a.k, "limit": a.limit, "bertscore": not a.no_bertscore,
              "reference_file": a.reference_file, "qrels_file": a.qrels_file}
    with new_session() as db:
        run = EvalRun(suite="+".join(a.suites), status="queued", params=params)
        db.add(run)
        db.commit()
        run_id = run.id
    execute_run(run_id)
    with new_session() as db:
        run = db.get(EvalRun, run_id)
        if run.status != "done":
            print(f"Run failed: {run.error}")
            return 1
        print(f"Report: {run.report_dir}/report.md")
        print((Path(run.report_dir) / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

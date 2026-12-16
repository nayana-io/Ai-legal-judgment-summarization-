"""Ingestion worker: ``python -m app.worker`` (use with INGEST_MODE=worker).

Polls the database for queued judgments. Several workers can run in parallel on PostgreSQL
(rows are claimed with SELECT ... FOR UPDATE SKIP LOCKED).
"""
from __future__ import annotations

import argparse
import logging
import time

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.models import Base
from app.db.session import get_engine, new_session
from app.services.ingestion import claim_next_job, process_judgment, requeue_stale

logger = logging.getLogger("worker")


def main() -> None:
    ap = argparse.ArgumentParser(description="NyayaSaar ingestion worker")
    ap.add_argument("--once", action="store_true", help="process the queue until empty, then exit")
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between queue polls")
    args = ap.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)
    if settings.auto_create_tables:
        Base.metadata.create_all(get_engine())
    logger.info("Worker started (once=%s)", args.once)
    while True:
        try:
            with new_session() as db:
                n = requeue_stale(db)
                if n:
                    logger.warning("Re-queued %s stale jobs", n)
                job = claim_next_job(db)
            if job is not None:
                process_judgment(job.id)
                continue
            if args.once:
                break
        except Exception:  # noqa: BLE001 - e.g. database not migrated yet; keep polling
            if args.once:
                raise
            logger.exception("Worker loop error; retrying")
        time.sleep(args.poll)


if __name__ == "__main__":
    main()

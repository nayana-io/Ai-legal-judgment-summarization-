"""Batch-ingest a folder of PDFs / .txt judgments (idempotent and resumable).

Already-indexed files are skipped; failed or queued ones are (re)processed.

    python scripts/ingest_folder.py ../data/sample
    python scripts/ingest_folder.py /path/to/judgments --queue-only    # leave processing to `python -m app.worker`
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.db.models import Base, Judgment  # noqa: E402
from app.db.session import get_engine, new_session  # noqa: E402
from app.services.ingestion import process_judgment, register_upload  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--queue-only", action="store_true", help="register files but do not process them")
    ap.add_argument("--recursive", action="store_true")
    args = ap.parse_args()
    setup_logging(get_settings().log_level)
    Base.metadata.create_all(get_engine())
    pattern = "**/*" if args.recursive else "*"
    files = sorted(p for p in args.folder.glob(pattern) if p.suffix.lower() in {".pdf", ".txt"})
    if not files:
        print(f"No .pdf or .txt files found in {args.folder}")
        return 1
    done = skipped = failed = 0
    start = time.time()
    for i, path in enumerate(files, 1):
        with new_session() as db:
            j, _created = register_upload(db, path.read_bytes(), path.name, path.stem)
            if j.status == "indexed":
                skipped += 1
                print(f"[{i}/{len(files)}] skip   {path.name}")
                continue
            jid = j.id
        if args.queue_only:
            print(f"[{i}/{len(files)}] queued {path.name}")
            continue
        process_judgment(jid)
        with new_session() as db:
            status = db.get(Judgment, jid).status
        done += status == "indexed"
        failed += status != "indexed"
        print(f"[{i}/{len(files)}] {status:7s} {path.name}")
    print(f"Done in {time.time() - start:.1f}s: {done} indexed, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

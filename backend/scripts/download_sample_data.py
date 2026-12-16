"""Prepare data for the project.

    python scripts/download_sample_data.py                 # (re)generate the bundled SYNTHETIC samples + eval files
    python scripts/download_sample_data.py --urls urls.txt # download PDFs you list, politely and with a clear notice

No real-judgment URLs are bundled on purpose: portal URLs change, and every source has its own terms of use
(Supreme Court / High Court portals, Indian Kanoon). Put URLs you are allowed to download into urls.txt (one per
line). See docs/DATA.md for ILDC and other datasets.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urls", type=Path, help="text file with one PDF URL per line")
    ap.add_argument("--out", type=Path, default=HERE.parents[1] / "data" / "downloads")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds between requests")
    a = ap.parse_args()
    if not a.urls:
        return subprocess.call([sys.executable, str(HERE / "make_sample_data.py")])
    print("Reminder: you are responsible for complying with the terms of use of every site you download from.")
    a.out.mkdir(parents=True, exist_ok=True)
    for i, url in enumerate([u.strip() for u in a.urls.read_text().splitlines() if u.strip() and not u.startswith("#")], 1):
        name = f"doc_{i:04d}.pdf"
        try:
            r = httpx.get(url, timeout=60, follow_redirects=True, headers={"User-Agent": "NyayaSaar-research/0.1"})
            r.raise_for_status()
            if not r.content.startswith(b"%PDF-"):
                print(f"skip (not a PDF): {url}")
                continue
            (a.out / name).write_bytes(r.content)
            print(f"saved {name} <- {url}")
        except Exception as exc:  # noqa: BLE001
            print(f"failed {url}: {exc}")
        time.sleep(a.delay)
    print(f"Next: python scripts/ingest_folder.py {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

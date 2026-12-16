"""Write evaluation reports: metrics.json, report.md and (if matplotlib is installed) PNG charts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"


def write_report(out_dir: Path, metrics: dict, params: dict) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    lines = ["# NyayaSaar evaluation report", "", f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]
    if params.get("dataset_note"):
        lines += [f"> {params['dataset_note']}", ""]
    s = metrics.get("summarization")
    if s:
        lines += ["## Summarization quality", "", f"Documents scored: {s.get('n', 0)}  |  ROUGE implementation: {s['rouge'].get('implementation')}", "",
                  "| Metric | Precision | Recall | F1 |", "|---|---|---|---|"]
        for k in ("rouge1", "rouge2", "rougeL"):
            r = s["rouge"].get(k, {})
            lines.append(f"| {k.upper()} | {_pct(r.get('precision'))} | {_pct(r.get('recall'))} | {_pct(r.get('f1'))} |")
        b = s.get("bertscore", {})
        if b.get("available"):
            lines.append(f"| BERTScore ({b['model']}) | {_pct(b['precision'])} | {_pct(b['recall'])} | {_pct(b['f1'])} |")
        else:
            lines += ["", f"BERTScore not computed: {b.get('error', 'not requested')}"]
        lines.append("")
    r = metrics.get("retrieval")
    if r:
        ks = sorted({int(k.split('@')[1]) for k in r["mean"] if k.startswith("precision@")})
        lines += ["## Retrieval relevance", "", f"Queries: {r['n_queries']}  |  MRR: {_pct(r['mean'].get('mrr'))}", "",
                  "| k | precision@k | recall@k | nDCG@k |", "|---|---|---|---|"]
        for k in ks:
            m = r["mean"]
            lines.append(f"| {k} | {_pct(m.get(f'precision@{k}'))} | {_pct(m.get(f'recall@{k}'))} | {_pct(m.get(f'ndcg@{k}'))} |")
        lines.append("")
    h = metrics.get("hallucination")
    if h:
        lines += ["## Hallucination check", "",
                  f"Method: {h.get('method')}  |  Sentences checked: {h.get('sentences')}  |  **Supported ratio: {_pct(h.get('supported_ratio'))}**", ""]
        if h.get("unsupported_examples"):
            lines += ["Unsupported sentences (examples):", ""]
            lines += [f"- ({e['source_id']}) {e['sentence']}" + (f"  _missing in source: {', '.join(e['missing_entities'])}_" if e["missing_entities"] else "")
                      for e in h["unsupported_examples"]]
        lines.append("")
    lines += ["---", "Outputs are informational and are not legal advice."]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    files = ["report.md", "metrics.json"]
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def bar(name: str, labels: list[str], values: list[float], title: str) -> None:
            fig, ax = plt.subplots(figsize=(6, 3.2))
            ax.bar(labels, values, color="#243B8F")
            ax.set_ylim(0, 1)
            ax.set_title(title)
            for i, v in enumerate(values):
                ax.text(i, min(v + 0.02, 0.97), f"{v:.2f}", ha="center", fontsize=8)
            fig.tight_layout()
            fig.savefig(out_dir / name, dpi=130)
            plt.close(fig)

        if s:
            bar("rouge.png", ["ROUGE-1", "ROUGE-2", "ROUGE-L"], [s["rouge"].get(k, {}).get("f1", 0) for k in ("rouge1", "rouge2", "rougeL")], "ROUGE F1")
            files.append("rouge.png")
        if r and r["mean"]:
            ks = sorted({int(k.split('@')[1]) for k in r["mean"] if k.startswith("precision@")})
            bar("retrieval.png", [f"P@{k}" for k in ks] + [f"R@{k}" for k in ks], [r["mean"][f"precision@{k}"] for k in ks] + [r["mean"][f"recall@{k}"] for k in ks], "Retrieval precision / recall")
            files.append("retrieval.png")
        if h:
            bar("hallucination.png", ["Supported", "Unsupported"], [h.get("supported_ratio", 0), 1 - h.get("supported_ratio", 0)], "Summary sentences vs source")
            files.append("hallucination.png")
    except ImportError:
        pass
    return files

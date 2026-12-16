"""Fine-tune InLegalBERT (or any BERT-style encoder) to predict case outcome: allowed (1) vs dismissed (0).

This is the ONLY training in NyayaSaar. Everything else uses pretrained models as they are.

Data: ILDC (Indian Legal Documents Corpus; Malik et al., ACL 2021). Download it yourself (see ../docs/DATA.md)
and point --csv at it. The CSV needs a text column and a label column (1 = appeal/petition accepted in full or
in part, 0 = rejected; check the dataset card for the exact convention of the file you use). An optional split
column may hold train / dev (or validation) / test; otherwise an 80/10/10 split is made.

Long documents: each document is cut into 510-token windows and only the LAST --max-windows windows are used
(the end of a judgment carries most of the signal in published ILDC work). Every window inherits the document
label. Evaluation is per document, using the same position-weighted average that the API uses at inference.

Example (GPU strongly recommended; free Colab/Kaggle GPUs are enough for a short run):

    pip install -r ../backend/requirements-ml.txt
    python finetune_outcome.py --csv ILDC_single.csv --text-col text --label-col label --split-col split \\
        --output-dir ../backend/var/outcome-model --epochs 3 --batch-size 8

Then set PREDICTOR_ENABLED=true and PREDICTOR_MODEL_PATH=<output-dir> for the backend.
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
import sys
from pathlib import Path

import numpy as np

csv.field_size_limit(sys.maxsize)  # ILDC documents are long
LABELS = {0: "dismissed", 1: "allowed"}


def load_rows(path: Path, text_col: str, label_col: str, split_col: str | None, seed: int) -> dict[str, list[tuple[str, int]]]:
    rows: list[tuple[str, int, str | None]] = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            text = (r.get(text_col) or "").strip()
            if not text:
                continue
            split = (r.get(split_col) or "").strip().lower() if split_col else None
            rows.append((text, int(float(r[label_col])), split))
    out: dict[str, list[tuple[str, int]]] = {"train": [], "validation": [], "test": []}
    if split_col:
        alias = {"train": "train", "dev": "validation", "val": "validation", "validation": "validation", "test": "test"}
        for text, label, split in rows:
            out[alias.get(split or "", "train")].append((text, label))
    else:
        rng = random.Random(seed)
        rng.shuffle(rows)
        n = len(rows)
        for i, (text, label, _) in enumerate(rows):
            out["train" if i < 0.8 * n else "validation" if i < 0.9 * n else "test"].append((text, label))
    return out


def windows(tok, text: str, size: int, max_windows: int) -> list[list[int]]:
    ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
    wins = [ids[i : i + size] for i in range(0, len(ids), size)] or [[]]
    return wins[-max_windows:]


def build_examples(tok, rows: list[tuple[str, int]], size: int, max_windows: int) -> list[dict]:
    examples = []
    for doc_id, (text, label) in enumerate(rows):
        wins = windows(tok, text, size, max_windows)
        for pos, w in enumerate(wins):
            ids = tok.build_inputs_with_special_tokens(w)
            examples.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": label, "doc_id": doc_id, "pos": pos})
    return examples


def doc_level_metrics(logits: np.ndarray, examples: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    z = logits - logits.max(axis=1, keepdims=True)
    probs = (np.exp(z) / np.exp(z).sum(axis=1, keepdims=True))[:, 1]
    by_doc: dict[int, list[tuple[int, float, int]]] = {}
    for p, e in zip(probs, examples):
        by_doc.setdefault(e["doc_id"], []).append((e["pos"], float(p), e["labels"]))
    y_true, y_pred = [], []
    for items in by_doc.values():
        items.sort()
        weights = np.arange(1, len(items) + 1)  # later windows count more (same rule as backend/app/services/predictor.py)
        p = float(np.average([x[1] for x in items], weights=weights))
        y_true.append(items[0][2])
        y_pred.append(int(p >= 0.5))
    return {"documents": len(y_true), "accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, average="macro")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--split-col", default=None)
    ap.add_argument("--model", default="law-ai/InLegalBERT")
    ap.add_argument("--output-dir", type=Path, default=Path("outcome-model"))
    ap.add_argument("--max-windows", type=int, default=4)
    ap.add_argument("--window-size", type=int, default=510)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-docs", type=int, default=None, help="use only the first N documents of each split (quick test)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                              TrainingArguments, set_seed)

    set_seed(a.seed)
    splits = load_rows(a.csv, a.text_col, a.label_col, a.split_col, a.seed)
    if a.max_docs:
        splits = {k: v[: a.max_docs] for k, v in splits.items()}
    print({k: len(v) for k, v in splits.items()}, "documents per split")

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.model_max_length = 10**9  # we window manually; silence the length warning
    ex = {k: build_examples(tok, v, a.window_size, a.max_windows) for k, v in splits.items()}
    ds = {k: Dataset.from_list(v) for k, v in ex.items() if v}
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()}
    )

    def window_metrics(eval_pred):
        logits, labels = eval_pred
        return {"accuracy": accuracy_score(labels, logits.argmax(axis=1))}

    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs = dict(
        output_dir=str(a.output_dir / "checkpoints"), per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size * 2,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, num_train_epochs=a.epochs, weight_decay=0.01, warmup_ratio=0.1,
        save_strategy="epoch", save_total_limit=2, logging_steps=50, load_best_model_at_end=True, metric_for_best_model="accuracy",
        report_to="none", fp16=torch.cuda.is_available(), seed=a.seed,
    )
    kwargs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    trainer = Trainer(
        model=model, args=TrainingArguments(**kwargs), train_dataset=ds["train"], eval_dataset=ds.get("validation"),
        data_collator=DataCollatorWithPadding(tok), compute_metrics=window_metrics,
    )
    trainer.train()

    results = {}
    for name in ("validation", "test"):
        if name in ds:
            pred = trainer.predict(ds[name])
            results[name] = doc_level_metrics(pred.predictions, ex[name])
            print(name, json.dumps(results[name]))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(a.output_dir))
    tok.save_pretrained(str(a.output_dir))
    (a.output_dir / "metrics.json").write_text(json.dumps({"model": a.model, "args": {k: str(v) for k, v in vars(a).items()}, "document_level": results}, indent=2))
    print(f"Saved to {a.output_dir}. Set PREDICTOR_ENABLED=true and PREDICTOR_MODEL_PATH={a.output_dir}")


if __name__ == "__main__":
    main()

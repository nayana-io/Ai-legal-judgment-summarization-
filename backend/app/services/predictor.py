"""Optional outcome prediction (allowed vs dismissed) with a fine-tuned InLegalBERT classifier.

Train with ``ml/finetune_outcome.py`` on ILDC, then set PREDICTOR_ENABLED=true and PREDICTOR_MODEL_PATH.
Long judgments are encoded as 512-token windows taken from the END of the text (the part carrying
most signal in published ILDC work) and averaged with position weights. Explanations use occlusion:
remove one sentence, re-score, and report the largest probability changes.

Published ILDC accuracy is only around 60-78%. Treat this as an experimental research module.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from app.services.chunker import split_sentences
from app.services.outcome import detect_outcome

logger = logging.getLogger(__name__)
NOTE = (
    "Experimental prediction from a model trained on a public dataset; typical accuracy is roughly 60-78%. "
    "It is not a forecast of what a court will do and must not be used as legal advice."
)


def strip_decision(text: str) -> tuple[str, bool]:
    """Remove the written decision (operative paragraph onwards) so the model predicts rather than reads it."""
    outcome, sentence = detect_outcome(text, tail_chars=4000)
    if sentence is None:
        return text, False
    pos = text.rfind(sentence[:80], max(0, len(text) - 4500))
    if pos < 0:
        return text, False
    cut = text.rfind("\n\n", 0, pos)
    return text[: cut if cut > 0 else pos], True


class OutcomePredictor:
    def __init__(self, path: str, max_windows: int = 4):
        self.path, self.max_windows = path, max_windows
        self._lock = threading.Lock()
        self._loaded = None

    def _load(self):
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    import torch
                    from transformers import AutoModelForSequenceClassification, AutoTokenizer

                    tok = AutoTokenizer.from_pretrained(self.path)
                    model = AutoModelForSequenceClassification.from_pretrained(self.path).eval()
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model.to(device)
                    label2id = {k.lower(): v for k, v in model.config.label2id.items()}
                    self._loaded = (tok, model, torch, device, int(label2id.get("allowed", 1)))
        return self._loaded

    def _windows(self, text: str) -> list[list[int]]:
        tok = self._load()[0]
        ids = tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        size = min(510, tok.model_max_length - 2 if tok.model_max_length < 10**6 else 510)
        wins = [ids[i : i + size] for i in range(0, len(ids), size)] or [[]]
        return wins[-self.max_windows :]

    def _prob_allowed(self, text: str) -> float:
        tok, model, torch, device, allowed_idx = self._load()
        wins = self._windows(text)
        batch = [tok.build_inputs_with_special_tokens(w) for w in wins]
        width = max(len(b) for b in batch)
        pad = tok.pad_token_id or 0
        input_ids = torch.tensor([b + [pad] * (width - len(b)) for b in batch], device=device)
        mask = torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in batch], device=device)
        with torch.no_grad():
            probs = torch.softmax(model(input_ids=input_ids, attention_mask=mask).logits, dim=-1)[:, allowed_idx]
        weights = torch.arange(1, len(wins) + 1, dtype=probs.dtype, device=device)  # later windows count more
        return float((probs * weights).sum() / weights.sum())

    def predict(self, text: str, *, blind: bool = True, explain_top_n: int = 12) -> dict:
        removed = False
        if blind:
            text, removed = strip_decision(text)
        p_allowed = self._prob_allowed(text)
        label = "allowed" if p_allowed >= 0.5 else "dismissed"
        p_label = p_allowed if label == "allowed" else 1 - p_allowed
        tail_start = max(0, len(text) - 6000)
        sentences = [(s, e) for s, e in split_sentences(text, tail_start) if e - s > 40][-explain_top_n:]
        effects = []
        for s, e in sentences:
            reduced = text[:s] + text[e:]
            p2 = self._prob_allowed(reduced)
            p2_label = p2 if label == "allowed" else 1 - p2
            delta = p_label - p2_label  # >0: the sentence pushed towards the predicted outcome
            effects.append({"text": re.sub(r"\s+", " ", text[s:e]).strip()[:400], "delta": round(delta, 4),
                            "effect": "supports" if delta > 0 else "opposes", "char_start": s, "char_end": e})
        effects.sort(key=lambda x: -abs(x["delta"]))
        return {"label": label, "prob_allowed": round(p_allowed, 4), "confidence": round(p_label, 4),
                "decision_text_removed": removed, "explanation": effects[:5], "note": NOTE}


def build_predictor(settings) -> OutcomePredictor | None:
    if not settings.predictor_enabled:
        return None
    if not settings.predictor_model_path or not Path(settings.predictor_model_path).exists():
        logger.warning("PREDICTOR_ENABLED=true but PREDICTOR_MODEL_PATH is missing; prediction disabled")
        return None
    return OutcomePredictor(settings.predictor_model_path, settings.predictor_max_windows)

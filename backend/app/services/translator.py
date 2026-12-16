"""Translation into Indian languages: IndicTrans2 (AI4Bharat) or an LLM fallback."""
from __future__ import annotations

import importlib.util
import json
import logging
import threading
from abc import ABC, abstractmethod

from app.core.config import LANGUAGES
from app.llm import prompts
from app.llm.base import extract_json
from app.services.chunker import split_sentences

logger = logging.getLogger(__name__)


class Translator(ABC):
    name = "translator"
    batch_size = 8

    @abstractmethod
    def _translate_sentences(self, sentences: list[str], target: str) -> list[str]: ...

    def translate(self, texts: list[str], target: str) -> list[str]:
        """Translate English texts sentence by sentence (long inputs hurt translation quality)."""
        if target not in LANGUAGES or target == "en":
            return list(texts)
        pieces: list[list[str]] = []
        flat: list[str] = []
        for t in texts:
            sents = [t[s:e].strip() for s, e in split_sentences(t)] or [t]
            sents = [s for s in sents if s] or [t]
            pieces.append(sents)
            flat.extend(sents)
        unique = list(dict.fromkeys(flat))
        done: dict[str, str] = {}
        for i in range(0, len(unique), self.batch_size):
            batch = unique[i : i + self.batch_size]
            for src, out in zip(batch, self._translate_sentences(batch, target)):
                done[src] = out
        return [" ".join(done.get(s, s) for s in sents) for sents in pieces]


class IndicTrans2Translator(Translator):
    name = "indictrans2"

    def __init__(self, model_name: str, device: str | None = None):
        self.model_name, self.device = model_name, device
        self._loaded = None
        self._lock = threading.Lock()

    def _load(self):
        if self._loaded is None:
            with self._lock:
                if self._loaded is None:
                    import torch
                    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                    try:
                        from IndicTransToolkit.processor import IndicProcessor
                    except ImportError:  # newer toolkit versions export it at the top level
                        from IndicTransToolkit import IndicProcessor
                    device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
                    logger.info("Loading IndicTrans2 model %s on %s", self.model_name, device)
                    tok = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
                    model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, trust_remote_code=True).to(device)
                    model.eval()
                    self._loaded = (tok, model, IndicProcessor(inference=True), device, torch)
        return self._loaded

    def _translate_sentences(self, sentences, target):
        tok, model, ip, device, torch = self._load()
        tgt = LANGUAGES[target]["indictrans"]
        batch = ip.preprocess_batch(sentences, src_lang="eng_Latn", tgt_lang=tgt)
        inputs = tok(batch, truncation=True, padding="longest", return_tensors="pt", return_attention_mask=True).to(device)
        with torch.no_grad():
            generated = model.generate(**inputs, use_cache=True, min_length=0, max_length=256, num_beams=5, num_return_sequences=1)
        decoded = tok.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        return ip.postprocess_batch(decoded, lang=tgt)


class LLMTranslator(Translator):
    name = "llm"
    batch_size = 12

    def __init__(self, llm):
        self.llm = llm

    def _translate_sentences(self, sentences, target):
        language = LANGUAGES[target]["name"]
        raw = self.llm.complete(
            prompts.TRANSLATE_SYSTEM, prompts.translate_prompt(language, json.dumps(sentences, ensure_ascii=False)), json_mode=False
        )
        try:
            out = extract_json(raw)
            if isinstance(out, list) and len(out) == len(sentences):
                return [str(x) for x in out]
        except ValueError:
            pass
        logger.warning("LLM translation batch was malformed; translating sentence by sentence")
        result = []
        for s in sentences:
            single = self.llm.complete(prompts.TRANSLATE_SYSTEM, prompts.translate_prompt(language, json.dumps([s], ensure_ascii=False)))
            try:
                arr = extract_json(single)
                result.append(str(arr[0]) if isinstance(arr, list) and arr else s)
            except ValueError:
                result.append(s)
        return result


def build_translator(settings, llm) -> Translator | None:
    backend = settings.translation_backend
    have_indic = importlib.util.find_spec("IndicTransToolkit") is not None and importlib.util.find_spec("transformers") is not None
    if backend == "none":
        return None
    if backend == "indictrans2" or (backend == "auto" and have_indic):
        if not have_indic:
            raise RuntimeError("TRANSLATION_BACKEND=indictrans2 needs transformers and IndicTransToolkit (requirements-ml.txt)")
        return IndicTrans2Translator(settings.indictrans_model, settings.embedding_device)
    if backend == "llm" or (backend == "auto" and llm is not None):
        if llm is None:
            raise RuntimeError("TRANSLATION_BACKEND=llm needs LLM_PROVIDER to be configured")
        return LLMTranslator(llm)
    if backend not in ("auto",):
        raise RuntimeError(f"Unknown TRANSLATION_BACKEND '{backend}'")
    return None

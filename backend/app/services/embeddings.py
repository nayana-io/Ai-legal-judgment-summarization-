"""Embedding backends.

* ``SentenceTransformerEmbedder`` - real semantic embeddings (default: multilingual-e5-base;
  BAAI/bge-m3 is a stronger, larger alternative; law-ai/InLegalBERT can be used via a
  sentence-transformers mean-pooling wrapper).
* ``HashingEmbedder`` - offline, dependency-free bag-of-words hashing. It is *lexical*, not
  semantic. It exists so tests and a first demo run on a laptop with no model downloads.
"""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
import re
import threading
from collections import Counter
from collections.abc import Sequence

import numpy as np

logger = logging.getLogger(__name__)

_STOP = frozenset(
    "the a an of and or to in on for by with as at is are was were be been this that these those it its he she "
    "they his her their him them from which who whom whose not no but if then than so such shall may can could "
    "would should has have had do does did under over into upon any all also said hereinafter herein thereof "
    "thereto".split()
)
_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    kind = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        toks = [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and (len(t) > 1 or t.isdigit())]
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        v = np.zeros(self.dim, dtype=np.float32)
        for feat, count in Counter(feats).items():
            h = int.from_bytes(hashlib.md5(feat.encode("utf-8")).digest()[:8], "little")
            v[h % self.dim] += (1.0 if (h >> 63) & 1 else -1.0) * (1.0 + math.log(count))
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class SentenceTransformerEmbedder:
    kind = "sentence-transformers"

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 32):
        self.model_name = model_name
        self.name = f"st:{model_name}"
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._dim: int | None = None
        self._lock = threading.Lock()
        e5 = "e5" in model_name.lower()  # E5 models expect "query: " / "passage: " prefixes
        self._doc_prefix = "passage: " if e5 else ""
        self._query_prefix = "query: " if e5 else ""

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("Loading embedding model %s", self.model_name)
                    model = SentenceTransformer(self.model_name, device=self.device)
                    model.max_seq_length = min(512, model.max_seq_length or 512)
                    self._dim = int(model.get_sentence_embedding_dimension())
                    self._model = model
        return self._model

    @property
    def dim(self) -> int:
        self._load()
        assert self._dim is not None
        return self._dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        arr = self._load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True
        )
        return arr.astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([self._doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([self._query_prefix + text])[0]


def build_embedder(settings):
    backend = settings.embedding_backend
    if backend in ("auto", "sentence-transformers"):
        if importlib.util.find_spec("sentence_transformers") is not None:
            return SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_device, settings.embedding_batch_size)
        if backend == "sentence-transformers":
            raise RuntimeError(
                "EMBEDDING_BACKEND=sentence-transformers but the package is missing. "
                "Run `pip install -r requirements-ml.txt`, or set EMBEDDING_BACKEND=hashing for a lexical demo."
            )
        logger.warning(
            "sentence-transformers is not installed: using the HASHING embedder. Search will be lexical, "
            "not semantic. Install requirements-ml.txt for real semantic search."
        )
    elif backend != "hashing":
        raise RuntimeError(f"Unknown EMBEDDING_BACKEND '{backend}'")
    return HashingEmbedder()

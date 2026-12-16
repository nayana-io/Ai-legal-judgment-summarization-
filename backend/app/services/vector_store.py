"""Vector stores behind one interface: pgvector (production), FAISS and numpy (laptop/dev).

Vectors are L2-normalised, so inner product == cosine similarity for every backend.
Each embedding model gets its own namespace (file / table), so switching models never mixes
incompatible vectors; run ``scripts/reindex.py`` after changing the embedding model.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
from abc import ABC, abstractmethod
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

Hit = tuple[int, int, float]  # (chunk_id, judgment_id, score)


class VectorStore(ABC):
    backend: str = "base"

    @abstractmethod
    def upsert(self, chunk_ids: Sequence[int], judgment_id: int, vectors: np.ndarray) -> None: ...

    @abstractmethod
    def delete_judgment(self, judgment_id: int) -> None: ...

    @abstractmethod
    def search(
        self,
        query: np.ndarray,
        k: int,
        judgment_ids: Collection[int] | None = None,
        exclude_judgment_id: int | None = None,
    ) -> list[Hit]: ...

    @abstractmethod
    def get_judgment_vectors(self, judgment_id: int) -> np.ndarray: ...

    @abstractmethod
    def count(self) -> int: ...


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


class NumpyVectorStore(VectorStore):
    """Exact search over an in-memory matrix persisted as .npz. Fine up to ~200k chunks."""

    backend = "numpy"

    def __init__(self, path: Path, dim: int):
        self.path, self.dim = path, dim
        self._lock = threading.RLock()
        self._ids = np.empty(0, dtype=np.int64)
        self._jids = np.empty(0, dtype=np.int64)
        self._mat = np.empty((0, dim), dtype=np.float32)
        if path.exists():
            z = np.load(path)
            if z["mat"].shape[1] != dim:
                raise RuntimeError(f"{path} has dim {z['mat'].shape[1]}, expected {dim}; run scripts/reindex.py")
            self._ids, self._jids, self._mat = z["ids"], z["jids"], z["mat"]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, ids=self._ids, jids=self._jids, mat=self._mat)
        tmp.replace(self.path)

    def upsert(self, chunk_ids, judgment_id, vectors):
        ids = np.asarray(chunk_ids, dtype=np.int64)
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        with self._lock:
            keep = ~np.isin(self._ids, ids)
            self._ids = np.concatenate([self._ids[keep], ids])
            self._jids = np.concatenate([self._jids[keep], np.full(len(ids), judgment_id, dtype=np.int64)])
            self._mat = np.vstack([self._mat[keep], vecs])
            self._save()

    def delete_judgment(self, judgment_id):
        with self._lock:
            keep = self._jids != judgment_id
            if not keep.all():
                self._ids, self._jids, self._mat = self._ids[keep], self._jids[keep], self._mat[keep]
                self._save()

    def search(self, query, k, judgment_ids=None, exclude_judgment_id=None):
        with self._lock:
            if len(self._ids) == 0:
                return []
            mask = np.ones(len(self._ids), dtype=bool)
            if judgment_ids is not None:
                mask &= np.isin(self._jids, np.fromiter(judgment_ids, dtype=np.int64))
            if exclude_judgment_id is not None:
                mask &= self._jids != exclude_judgment_id
            idx = np.flatnonzero(mask)
            if idx.size == 0:
                return []
            scores = self._mat[idx] @ np.asarray(query, dtype=np.float32)
            top = np.argsort(-scores)[:k]
            return [(int(self._ids[idx[i]]), int(self._jids[idx[i]]), float(scores[i])) for i in top]

    def get_judgment_vectors(self, judgment_id):
        with self._lock:
            return self._mat[self._jids == judgment_id].copy()

    def count(self):
        return int(len(self._ids))


class FaissVectorStore(VectorStore):
    """Exact inner-product index (IndexFlatIP) with id mapping; swap in IVF/HNSW for very large corpora."""

    backend = "faiss"

    def __init__(self, path: Path, dim: int):
        import faiss

        self._faiss = faiss
        self.dim = dim
        self.index_path = path.with_suffix(".faiss")
        self.meta_path = path.with_suffix(".meta.npz")
        self._lock = threading.RLock()
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            if self.index.d != dim:
                raise RuntimeError(f"{self.index_path} has dim {self.index.d}, expected {dim}; run scripts/reindex.py")
            meta = np.load(self.meta_path)
            self._jid_of = dict(zip(meta["ids"].tolist(), meta["jids"].tolist()))
        else:
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
            self._jid_of: dict[int, int] = {}

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self.index, str(self.index_path))
        ids = np.fromiter(self._jid_of.keys(), dtype=np.int64, count=len(self._jid_of))
        jids = np.fromiter(self._jid_of.values(), dtype=np.int64, count=len(self._jid_of))
        np.savez(self.meta_path, ids=ids, jids=jids)

    def upsert(self, chunk_ids, judgment_id, vectors):
        ids = np.asarray(chunk_ids, dtype=np.int64)
        with self._lock:
            existing = [i for i in ids.tolist() if i in self._jid_of]
            if existing:
                self.index.remove_ids(np.asarray(existing, dtype=np.int64))
            self.index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids)
            for i in ids.tolist():
                self._jid_of[i] = judgment_id
            self._save()

    def delete_judgment(self, judgment_id):
        with self._lock:
            ids = [c for c, j in self._jid_of.items() if j == judgment_id]
            if ids:
                self.index.remove_ids(np.asarray(ids, dtype=np.int64))
                for c in ids:
                    del self._jid_of[c]
                self._save()

    def search(self, query, k, judgment_ids=None, exclude_judgment_id=None):
        with self._lock:
            n = self.index.ntotal
            if n == 0:
                return []
            allowed = set(judgment_ids) if judgment_ids is not None else None
            fetch = min(n, k if allowed is None and exclude_judgment_id is None else max(k * 10, 50))
            q = np.asarray(query, dtype=np.float32).reshape(1, -1)
            while True:  # over-fetch then post-filter; widen until k hits or the index is exhausted
                scores, ids = self.index.search(q, fetch)
                out: list[Hit] = []
                for score, cid in zip(scores[0], ids[0]):
                    if cid < 0:
                        continue
                    jid = self._jid_of.get(int(cid))
                    if jid is None or (allowed is not None and jid not in allowed) or jid == exclude_judgment_id:
                        continue
                    out.append((int(cid), jid, float(score)))
                    if len(out) >= k:
                        break
                if len(out) >= k or fetch >= n:
                    return out
                fetch = min(n, fetch * 4)

    def get_judgment_vectors(self, judgment_id):
        with self._lock:
            ids = [c for c, j in self._jid_of.items() if j == judgment_id]
            if not ids:
                return np.empty((0, self.dim), dtype=np.float32)
            return np.vstack([self.index.reconstruct(int(i)) for i in ids]).astype(np.float32)

    def count(self):
        return int(self.index.ntotal)


class PgVectorStore(VectorStore):
    """PostgreSQL + pgvector with an HNSW cosine index. Requires the `vector` extension.

    Queries on small corpora (<= EXACT_SCAN_MAX_ROWS vectors) and filtered queries use an exact scan, so
    results match the numpy/FAISS backends; very large unfiltered corpora use approximate HNSW search.
    """

    backend = "pgvector"

    def __init__(self, engine, table: str, dim: int):
        from sqlalchemy import text

        if not re.fullmatch(r"[a-z0-9_]{1,60}", table):
            raise ValueError(f"unsafe table name {table!r}")
        self.engine, self.table, self.dim = engine, table, dim
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(
                text(
                    f"CREATE TABLE IF NOT EXISTS {table} ("
                    f"chunk_id BIGINT PRIMARY KEY, judgment_id BIGINT NOT NULL, embedding vector({dim}) NOT NULL)"
                )
            )
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS {table}_jid ON {table} (judgment_id)"))
        try:  # HNSW needs pgvector >= 0.5; exact scan still works without it
            with engine.begin() as conn:
                conn.execute(text(f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} USING hnsw (embedding vector_cosine_ops)"))
        except Exception as exc:  # pragma: no cover - depends on server version
            logger.warning("Could not create HNSW index (%s); falling back to exact search", exc)

    EXACT_SCAN_MAX_ROWS = 20_000  # up to this many vectors an exact scan is fast and gives exact results

    def _exact_scan_preferred(self, conn, filtered: bool) -> bool:
        from sqlalchemy import text

        if filtered:
            return True
        n = conn.execute(text(f"SELECT COUNT(*) FROM (SELECT 1 FROM {self.table} LIMIT :lim) t"), {"lim": self.EXACT_SCAN_MAX_ROWS + 1}).scalar_one()
        return n <= self.EXACT_SCAN_MAX_ROWS

    @staticmethod
    def _lit(vec: np.ndarray) -> str:
        return "[" + ",".join(f"{float(x):.7g}" for x in vec) + "]"

    def upsert(self, chunk_ids, judgment_id, vectors):
        from sqlalchemy import text

        rows = [{"cid": int(c), "jid": int(judgment_id), "emb": self._lit(v)} for c, v in zip(chunk_ids, vectors)]
        if not rows:
            return
        sql = text(
            f"INSERT INTO {self.table} (chunk_id, judgment_id, embedding) VALUES (:cid, :jid, CAST(:emb AS vector)) "
            "ON CONFLICT (chunk_id) DO UPDATE SET judgment_id = EXCLUDED.judgment_id, embedding = EXCLUDED.embedding"
        )
        with self.engine.begin() as conn:
            conn.execute(sql, rows)

    def delete_judgment(self, judgment_id):
        from sqlalchemy import text

        with self.engine.begin() as conn:
            conn.execute(text(f"DELETE FROM {self.table} WHERE judgment_id = :j"), {"j": int(judgment_id)})

    def search(self, query, k, judgment_ids=None, exclude_judgment_id=None):
        from sqlalchemy import bindparam, text

        where, params = [], {"q": self._lit(query), "k": int(k)}
        if judgment_ids is not None:
            if not judgment_ids:
                return []
            where.append("judgment_id IN :jids")
            params["jids"] = [int(j) for j in judgment_ids]
        if exclude_judgment_id is not None:
            where.append("judgment_id <> :excl")
            params["excl"] = int(exclude_judgment_id)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        stmt = text(
            f"SELECT chunk_id, judgment_id, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM {self.table} "
            f"{clause} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k"
        )
        if judgment_ids is not None:
            stmt = stmt.bindparams(bindparam("jids", expanding=True))
        with self.engine.begin() as conn:
            if self._exact_scan_preferred(conn, filtered=bool(where)):
                # Exact results: small corpora and filtered queries (an HNSW scan post-filters and can miss rows).
                conn.execute(text("SET LOCAL enable_indexscan = off"))
            else:
                try:  # large unfiltered corpus: approximate HNSW search with a wider candidate list
                    conn.execute(text(f"SET LOCAL hnsw.ef_search = {max(200, min(1000, int(k)))}"))
                except Exception:  # pragma: no cover - older pgvector without HNSW
                    pass
            rows = conn.execute(stmt, params).all()
        return [(int(r[0]), int(r[1]), float(r[2])) for r in rows]

    def get_judgment_vectors(self, judgment_id):
        from sqlalchemy import text

        with self.engine.begin() as conn:
            rows = conn.execute(
                text(f"SELECT embedding::text FROM {self.table} WHERE judgment_id = :j"), {"j": int(judgment_id)}
            ).all()
        if not rows:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.array([[float(x) for x in r[0].strip("[]").split(",")] for r in rows], dtype=np.float32)

    def count(self):
        from sqlalchemy import text

        with self.engine.begin() as conn:
            return int(conn.execute(text(f"SELECT COUNT(*) FROM {self.table}")).scalar_one())


def build_vector_store(settings, embedder, engine) -> VectorStore:
    backend = settings.vector_backend
    if backend == "auto":
        backend = "pgvector" if settings.is_postgres else "numpy"
    slug = slugify(embedder.name)
    dim = embedder.dim
    if backend == "pgvector":
        if not settings.is_postgres:
            raise RuntimeError("VECTOR_BACKEND=pgvector needs a PostgreSQL DATABASE_URL")
        table = f"chunk_vectors_{slug}"
        if len(table) > 55:
            table = table[:48] + "_" + hashlib.md5(slug.encode()).hexdigest()[:6]
        return PgVectorStore(engine, table, dim)
    path = settings.vectors_dir / f"{slug}.npz"
    if backend == "faiss":
        return FaissVectorStore(path, dim)
    if backend == "numpy":
        return NumpyVectorStore(path, dim)
    raise RuntimeError(f"Unknown VECTOR_BACKEND '{backend}'")

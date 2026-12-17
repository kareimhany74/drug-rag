"""Vector index backed by Supabase (pgvector) with local NumPy fallback."""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from utils.helpers import get_logger

logger = get_logger(__name__)

EMBEDDINGS_FILE = "embeddings.npy"
CHUNKS_FILE = "chunks.json.gz"
MANIFEST_FILE = "manifest.json"
INDEX_FORMAT_VERSION = 1


class IndexNotFound(FileNotFoundError):
    pass


class IndexCorrupt(ValueError):
    pass


@dataclass
class Hit:
    chunk_id: str
    text: str
    metadata: dict[str, Any]
    similarity: float

    @property
    def doc_id(self) -> str:
        return str(self.metadata.get("doc_id", self.chunk_id))

    @property
    def doc_type(self) -> str:
        return str(self.metadata.get("doc_type", ""))


def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, condition in where.items():
        if condition is None or condition == [] or condition == "":
            continue
        val = metadata.get(key)
        if isinstance(condition, dict):
            if "$ne" in condition and val == condition["$ne"]:
                return False
            if "$in" in condition and val not in set(condition["$in"]):
                return False
            if "$eq" in condition and val != condition["$eq"]:
                return False
        elif isinstance(condition, (list, tuple, set)):
            if val not in set(condition):
                return False
        else:
            if val != condition:
                return False
    return True


def _condition_mask(values: list[Any], condition: Any) -> np.ndarray:
    if isinstance(condition, dict):
        if "$ne" in condition:
            target = condition["$ne"]
            return np.array([v != target for v in values], dtype=bool)
        if "$in" in condition:
            allowed = set(condition["$in"])
            return np.array([v in allowed for v in values], dtype=bool)
        if "$eq" in condition:
            target = condition["$eq"]
            return np.array([v == target for v in values], dtype=bool)
        raise ValueError(f"Unsupported filter operator in {condition!r}")
    if isinstance(condition, (list, tuple, set)):
        allowed = set(condition)
        return np.array([v in allowed for v in values], dtype=bool)
    return np.array([v == condition for v in values], dtype=bool)


class VectorIndex:
    def __init__(self, ids: list[str], texts: list[str], metadatas: list[dict], vectors: np.ndarray,
                 manifest: dict | None = None, supabase_client: Any = None) -> None:
        if not (len(ids) == len(texts) == len(metadatas) == len(vectors)):
            raise IndexCorrupt(
                f"Index parts disagree: {len(ids)} ids, {len(texts)} texts, "
                f"{len(metadatas)} metadatas, {len(vectors)} vectors"
            )
        if len(set(ids)) != len(ids):
            raise IndexCorrupt("Duplicate chunk ids in the index")
        vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = vectors / norms
        self.ids = ids
        self.texts = texts
        self.metadatas = metadatas
        self.manifest = manifest or {}
        self.supabase = supabase_client
        self._columns: dict[str, list[Any]] = {}

    @classmethod
    def _init_supabase(cls) -> Any:
        url = os.environ.get("SUPABASE_URL", "").strip()
        key = os.environ.get("SUPABASE_KEY", "").strip()
        if not url or not key:
            return None
        try:
            from supabase import create_client
            client = create_client(url, key)
            logger.info("Connected to Supabase pgvector database")
            return client
        except Exception as exc:
            logger.warning("Failed to initialize Supabase client: %s", exc)
            return None

    # -- loading ------------------------------------------------------------------
    @classmethod
    def load(cls, index_dir: Path) -> "VectorIndex":
        index_dir = Path(index_dir)
        supabase_client = cls._init_supabase()
        manifest_path = index_dir / MANIFEST_FILE
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

        # Load local metadata/vectors if present (keeps __len__ & dimension working cleanly)
        paths = [index_dir / name for name in (EMBEDDINGS_FILE, CHUNKS_FILE, MANIFEST_FILE)]
        if all(p.exists() for p in paths):
            if int(manifest.get("format_version", 0)) != INDEX_FORMAT_VERSION:
                raise IndexCorrupt("Index format version mismatch: rebuild with `python build_index.py`.")
            with gzip.open(index_dir / CHUNKS_FILE, "rt", encoding="utf-8") as handle:
                chunks = json.load(handle)
            vectors = np.load(index_dir / EMBEDDINGS_FILE, allow_pickle=False)
            index = cls(chunks["ids"], chunks["texts"], chunks["metadatas"], vectors, manifest,
                        supabase_client=supabase_client)
            backend = "Supabase pgvector" if supabase_client else "local NumPy"
            logger.info("Loaded vector index (%s): %d chunks x %d dims", backend, len(index), index.dimension)
            return index

        if supabase_client is not None:
            return cls([], [], [], np.zeros((0, int(manifest.get("dimension", 768))), dtype=np.float32),
                       manifest, supabase_client=supabase_client)

        missing = [p.name for p in paths if not p.exists()]
        raise IndexNotFound(
            f"Vector index not found in {index_dir} (missing {', '.join(missing)}) "
            "and SUPABASE_URL/SUPABASE_KEY are not configured."
        )

    # -- properties ---------------------------------------------------------------
    def __len__(self) -> int:
        if self.ids:
            return len(self.ids)
        return int(self.manifest.get("count", 0))

    @property
    def dimension(self) -> int:
        if self.vectors.ndim == 2 and self.vectors.shape[1] > 0:
            return int(self.vectors.shape[1])
        return int(self.manifest.get("dimension", 768))

    def column(self, key: str) -> list[Any]:
        if key not in self._columns:
            self._columns[key] = [m.get(key) for m in self.metadatas]
        return self._columns[key]

    # -- search -----------------------------------------------------------------------
    def mask(self, where: dict[str, Any] | None) -> np.ndarray:
        """Boolean mask for an AND of conditions: value, list (in), {"$ne"|"$in"|"$eq": ...}."""
        result = np.ones(len(self.ids), dtype=bool)
        for key, condition in (where or {}).items():
            if condition is None or condition == [] or condition == "":
                continue
            result &= _condition_mask(self.column(key), condition)
        return result

    def _search_supabase(self, query_vec: list[float], top_k: int,
                         where: dict[str, Any] | None = None) -> list[Hit] | None:
        if self.supabase is None:
            return None
        try:
            # Fetch extra candidates if we need to apply metadata filters
            fetch_k = top_k * 5 if where else top_k
            resp = self.supabase.rpc(
                "match_rag_chunks",
                {
                    "query_embedding": query_vec,
                    "match_count": fetch_k,
                    "match_threshold": 0.0,
                },
            ).execute()
            rows = resp.data or []
            hits: list[Hit] = []
            for row in rows:
                meta = row.get("metadata") or {}
                if not _matches_where(meta, where):
                    continue
                hits.append(
                    Hit(
                        chunk_id=str(row.get("id", "")),
                        text=str(row.get("content", "")),
                        metadata=meta,
                        similarity=float(row.get("similarity", 0.0)),
                    )
                )
                if len(hits) >= top_k:
                    break
            return hits
        except Exception as exc:
            logger.warning("Supabase search failed, falling back to local index: %s", exc)
            return None

    def search(self, query_vector: np.ndarray, top_k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        if top_k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(q))
        if norm == 0:
            raise ValueError("Query vector is all zeros")
        q = q / norm

        # 1. Primary path: Supabase pgvector RPC
        if self.supabase is not None:
            sb_hits = self._search_supabase(q.tolist(), top_k, where)
            if sb_hits is not None:
                return sb_hits

        # 2. Fallback: local NumPy matrix-vector product
        if not self.ids:
            return []
        if q.shape[0] != self.dimension:
            raise ValueError(f"Query dimension {q.shape[0]} != index dimension {self.dimension}")
        candidates = np.flatnonzero(self.mask(where))
        if candidates.size == 0:
            return []
        sims = self.vectors[candidates] @ q
        k = min(top_k, candidates.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [
            Hit(
                chunk_id=self.ids[candidates[i]],
                text=self.texts[candidates[i]],
                metadata=dict(self.metadatas[candidates[i]]),
                similarity=float(sims[i]),
            )
            for i in top
        ]


def save_index(index_dir: Path, ids: list[str], texts: list[str], metadatas: list[dict], vectors: np.ndarray,
               manifest: dict) -> dict[str, int]:
    """Write the three index files atomically-ish (temp file + rename). Returns file sizes."""
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise IndexCorrupt("Refusing to save: some vectors are all zeros (not embedded)")
    vectors16 = (vectors / norms).astype(np.float16)

    tmp_npy = index_dir / (EMBEDDINGS_FILE + ".tmp.npy")
    np.save(tmp_npy, vectors16, allow_pickle=False)
    tmp_npy.replace(index_dir / EMBEDDINGS_FILE)

    tmp_chunks = index_dir / (CHUNKS_FILE + ".tmp")
    with gzip.open(tmp_chunks, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump({"ids": ids, "texts": texts, "metadatas": metadatas}, handle, ensure_ascii=False,
                  separators=(",", ":"))
    tmp_chunks.replace(index_dir / CHUNKS_FILE)

    manifest = {**manifest, "format_version": INDEX_FORMAT_VERSION, "count": len(ids),
                "dimension": int(vectors.shape[1])}
    (index_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {name: (index_dir / name).stat().st_size for name in (EMBEDDINGS_FILE, CHUNKS_FILE, MANIFEST_FILE)}
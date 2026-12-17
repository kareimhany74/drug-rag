"""In-memory vector index loaded from files committed to the repository.

Files in ``data/index/`` (written by ``build_index.py``):

* ``embeddings.npy``  - float16 matrix (n_chunks x dimension), rows L2-normalised
* ``chunks.json.gz``  - {"ids": [...], "texts": [...], "metadatas": [...]}
* ``manifest.json``   - embedding model, dimension, style, dataset facts

Search is exact (brute force): one matrix-vector product over ~2,000 rows
takes about a millisecond, so no approximate index is needed. Because rows
and queries are unit vectors, the dot product *is* the cosine similarity
(range -1..1). The value shown in the UI is that cosine similarity, not a
converted distance.
"""

from __future__ import annotations

import gzip
import json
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
                 manifest: dict | None = None) -> None:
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
        self.vectors = vectors / norms  # re-normalise after float16 storage
        self.ids = ids
        self.texts = texts
        self.metadatas = metadatas
        self.manifest = manifest or {}
        self._columns: dict[str, list[Any]] = {}

    # -- loading ------------------------------------------------------------------
    @classmethod
    def load(cls, index_dir: Path) -> "VectorIndex":
        index_dir = Path(index_dir)
        paths = [index_dir / name for name in (EMBEDDINGS_FILE, CHUNKS_FILE, MANIFEST_FILE)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise IndexNotFound(
                f"Vector index not found in {index_dir} (missing {', '.join(missing)}). "
                "Run `python build_index.py` locally with your GEMINI_API_KEY, then commit data/index/."
            )
        manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
        if int(manifest.get("format_version", 0)) != INDEX_FORMAT_VERSION:
            raise IndexCorrupt("Index format version mismatch: rebuild with `python build_index.py`.")
        with gzip.open(index_dir / CHUNKS_FILE, "rt", encoding="utf-8") as handle:
            chunks = json.load(handle)
        vectors = np.load(index_dir / EMBEDDINGS_FILE, allow_pickle=False)
        index = cls(chunks["ids"], chunks["texts"], chunks["metadatas"], vectors, manifest)
        expected_dim = int(manifest.get("dimension", index.dimension))
        if index.dimension != expected_dim:
            raise IndexCorrupt(f"Vectors have dimension {index.dimension}, manifest says {expected_dim}")
        logger.info("Loaded vector index: %d chunks x %d dims (%s)", len(index), index.dimension,
                    manifest.get("embedding_model"))
        return index

    # -- properties ---------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.ids)

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 and len(self.vectors) else 0

    def column(self, key: str) -> list[Any]:
        if key not in self._columns:
            self._columns[key] = [m.get(key) for m in self.metadatas]
        return self._columns[key]

    # -- search -----------------------------------------------------------------------
    def mask(self, where: dict[str, Any] | None) -> np.ndarray:
        """Boolean mask for an AND of conditions: value, list (in), {"$ne"|"$in"|"$eq": ...}."""
        result = np.ones(len(self), dtype=bool)
        for key, condition in (where or {}).items():
            if condition is None or condition == [] or condition == "":
                continue
            result &= _condition_mask(self.column(key), condition)
        return result

    def search(self, query_vector: np.ndarray, top_k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        if top_k <= 0 or not len(self):
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dimension:
            raise ValueError(f"Query dimension {q.shape[0]} != index dimension {self.dimension}")
        norm = float(np.linalg.norm(q))
        if norm == 0:
            raise ValueError("Query vector is all zeros")
        q = q / norm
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

"""One-time (local) index builder: CSV → documents → chunks → Gemini embeddings → data/index/.

    python build_index.py --dry-run     # check the data pipeline, no API calls
    python build_index.py               # embed everything (resumes if interrupted)
    python build_index.py --force       # ignore saved vectors and embed again

Needs GEMINI_API_KEY (in .env or the environment). Commit the resulting
data/index/ folder; the deployed API only reads those files.

Re-running is cheap: vectors whose chunk text did not change are reused, and
progress is checkpointed after every batch in data/index/.cache/ (git-ignored),
so an interrupted run (rate limits, network) continues where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag.config import load_settings  # noqa: E402  (also loads .env)
from rag.embeddings import (  # noqa: E402
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL,
    GeminiEmbedder,
    embedding_style,
)
from rag.vector_index import CHUNKS_FILE, EMBEDDINGS_FILE, MANIFEST_FILE, VectorIndex, save_index  # noqa: E402
from utils.helpers import setup_logging  # noqa: E402

INDEX_DIR = ROOT / "data" / "index"
CACHE_DIR = INDEX_DIR / ".cache"

# Metadata field -> codebook column, for the UI's filter drop-downs.
FILTER_FIELDS = {"gender": "Gender", "age_group": "Age", "country": "Country",
                 "education": "Education", "ethnicity": "Ethnicity"}


def prepare(dataset: Path, chunk_size: int, chunk_overlap: int, fix_headers: str):
    from ingestion.chunking import chunk_documents
    from ingestion.data_loader import load_dataset, profile_dataset
    from ingestion.documents import build_documents
    from ingestion.preprocessing import preprocess

    df = load_dataset(dataset, fix_headers=fix_headers)
    profile = profile_dataset(df, dataset)
    clean = preprocess(df)
    documents = build_documents(clean, profile)
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    return profile, documents, chunks


def load_reusable_vectors(model: str, dim: int, style: str) -> dict[str, np.ndarray]:
    """content_hash -> vector, from the existing index and the checkpoint cache."""
    found: dict[str, np.ndarray] = {}
    try:
        old = VectorIndex.load(INDEX_DIR)
        m = old.manifest
        if (m.get("embedding_model"), int(m.get("dimension", 0)), m.get("embedding_style")) == (model, dim, style):
            for meta, vec in zip(old.metadatas, old.vectors):
                if meta.get("content_hash"):
                    found[meta["content_hash"]] = vec
    except Exception:  # noqa: BLE001 - no usable index yet
        pass
    cache = cache_path(model, dim, style)
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        for h, vec in zip(data["hashes"], data["vectors"]):
            found[str(h)] = vec.astype(np.float32)
    return found


def cache_path(model: str, dim: int, style: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in f"{model}-{dim}-{style}")
    return CACHE_DIR / f"{safe}.npz"


def save_cache(path: Path, vectors_by_hash: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    hashes = np.array(list(vectors_by_hash.keys()))
    vectors = np.vstack(list(vectors_by_hash.values())).astype(np.float16)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, hashes=hashes, vectors=vectors)
    tmp.replace(path)


def filter_options() -> dict[str, list[str]]:
    from ingestion.codebook import CATEGORY_ORDER

    return {field: list(CATEGORY_ORDER[column]) for field, column in FILTER_FIELDS.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=os.getenv("DATASET_PATH", "data/drug_consumption.csv"))
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--dim", type=int, default=int(os.getenv("EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM)))
    parser.add_argument("--chunk-size", type=int, default=int(os.getenv("CHUNK_SIZE", 1600)))
    parser.add_argument("--chunk-overlap", type=int, default=int(os.getenv("CHUNK_OVERLAP", 150)))
    parser.add_argument("--fix-headers", default=os.getenv("FIX_DRUG_HEADERS", "auto"), choices=["auto", "off"])
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("EMBED_BATCH_SIZE", 16)),
                        help="passages per request (gemini-embedding-001 only; gemini-embedding-2 always sends 1)")
    parser.add_argument("--rpm", type=int, default=int(os.getenv("EMBED_RPM", 30)),
                        help="max embedding requests per minute (keep below your free-tier limit)")
    parser.add_argument("--tpm", type=int, default=int(os.getenv("EMBED_TPM", 25000)),
                        help="max estimated input tokens per minute (keep below your free-tier limit)")
    parser.add_argument("--force", action="store_true", help="do not reuse saved vectors")
    parser.add_argument("--dry-run", action="store_true", help="prepare documents only; no API calls")
    args = parser.parse_args(argv)
    setup_logging("INFO")

    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    if not 128 <= args.dim <= 3072:
        parser.error("--dim must be between 128 and 3072")

    profile, documents, chunks = prepare(dataset, args.chunk_size, args.chunk_overlap, args.fix_headers)
    doc_types = Counter(d.doc_type for d in documents)
    print(json.dumps({
        "dataset": profile.name, "rows": profile.n_rows, "columns": profile.n_columns,
        "missing_values": profile.total_missing, "duplicate_rows": profile.duplicate_rows,
        "missing_ids": profile.missing_ids, "header_corrections": profile.header_corrections,
        "documents": len(documents), "doc_types": doc_types, "chunks": len(chunks),
        "max_chunk_chars": max(len(c.text) for c in chunks),
    }, indent=2))
    if args.dry_run:
        print("Dry run: no embeddings computed.")
        return 0

    settings = load_settings()
    if not settings.has_api_key:
        print("ERROR: GEMINI_API_KEY is not set. Put it in the .env file (see README).", file=sys.stderr)
        return 2

    style = embedding_style(args.model)
    reusable = {} if args.force else load_reusable_vectors(args.model, args.dim, style)
    todo = [c for c in chunks if c.content_hash not in reusable]
    print(f"Embedding model: {args.model} ({style} style, {args.dim} dims). "
          f"Reusing {len(chunks) - len(todo)} vectors, embedding {len(todo)} chunks.")

    if todo:
        embedder = GeminiEmbedder(settings.gemini_api_key, args.model, args.dim, style)
        if not embedder.can_batch:
            print(f"Note: {args.model} combines a list of inputs into ONE embedding, so each passage needs its own "
                  "request. For faster indexing use --model gemini-embedding-001.")
        eta = embedder.estimate_minutes([c.text for c in todo], args.batch_size, args.rpm, args.tpm)
        print(f"Pacing: {args.rpm} requests/min, ~{args.tpm} tokens/min, batch size "
              f"{args.batch_size if embedder.can_batch else 1}. Estimated time: ~{eta:.0f} min "
              "(plus any waits the API asks for).")
        cache = cache_path(args.model, args.dim, style)
        started = time.time()

        def checkpoint(start: int, vectors: np.ndarray) -> None:
            for chunk, vec in zip(todo[start : start + len(vectors)], vectors):
                reusable[chunk.content_hash] = vec
            save_cache(cache, reusable)
            done = min(start + len(vectors), len(todo))
            rate = done / max(1e-6, time.time() - started)
            eta = (len(todo) - done) / max(rate, 1e-6)
            print(f"  embedded {done}/{len(todo)}  (~{eta / 60:.1f} min left)", flush=True)

        try:
            embedder.embed_documents(
                [c.text.split("\n", 1)[0] for c in todo],
                [c.text for c in todo],
                batch_size=args.batch_size,
                requests_per_minute=args.rpm,
                tokens_per_minute=args.tpm,
                on_batch=checkpoint,
            )
        except KeyboardInterrupt:
            print("\nInterrupted. Progress is saved; run the same command again to continue.")
            return 130
        except Exception as exc:  # noqa: BLE001
            print(f"\nStopped: {exc}\nProgress is saved; run the same command again to continue.", file=sys.stderr)
            return 1

    vectors = np.vstack([reusable[c.content_hash] for c in chunks])
    manifest = {
        "embedding_model": args.model,
        "embedding_style": style,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": profile.name,
        "dataset_sha256": profile.sha256,
        "dataset_rows": profile.n_rows,
        "dataset_columns": profile.n_columns,
        "missing_ids": profile.missing_ids,
        "header_corrections": profile.header_corrections,
        "documents": len(documents),
        "doc_type_counts": dict(doc_types),
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "filter_options": filter_options(),
    }
    sizes = save_index(INDEX_DIR, [c.chunk_id for c in chunks], [c.text for c in chunks],
                       [c.metadata for c in chunks], vectors, manifest)
    VectorIndex.load(INDEX_DIR)  # verify it reads back
    print("Saved index:", {k: f"{v / 1024:.0f} KB" for k, v in sizes.items()})
    print(f"Next: git add {INDEX_DIR.relative_to(ROOT)}/{EMBEDDINGS_FILE} "
          f"{INDEX_DIR.relative_to(ROOT)}/{CHUNKS_FILE} {INDEX_DIR.relative_to(ROOT)}/{MANIFEST_FILE} and commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

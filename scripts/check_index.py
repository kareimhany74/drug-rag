"""Check the committed vector index before you push / deploy.

    python scripts/check_index.py                       # offline checks only
    python scripts/check_index.py --query "heroin"      # + one real search (needs GEMINI_API_KEY)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.config import load_settings  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from rag.vector_index import VectorIndex  # noqa: E402

ok = True


def check(name: str, passed: bool, detail: str = "") -> None:
    global ok
    ok &= passed
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None)
    args = parser.parse_args()
    settings = load_settings()

    try:
        index = VectorIndex.load(settings.index_dir)
    except Exception as exc:  # noqa: BLE001
        check("index loads", False, str(exc))
        return 1
    m = index.manifest
    check("index loads", True, f"{len(index)} chunks x {index.dimension} dims, model {m.get('embedding_model')}")
    check("count matches manifest", len(index) == int(m.get("count", -1)))
    norms = np.linalg.norm(index.vectors, axis=1)
    check("vectors are unit length", bool(np.allclose(norms, 1.0, atol=1e-3)), f"min {norms.min():.4f}")
    types = Counter(index.column("doc_type"))
    check("respondent records present", types.get("record", 0) == m.get("dataset_rows"),
          f"{types.get('record', 0)} records for {m.get('dataset_rows')} rows")
    check("statistics documents present", sum(v for k, v in types.items() if k != "record") >= 66,
          f"{sum(v for k, v in types.items() if k != 'record')} summary chunks")
    check("header correction recorded", "header_corrections" in m, str(m.get("header_corrections")))
    size = sum((settings.index_dir / f).stat().st_size for f in ("embeddings.npy", "chunks.json.gz", "manifest.json"))
    check("index size is small", size < 20 * 1024 * 1024, f"{size / 1024 / 1024:.1f} MB")

    if args.query:
        if not settings.has_api_key:
            check("live search", False, "GEMINI_API_KEY not set")
        else:
            result = RAGPipeline(settings, index=index).retrieve(args.query, threshold=-1.0)
            check("live search", bool(result.chunks), f"{result.seconds:.2f}s")
            for hit in result.chunks[:8]:
                print(f"   {hit.similarity:.3f}  {hit.doc_id}")
    print("\nAll checks passed." if ok else "\nSome checks failed.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

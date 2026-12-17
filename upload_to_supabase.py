"""Upload pre-computed local vectors from data/index/ to Supabase (pgvector)."""

import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from rag.vector_index import VectorIndex

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise SystemExit("ERROR: SUPABASE_URL or SUPABASE_KEY is missing in .env")

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

index_dir = Path(__file__).resolve().parent / "data" / "index"
index = VectorIndex.load(index_dir)

total = len(index.ids)
print(f"Loaded {total} chunks from {index_dir}. Uploading to Supabase...")

BATCH_SIZE = 100
for start in range(0, total, BATCH_SIZE):
    end = min(start + BATCH_SIZE, total)
    rows = []
    for i in range(start, end):
        rows.append({
            "id": str(index.ids[i]),
            "content": index.texts[i],
            "metadata": index.metadatas[i],
            "embedding": index.vectors[i].tolist(),
        })
    supabase.table("rag_chunks").upsert(rows).execute()
    print(f"Uploaded {end}/{total}")

print("Done! All vectors are now in Supabase.")
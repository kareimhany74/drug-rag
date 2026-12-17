"""Structure-aware chunking with configurable size and overlap.

Documents are made of lines that each hold one complete idea (a respondent's
demographics, their substance-use answers, one table row...). The chunker:

1. keeps a document whole when it fits in ``chunk_size`` characters - this is
   the normal case for respondent records, so a record is never split;
2. otherwise packs whole lines into chunks, carrying the last line(s) of the
   previous chunk forward as overlap (up to ``chunk_overlap`` characters);
3. splits a single over-long line on sentence / ';' boundaries, and only as a
   last resort on characters;
4. prefixes every continuation chunk with the document's first line, so each
   chunk still says which respondent or table it belongs to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from ingestion.documents import Document
from utils.helpers import get_logger, sha256_text

logger = get_logger(__name__)

_SPLIT_RE = re.compile(r"(?<=[.;])\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return self.metadata.get("content_hash", "")


def _split_long_unit(unit: str, size: int, overlap: int) -> list[str]:
    """Split one line that is longer than ``size``."""
    pieces = [p for p in _SPLIT_RE.split(unit) if p]
    out: list[str] = []
    current = ""
    for piece in pieces:
        if len(piece) > size:  # still too long: hard character split
            if current:
                out.append(current)
                current = ""
            step = max(1, size - overlap)
            out.extend(piece[i : i + size] for i in range(0, len(piece), step))
            continue
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= size:
            current = candidate
        else:
            out.append(current)
            current = piece
    if current:
        out.append(current)
    return out


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks of whole lines (see module docstring)."""
    if chunk_size < 50:
        raise ValueError("chunk_size too small")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    lines = [ln for ln in text.split("\n") if ln.strip()]
    header = lines[0]
    budget = max(50, chunk_size - len(header) - 30)  # room for the header prefix

    units: list[str] = []
    for line in lines[1:]:
        units.extend(_split_long_unit(line, budget, chunk_overlap) if len(line) > budget else [line])

    bodies: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        added = len(unit) + (1 if current else 0)
        if current and current_len + added > budget:
            bodies.append(current)
            # Overlap: carry trailing whole units that fit in chunk_overlap.
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                if carry_len + len(prev) + 1 > chunk_overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            if not carry and chunk_overlap > 0:
                carry = [current[-1][-chunk_overlap:]]
                carry_len = len(carry[0])
            if carry_len + len(unit) + 1 > budget:
                carry, carry_len = [], 0
            current = carry
            current_len = carry_len
        current.append(unit)
        current_len += len(unit) + (1 if len(current) > 1 else 0)
    if current:
        bodies.append(current)

    total = len(bodies)
    chunks = []
    for i, body in enumerate(bodies):
        if i == 0:
            chunks.append("\n".join([header, *body]))
        else:
            chunks.append("\n".join([f"{header} (continued, part {i + 1} of {total})", *body]))
    return chunks


def chunk_documents(documents: Iterable[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    split_docs = 0
    for doc in documents:
        parts = split_text(doc.text, chunk_size, chunk_overlap)
        if len(parts) > 1:
            split_docs += 1
        for index, part in enumerate(parts):
            chunk_id = doc.doc_id if len(parts) == 1 else f"{doc.doc_id}#{index}"
            metadata = {
                **doc.metadata,
                "chunk_index": index,
                "chunk_count": len(parts),
                "char_length": len(part),
                "content_hash": sha256_text(part),
            }
            chunks.append(Chunk(chunk_id=chunk_id, doc_id=doc.doc_id, text=part, metadata=metadata))
    logger.info(
        "Chunking (size=%d, overlap=%d): %d chunks; %d documents needed splitting",
        chunk_size,
        chunk_overlap,
        len(chunks),
        split_docs,
    )
    return chunks

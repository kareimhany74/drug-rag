"""Semantic retrieval over the in-memory vector index.

Each question is embedded once (Gemini Embedding API) and searched twice:

* respondent records (``doc_type == "record"``, ``top_k`` hits), with optional
  metadata filters (gender, age group, country, ...);
* dataset-level statistics (``doc_type != "record"``, ``summary_k`` hits), so
  "how many / what share" questions get population figures.

If the question names a respondent ID ("respondent 12", "ID 1500",
"المشارك 12"), the record search is restricted to those IDs: embeddings are
poor at matching exact numbers. Hits below the relevance threshold are dropped
(an explicitly named respondent is always kept).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from rag.vector_index import Hit, VectorIndex
from utils.helpers import get_logger

logger = get_logger(__name__)

DOC_TYPE_RECORD = "record"
DOC_SCOPE_ALL = "all"
DOC_SCOPE_RECORDS = "records"
DOC_SCOPE_SUMMARIES = "summaries"
SCOPES = (DOC_SCOPE_ALL, DOC_SCOPE_RECORDS, DOC_SCOPE_SUMMARIES)

# Metadata fields the UI may filter on (respondent records only).
FILTERABLE_FIELDS = ("gender", "age_group", "country", "education", "ethnicity")

_ID_PATTERN = re.compile(
    r"(?:\b(?:respondents?|participants?|records?|rows?|subjects?|ids?)\b|#|المستجيب|المشارك|السجل|رقم)"
    r"\s*(?:no\.?|number|num\.?|id|#|رقم)?\s*[:#]?\s*"
    r"(\d{1,5}(?:\s*(?:,|and|&|و|or)\s*\d{1,5})*)(?!\s*[-–+%.\d])",
    flags=re.IGNORECASE,
)


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


class InvalidQuestion(ValueError):
    pass


def extract_respondent_ids(question: str) -> list[int]:
    ids: list[int] = []
    for match in _ID_PATTERN.finditer(question):
        for number in re.findall(r"\d{1,5}", match.group(1)):
            value = int(number)
            if value not in ids:
                ids.append(value)
    return ids


def validate_question(question: str, max_chars: int = 1000) -> str:
    text = (question or "").strip()
    if not text:
        raise InvalidQuestion("Please type a question.")
    if len(text) > max_chars:
        raise InvalidQuestion(f"The question is too long ({len(text)} characters; limit {max_chars}).")
    if not re.search(r"\w", text):
        raise InvalidQuestion("The question contains no words.")
    return text


def clean_filters(filters: dict[str, Any] | None) -> dict[str, list[str]]:
    """Keep only known filter fields with non-empty lists of strings."""
    out: dict[str, list[str]] = {}
    for key, value in (filters or {}).items():
        if key not in FILTERABLE_FIELDS or value in (None, "", []):
            continue
        values = value if isinstance(value, list) else [value]
        values = [str(v) for v in values if str(v).strip()][:20]
        if values:
            out[key] = values
    return out


@dataclass
class RetrievalResult:
    query: str
    chunks: list[Hit]
    dropped: list[Hit] = field(default_factory=list)
    respondent_ids: list[int] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    threshold: float = 0.0
    seconds: float = 0.0

    @property
    def is_empty(self) -> bool:
        return not self.chunks

    @property
    def doc_ids(self) -> list[str]:
        return [c.doc_id for c in self.chunks]


class Retriever:
    def __init__(self, embedder: QueryEmbedder, index: VectorIndex, max_question_chars: int = 1000) -> None:
        self.embedder = embedder
        self.index = index
        self.max_question_chars = max_question_chars

    def retrieve(
        self,
        question: str,
        top_k: int = 6,
        summary_k: int = 3,
        threshold: float = 0.0,
        filters: dict[str, Any] | None = None,
        scope: str = DOC_SCOPE_ALL,
    ) -> RetrievalResult:
        started = time.time()
        query = validate_question(question, self.max_question_chars)
        if scope not in SCOPES:
            scope = DOC_SCOPE_ALL
        filters = clean_filters(filters)
        ids = extract_respondent_ids(query)
        vector = self.embedder.embed_query(query)

        hits: list[Hit] = []
        if scope in (DOC_SCOPE_ALL, DOC_SCOPE_RECORDS) and top_k > 0:
            where: dict[str, Any] = {"doc_type": DOC_TYPE_RECORD, **filters}
            if ids:
                where["respondent_id"] = ids
            hits += self.index.search(vector, top_k, where)
        if scope in (DOC_SCOPE_ALL, DOC_SCOPE_SUMMARIES):
            k = summary_k if scope == DOC_SCOPE_ALL else max(top_k, summary_k)
            if k > 0:
                hits += self.index.search(vector, k, {"doc_type": {"$ne": DOC_TYPE_RECORD}})

        unique: dict[str, Hit] = {}
        for hit in hits:
            if hit.chunk_id not in unique or hit.similarity > unique[hit.chunk_id].similarity:
                unique[hit.chunk_id] = hit
        ranked = sorted(unique.values(), key=lambda h: h.similarity, reverse=True)
        kept = [h for h in ranked if h.similarity >= threshold or h.metadata.get("respondent_id") in ids]
        dropped = [h for h in ranked if h not in kept]

        result = RetrievalResult(query, kept, dropped, ids, filters, threshold, time.time() - started)
        logger.info("Retrieved %d chunks (%d below %.2f) in %.2fs; ids=%s filters=%s",
                    len(kept), len(dropped), threshold, result.seconds, ids or "-", filters or "-")
        return result

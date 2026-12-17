"""Question → retrieval → Gemini → grounded answer with sources (JSON-ready)."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Sequence

from rag.config import SUGGESTED_GEMINI_MODELS, Settings
from rag.embeddings import GeminiEmbedder
from rag.generator import GeminiGenerator, GenerationError, GeneratorUnavailable
from rag.prompts import NO_CONTEXT_MESSAGE_AR, NO_CONTEXT_MESSAGE_EN, source_label
from rag.retriever import DOC_SCOPE_ALL, FILTERABLE_FIELDS, InvalidQuestion, RetrievalResult, Retriever
from rag.vector_index import Hit, VectorIndex
from utils.helpers import contains_arabic, get_logger

logger = get_logger(__name__)

_MODEL_NAME_RE = re.compile(r"^gemini-[a-z0-9][a-z0-9.\-]{0,60}$")
_PUBLIC_META_KEYS = ("respondent_id", "source_row", "source", "age_group", "gender", "education", "country",
                     "ethnicity", "drug", "field", "chunk_index", "chunk_count")


def source_payload(hits: Sequence[Hit]) -> list[dict[str, Any]]:
    return [
        {
            "label": source_label(i),
            "chunk_id": h.chunk_id,
            "doc_id": h.doc_id,
            "doc_type": h.doc_type,
            "similarity": round(h.similarity, 4),
            "text": h.text,
            "metadata": {k: h.metadata[k] for k in _PUBLIC_META_KEYS if k in h.metadata},
        }
        for i, h in enumerate(hits)
    ]


def clean_history(history: Any, max_turns: int = 6, max_chars: int = 1500) -> list[dict[str, str]]:
    out = []
    for turn in (history or [])[-max_turns:]:
        if not isinstance(turn, dict):
            continue
        role = "user" if turn.get("role") == "user" else "assistant"
        content = str(turn.get("content", ""))[:max_chars].strip()
        if content:
            out.append({"role": role, "content": content})
    return out


def retrieval_query_for(question: str, history: Sequence[dict] | None) -> str:
    """Short follow-ups ("and for women?") are expanded with the previous user question."""
    if history and len(question.split()) <= 6:
        previous = [t["content"] for t in history if t.get("role") == "user"]
        if previous:
            return f"{previous[-1]} {question}"
    return question


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        index: VectorIndex | None = None,
        embedder=None,
        generator_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings
        self._index = index
        self._embedder = embedder
        self._generator_factory = generator_factory
        self._generators: dict[str, Any] = {}

    # -- lazy components (created on first use, reused by warm instances) ----------
    @property
    def index(self) -> VectorIndex:
        if self._index is None:
            self._index = VectorIndex.load(self.settings.index_dir)
        return self._index

    @property
    def embedder(self):
        if self._embedder is None:
            m = self.index.manifest
            self._embedder = GeminiEmbedder(
                self.settings.gemini_api_key,
                model=m["embedding_model"],
                dimension=int(m["dimension"]),
                style=m.get("embedding_style"),
            )
        return self._embedder

    @property
    def retriever(self) -> Retriever:
        return Retriever(self.embedder, self.index, self.settings.max_question_chars)

    def resolve_model(self, requested: str | None) -> str:
        name = (requested or "").strip().removeprefix("models/")
        if not name:
            return self.settings.gemini_model
        if self.settings.allowed_models:
            if name not in self.settings.allowed_models:
                raise InvalidQuestion(f"Model '{name}' is not allowed on this deployment.")
        elif not _MODEL_NAME_RE.match(name):
            raise InvalidQuestion(f"'{name}' is not a valid Gemini model name.")
        return name

    def generator(self, model: str):
        if model not in self._generators:
            if self._generator_factory:
                self._generators[model] = self._generator_factory(model)
            else:
                self._generators[model] = GeminiGenerator(
                    api_key=self.settings.gemini_api_key,
                    model=model,
                    temperature=self.settings.gemini_temperature,
                    max_output_tokens=self.settings.gemini_max_output_tokens,
                    retries=1,
                )
        return self._generators[model]

    # -- operations -------------------------------------------------------------------
    def _options(self, opts: dict[str, Any]) -> dict[str, Any]:
        s = self.settings

        def num(key, default, lo, hi, cast):
            try:
                value = cast(opts.get(key, default) if opts.get(key) is not None else default)
            except (TypeError, ValueError):
                value = default
            return max(lo, min(hi, value))

        return {
            "top_k": num("top_k", s.top_k, 0, 20, int),
            "summary_k": num("summary_k", s.summary_k, 0, 10, int),
            "threshold": num("threshold", s.relevance_threshold, -1.0, 1.0, float),
            "filters": opts.get("filters") or {},
            "scope": opts.get("scope") or DOC_SCOPE_ALL,
        }

    def retrieve(self, question: str, history: Sequence[dict] | None = None, **opts) -> RetrievalResult:
        o = self._options(opts)
        return self.retriever.retrieve(retrieval_query_for(question, history), **o)

    def ask(self, question: str, history: Any = None, model: str | None = None, **opts) -> dict[str, Any]:
        history = clean_history(history)
        model_name = self.resolve_model(model)
        retrieval = self.retrieve(question, history, **opts)
        result: dict[str, Any] = {
            "question": question,
            "answer": "",
            "sources": source_payload(retrieval.chunks),
            "dropped_below_threshold": len(retrieval.dropped),
            "respondent_ids": retrieval.respondent_ids,
            "retrieval_query": retrieval.query,
            "threshold": retrieval.threshold,
            "model": None,
            "used_llm": False,
            "error": None,
            "timing": {"retrieval_s": round(retrieval.seconds, 3), "generation_s": 0.0},
        }
        if retrieval.is_empty:
            result["answer"] = NO_CONTEXT_MESSAGE_AR if contains_arabic(question) else NO_CONTEXT_MESSAGE_EN
            return result
        started = time.time()
        try:
            generated = self.generator(model_name).generate(question, retrieval.chunks, history)
        except (GeneratorUnavailable, GenerationError) as exc:
            result["error"] = str(exc)
            result["answer"] = "The answer could not be generated. " + str(exc)
            return result
        result.update(answer=generated.text, model=generated.model, used_llm=True)
        result["timing"]["generation_s"] = round(time.time() - started, 2)
        return result

    def meta(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "has_api_key": self.settings.has_api_key,
            "access_code_required": bool(self.settings.access_code),
            "default_model": self.settings.gemini_model,
            "models": list(self.settings.allowed_models) or list(dict.fromkeys(
                [self.settings.gemini_model, *SUGGESTED_GEMINI_MODELS])),
            "model_choice_locked": bool(self.settings.allowed_models),
            "defaults": {"top_k": self.settings.top_k, "summary_k": self.settings.summary_k,
                         "threshold": self.settings.relevance_threshold},
            "filterable_fields": list(FILTERABLE_FIELDS),
        }
        try:
            m = self.index.manifest
            info["index"] = {
                "loaded": True,
                "chunks": len(self.index),
                "dimension": self.index.dimension,
                **{k: m.get(k) for k in ("embedding_model", "embedding_style", "created_at", "dataset",
                                         "dataset_rows", "dataset_columns", "documents", "doc_type_counts",
                                         "header_corrections", "missing_ids", "filter_options",
                                         "chunk_size", "chunk_overlap")},
            }
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            info["index"] = {"loaded": False, "error": str(exc)}
        return info

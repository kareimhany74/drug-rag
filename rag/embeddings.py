"""Gemini Embedding API wrapper, shared by the index builder and the API.

Documents and queries must use the same model, dimension and input style, so
both sides use this module, and the API reads the model from the index
manifest.

Model choice and batching
-------------------------
* ``gemini-embedding-001`` (default): text-only, multilingual. A list of
  strings in one ``embed_content`` call returns **one embedding per string**,
  so passages are sent in real batches. Retrieval intent is passed as
  ``task_type`` (RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY).
* ``gemini-embedding-2``: multimodal. A list of inputs in one call is
  **aggregated into a single embedding** (by design), so it cannot batch
  passages through ``embed_content``; this module sends one passage per
  request, which is slow on the free tier. Retrieval intent goes into the
  text ("task: search result | query: ..." / "title: ... | text: ...").

Free-tier pacing
----------------
Free-tier limits for gemini-embedding-001 are roughly 100 requests/min,
30,000 tokens/min and 1,000 requests/day (check yours in AI Studio). The
whole dataset is ~600-700k tokens, so the token limit, not the request
count, sets the floor of ~25 minutes; batching keeps it to ~120 requests,
well under the daily cap. Defaults: 16 passages per request, 30 requests/min,
25,000 tokens/min.

``RatePacer`` keeps a rolling 60-second window of requests and (estimated)
input tokens and sleeps *before* a call would exceed either budget. On a 429
the call waits for the server's retry delay (or a full minute) and retries.
Daily quota errors stop immediately; the caller's checkpoint lets the run
resume later.

All vectors are L2-normalised, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import re
import time
from collections import deque
from typing import Callable, Sequence

import numpy as np

from utils.helpers import get_logger, redact_secrets

logger = get_logger(__name__)

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIM = 768

STYLE_PREFIX = "prefix"
STYLE_TASK_TYPE = "task_type"

# gemini-embedding-001 accepts up to 2,048 input tokens per text.
MAX_TOKENS_PER_TEXT = {"gemini-embedding-001": 2048}


class EmbeddingError(RuntimeError):
    pass


class RateLimited(EmbeddingError):
    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class DailyQuotaExceeded(EmbeddingError):
    """Retrying today will not help; resume after the quota resets."""


def embedding_style(model: str) -> str:
    """Older text models take task_type; gemini-embedding-2+ take text prefixes."""
    name = model.lower().removeprefix("models/")
    if name.startswith("gemini-embedding-0") or name.startswith("text-embedding"):
        return STYLE_TASK_TYPE
    return STYLE_PREFIX


def supports_list_batching(model: str) -> bool:
    """True when a list of strings yields one embedding per string."""
    return embedding_style(model) == STYLE_TASK_TYPE


def format_query(text: str, style: str) -> str:
    text = text.strip()
    return f"task: search result | query: {text}" if style == STYLE_PREFIX else text


def format_document(title: str, text: str, style: str) -> str:
    if style != STYLE_PREFIX:
        return text
    return f"title: {title.strip() or 'none'} | text: {text}"


def estimate_tokens(text: str) -> int:
    """Slightly conservative token estimate (this number-heavy text ≈ 3.5 characters per token)."""
    return max(1, int(len(text) / 3.5) + 1)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(vectors)) or np.any(norms == 0):
        raise EmbeddingError("Embedding API returned an empty or invalid vector")
    return vectors / norms


def _retry_after(message: str) -> float | None:
    match = re.search(r"retry in ([\d.]+)\s*s", message, flags=re.IGNORECASE) or re.search(
        r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", message
    )
    return float(match.group(1)) if match else None


def _is_daily_quota(message: str) -> bool:
    return bool(re.search(r"per[ _-]?day|PerDay|daily", message, flags=re.IGNORECASE))


class RatePacer:
    """Rolling 60-second budget for requests and input tokens."""

    def __init__(self, requests_per_minute: int, tokens_per_minute: int,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self.rpm = max(1, int(requests_per_minute))
        self.tpm = max(1, int(tokens_per_minute))
        self._clock, self._sleep = clock, sleep
        self._events: deque[tuple[float, int]] = deque()  # (time, tokens)

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= 60.0:
            self._events.popleft()

    def wait(self, tokens: int) -> float:
        """Block until a request of ``tokens`` fits both budgets. Returns seconds slept."""
        tokens = min(tokens, self.tpm)  # a single oversized request still has to go through
        slept = 0.0
        while True:
            now = self._clock()
            self._prune(now)
            used = sum(t for _, t in self._events)
            if len(self._events) < self.rpm and used + tokens <= self.tpm:
                self._events.append((now, tokens))
                return slept
            # Sleep until the oldest event leaves the window.
            delay = max(0.05, 60.0 - (now - self._events[0][0]) + 0.05)
            self._sleep(delay)
            slept += delay

    def penalise(self, seconds: float) -> None:
        """After a 429, pause and forget the window (the server's view wins)."""
        self._sleep(seconds)
        self._events.clear()


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str = DEFAULT_EMBEDDING_MODEL, dimension: int = DEFAULT_EMBEDDING_DIM,
                 style: str | None = None) -> None:
        if not api_key:
            raise EmbeddingError("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - depends on install
            raise EmbeddingError("google-genai is not installed: pip install -r requirements.txt") from exc
        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model
        self.dimension = int(dimension)
        self.style = style or embedding_style(model)

    @property
    def can_batch(self) -> bool:
        return self.style == STYLE_TASK_TYPE

    # -- one API call -------------------------------------------------------------
    def _config(self, task_type: str | None):
        kwargs: dict = {"output_dimensionality": self.dimension}
        if self.style == STYLE_TASK_TYPE and task_type:
            kwargs["task_type"] = task_type
        return self._types.EmbedContentConfig(**kwargs)

    def _embed(self, contents: list[str], task_type: str | None) -> np.ndarray:
        if len(contents) > 1 and not self.can_batch:
            raise EmbeddingError(f"{self.model} aggregates a list into one embedding; send one text per call")
        try:
            result = self._client.models.embed_content(
                model=self.model,
                contents=contents if len(contents) > 1 else contents[0],
                config=self._config(task_type),
            )
        except Exception as exc:  # noqa: BLE001 - the SDK raises several error types
            message = redact_secrets(str(exc))
            if "429" in message or "RESOURCE_EXHAUSTED" in message or "quota" in message.lower():
                if _is_daily_quota(message):
                    raise DailyQuotaExceeded(
                        "Daily embedding quota reached. Progress is saved; run the same command again after the "
                        "quota resets. Details: " + message[:300]
                    ) from None
                raise RateLimited(message[:400], _retry_after(message)) from None
            raise EmbeddingError(f"Embedding request failed: {message[:400]}") from None
        embeddings = getattr(result, "embeddings", None) or []
        if len(embeddings) != len(contents):
            raise EmbeddingError(
                f"{self.model} returned {len(embeddings)} embeddings for {len(contents)} inputs. "
                "Use gemini-embedding-001 for batched text embedding, or --batch-size 1."
            )
        vectors = np.array([e.values for e in embeddings], dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise EmbeddingError(f"Got shape {vectors.shape}, expected (*, {self.dimension})")
        return normalize_rows(vectors)

    # -- public ---------------------------------------------------------------------
    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([format_query(text, self.style)], "RETRIEVAL_QUERY")[0]

    def plan_batches(self, contents: Sequence[str], batch_size: int, max_batch_tokens: int) -> list[tuple[int, int]]:
        """Split into (start, end) groups by count and estimated tokens (1 per group if not batchable)."""
        size = max(1, batch_size) if self.can_batch else 1
        groups, start, tokens = [], 0, 0
        for i, text in enumerate(contents):
            t = estimate_tokens(text)
            if i > start and (i - start >= size or tokens + t > max_batch_tokens):
                groups.append((start, i))
                start, tokens = i, 0
            tokens += t
        if start < len(contents):
            groups.append((start, len(contents)))
        return groups

    def embed_documents(
        self,
        titles: Sequence[str],
        texts: Sequence[str],
        batch_size: int = 16,
        requests_per_minute: int = 30,
        tokens_per_minute: int = 25_000,
        max_retries: int = 10,
        on_batch: Callable[[int, np.ndarray], None] | None = None,
        pacer: RatePacer | None = None,
    ) -> np.ndarray:
        """Embed passages in paced batches; ``on_batch(start, vectors)`` after each success."""
        if len(titles) != len(texts):
            raise ValueError("titles and texts must have the same length")
        contents = [format_document(t, x, self.style) for t, x in zip(titles, texts)]
        limit = MAX_TOKENS_PER_TEXT.get(self.model)
        if limit:
            too_long = sum(estimate_tokens(c) > limit for c in contents)
            if too_long:
                logger.warning("%d passages may exceed %d tokens and be truncated by the API", too_long, limit)

        pacer = pacer or RatePacer(requests_per_minute, tokens_per_minute)
        max_batch_tokens = max(1, tokens_per_minute // 2)  # leave room so a batch never fills the whole window
        out = np.zeros((len(contents), self.dimension), dtype=np.float32)
        for start, end in self.plan_batches(contents, batch_size, max_batch_tokens):
            group = contents[start:end]
            group_tokens = sum(estimate_tokens(c) for c in group)
            for attempt in range(max_retries + 1):
                pacer.wait(group_tokens)
                try:
                    vectors = self._embed(list(group), "RETRIEVAL_DOCUMENT")
                    break
                except RateLimited as exc:
                    if attempt == max_retries:
                        raise
                    delay = (exc.retry_after + 2) if exc.retry_after else min(300.0, 60.0 * (attempt + 1))
                    logger.warning("Rate limited (attempt %d); waiting %.0fs", attempt + 1, delay)
                    pacer.penalise(delay)
            out[start:end] = vectors
            if on_batch:
                on_batch(start, vectors)
        return out

    def estimate_minutes(self, texts: Sequence[str], batch_size: int, requests_per_minute: int,
                         tokens_per_minute: int) -> float:
        contents = [format_document("x" * 40, t, self.style) for t in texts]
        requests = len(self.plan_batches(contents, batch_size, max(1, tokens_per_minute // 2)))
        tokens = sum(estimate_tokens(c) for c in contents)
        return max(requests / max(1, requests_per_minute), tokens / max(1, tokens_per_minute))

"""Small shared helpers: logging with secret redaction, hashing, text utils."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")

# Google API keys start with "AIza"; also redact anything after "key=".
_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s&'\"]+)"),
]

_ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿ]")


def redact_secrets(text: str) -> str:
    """Remove anything that looks like an API key from a string."""
    if not text:
        return text
    text = _SECRET_PATTERNS[0].sub("[REDACTED]", text)
    text = _SECRET_PATTERNS[1].sub(lambda m: m.group(1) + "[REDACTED]", text)
    return text


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D401
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - malformed log call
            return True
        cleaned = redact_secrets(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


_LOGGING_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once, with API-key redaction on every record."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        logging.getLogger().setLevel(level)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    )
    handler.addFilter(_RedactingFilter())
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(level)
    # Third-party libraries are noisy at INFO.
    for noisy in ("httpx", "urllib3", "chromadb.telemetry", "sentence_transformers", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_hash(obj: Any) -> str:
    """Hash any JSON-serialisable object deterministically."""
    return sha256_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str))


def normalize_text(text: str) -> str:
    """Unicode-normalise and collapse whitespace inside lines (keeps newlines)."""
    text = unicodedata.normalize("NFKC", str(text))
    lines = [re.sub(r"[ \t ]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def contains_arabic(text: str) -> bool:
    return bool(_ARABIC_RE.search(text or ""))


def batched(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    if size < 1:
        raise ValueError("batch size must be >= 1")
    for start in range(0, len(items), size):
        yield items[start : start + size]


def pct(part: float, whole: float, digits: int = 1) -> str:
    """Format a percentage string, safe for whole == 0."""
    if not whole:
        return "0.0%"
    return f"{100.0 * part / whole:.{digits}f}%"


def mask_secret(value: str) -> str:
    """Show only that a secret is set, never its content."""
    if not value:
        return "not set"
    return f"set ({len(value)} characters, hidden)"


def unique_preserve_order(values: Iterable[T]) -> list[T]:
    seen: set = set()
    out: list[T] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out

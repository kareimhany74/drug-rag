"""Runtime settings for the serverless API, read from environment variables.

On Vercel, set them under Project → Settings → Environment Variables.
Locally, put them in a `.env` file (loaded if python-dotenv is installed).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:  # optional locally; not installed on Vercel (env vars come from the platform)
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    load_dotenv(PROJECT_ROOT / ".env.local", override=False)
except ImportError:
    pass

DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
SUGGESTED_GEMINI_MODELS = ["gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _int(name: str, default: int) -> int:
    try:
        return int(_str(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name, str(default)))
    except ValueError:
        return default


def _optional_float(name: str) -> float | None:
    raw = _str(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    allowed_models: tuple[str, ...] = ()  # empty = any "gemini-*" model name
    gemini_temperature: float | None = None  # None = the model's default
    gemini_max_output_tokens: int = 0  # 0 = model default

    index_dir: Path = PROJECT_ROOT / "data" / "index"

    top_k: int = 6
    summary_k: int = 3
    relevance_threshold: float = 0.45

    # Protection for a public deployment (your Gemini quota is behind it).
    access_code: str = field(default="", repr=False)  # empty = open to anyone with the URL
    rate_limit_per_minute: int = 20  # per visitor IP, per server instance
    max_question_chars: int = 1000

    log_level: str = "INFO"

    @property
    def has_api_key(self) -> bool:
        return bool(self.gemini_api_key)

    def with_overrides(self, **changes) -> "Settings":
        return replace(self, **changes)


def load_settings() -> Settings:
    allowed = tuple(m.strip() for m in _str("ALLOWED_GEMINI_MODELS").split(",") if m.strip())
    index_dir = Path(_str("INDEX_DIR", "data/index"))
    if not index_dir.is_absolute():
        index_dir = PROJECT_ROOT / index_dir
    return Settings(
        gemini_api_key=_str("GEMINI_API_KEY") or _str("GOOGLE_API_KEY"),
        gemini_model=_str("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        allowed_models=allowed,
        gemini_temperature=_optional_float("GEMINI_TEMPERATURE"),
        gemini_max_output_tokens=_int("GEMINI_MAX_OUTPUT_TOKENS", 0),
        index_dir=index_dir,
        top_k=_int("TOP_K", 6),
        summary_k=_int("SUMMARY_K", 3),
        relevance_threshold=_float("RELEVANCE_THRESHOLD", 0.45),
        access_code=_str("APP_ACCESS_CODE"),
        rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 20),
        max_question_chars=_int("MAX_QUESTION_CHARS", 1000),
        log_level=_str("LOG_LEVEL", "INFO").upper(),
    )
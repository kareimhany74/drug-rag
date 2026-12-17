"""Metric functions for the evaluation module (pure Python, unit-tested)."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

ABSTENTION_PATTERNS = [
    r"does not (?:provide|contain|include|record|have)",
    r"doesn't (?:provide|contain|include|record|have)",
    r"not (?:enough|sufficient) information",
    r"no (?:information|data|record)",
    r"(?:is|are) not (?:available|recorded|included|present|in the dataset)",
    r"cannot (?:be )?(?:answer|determine|find)",
    r"can't (?:answer|determine|find)",
    r"not (?:part of|covered by|in) (?:the|this) dataset",
    r"لا (?:تتوفر|يتوفر|توجد|يوجد|تحتوي|يحتوي|تقدم|يقدم)",
    r"غير (?:متوفر|متوفرة|موجود|موجودة)",
]
_ABSTAIN_RE = re.compile("|".join(ABSTENTION_PATTERNS), flags=re.IGNORECASE)
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").translate(_ARABIC_DIGITS).lower()
    text = text.replace("−", "-").replace("–", "-")
    return re.sub(r"\s+", " ", text)


def is_abstention(answer: str) -> bool:
    return bool(_ABSTAIN_RE.search(normalize(answer)))


_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|(?<![\w.])[-+]?\d+(?:[.,]\d+)?")


def _to_float(token: str) -> float:
    if re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", token):  # 1,885 or 1,885.5
        return float(token.replace(",", ""))
    return float(token.replace(",", "."))  # decimal comma (e.g. 85,1)


def numbers_in(text: str) -> list[float]:
    out = []
    for token in _NUMBER_RE.findall(normalize(text)):
        try:
            out.append(_to_float(token))
        except ValueError:
            continue
    return out


def fact_present(fact: str, text: str, tolerance: float = 0.051) -> bool:
    """Is ``fact`` in ``text``? Numbers match within ``tolerance``; strings case-insensitively."""
    norm_fact = normalize(fact)
    norm_text = normalize(text)
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", norm_fact):
        target = float(norm_fact)
        return any(abs(v - target) <= tolerance for v in numbers_in(norm_text))
    return norm_fact in norm_text


def fact_coverage(facts: Sequence[str], text: str, any_of: Sequence[str] = ()) -> float | None:
    """Share of required facts found; ``any_of`` counts as one fact satisfied by any alternative."""
    checks = [fact_present(f, text) for f in facts]
    if any_of:
        checks.append(any(fact_present(f, text) for f in any_of))
    if not checks:
        return None
    return sum(checks) / len(checks)


def retrieval_scores(retrieved_doc_ids: Sequence[str], expected: Sequence[str]) -> dict:
    """hit (any expected doc retrieved), recall over expected docs, reciprocal rank."""
    if not expected:
        return {"hit": None, "recall": None, "rr": None, "rank": None}
    ranks = [i + 1 for i, d in enumerate(retrieved_doc_ids) if d in expected]
    found = {d for d in retrieved_doc_ids if d in expected}
    first = ranks[0] if ranks else None
    return {
        "hit": 1.0 if ranks else 0.0,
        # at least one expected doc suffices when alternatives are listed
        "recall": len(found) / len(expected),
        "rr": 1.0 / first if first else 0.0,
        "rank": first,
    }


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def numeric_faithfulness(answer: str, context: str, ignore_small_ints: bool = True) -> float | None:
    """Share of numbers in the answer that also appear in the context.

    A cheap, deterministic faithfulness proxy: invented statistics usually
    show up as numbers that are nowhere in the retrieved context. Citation
    labels ([S1]) and small integers (list numbering, "3 substances") are
    ignored.
    """
    cleaned = re.sub(r"\[s\d+\]", " ", normalize(answer))
    cleaned = re.sub(r"\bcl\d\b", " ", cleaned)
    values = numbers_in(cleaned)
    if ignore_small_ints:
        values = [v for v in values if not (float(v).is_integer() and abs(v) <= 10)]
    if not values:
        return None
    context_values = numbers_in(context)
    supported = sum(1 for v in values if any(abs(v - c) <= 0.051 for c in context_values))
    return supported / len(values)


def mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None

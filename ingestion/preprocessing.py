"""Clean the raw table and decode it into human-readable fields.

Nothing valuable is thrown away: rows with missing values are kept (missing
fields are written as "not recorded"); only exact duplicate rows and repeated
IDs are dropped, and both are logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ingestion.codebook import (
    CATEGORICAL_CODEBOOK,
    DRUG_COLUMNS,
    ID_COLUMN,
    PERSONALITY_COLUMNS,
    USAGE_CLASSES,
    decode_value,
)
from utils.helpers import get_logger, normalize_text

logger = get_logger(__name__)

NOT_RECORDED = "not recorded"


@dataclass
class PreprocessReport:
    input_rows: int
    output_rows: int
    dropped_duplicate_rows: int
    dropped_duplicate_ids: int
    dropped_missing_id: int
    filled_missing: dict[str, int] = field(default_factory=dict)
    personality_bands: dict[str, tuple[float, float]] = field(default_factory=dict)


@dataclass
class CleanDataset:
    """Raw codes plus decoded labels, one row per respondent."""

    frame: pd.DataFrame
    report: PreprocessReport

    def __len__(self) -> int:
        return len(self.frame)


def _band(value: float, low: float, high: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return NOT_RECORDED
    if value <= low:
        return "low"
    if value >= high:
        return "high"
    return "average"


def preprocess(df: pd.DataFrame) -> CleanDataset:
    """Return a cleaned, decoded copy of ``df``."""
    input_rows = len(df)
    work = df.copy()

    # 1) Rows without an ID cannot be traced back to the source -> drop.
    missing_id = work[ID_COLUMN].isna()
    dropped_missing_id = int(missing_id.sum())
    if dropped_missing_id:
        logger.warning("Dropping %d rows without an ID", dropped_missing_id)
    work = work.loc[~missing_id].copy()
    work[ID_COLUMN] = work[ID_COLUMN].astype(int)

    # 2) Exact duplicate rows, then repeated IDs (keep first occurrence).
    dup_rows = work.duplicated()
    dropped_duplicate_rows = int(dup_rows.sum())
    work = work.loc[~dup_rows]
    dup_ids = work[ID_COLUMN].duplicated()
    dropped_duplicate_ids = int(dup_ids.sum())
    if dropped_duplicate_rows or dropped_duplicate_ids:
        logger.warning(
            "Dropped %d duplicate rows and %d repeated IDs",
            dropped_duplicate_rows,
            dropped_duplicate_ids,
        )
    work = work.loc[~dup_ids].reset_index(drop=True)

    # Row number in the original file (1-based, header excluded) for traceability.
    original_index = df.index[df[ID_COLUMN].isin(work[ID_COLUMN])]
    id_to_row = {
        int(i): int(r) + 1 for i, r in zip(df.loc[original_index, ID_COLUMN], original_index)
    }
    work["source_row"] = work[ID_COLUMN].map(id_to_row)

    filled: dict[str, int] = {}

    # 3) Decode quantified categorical codes.
    for column in CATEGORICAL_CODEBOOK:
        decoded = work[column].map(lambda v, c=column: decode_value(c, v))
        n_unknown = int(decoded.isna().sum())
        if n_unknown:
            filled[column] = n_unknown
        work[f"{column}_label"] = decoded.fillna(NOT_RECORDED).map(normalize_text)

    # 4) Personality scores: keep the numbers, add a relative band.
    bands: dict[str, tuple[float, float]] = {}
    for column in PERSONALITY_COLUMNS:
        values = pd.to_numeric(work[column], errors="coerce")
        n_missing = int(values.isna().sum())
        if n_missing:
            filled[column] = n_missing
        low, high = float(values.quantile(0.25)), float(values.quantile(0.75))
        bands[column] = (round(low, 5), round(high, 5))
        work[f"{column}_band"] = values.map(lambda v, lo=low, hi=high: _band(v, lo, hi))

    # 5) Drug usage classes -> integer level (-1 = not recorded) and label.
    for column in DRUG_COLUMNS:
        codes = work[column].astype("string").str.strip().str.upper()
        valid = codes.isin(list(USAGE_CLASSES))
        n_invalid = int((~valid).sum())
        if n_invalid:
            filled[column] = n_invalid
        work[f"{column}_level"] = [
            int(code[2:]) if ok else -1 for code, ok in zip(codes.fillna(""), valid)
        ]
        work[f"{column}_label"] = [
            USAGE_CLASSES[code] if ok else NOT_RECORDED for code, ok in zip(codes.fillna(""), valid)
        ]

    report = PreprocessReport(
        input_rows=input_rows,
        output_rows=len(work),
        dropped_duplicate_rows=dropped_duplicate_rows,
        dropped_duplicate_ids=dropped_duplicate_ids,
        dropped_missing_id=dropped_missing_id,
        filled_missing=filled,
        personality_bands=bands,
    )
    logger.info(
        "Preprocessing: %d -> %d rows; fields marked '%s': %s",
        input_rows,
        len(work),
        NOT_RECORDED,
        filled or "none",
    )
    return CleanDataset(frame=work, report=report)

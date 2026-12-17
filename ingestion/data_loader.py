"""Load and validate the dataset file and produce a data-quality profile."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from ingestion.codebook import (
    CATEGORICAL_CODEBOOK,
    DRUG_COLUMNS,
    EXPECTED_COLUMNS,
    ID_COLUMN,
    PERSONALITY_COLUMNS,
    USAGE_CLASSES,
    decode_value,
)
from utils.helpers import get_logger, sha256_file

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".csv"}

# ---------------------------------------------------------------------------
# Header correction for four mislabelled substance columns
# ---------------------------------------------------------------------------
# In the supplied CSV the headers of columns 18-21 read
# "Cannabis, Chocolate, Cocaine, Caffeine", but the values underneath follow
# the official UCI order "Caffeine, Cannabis, Chocolate, Cocaine". Evidence
# (never-used / CL0 counts published by UCI for dataset 373):
#   Caffeine 27, Cannabis 413, Chocolate 32, Coke 1038
# whereas the file shows CL0 = 27 under "Cannabis", 413 under "Chocolate",
# 32 under "Cocaine" and 1038 under "Caffeine". Left uncorrected, the data
# would claim that 98.6% of respondents had used cannabis and 43% used
# cocaine daily. The fix is applied only when the file shows this exact
# pattern, and it is logged and written into the dataset overview document.
SHIFTED_HEADER_FIX = {
    "Cannabis": "Caffeine",
    "Chocolate": "Cannabis",
    "Cocaine": "Chocolate",
    "Caffeine": "Cocaine",
}


def _cl0_share(series: pd.Series) -> float:
    values = series.astype("string").str.strip().str.upper()
    return float((values == "CL0").mean())


def detect_shifted_substance_headers(df: pd.DataFrame) -> bool:
    """True when the four columns carry the tell-tale CL0 pattern described above."""
    needed = list(SHIFTED_HEADER_FIX)
    if any(c not in df.columns for c in needed):
        return False
    return (
        _cl0_share(df["Cannabis"]) < 0.05      # really Caffeine (~1.4% never used)
        and _cl0_share(df["Chocolate"]) > 0.10  # really Cannabis (~21.9%)
        and _cl0_share(df["Cocaine"]) < 0.05    # really Chocolate (~1.7%)
        and _cl0_share(df["Caffeine"]) > 0.40   # really Cocaine (~55.1%)
    )


class DatasetValidationError(ValueError):
    """Raised when the input file does not look like the expected dataset."""


@dataclass
class DatasetProfile:
    """Facts about the raw file, shown on the dashboard and in the overview doc."""

    name: str
    path: str
    file_format: str
    file_size_bytes: int
    sha256: str
    n_rows: int
    n_columns: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    total_missing: int
    duplicate_rows: int
    duplicate_rows_ignoring_id: int
    duplicate_ids: int
    id_min: int
    id_max: int
    missing_ids: list[int]
    unknown_codes: dict[str, int] = field(default_factory=dict)
    invalid_usage_codes: dict[str, int] = field(default_factory=dict)
    header_corrections: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def load_dataset(path: Path, fix_headers: str = "auto") -> pd.DataFrame:
    """Read the CSV and run structural validation. Returns the raw DataFrame.

    ``fix_headers``: "auto" (default) applies ``SHIFTED_HEADER_FIX`` only if
    the data shows the mislabelled-column pattern; "off" never changes headers.
    Applied corrections are stored in ``df.attrs["header_corrections"]``.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DatasetValidationError(
            f"Unsupported file type {path.suffix!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise DatasetValidationError(f"Dataset file is empty: {path}")

    logger.info("Loading dataset %s", path.name)
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DatasetValidationError(f"Missing expected columns: {missing_cols}")
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra_cols:
        logger.warning("Ignoring unexpected columns: %s", extra_cols)
        df = df[EXPECTED_COLUMNS]

    if df.empty:
        raise DatasetValidationError("Dataset contains no rows")

    corrections: dict[str, str] = {}
    if fix_headers.lower() != "off" and detect_shifted_substance_headers(df):
        corrections = dict(SHIFTED_HEADER_FIX)
        df = df.rename(columns=corrections)[EXPECTED_COLUMNS]
        logger.warning(
            "Corrected mislabelled substance headers (file label -> actual content): %s",
            corrections,
        )

    numeric_cols = [ID_COLUMN, *CATEGORICAL_CODEBOOK, *PERSONALITY_COLUMNS]
    for column in numeric_cols:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    for column in DRUG_COLUMNS:
        df[column] = df[column].astype("string").str.strip().str.upper()

    df.attrs["header_corrections"] = corrections
    logger.info("Loaded %d rows x %d columns", len(df), df.shape[1])
    return df


def profile_dataset(df: pd.DataFrame, path: Path) -> DatasetProfile:
    """Compute missing values, duplicates, ID gaps and invalid codes."""
    path = Path(path)
    missing = {c: int(n) for c, n in df.isna().sum().items()}
    ids = pd.to_numeric(df[ID_COLUMN], errors="coerce").dropna().astype(int)
    id_set = set(ids.tolist())
    id_min, id_max = (int(ids.min()), int(ids.max())) if len(ids) else (0, 0)
    missing_ids = [i for i in range(id_min, id_max + 1) if i not in id_set] if len(ids) else []

    unknown_codes: dict[str, int] = {}
    for column in CATEGORICAL_CODEBOOK:
        decoded = df[column].map(lambda v, c=column: decode_value(c, v))
        unknown_codes[column] = int(decoded.isna().sum())

    valid_usage = set(USAGE_CLASSES)
    invalid_usage = {
        column: int((~df[column].isin(valid_usage)).sum()) for column in DRUG_COLUMNS
    }

    profile = DatasetProfile(
        name=path.name,
        path=str(path),
        file_format=path.suffix.lstrip(".").upper(),
        file_size_bytes=path.stat().st_size,
        sha256=sha256_file(path),
        n_rows=int(len(df)),
        n_columns=int(df.shape[1]),
        columns=list(df.columns),
        dtypes={c: str(t) for c, t in df.dtypes.items()},
        missing_values=missing,
        total_missing=int(sum(missing.values())),
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_rows_ignoring_id=int(df.drop(columns=[ID_COLUMN]).duplicated().sum()),
        duplicate_ids=int(ids.duplicated().sum()),
        id_min=id_min,
        id_max=id_max,
        missing_ids=missing_ids,
        unknown_codes=unknown_codes,
        invalid_usage_codes=invalid_usage,
        header_corrections=dict(df.attrs.get("header_corrections", {})),
    )

    logger.info(
        "Profile: %d rows, %d missing values, %d duplicate rows, %d duplicate IDs, ID gaps %s",
        profile.n_rows,
        profile.total_missing,
        profile.duplicate_rows,
        profile.duplicate_ids,
        profile.missing_ids[:10],
    )
    if any(unknown_codes.values()):
        logger.warning("Values not found in codebook: %s", unknown_codes)
    if any(invalid_usage.values()):
        logger.warning("Invalid usage codes: %s", {k: v for k, v in invalid_usage.items() if v})
    return profile

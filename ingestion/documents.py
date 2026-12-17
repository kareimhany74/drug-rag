"""Convert the cleaned table into searchable documents.

Two kinds of documents are produced:

* ``record`` documents - one per respondent, keeping the whole row together
  (ID, all demographics, all personality scores and all 19 usage answers) so
  the relationship between columns is never broken.
* summary documents - statistics computed with pandas over the whole table
  (usage distributions per substance, breakdowns by demographic group,
  personality averages, data-quality facts and the codebook). These let the
  system answer "how many / what share" questions that no single row answers.

Every number in a summary document is computed from the dataset here; none is
typed by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ingestion.codebook import (
    CATEGORICAL_CODEBOOK,
    CATEGORY_ORDER,
    DRUG_COLUMNS,
    FICTITIOUS_SUBSTANCES,
    ID_COLUMN,
    LEGAL_SUBSTANCES,
    PERSONALITY_COLUMNS,
    USAGE_CLASSES,
    drug_key,
)
from ingestion.data_loader import DatasetProfile
from ingestion.preprocessing import NOT_RECORDED, CleanDataset
from utils.helpers import get_logger, normalize_text, pct

logger = get_logger(__name__)

DOC_TYPE_RECORD = "record"
SUMMARY_DOC_TYPES = (
    "dataset_overview",
    "codebook",
    "demographic_summary",
    "drug_summary",
    "drug_demographics",
    "personality_summary",
    "overclaimer_summary",
    "polydrug_summary",
)

LAST_YEAR = 3  # CL3 or more recent
LAST_MONTH = 4
LAST_WEEK = 5
LAST_DAY = 6

ILLICIT_COLUMNS = [c for c in DRUG_COLUMNS if c not in LEGAL_SUBSTANCES | FICTITIOUS_SUBSTANCES]


@dataclass
class Document:
    doc_id: str
    doc_type: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.text = normalize_text(self.text)
        self.metadata = {"doc_id": self.doc_id, "doc_type": self.doc_type, **self.metadata}


# --------------------------------------------------------------------------
# Record documents
# --------------------------------------------------------------------------

def _usage_phrase(label: str) -> str:
    return label[0].lower() + label[1:] if label and label != NOT_RECORDED else label


def build_record_document(row: pd.Series, source_name: str) -> Document:
    rid = int(row[ID_COLUMN])
    demographics = (
        f"Demographics: age group {row['Age_label']}; gender {row['Gender_label'].lower()}; "
        f"education: {row['Education_label']}; country of residence: {row['Country_label']}; "
        f"ethnicity: {row['Ethnicity_label']}."
    )

    traits = []
    for column, name in PERSONALITY_COLUMNS.items():
        value = row[column]
        if pd.isna(value):
            traits.append(f"{name} {NOT_RECORDED}")
        else:
            traits.append(f"{name} {float(value):+.2f} ({row[f'{column}_band']})")
    personality = "Personality scores (standardised, band vs all respondents): " + "; ".join(traits) + "."

    usage_parts, recent = [], []
    for column, name in DRUG_COLUMNS.items():
        level = int(row[f"{column}_level"])
        label = row[f"{column}_label"]
        code = f"CL{level}" if level >= 0 else "n/a"
        usage_parts.append(f"{name}: {_usage_phrase(label)} ({code})")
        if level >= LAST_YEAR:
            recent.append(name)

    lines = [
        f"Survey respondent ID {rid} (source: {source_name}, data row {int(row['source_row'])}).",
        demographics,
        personality,
        "Substance use: " + "; ".join(usage_parts) + ".",
        "Used in the last year or more recently: " + (", ".join(recent) if recent else "none") + ".",
    ]

    n_illicit_recent = sum(int(row[f"{c}_level"]) >= LAST_YEAR for c in ILLICIT_COLUMNS)
    metadata: dict[str, Any] = {
        "source": source_name,
        "respondent_id": rid,
        "source_row": int(row["source_row"]),
        "age_group": row["Age_label"],
        "gender": row["Gender_label"],
        "education": row["Education_label"],
        "country": row["Country_label"],
        "ethnicity": row["Ethnicity_label"],
        "n_illicit_last_year": int(n_illicit_recent),
        "semer_overclaimer": bool(int(row["Semer_level"]) > 0),
    }
    for column in DRUG_COLUMNS:
        metadata[f"{drug_key(column)}_level"] = int(row[f"{column}_level"])
    for column in PERSONALITY_COLUMNS:
        value = row[column]
        metadata[column.lower()] = float(value) if pd.notna(value) else -99.0

    return Document(doc_id=f"record:{rid}", doc_type=DOC_TYPE_RECORD, text="\n".join(lines), metadata=metadata)


# --------------------------------------------------------------------------
# Summary documents
# --------------------------------------------------------------------------

def _count_line(counts: pd.Series, total: int) -> str:
    return "; ".join(f"{label}: {int(n)} ({pct(n, total)})" for label, n in counts.items())


def _ordered_counts(series: pd.Series, order: list[str]) -> pd.Series:
    counts = series.value_counts()
    labels = [o for o in order if o in counts.index] + [i for i in counts.index if i not in order]
    return counts.reindex(labels)


def _header_note(profile: DatasetProfile) -> str:
    if not profile.header_corrections:
        return "Column headers were used as found in the file."
    pairs = "; ".join(f"values under '{src}' are {dst}" for src, dst in profile.header_corrections.items())
    return (
        "Header correction applied: four substance column headers in the file were mislabelled ("
        + pairs
        + "). Detected from the never-used (CL0) counts, which match the official UCI figures "
        "(Caffeine 27, Cannabis 413, Chocolate 32, Cocaine 1038) only after the correction."
    )


def _overview_doc(profile: DatasetProfile, data: CleanDataset, source: str) -> Document:
    rep = data.report
    lines = [
        f"Dataset overview: {profile.name}.",
        f"File format {profile.file_format}; {profile.n_rows} rows (respondents) and {profile.n_columns} columns.",
        "Content: an anonymous online survey of drug use (UCI 'Drug consumption (quantified)' dataset). "
        "Each row is one respondent with an ID, 5 demographic fields (age group, gender, education, "
        "country, ethnicity), 7 personality and behaviour scores (neuroticism, extraversion, openness, "
        "agreeableness, conscientiousness, impulsivity, sensation seeking) and the most recent use of 19 "
        "substances on a 7-level scale from CL0 (never used) to CL6 (used in the last day).",
        f"Columns: {', '.join(profile.columns)}.",
        f"Missing values: {profile.total_missing} in total. Exact duplicate rows: {profile.duplicate_rows}. "
        f"Duplicate rows ignoring the ID: {profile.duplicate_rows_ignoring_id}. Repeated IDs: {profile.duplicate_ids}.",
        f"Respondent IDs range from {profile.id_min} to {profile.id_max}; IDs not present in the file: "
        f"{', '.join(map(str, profile.missing_ids)) if profile.missing_ids else 'none'}.",
        f"After preprocessing {rep.output_rows} respondents were indexed "
        f"({rep.dropped_duplicate_rows} duplicate rows and {rep.dropped_duplicate_ids} repeated IDs removed).",
        _header_note(profile),
        "Not in the dataset: names, exact ages, income, occupation, city, health conditions, dates of "
        "the survey answers, amounts or frequency of use beyond the 7 recency levels, and any substance "
        "other than the 19 listed.",
    ]
    return Document("summary:dataset_overview", "dataset_overview", "\n".join(lines), {"source": source})


def _codebook_doc(data: CleanDataset, source: str) -> list[Document]:
    lines = ["Codebook: how the coded values in the dataset are decoded."]
    for column, mapping in CATEGORICAL_CODEBOOK.items():
        lines.append(f"{column}: " + "; ".join(f"{code:g} = {label}" for code, label in mapping.items()) + ".")
    usage = "; ".join(f"{code} = {label}" for code, label in USAGE_CLASSES.items())
    lines.append(f"Substance use classes: {usage}.")
    lines.append(
        "Semer (Semeron) is a fictitious drug included in the survey to identify over-claimers; "
        "anyone reporting Semeron use gave at least one false answer."
    )
    doc1 = Document("summary:codebook", "codebook", "\n".join(lines), {"source": source})

    band_lines = [
        "Codebook: personality and behaviour scores.",
        "The seven scores (Nscore, Escore, Oscore, Ascore, Cscore, Impulsivity, SensationSeeking) are stored "
        "as standardised (quantified) values with a sample mean of about 0 and a standard deviation of about 1. "
        "Higher values mean more of the trait. Bands used in this system: 'low' = at or below the 25th "
        "percentile of all respondents, 'high' = at or above the 75th percentile, 'average' otherwise.",
    ]
    for column, (low, high) in data.report.personality_bands.items():
        band_lines.append(f"{PERSONALITY_COLUMNS[column]} ({column}): 25th percentile {low:+.3f}, 75th percentile {high:+.3f}.")
    doc2 = Document("summary:codebook_personality", "codebook", "\n".join(band_lines), {"source": source})
    return [doc1, doc2]


def _demographic_docs(frame: pd.DataFrame, source: str) -> list[Document]:
    docs = []
    total = len(frame)
    names = {"Age": "age group", "Gender": "gender", "Education": "education level",
             "Country": "country of residence", "Ethnicity": "ethnicity"}
    for column in CATEGORICAL_CODEBOOK:
        counts = _ordered_counts(frame[f"{column}_label"], CATEGORY_ORDER[column])
        most = counts.idxmax()
        lines = [
            f"Demographic summary: respondents by {names[column]} ({column}), all {total} respondents.",
            f"Distribution: {_count_line(counts, total)}.",
            f"Most common {names[column]}: {most} with {int(counts.max())} respondents ({pct(counts.max(), total)}).",
        ]
        docs.append(Document(f"summary:demographics:{column.lower()}", "demographic_summary",
                             "\n".join(lines), {"source": source, "field": column}))
    return docs


def _rate(levels: pd.Series, threshold: int) -> tuple[int, int]:
    valid = levels[levels >= 0]
    return int((valid >= threshold).sum()), int(len(valid))


def _drug_docs(frame: pd.DataFrame, source: str) -> list[Document]:
    docs: list[Document] = []
    total = len(frame)
    for column, name in DRUG_COLUMNS.items():
        levels = frame[f"{column}_level"]
        valid = levels[levels >= 0]
        counts = valid.value_counts().reindex(range(7), fill_value=0)
        dist = "; ".join(
            f"{label.lower()} (CL{i}): {int(counts[i])} ({pct(counts[i], len(valid))})"
            for i, label in enumerate(USAGE_CLASSES.values())
        )
        ever, n = _rate(levels, 1)
        year, _ = _rate(levels, LAST_YEAR)
        month, _ = _rate(levels, LAST_MONTH)
        week, _ = _rate(levels, LAST_WEEK)
        day, _ = _rate(levels, LAST_DAY)
        never = n - ever
        extra = ""
        if column in FICTITIOUS_SUBSTANCES:
            extra = " Semeron does not exist; any reported use is an over-claim."
        elif column in LEGAL_SUBSTANCES:
            extra = " This substance is legal in the surveyed countries."
        lines = [
            f"Substance use summary: {name} (column {column}), computed over {n} respondents.{extra}",
            f"Distribution of most recent use: {dist}.",
            f"Never used {name}: {never} respondents ({pct(never, n)}). Ever used (CL1-CL6): {ever} ({pct(ever, n)}).",
            f"Used in the last year (CL3-CL6): {year} ({pct(year, n)}). Used in the last month (CL4-CL6): "
            f"{month} ({pct(month, n)}). Used in the last week (CL5-CL6): {week} ({pct(week, n)}). "
            f"Used in the last day (CL6): {day} ({pct(day, n)}).",
        ]
        if total != n:
            lines.append(f"{total - n} respondents have no recorded answer for {name}.")
        docs.append(Document(f"summary:drug:{drug_key(column)}", "drug_summary", "\n".join(lines),
                             {"source": source, "drug": drug_key(column)}))

        # Breakdown of last-year use by demographic group.
        breakdown = [f"Last-year use of {name} (CL3-CL6) by demographic group, as count of users / group size (share)."]
        for demo in ("Gender", "Age", "Education", "Country", "Ethnicity"):
            parts = []
            for group in CATEGORY_ORDER[demo]:
                mask = frame[f"{demo}_label"] == group
                if not mask.any():
                    continue
                users, size = _rate(levels[mask], LAST_YEAR)
                parts.append(f"{group}: {users}/{size} ({pct(users, size)})")
            breakdown.append(f"By {demo.lower()}: " + "; ".join(parts) + ".")
        docs.append(Document(f"summary:drug_demographics:{drug_key(column)}", "drug_demographics",
                             "\n".join(breakdown), {"source": source, "drug": drug_key(column)}))
    return docs


def _personality_docs(frame: pd.DataFrame, source: str) -> list[Document]:
    docs = []
    for column, name in DRUG_COLUMNS.items():
        if column in FICTITIOUS_SUBSTANCES:
            continue
        levels = frame[f"{column}_level"]
        users = frame[levels >= LAST_YEAR]
        never = frame[levels == 0]
        parts = []
        for trait_col, trait in PERSONALITY_COLUMNS.items():
            u = users[trait_col].mean()
            v = never[trait_col].mean()
            if pd.isna(u) or pd.isna(v):
                continue
            parts.append(f"{trait}: users {u:+.2f} vs never-users {v:+.2f} (difference {u - v:+.2f})")
        lines = [
            f"Personality profile by {name} use: mean standardised scores of last-year users "
            f"(CL3-CL6, n={len(users)}) compared with people who never used {name} (CL0, n={len(never)}).",
            "; ".join(parts) + ".",
            "Positive difference = users score higher on the trait. These are descriptive averages, not causal effects.",
        ]
        docs.append(Document(f"summary:personality:{drug_key(column)}", "personality_summary",
                             "\n".join(lines), {"source": source, "drug": drug_key(column)}))
    return docs


def _overclaimer_doc(frame: pd.DataFrame, source: str) -> Document:
    over = frame[frame["Semer_level"] > 0]
    ids = ", ".join(str(int(i)) for i in over[ID_COLUMN])
    detail = "; ".join(
        f"ID {int(r[ID_COLUMN])}: {r['Semer_label'].lower()}" for _, r in over.iterrows()
    )
    lines = [
        "Over-claimers: respondents who reported using the fictitious drug Semeron (Semer column).",
        f"{len(over)} of {len(frame)} respondents ({pct(len(over), len(frame))}) reported some Semeron use. "
        f"Their IDs: {ids or 'none'}.",
        f"Reported Semeron use: {detail or 'none'}.",
        "Their other answers may be less reliable.",
    ]
    return Document("summary:overclaimers", "overclaimer_summary", "\n".join(lines), {"source": source})


def _polydrug_doc(frame: pd.DataFrame, source: str) -> Document:
    n_recent = sum((frame[f"{c}_level"] >= LAST_YEAR).astype(int) for c in ILLICIT_COLUMNS)
    counts = n_recent.value_counts().sort_index()
    total = len(frame)
    names = ", ".join(DRUG_COLUMNS[c] for c in ILLICIT_COLUMNS)
    lines = [
        "Poly-substance use: number of different non-legal substances each respondent used in the last year "
        f"(CL3-CL6), counting {len(ILLICIT_COLUMNS)} substances: {names}. "
        "Alcohol, caffeine, chocolate, nicotine and the fictitious Semeron are excluded.",
        "Distribution: " + "; ".join(f"{int(k)} substances: {int(v)} respondents ({pct(v, total)})" for k, v in counts.items()) + ".",
        f"Respondents with none in the last year: {int(counts.get(0, 0))} ({pct(counts.get(0, 0), total)}). "
        f"With 3 or more: {int((n_recent >= 3).sum())} ({pct((n_recent >= 3).sum(), total)}). "
        f"Mean number per respondent: {n_recent.mean():.2f}; maximum: {int(n_recent.max())}.",
    ]
    return Document("summary:polydrug", "polydrug_summary", "\n".join(lines), {"source": source})


def build_summary_documents(data: CleanDataset, profile: DatasetProfile) -> list[Document]:
    frame = data.frame
    source = profile.name
    docs: list[Document] = [_overview_doc(profile, data, source)]
    docs += _codebook_doc(data, source)
    docs += _demographic_docs(frame, source)
    docs += _drug_docs(frame, source)
    docs += _personality_docs(frame, source)
    docs.append(_overclaimer_doc(frame, source))
    docs.append(_polydrug_doc(frame, source))
    return docs


def build_documents(data: CleanDataset, profile: DatasetProfile) -> list[Document]:
    """All documents: dataset-level summaries first, then one per respondent."""
    summaries = build_summary_documents(data, profile)
    records = [build_record_document(row, profile.name) for _, row in data.frame.iterrows()]
    logger.info("Built %d summary documents and %d respondent documents", len(summaries), len(records))
    return summaries + records

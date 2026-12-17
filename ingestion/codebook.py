"""Codebook for the UCI "Drug consumption (quantified)" dataset.

The CSV stores demographic answers as quantified (real-valued) codes. These
mappings come from the dataset's official documentation
(UCI Machine Learning Repository, dataset 373; Fehrman et al., 2017).
"""

from __future__ import annotations

from collections import OrderedDict

AGE = {
    -0.95197: "18-24",
    -0.07854: "25-34",
    0.49788: "35-44",
    1.09449: "45-54",
    1.82213: "55-64",
    2.59171: "65+",
}

GENDER = {0.48246: "Female", -0.48246: "Male"}

EDUCATION = {
    -2.43591: "Left school before 16 years",
    -1.73790: "Left school at 16 years",
    -1.43719: "Left school at 17 years",
    -1.22751: "Left school at 18 years",
    -0.61113: "Some college or university, no certificate or degree",
    -0.05921: "Professional certificate/diploma",
    0.45468: "University degree",
    1.16365: "Masters degree",
    1.98437: "Doctorate degree",
}

COUNTRY = {
    -0.09765: "Australia",
    0.24923: "Canada",
    -0.46841: "New Zealand",
    -0.28519: "Other",
    0.21128: "Republic of Ireland",
    0.96082: "UK",
    -0.57009: "USA",
}

ETHNICITY = {
    -0.50212: "Asian",
    -1.10702: "Black",
    1.90725: "Mixed-Black/Asian",
    0.12600: "Mixed-White/Asian",
    -0.22166: "Mixed-White/Black",
    0.11440: "Other",
    -0.31685: "White",
}

CATEGORICAL_CODEBOOK = OrderedDict(
    [
        ("Age", AGE),
        ("Gender", GENDER),
        ("Education", EDUCATION),
        ("Country", COUNTRY),
        ("Ethnicity", ETHNICITY),
    ]
)

# Display order of ordered categories (used for tables and breakdowns).
CATEGORY_ORDER = {column: list(mapping.values()) for column, mapping in CATEGORICAL_CODEBOOK.items()}
CATEGORY_ORDER["Education"] = [EDUCATION[k] for k in sorted(EDUCATION)]
CATEGORY_ORDER["Age"] = [AGE[k] for k in sorted(AGE)]

# Personality measures (already standardised in the CSV, mean ~0, sd ~1).
PERSONALITY_COLUMNS = OrderedDict(
    [
        ("Nscore", "Neuroticism"),
        ("Escore", "Extraversion"),
        ("Oscore", "Openness to experience"),
        ("Ascore", "Agreeableness"),
        ("Cscore", "Conscientiousness"),
        ("Impulsivity", "Impulsivity"),
        ("SensationSeeking", "Sensation seeking"),
    ]
)

# Drug columns, in CSV order, with readable names.
DRUG_COLUMNS = OrderedDict(
    [
        ("Alcohol", "Alcohol"),
        ("Amphetamines", "Amphetamines"),
        ("AmylNitrite", "Amyl nitrite"),
        ("Benzodiazepines", "Benzodiazepines"),
        ("Cannabis", "Cannabis"),
        ("Chocolate", "Chocolate"),
        ("Cocaine", "Cocaine"),
        ("Caffeine", "Caffeine"),
        ("Crack", "Crack"),
        ("Ecstasy", "Ecstasy"),
        ("Heroin", "Heroin"),
        ("Ketamine", "Ketamine"),
        ("LegalHighs", "Legal highs"),
        ("LSD", "LSD"),
        ("Methadone", "Methadone"),
        ("Mushrooms", "Magic mushrooms"),
        ("Nicotine", "Nicotine"),
        ("Semer", "Semeron (fictitious drug)"),
        ("VolatileSubstances", "Volatile substance abuse"),
    ]
)

# Substances that are legal in most of the surveyed countries.
LEGAL_SUBSTANCES = {"Alcohol", "Caffeine", "Chocolate", "Nicotine"}
FICTITIOUS_SUBSTANCES = {"Semer"}

USAGE_CLASSES = OrderedDict(
    [
        ("CL0", "Never used"),
        ("CL1", "Used over a decade ago"),
        ("CL2", "Used in the last decade"),
        ("CL3", "Used in the last year"),
        ("CL4", "Used in the last month"),
        ("CL5", "Used in the last week"),
        ("CL6", "Used in the last day"),
    ]
)

ID_COLUMN = "ID"
EXPECTED_COLUMNS = (
    [ID_COLUMN]
    + list(CATEGORICAL_CODEBOOK)
    + list(PERSONALITY_COLUMNS)
    + list(DRUG_COLUMNS)
)

_TOLERANCE = 1e-4


def decode_value(column: str, value: float) -> str | None:
    """Decode a quantified categorical value; ``None`` if it is not in the codebook."""
    mapping = CATEGORICAL_CODEBOOK[column]
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    for code, label in mapping.items():
        if abs(code - numeric) <= _TOLERANCE:
            return label
    return None


def usage_level(code: str) -> int:
    """'CL4' -> 4. Raises ValueError for unknown codes."""
    code = str(code).strip().upper()
    if code not in USAGE_CLASSES:
        raise ValueError(f"Unknown usage class: {code!r}")
    return int(code[2:])


def drug_key(column: str) -> str:
    """Metadata-safe key for a drug column, e.g. 'LegalHighs' -> 'legalhighs'."""
    return column.lower()

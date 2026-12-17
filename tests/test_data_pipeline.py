"""Offline tests for loading, preprocessing and document building (real dataset)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from rag.config import PROJECT_ROOT
from ingestion.codebook import DRUG_COLUMNS
from ingestion.data_loader import (
    DatasetValidationError,
    detect_shifted_substance_headers,
    load_dataset,
    profile_dataset,
)
from ingestion.documents import DOC_TYPE_RECORD, build_documents
from ingestion.preprocessing import preprocess

DATA = PROJECT_ROOT / "data" / "drug_consumption.csv"


class DataPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = pd.read_csv(DATA)
        cls.df = load_dataset(DATA)
        cls.profile = profile_dataset(cls.df, DATA)
        cls.clean = preprocess(cls.df)
        cls.docs = build_documents(cls.clean, cls.profile)
        cls.by_id = {d.doc_id: d for d in cls.docs}

    def test_profile_counts(self):
        p = self.profile
        self.assertEqual(p.n_rows, 1885)
        self.assertEqual(p.n_columns, 32)
        self.assertEqual(p.total_missing, 0)
        self.assertEqual(p.duplicate_rows, 0)
        self.assertEqual(p.duplicate_ids, 0)
        self.assertEqual(p.missing_ids, [294, 299, 742])
        self.assertEqual(sum(p.unknown_codes.values()), 0)
        self.assertEqual(sum(p.invalid_usage_codes.values()), 0)

    def test_header_correction_matches_official_counts(self):
        # Raw file: CL0 counts sit under the wrong headers.
        self.assertTrue(detect_shifted_substance_headers(self.raw))
        self.assertEqual(int((self.raw["Cannabis"] == "CL0").sum()), 27)
        # After correction they match UCI: Caffeine 27, Cannabis 413, Chocolate 32, Cocaine 1038.
        expected = {"Caffeine": 27, "Cannabis": 413, "Chocolate": 32, "Cocaine": 1038}
        for column, count in expected.items():
            self.assertEqual(int((self.df[column] == "CL0").sum()), count, column)
        self.assertEqual(self.profile.header_corrections["Cannabis"], "Caffeine")

    def test_header_fix_can_be_disabled(self):
        df = load_dataset(DATA, fix_headers="off")
        self.assertEqual(int((df["Cannabis"] == "CL0").sum()), 27)
        self.assertEqual(df.attrs["header_corrections"], {})

    def test_header_fix_not_applied_to_correct_file(self):
        self.assertFalse(detect_shifted_substance_headers(self.df))

    def test_unchanged_columns_untouched(self):
        for column in ("Alcohol", "Heroin", "Nicotine", "Semer"):
            pd.testing.assert_series_equal(
                self.df[column].astype(str).reset_index(drop=True),
                self.raw[column].astype(str).reset_index(drop=True),
                check_names=False,
            )

    def test_decoding_row_1(self):
        row = self.clean.frame.iloc[0]
        self.assertEqual(row["ID"], 1)
        self.assertEqual(row["Age_label"], "35-44")
        self.assertEqual(row["Gender_label"], "Female")
        self.assertEqual(row["Education_label"], "Professional certificate/diploma")
        self.assertEqual(row["Country_label"], "UK")
        self.assertEqual(row["Ethnicity_label"], "Mixed-White/Asian")
        self.assertEqual(row["Alcohol_level"], 5)

    def test_document_counts_and_unique_ids(self):
        records = [d for d in self.docs if d.doc_type == DOC_TYPE_RECORD]
        self.assertEqual(len(records), 1885)
        self.assertEqual(len(self.docs), len({d.doc_id for d in self.docs}))
        for column in DRUG_COLUMNS:
            self.assertIn(f"summary:drug:{column.lower()}", self.by_id)

    def test_record_document_is_traceable_and_complete(self):
        doc = self.by_id["record:12"]
        row = self.clean.frame.loc[self.clean.frame["ID"] == 12].iloc[0]
        self.assertIn("Survey respondent ID 12", doc.text)
        self.assertEqual(doc.metadata["respondent_id"], 12)
        self.assertEqual(doc.metadata["source"], "drug_consumption.csv")
        self.assertIn(f"Cannabis: {row['Cannabis_label'].lower()} (CL{row['Cannabis_level']})", doc.text)
        for name in ("Alcohol", "Heroin", "Volatile substance abuse", "Neuroticism", "Sensation seeking"):
            self.assertIn(name, doc.text)

    def test_metadata_types_are_chroma_compatible(self):
        for doc in self.docs:
            for key, value in doc.metadata.items():
                self.assertIsInstance(value, (str, int, float, bool), f"{doc.doc_id}.{key}={value!r}")

    def test_summary_numbers_match_pandas(self):
        f = self.clean.frame
        never = int((f["Heroin_level"] == 0).sum())
        text = self.by_id["summary:drug:heroin"].text
        self.assertIn(f"Never used Heroin: {never} respondents ({100 * never / len(f):.1f}%)", text)
        females = int((f["Gender_label"] == "Female").sum())
        self.assertIn(f"Female: {females}", self.by_id["summary:demographics:gender"].text)
        self.assertIn("Their IDs:", self.by_id["summary:overclaimers"].text)

    def test_validation_errors(self):
        with self.assertRaises(FileNotFoundError):
            load_dataset(Path("does/not/exist.csv"))
        with tempfile.TemporaryDirectory() as tmp:
            wrong_type = Path(tmp) / "data.txt"
            wrong_type.write_text("a,b\n1,2\n")
            with self.assertRaises(DatasetValidationError):
                load_dataset(wrong_type)
            wrong_cols = Path(tmp) / "data.csv"
            wrong_cols.write_text("a,b\n1,2\n")
            with self.assertRaises(DatasetValidationError):
                load_dataset(wrong_cols)


if __name__ == "__main__":
    unittest.main()

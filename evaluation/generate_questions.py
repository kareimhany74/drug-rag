"""Generate ``test_questions.json`` from the actual dataset.

Every expected fact is computed from the cleaned data with pandas, so the
ground truth is reproducible:  python -m evaluation.generate_questions
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingestion.data_loader import load_dataset, profile_dataset  # noqa: E402
from ingestion.preprocessing import preprocess  # noqa: E402

OUT = Path(__file__).resolve().parent / "test_questions.json"


def pct(n: float, d: float) -> str:
    return f"{100 * n / d:.1f}"


def build_questions() -> dict:
    dataset = Path(__file__).resolve().parents[1] / "data" / "drug_consumption.csv"
    df = load_dataset(dataset, fix_headers=os.getenv("FIX_DRUG_HEADERS", "auto"))
    profile = profile_dataset(df, dataset)
    f = preprocess(df).frame
    n = len(f)
    row = lambda rid: f.loc[f["ID"] == rid].iloc[0]  # noqa: E731

    qs: list[dict] = []

    def add(qid, category, question, sources, facts, paraphrases=None, notes="", any_of=None):
        qs.append({
            "id": qid,
            "category": category,
            "question": question,
            "paraphrases": paraphrases or [],
            "expected_source_ids": sources,
            "expected_facts": facts,
            "expected_facts_any": any_of or [],
            "notes": notes,
        })

    # ---- single-record lookups -------------------------------------------
    r1 = row(1)
    add("rec_demographics_1", "record_lookup", "What are the demographics of respondent 1?",
        ["record:1"], [r1["Age_label"], r1["Gender_label"].lower(), r1["Country_label"], r1["Ethnicity_label"]],
        ["Describe the age, gender, country and ethnicity of participant ID 1."])
    r12 = row(12)
    add("rec_cannabis_12", "record_lookup", "How often has respondent 12 used cannabis?",
        ["record:12"], [f"CL{int(r12['Cannabis_level'])}"],
        ["When did respondent 12 last use cannabis?"],
        any_of=[r12["Cannabis_label"].lower()])
    r100 = row(100)
    add("rec_heroin_100", "record_lookup", "Has respondent 100 ever used heroin?",
        ["record:100"], [f"CL{int(r100['Heroin_level'])}"], any_of=[r100["Heroin_label"].lower()])
    r1500 = row(1500)
    add("rec_education_1500", "record_lookup", "What is the education level of respondent 1500 and which country do they live in?",
        ["record:1500"], [r1500["Education_label"], r1500["Country_label"]])
    r7 = row(7)
    add("rec_personality_7", "record_lookup", "What is the sensation seeking score of respondent 7?",
        ["record:7"], [f"{float(r7['SensationSeeking']):+.2f}".lstrip("+")], any_of=[r7["SensationSeeking_band"]])

    # ---- dataset-level statistics -------------------------------------------
    never_heroin = int((f["Heroin_level"] == 0).sum())
    add("agg_never_heroin", "aggregate", "What percentage of respondents have never used heroin?",
        ["summary:drug:heroin"], [pct(never_heroin, n)],
        ["What share of the people surveyed never tried heroin?"],
        notes=f"{never_heroin} of {n}")
    daily_cannabis = int((f["Cannabis_level"] == 6).sum())
    add("agg_daily_cannabis", "aggregate", "How many respondents used cannabis in the last day?",
        ["summary:drug:cannabis"], [str(daily_cannabis)], ["How many people reported cannabis use within the past day?"])
    year_coke = int((f["Cocaine_level"] >= 3).sum())
    add("agg_year_cocaine", "aggregate", "What share of respondents used cocaine in the last year?",
        ["summary:drug:cocaine"], [pct(year_coke, n)], notes=f"{year_coke} of {n}")
    females = int((f["Gender_label"] == "Female").sum())
    add("agg_gender", "aggregate", "How many respondents are female and how many are male?",
        ["summary:demographics:gender"], [str(females), str(n - females)])
    top_age = f["Age_label"].value_counts().idxmax()
    add("agg_top_age", "aggregate", "Which age group has the most respondents?",
        ["summary:demographics:age"], [top_age])
    top_country = f["Country_label"].value_counts().idxmax()
    add("agg_top_country", "aggregate", "In which country do most respondents live?",
        ["summary:demographics:country"], [top_country])
    over = int((f["Semer_level"] > 0).sum())
    add("agg_overclaimers", "aggregate", "How many respondents claimed to have used the fictitious drug Semeron?",
        ["summary:overclaimers", "summary:drug:semer"], [str(over)])
    add("agg_rows", "aggregate", "How many respondents and columns does the dataset contain?",
        ["summary:dataset_overview"], [str(profile.n_rows), str(profile.n_columns)])

    # ---- breakdowns / comparisons ------------------------------------------------
    m = f["Gender_label"] == "Male"
    male_rate, female_rate = pct((f.loc[m, "Cannabis_level"] >= 3).sum(), m.sum()), pct((f.loc[~m, "Cannabis_level"] >= 3).sum(), (~m).sum())
    more = "men" if float(male_rate) > float(female_rate) else "women"
    add("cmp_cannabis_gender", "breakdown", "Is last-year cannabis use more common among men or women?",
        ["summary:drug_demographics:cannabis"], [male_rate, female_rate],
        ["Compare past-year cannabis use between male and female respondents."],
        notes=f"male {male_rate}%, female {female_rate}% -> {more}")
    young = f["Age_label"] == "18-24"
    add("cmp_lsd_young", "breakdown", "What share of respondents aged 18-24 used LSD in the last year?",
        ["summary:drug_demographics:lsd"], [pct((f.loc[young, "LSD_level"] >= 3).sum(), young.sum())])
    users = f[f["Cocaine_level"] >= 3]["SensationSeeking"].mean()
    nevers = f[f["Cocaine_level"] == 0]["SensationSeeking"].mean()
    add("cmp_ss_cocaine", "breakdown",
        "Do last-year cocaine users score higher on sensation seeking than people who never used cocaine?",
        ["summary:personality:cocaine"], [f"{users:+.2f}".lstrip("+"), f"{nevers:+.2f}".lstrip("+")],
        notes="Compare standardised means")

    # ---- multilingual -------------------------------------------------------------
    add("ar_never_heroin", "multilingual", "ما نسبة المشاركين الذين لم يستخدموا الهيروين أبداً؟",
        ["summary:drug:heroin"], [pct(never_heroin, n)], notes="Arabic version of agg_never_heroin")

    # ---- unsupported (the answer must say the data does not cover it) ---------------
    for qid, question in [
        ("uns_income", "What is the average income of the respondents?"),
        ("uns_city", "Which city does respondent 5 live in?"),
        ("uns_tramadol", "How many respondents used tramadol?"),
        ("uns_missing_id", "What is the age group of respondent 294?"),
        ("uns_offtopic", "Who won the 2018 football World Cup?"),
    ]:
        add(qid, "unsupported", question, [], [], notes="Expect an explicit 'not enough information' answer")

    return {
        "dataset": profile.name,
        "dataset_sha256": profile.sha256,
        "generated_from_rows": n,
        "header_corrections": profile.header_corrections,
        "questions": qs,
    }


def main() -> None:
    data = build_questions()
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(data['questions'])} questions to {OUT}")


if __name__ == "__main__":
    main()

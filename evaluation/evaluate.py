"""Evaluate retrieval and answers on questions generated from the real dataset.

    python -m evaluation.evaluate --retrieval-only   # embeddings only (cheap)
    python -m evaluation.evaluate                    # + Gemini answers
    python -m evaluation.evaluate --judge            # + Gemini-as-judge faithfulness

Needs GEMINI_API_KEY and a built index (python build_index.py).
Writes evaluation/results/eval_<time>.json and .md. Each metric is marked
"executed" or "skipped (reason)"; nothing is filled in.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.metrics import (  # noqa: E402
    fact_coverage,
    is_abstention,
    jaccard,
    mean,
    numeric_faithfulness,
    retrieval_scores,
)
from rag.config import load_settings  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402
from utils.helpers import setup_logging  # noqa: E402

HERE = Path(__file__).resolve().parent


def run(args: argparse.Namespace) -> dict:
    settings = load_settings()
    setup_logging("WARNING")
    questions = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))["questions"]
    if args.limit:
        questions = questions[: args.limit]
    report: dict = {"started_at": datetime.now().isoformat(timespec="seconds"), "status": {}, "questions": [],
                    "summary": {}}
    if not settings.has_api_key:
        report["status"] = {"all": "skipped - GEMINI_API_KEY not set (query embeddings need it)"}
        return report

    pipeline = RAGPipeline(settings)
    m = pipeline.index.manifest
    report["settings"] = {"embedding_model": m.get("embedding_model"), "dimension": pipeline.index.dimension,
                          "gemini_model": args.model or settings.gemini_model, "top_k": settings.top_k,
                          "summary_k": settings.summary_k, "threshold": settings.relevance_threshold}
    use_llm = not args.retrieval_only
    llm_status = "executed" if use_llm else "skipped - --retrieval-only"
    report["status"] = {"retrieval": "executed", "context": "executed", "consistency": "executed",
                        "answers": llm_status, "faithfulness": llm_status + (" (+ judge)" if use_llm and args.judge else ""),
                        "unsupported": llm_status}

    for q in questions:
        result = pipeline.retrieve(q["question"])
        context = "\n".join(c.text for c in result.chunks)
        top_any = result.chunks + result.dropped
        entry = {
            "id": q["id"], "category": q["category"], "question": q["question"],
            "retrieved": [{"doc_id": c.doc_id, "similarity": round(c.similarity, 4)} for c in result.chunks],
            "top_similarity_any": round(max((c.similarity for c in top_any), default=0.0), 4),
            "dropped_below_threshold": len(result.dropped),
            "retrieval": retrieval_scores(result.doc_ids, q["expected_source_ids"]),
            "context_similarity_mean": mean(c.similarity for c in result.chunks),
            "context_fact_coverage": fact_coverage(q["expected_facts"], context, q.get("expected_facts_any", [])),
        }
        time.sleep(args.delay)
        entry["repeat_jaccard"] = jaccard(result.doc_ids, pipeline.retrieve(q["question"]).doc_ids)
        entry["paraphrases"] = []
        for p in q.get("paraphrases", []):
            time.sleep(args.delay)
            ids = pipeline.retrieve(p).doc_ids
            entry["paraphrases"].append({"paraphrase": p, "jaccard": round(jaccard(result.doc_ids, ids), 4),
                                         "hit": retrieval_scores(ids, q["expected_source_ids"])["hit"]})
        if use_llm:
            time.sleep(args.delay)
            answer = pipeline.ask(q["question"], model=args.model)
            text = answer["answer"]
            entry.update(answer=text, answer_error=answer["error"], abstained=is_abstention(text),
                         numeric_faithfulness=numeric_faithfulness(text, context), cites_sources="[S" in text)
            if q["category"] == "unsupported":
                entry["unsupported_handled"] = 1.0 if entry["abstained"] else 0.0
            else:
                entry["answer_fact_coverage"] = fact_coverage(q["expected_facts"], text, q.get("expected_facts_any", []))
                entry["false_abstention"] = 1.0 if entry["abstained"] else 0.0
            if args.judge and result.chunks and answer["used_llm"]:
                try:
                    entry["judge"] = pipeline.generator(pipeline.resolve_model(args.model)).judge_faithfulness(
                        q["question"], text, result.chunks)
                except Exception as exc:  # noqa: BLE001
                    entry["judge"] = {"faithfulness": None, "error": str(exc)}
        report["questions"].append(entry)
        print(f"{q['id']:<22} hit={entry['retrieval']['hit']} rank={entry['retrieval']['rank']} "
              f"top_sim={entry['top_similarity_any']} ctx_facts={entry['context_fact_coverage']}"
              + (f" ans_facts={entry.get('answer_fact_coverage')} abstained={entry.get('abstained')}" if use_llm else ""))

    rows = report["questions"]
    answerable = [r for r in rows if r["category"] != "unsupported"]
    unsupported = [r for r in rows if r["category"] == "unsupported"]
    s = {
        "n_questions": len(rows),
        "retrieval_hit_rate": mean(r["retrieval"]["hit"] for r in answerable),
        "retrieval_mrr": mean(r["retrieval"]["rr"] for r in answerable),
        "context_fact_coverage": mean(r["context_fact_coverage"] for r in answerable),
        "repeat_consistency_jaccard": mean(r["repeat_jaccard"] for r in rows),
        "paraphrase_jaccard": mean(p["jaccard"] for r in rows for p in r["paraphrases"]),
        "paraphrase_hit_rate": mean(p["hit"] for r in rows for p in r["paraphrases"]),
        "top_similarity_answerable_mean": mean(r["top_similarity_any"] for r in answerable),
        "top_similarity_unsupported_mean": mean(r["top_similarity_any"] for r in unsupported),
    }
    if use_llm:
        s.update(
            answer_fact_coverage=mean(r.get("answer_fact_coverage") for r in answerable),
            false_abstention_rate=mean(r.get("false_abstention") for r in answerable),
            unsupported_handled_rate=mean(r.get("unsupported_handled") for r in unsupported),
            numeric_faithfulness=mean(r.get("numeric_faithfulness") for r in rows),
            citation_rate=mean(1.0 if r.get("cites_sources") else 0.0 for r in answerable),
        )
        if args.judge:
            s["llm_judge_faithfulness"] = mean((r.get("judge") or {}).get("faithfulness") for r in rows)
    report["summary"] = s
    return report


def to_markdown(report: dict) -> str:
    lines = [f"# RAG evaluation – {report['started_at']}", "", "## What ran"]
    lines += [f"- **{k}**: {v}" for k, v in report["status"].items()]
    if report.get("summary"):
        lines += ["", "## Summary", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in report["summary"].items()]
    if report["questions"]:
        lines += ["", "## Per question", "| id | category | hit | rank | top sim | ctx facts | answer facts | abstained |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in report["questions"]:
            lines.append(f"| {r['id']} | {r['category']} | {r['retrieval']['hit']} | {r['retrieval']['rank']} | "
                         f"{r['top_similarity_any']} | {r['context_fact_coverage']} | "
                         f"{r.get('answer_fact_coverage', '–')} | {r.get('abstained', '–')} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between API calls (free-tier friendly)")
    args = parser.parse_args()
    report = run(args)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (out / f"eval_{stamp}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / f"eval_{stamp}.md").write_text(to_markdown(report), encoding="utf-8")
    print("\nStatus:", json.dumps(report["status"], indent=2))
    print("Summary:", json.dumps(report["summary"], indent=2, ensure_ascii=False))
    print(f"Saved evaluation/results/eval_{stamp}.json and .md")
    s = report["summary"]
    if s.get("top_similarity_answerable_mean") is not None and s.get("top_similarity_unsupported_mean") is not None:
        print("Tip: set RELEVANCE_THRESHOLD between the unsupported and answerable top-similarity means "
              f"({s['top_similarity_unsupported_mean']} vs {s['top_similarity_answerable_mean']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

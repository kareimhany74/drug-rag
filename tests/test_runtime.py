"""Runtime RAG logic: vector index, embeddings formatting, retriever, pipeline, security, metrics.

Gemini is replaced by small in-process STUBS here, so these tests prove the
orchestration code, not the quality of real embeddings. Real checks:
`python scripts/check_index.py` and `python -m evaluation.evaluate`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evaluation.metrics import fact_present, is_abstention, numeric_faithfulness, retrieval_scores
from rag.config import PROJECT_ROOT, Settings
from rag.embeddings import (
    STYLE_PREFIX,
    STYLE_TASK_TYPE,
    DailyQuotaExceeded,
    EmbeddingError,
    GeminiEmbedder,
    RatePacer,
    supports_list_batching,
    embedding_style,
    format_document,
    format_query,
    normalize_rows,
)
from rag.generator import GenerationResult
from rag.pipeline import RAGPipeline, clean_history, retrieval_query_for
from rag.prompts import NO_CONTEXT_MESSAGE_AR, NO_CONTEXT_MESSAGE_EN
from rag.retriever import InvalidQuestion, Retriever, clean_filters, extract_respondent_ids
from rag.security import RateLimiter, check_access_code, client_ip
from rag.vector_index import IndexNotFound, VectorIndex, save_index
from utils.helpers import redact_secrets


def make_index() -> VectorIndex:
    """4-dim toy index: axis 0 = 'heroin statistics', axis 1 = 'respondent records'."""
    rows = [
        ("summary:drug:heroin", "drug_summary", [1, 0, 0, 0], {}),
        ("summary:overclaimers", "overclaimer_summary", [0.2, 0, 1, 0], {}),
        ("record:1", "record", [0.6, 0.8, 0, 0], {"respondent_id": 1, "gender": "Female"}),
        ("record:2", "record", [0.5, 0.8, 0.1, 0], {"respondent_id": 2, "gender": "Male"}),
        ("record:12", "record", [0, 0, 0, 1], {"respondent_id": 12, "gender": "Male"}),
    ]
    return VectorIndex(
        ids=[r[0] for r in rows],
        texts=[f"text of {r[0]}" for r in rows],
        metadatas=[{"doc_id": r[0], "doc_type": r[1], **r[3]} for r in rows],
        vectors=np.array([r[2] for r in rows], dtype=np.float32),
        manifest={"embedding_model": "stub", "dimension": 4},
    )


class StubEmbedder:
    def __init__(self, vector=(1, 0.3, 0, 0)):
        self.vector = np.array(vector, dtype=np.float32)
        self.calls = []

    def embed_query(self, text):
        self.calls.append(text)
        return self.vector


class StubGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, chunks, history=None):
        self.calls.append((question, [c.doc_id for c in chunks], history))
        return GenerationResult(text="85.1% never used heroin [S1].", model="stub-model", seconds=0.0)


class VectorIndexTests(unittest.TestCase):
    def test_search_is_cosine_and_sorted(self):
        idx = make_index()
        hits = idx.search(np.array([1, 0, 0, 0]), 3)
        self.assertEqual(hits[0].doc_id, "summary:drug:heroin")
        self.assertAlmostEqual(hits[0].similarity, 1.0, places=5)
        self.assertEqual([h.similarity for h in hits], sorted([h.similarity for h in hits], reverse=True))

    def test_filters(self):
        idx = make_index()
        self.assertEqual(int(idx.mask({"doc_type": "record"}).sum()), 3)
        self.assertEqual(int(idx.mask({"doc_type": {"$ne": "record"}}).sum()), 2)
        self.assertEqual(int(idx.mask({"doc_type": "record", "gender": ["Male"]}).sum()), 2)
        self.assertEqual(int(idx.mask({"respondent_id": [12, 99]}).sum()), 1)
        self.assertEqual(idx.search(np.ones(4), 5, {"respondent_id": [999]}), [])

    def test_save_and_load_roundtrip_float16(self):
        idx = make_index()
        with tempfile.TemporaryDirectory() as tmp:
            sizes = save_index(Path(tmp), idx.ids, idx.texts, idx.metadatas, idx.vectors, {"embedding_model": "stub"})
            self.assertEqual(set(sizes), {"embeddings.npy", "chunks.json.gz", "manifest.json"})
            loaded = VectorIndex.load(Path(tmp))
            self.assertEqual(np.load(Path(tmp) / "embeddings.npy").dtype, np.float16)
            self.assertEqual(loaded.ids, idx.ids)
            self.assertEqual(loaded.manifest["count"], 5)
            q = np.array([0.3, 0.5, 0.1, 0.2])
            self.assertEqual([h.doc_id for h in loaded.search(q, 5)], [h.doc_id for h in idx.search(q, 5)])

    def test_missing_index_message(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(IndexNotFound) as ctx:
            VectorIndex.load(Path(tmp))
        self.assertIn("build_index.py", str(ctx.exception))

    def test_refuses_zero_vectors(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            save_index(Path(tmp), ["a"], ["t"], [{}], np.zeros((1, 4)), {})


class FakeModels:
    """Mimics the API: gemini-embedding-001 returns one vector per list item,
    gemini-embedding-2 aggregates a list into ONE vector."""

    def __init__(self, fail_with=None):
        self.requests = []
        self.fail_with = list(fail_with or [])

    def embed_content(self, model, contents, config):
        self.requests.append((model, contents, config))
        if self.fail_with:
            raise RuntimeError(self.fail_with.pop(0))
        n = len(contents) if isinstance(contents, list) and model == "gemini-embedding-001" else 1
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(i + 1), 1.0, 0.0]) for i in range(n)])


def fake_genai(models: FakeModels):
    genai = types.ModuleType("google.genai")
    genai.Client = lambda api_key: SimpleNamespace(models=models)
    gtypes = types.ModuleType("google.genai.types")
    gtypes.EmbedContentConfig = lambda **kw: kw
    genai.types = gtypes
    google = types.ModuleType("google")
    google.genai = genai
    return {"google": google, "google.genai": genai, "google.genai.types": gtypes}


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def fake_pacer(rpm=1000, tpm=10**9):
    c = FakeClock()
    return RatePacer(rpm, tpm, clock=c.clock, sleep=c.sleep), c


class EmbeddingTests(unittest.TestCase):
    def test_style_and_formatting(self):
        self.assertEqual(embedding_style("gemini-embedding-2"), STYLE_PREFIX)
        self.assertEqual(embedding_style("gemini-embedding-001"), STYLE_TASK_TYPE)
        self.assertTrue(supports_list_batching("gemini-embedding-001"))
        self.assertFalse(supports_list_batching("gemini-embedding-2"))
        self.assertEqual(format_query(" hi ", STYLE_PREFIX), "task: search result | query: hi")
        self.assertEqual(format_document("T", "body", STYLE_PREFIX), "title: T | text: body")
        self.assertEqual(format_query("hi", STYLE_TASK_TYPE), "hi")
        self.assertAlmostEqual(float(np.linalg.norm(normalize_rows(np.array([3.0, 4.0]))[0])), 1.0)
        with self.assertRaises(EmbeddingError):
            normalize_rows(np.zeros(3))

    def _embedder(self, models, model="gemini-embedding-001"):
        saved = {k: sys.modules.get(k) for k in ("google", "google.genai", "google.genai.types")}
        sys.modules.update(fake_genai(models))
        try:
            return GeminiEmbedder("key", model=model, dimension=3)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_001_sends_real_batches(self):
        models = FakeModels()
        emb = self._embedder(models)
        pacer, _ = fake_pacer()
        out = emb.embed_documents(["t"] * 5, ["a", "b", "c", "d", "e"], batch_size=2, pacer=pacer)
        self.assertEqual(out.shape, (5, 3))
        self.assertEqual([len(r[1]) for r in models.requests], [2, 2, 1])
        self.assertEqual(models.requests[0][2]["task_type"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(models.requests[0][1], ["a", "b"])  # no prefix for task_type models
        self.assertTrue(np.allclose(np.linalg.norm(out, axis=1), 1.0))

    def test_embedding_2_sends_one_text_per_request_without_wasted_calls(self):
        models = FakeModels()
        emb = self._embedder(models, "gemini-embedding-2")
        pacer, _ = fake_pacer()
        out = emb.embed_documents(["t1", "t2", "t3"], ["a", "b", "c"], batch_size=16, pacer=pacer)
        self.assertEqual(out.shape, (3, 3))
        self.assertEqual(len(models.requests), 3)
        self.assertEqual(models.requests[0][1], "title: t1 | text: a")
        self.assertNotIn("task_type", models.requests[0][2])

    def test_count_mismatch_is_a_clear_error(self):
        models = FakeModels()
        emb = self._embedder(models, "gemini-embedding-001")
        models.embed_content = lambda model, contents, config: SimpleNamespace(
            embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0])])
        with self.assertRaises(EmbeddingError) as ctx:
            emb.embed_documents(["t", "t"], ["a", "b"], batch_size=2, pacer=fake_pacer()[0])
        self.assertIn("gemini-embedding-001", str(ctx.exception))

    def test_retry_after_429_uses_server_delay(self):
        models = FakeModels(fail_with=["429 RESOURCE_EXHAUSTED. Please retry in 7.5s."])
        emb = self._embedder(models)
        pacer, clock = fake_pacer()
        emb.embed_documents(["t"], ["a"], pacer=pacer)
        self.assertEqual(len(models.requests), 2)
        self.assertIn(9.5, clock.slept)  # 7.5s + 2s margin

    def test_daily_quota_stops_immediately(self):
        models = FakeModels(fail_with=["429 RESOURCE_EXHAUSTED quota_id: EmbedContentRequestsPerDayPerProject"])
        emb = self._embedder(models)
        with self.assertRaises(DailyQuotaExceeded):
            emb.embed_documents(["t"], ["a"], pacer=fake_pacer()[0])
        self.assertEqual(len(models.requests), 1)

    def test_pacer_respects_requests_and_tokens(self):
        pacer, clock = fake_pacer(rpm=2, tpm=10**9)
        for _ in range(3):
            pacer.wait(1)
        self.assertGreaterEqual(clock.now, 60.0)  # 3rd request waited for the window
        pacer, clock = fake_pacer(rpm=1000, tpm=100)
        pacer.wait(60)
        pacer.wait(60)  # would exceed 100 tokens/min -> waits
        self.assertGreaterEqual(clock.now, 60.0)

    def test_plan_batches_by_tokens(self):
        emb = self._embedder(FakeModels())
        texts = ["x" * 350] * 10  # ~101 tokens each
        groups = emb.plan_batches(texts, batch_size=16, max_batch_tokens=350)
        self.assertTrue(all(end - start <= 3 for start, end in groups))
        self.assertEqual(groups[0][0], 0)
        self.assertEqual(groups[-1][1], 10)


class RetrieverTests(unittest.TestCase):
    def test_records_plus_summaries(self):
        r = Retriever(StubEmbedder(), make_index()).retrieve("heroin?", top_k=2, summary_k=1)
        self.assertEqual(r.doc_ids[0], "summary:drug:heroin")
        self.assertEqual(set(r.doc_ids), {"summary:drug:heroin", "record:1", "record:2"})

    def test_threshold_and_id_rescue(self):
        r = Retriever(StubEmbedder(), make_index()).retrieve("respondent 12 cannabis?", top_k=3, summary_k=0,
                                                            threshold=0.5)
        self.assertEqual(r.doc_ids, ["record:12"])  # similarity 0, kept because named
        r2 = Retriever(StubEmbedder(), make_index()).retrieve("anything", top_k=3, summary_k=2, threshold=0.9)
        self.assertEqual(r2.doc_ids, ["summary:drug:heroin"])
        self.assertTrue(r2.dropped)

    def test_filters_scope_and_validation(self):
        idx = make_index()
        r = Retriever(StubEmbedder(), idx).retrieve("x", top_k=5, summary_k=0, filters={"gender": ["Male"]})
        self.assertEqual(set(r.doc_ids), {"record:2", "record:12"})
        r = Retriever(StubEmbedder(), idx).retrieve("x", top_k=5, summary_k=5, scope="summaries")
        self.assertTrue(all(d.startswith("summary:") for d in r.doc_ids))
        self.assertEqual(clean_filters({"gender": "Male", "evil": ["x"], "country": []}), {"gender": ["Male"]})
        for bad in ("", "  ", "???", "x" * 2000):
            with self.assertRaises(InvalidQuestion):
                Retriever(StubEmbedder(), idx).retrieve(bad)

    def test_id_extraction(self):
        self.assertEqual(extract_respondent_ids("How often has respondent 12 used cannabis?"), [12])
        self.assertEqual(extract_respondent_ids("respondents aged 18-24"), [])
        self.assertEqual(extract_respondent_ids("كم مرة استخدم المشارك رقم 12 القنب؟"), [12])
        self.assertEqual(extract_respondent_ids("compare respondents 5 and 7"), [5, 7])


class PipelineTests(unittest.TestCase):
    def make(self, index=None, key="k", **settings):
        gen = StubGenerator()
        s = Settings(gemini_api_key=key, **{"relevance_threshold": 0.0, **settings})
        p = RAGPipeline(s, index=index or make_index(), embedder=StubEmbedder(), generator_factory=lambda m: gen)
        return p, gen

    def test_ask_returns_answer_and_labelled_sources(self):
        p, gen = self.make()
        out = p.ask("What share never used heroin?", top_k=2, summary_k=1)
        self.assertTrue(out["used_llm"])
        self.assertEqual(out["sources"][0]["label"], "S1")
        self.assertEqual(out["sources"][0]["doc_id"], "summary:drug:heroin")
        self.assertIn("similarity", out["sources"][0])
        json.dumps(out)  # must be JSON serialisable

    def test_empty_retrieval_skips_llm(self):
        p, gen = self.make(relevance_threshold=0.99)
        out = p.ask("income?", threshold=0.99, top_k=0, summary_k=0)
        self.assertEqual(out["answer"], NO_CONTEXT_MESSAGE_EN)
        self.assertEqual(p.ask("ما الدخل؟", top_k=0, summary_k=0)["answer"], NO_CONTEXT_MESSAGE_AR)
        self.assertEqual(gen.calls, [])

    def test_model_validation(self):
        p, _ = self.make()
        self.assertEqual(p.resolve_model(None), p.settings.gemini_model)
        self.assertEqual(p.resolve_model("models/gemini-3.6-flash"), "gemini-3.6-flash")
        for bad in ("gpt-4", "gemini-<script>", "gemini-" + "x" * 80):
            with self.assertRaises(InvalidQuestion):
                p.resolve_model(bad)
        p2, _ = self.make(allowed_models=("gemini-a",))
        with self.assertRaises(InvalidQuestion):
            p2.resolve_model("gemini-b")

    def test_option_clamping_and_history(self):
        p, gen = self.make()
        out = p.ask("heroin", top_k=999, summary_k=-5, threshold="bad")
        self.assertLessEqual(len(out["sources"]), 20)
        hist = clean_history([{"role": "user", "content": "x" * 5000}, "junk", {"role": "hacker", "content": "y"}])
        self.assertEqual(len(hist[0]["content"]), 1500)
        self.assertEqual(hist[1]["role"], "assistant")
        self.assertEqual(retrieval_query_for("and women?", [{"role": "user", "content": "cannabis men"}]),
                         "cannabis men and women?")

    def test_meta_without_index(self):
        s = Settings(index_dir=Path(tempfile.mkdtemp()))
        meta = RAGPipeline(s).meta()
        self.assertFalse(meta["index"]["loaded"])
        self.assertIn("build_index.py", meta["index"]["error"])


class SecurityAndMetricsTests(unittest.TestCase):
    def test_access_code_and_rate_limit(self):
        self.assertTrue(check_access_code("", None))
        self.assertTrue(check_access_code("abc", "abc"))
        self.assertFalse(check_access_code("abc", "abd"))
        rl = RateLimiter(2)
        self.assertTrue(rl.allow("ip", 0))
        self.assertTrue(rl.allow("ip", 1))
        self.assertFalse(rl.allow("ip", 2))
        self.assertTrue(rl.allow("ip", 62))
        self.assertEqual(client_ip({"x-forwarded-for": "1.2.3.4, 10.0.0.1"}), "1.2.3.4")

    def test_secrets(self):
        self.assertNotIn("SECRET", repr(Settings(gemini_api_key="SECRET", access_code="SECRET")))
        key = "AIza" + "Q" * 35
        self.assertNotIn(key, redact_secrets(f"bad key {key}"))
        env = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertIn("GEMINI_API_KEY=\n", env)

    def test_metrics(self):
        self.assertTrue(fact_present("1885", "1,885 respondents"))
        self.assertTrue(is_abstention("The dataset does not provide enough information."))
        self.assertTrue(is_abstention("لا تتوفر معلومات كافية"))
        self.assertEqual(numeric_faithfulness("85.1% [S1]", "85.1%"), 1.0)
        self.assertEqual(retrieval_scores(["a", "b"], ["b"])["rr"], 0.5)


if __name__ == "__main__":
    unittest.main()

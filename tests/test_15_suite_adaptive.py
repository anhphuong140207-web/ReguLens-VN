"""Automated pytest suite for ReguLens VN FAST (6), BALANCED (6), DEEP (3 x 4 = 12 sub-queries), and Holdout (6) tests.

Evaluates live backend routing, scope gate, query decomposition, hybrid retrieval (Top-K=5),
citation verification, and grounded LLM generation (or deterministic retrieval/routing when
REGULENS_LIVE_LLM=0). Never hardcodes answers or inspects filenames inside production code.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator
from pathlib import Path

import pytest
from dotenv import load_dotenv

from src.adaptive_rag import AdaptiveLegalEngine, decompose_queries
from src.legal_corpus import classify_legal_scope
from src.providers.llm_router import MultiProviderLLMRouter

ROOT = Path(__file__).resolve().parents[1]
GT = json.loads((ROOT / "ground_truth.json").read_text(encoding="utf-8"))
ARTICLE_NUM_RE = re.compile(r"điều\s+(\d+)", re.IGNORECASE)


@pytest.fixture(scope="module")
def adaptive_engine() -> AdaptiveLegalEngine:
    return AdaptiveLegalEngine(use_dense=True)


@pytest.fixture(scope="module")
def llm_router() -> Generator[MultiProviderLLMRouter, None, None]:
    load_dotenv(ROOT / ".env.kaggle", override=False)
    load_dotenv(ROOT / ".env", override=True)
    router = MultiProviderLLMRouter(
        primary_provider="groq",
        groq_model=os.getenv("REGULENS_TEST_GROQ_MODEL", "qwen/qwen3.8-27b"),
        timeout_seconds=30.0,
    )
    yield router
    router.close()


@pytest.mark.parametrize("case", [c for c in GT["primary_tests"] if c["group"] == "fast"], ids=lambda c: c["test_id"])
def test_fast_early_abstention(
    case: dict, adaptive_engine: AdaptiveLegalEngine, llm_router: MultiProviderLLMRouter
) -> None:
    text = (ROOT / case["file"]).read_text(encoding="utf-8")
    out = adaptive_engine.evaluate_document(text, llm_router=llm_router, top_k=5, retrieval_mode="adaptive")
    assert out["actual_route"] == "early_abstain"
    assert out["compliance_label"] == "Out of scope"
    assert out["evidence"] == []
    assert out["citations"] == []
    assert out["hallucinated_citations"] == []
    assert out["sub_results"][0]["llm_called"] is False


@pytest.mark.parametrize(
    "case", [c for c in GT["primary_tests"] if c["group"] == "balanced"], ids=lambda c: c["test_id"]
)
def test_balanced_retrieval_and_compliance(
    case: dict, adaptive_engine: AdaptiveLegalEngine, llm_router: MultiProviderLLMRouter
) -> None:
    text = (ROOT / case["file"]).read_text(encoding="utf-8")
    in_scope, _ = classify_legal_scope(text)
    assert in_scope is True
    assert len(decompose_queries(text)) == 1

    ev, _ = adaptive_engine.retrieve(text, top_k=5, mode="adaptive")
    ev_arts = set()
    for e in ev:
        ev_arts.update(ARTICLE_NUM_RE.findall(str(e.get("locator", "")) + " " + str(e.get("article_key", ""))))
        ak = str(e.get("article_key", ""))
        if ak.startswith("BLLD:") and ak.split(":")[1].isdigit():
            ev_arts.add(ak.split(":")[1])
    exp_arts = set(ARTICLE_NUM_RE.findall(" ".join(case["blld_2019_references"])))
    assert exp_arts.issubset(ev_arts), f"Missing expected articles {exp_arts - ev_arts} in Top-5 {ev_arts}"

    if os.getenv("REGULENS_LIVE_LLM", "1") == "1" and os.getenv("GROQ_API_KEY"):
        out = adaptive_engine.evaluate_document(text, llm_router=llm_router, top_k=5, retrieval_mode="adaptive")
        assert out["actual_route"] == "balanced"
        assert out["compliance_label"] == case["expected_label"]
        assert out["hallucinated_citations"] == []
        assert len(out["citations"]) >= 1
        assert len(out["clause_analyses"]) >= 1


@pytest.mark.parametrize("case", [c for c in GT["primary_tests"] if c["group"] == "deep"], ids=lambda c: c["test_id"])
def test_deep_decomposition_and_compliance(
    case: dict, adaptive_engine: AdaptiveLegalEngine, llm_router: MultiProviderLLMRouter
) -> None:
    text = (ROOT / case["file"]).read_text(encoding="utf-8")
    sqs = decompose_queries(text)
    assert len(sqs) == 4
    for sq, gt_sub in zip(sqs, case["sub_queries"], strict=True):
        in_scope, _ = classify_legal_scope(sq)
        if gt_sub["expected_label"] == "Out of scope":
            assert in_scope is False
        else:
            assert in_scope is True

    if os.getenv("REGULENS_LIVE_LLM", "1") == "1" and os.getenv("GROQ_API_KEY"):
        out = adaptive_engine.evaluate_document(text, llm_router=llm_router, top_k=5, retrieval_mode="adaptive")
        assert out["actual_route"] == "deep"
        assert out["decomposed_count"] == 4
        assert out["hallucinated_citations"] == []
        for sub_out, gt_sub in zip(out["sub_results"], case["sub_queries"], strict=True):
            assert sub_out["actual_route"] == gt_sub["expected_route"]
            assert sub_out["compliance_label"] == gt_sub["expected_label"]


@pytest.mark.parametrize("case", GT["holdout_tests"], ids=lambda c: c["test_id"])
def test_holdout_generalization(
    case: dict, adaptive_engine: AdaptiveLegalEngine, llm_router: MultiProviderLLMRouter
) -> None:
    text = (ROOT / case["file"]).read_text(encoding="utf-8")
    if case["expected_route"] == "early_abstain":
        out = adaptive_engine.evaluate_document(text, llm_router=llm_router, top_k=5, retrieval_mode="adaptive")
        assert out["actual_route"] == "early_abstain"
        assert out["compliance_label"] == "Out of scope"
        assert out["sub_results"][0]["llm_called"] is False
    elif os.getenv("REGULENS_LIVE_LLM", "1") == "1" and os.getenv("GROQ_API_KEY"):
        out = adaptive_engine.evaluate_document(text, llm_router=llm_router, top_k=5, retrieval_mode="adaptive")
        assert out["actual_route"] == case["expected_route"]
        assert out["compliance_label"] == case["expected_label"]
        assert out["hallucinated_citations"] == []

"""Hand-calculated unit tests verifying every formula and edge case in experiments/audited_v2/metrics.py."""

from __future__ import annotations

import pytest

from experiments.audited_v2.metrics import (
    aggregate_generation_metrics,
    compute_retrieval_metrics,
    compute_routing_metrics,
    detect_abstention,
    evaluate_generation_record,
    wilson_ci95,
)


def test_api_failure_is_never_abstention_or_faithful():
    # Empty response with valid=False must NEVER be counted as abstention or faithful!
    assert detect_abstention("", valid=False) is False
    assert detect_abstention("ABSTAIN", valid=False) is False

    oos_fail = evaluate_generation_record(
        hop_type="out_of_scope",
        answer="",
        valid=False,
        retrieved_keys=[],
        gold_keys=[],
        judge_score=None,
        is_legal_domain=True,
    )
    assert oos_fail["api_error"] == 1
    assert oos_fail["abstained"] is False
    assert oos_fail["accurate"] == 0
    assert oos_fail["faithful"] == 0
    assert oos_fail["hallucinated"] == 0


def test_false_refusal_is_never_faithful():
    rec = evaluate_generation_record(
        hop_type="single_hop",
        answer="ABSTAIN: Không đủ căn cứ pháp lý.",
        valid=True,
        retrieved_keys=["BLLD:25"],
        gold_keys=["BLLD:25"],
        judge_score=0,
        is_legal_domain=True,
    )
    assert rec["abstained"] is True
    assert rec["false_refusal"] == 1
    assert rec["faithful"] == 0
    assert rec["accurate"] == 0
    assert rec["hallucinated"] == 0
    assert rec["citation_precision"] == 0.0
    assert rec["citation_recall"] == 0.0


def test_citation_precision_recall_and_hallucination_hand_calculated():
    # Gold: BLLD:107 & ND145:61 (numbers 107, 61). Answer cites Điều 107 & Điều 999 (fabricated).
    rec = evaluate_generation_record(
        hop_type="multi_hop",
        answer="Theo Điều 107 và Điều 999, làm thêm giờ tối đa 300 giờ.",
        valid=True,
        retrieved_keys=["BLLD:107", "ND145:61"],
        gold_keys=["BLLD:107", "ND145:61"],
        judge_score=1,
        is_legal_domain=True,
    )
    assert rec["citation_precision"] == pytest.approx(0.5)  # 1/2
    assert rec["citation_recall"] == pytest.approx(0.5)  # 1/2
    assert rec["hallucinated"] == 1  # Điều 999 fabricated
    assert rec["faithful"] == 0
    assert rec["accurate"] == 0

    # Clean multi-hop match: cites Điều 107 and Điều 61, both grounded and judge=1
    ok = evaluate_generation_record(
        hop_type="multi_hop",
        answer="Theo Điều 107 BLLĐ 2019 và Điều 61 Nghị định 145, tổng làm thêm tối đa 300 giờ.",
        valid=True,
        retrieved_keys=["BLLD:107", "ND145:61"],
        gold_keys=["BLLD:107", "ND145:61"],
        judge_score=1,
        is_legal_domain=True,
    )
    assert ok["citation_precision"] == pytest.approx(1.0)
    assert ok["citation_recall"] == pytest.approx(1.0)
    assert ok["hallucinated"] == 0
    assert ok["faithful"] == 1
    assert ok["accurate"] == 1


def test_retrieval_metrics_hand_calculated():
    # 3 queries:
    # Q1 (single_hop, gold=[A]): retrieved [A, B] -> R@1=1, R@3=1, R@5=1, R@10=1, Hit=1, MRR=1.0, FullCov=1
    # Q2 (multi_hop, gold=[A, B]): retrieved [C, A, D, E, F, B] ->
    #     R@1=0, R@3=0.5, R@5=0.5, R@10=1.0; Hit@1=0, Hit@3=1, Hit@5=1, Hit@10=1;
    #     MRR@5=0.5, MRR@10=0.5; FullCov@5=0, FullCov@10=1
    # Q3 (out_of_scope, gold=[]): retrieved [] -> OOS abstained=1/1, early_abstained=True (cold_ms=0.1)
    records = [
        {
            "hop_type": "single_hop",
            "gold_keys": ["A"],
            "retrieved_keys": ["A", "B"],
            "early_abstained": False,
            "cold_ms": 60.0,
            "warm_ms": 4.0,
        },
        {
            "hop_type": "multi_hop",
            "gold_keys": ["A", "B"],
            "retrieved_keys": ["C", "A", "D", "E", "F", "B"],
            "early_abstained": False,
            "cold_ms": 80.0,
            "warm_ms": 6.0,
        },
        {
            "hop_type": "out_of_scope",
            "gold_keys": [],
            "retrieved_keys": [],
            "early_abstained": True,
            "cold_ms": 0.1,
            "warm_ms": 0.1,
        },
    ]
    m = compute_retrieval_metrics(records)
    assert m["n_answerable"] == 2
    assert m["n_oos"] == 1
    assert m["recall_at_1"] == pytest.approx(50.0)
    assert m["recall_at_3"] == pytest.approx(75.0)
    assert m["recall_at_5"] == pytest.approx(75.0)
    assert m["recall_at_10"] == pytest.approx(100.0)
    assert m["hit_at_1"] == pytest.approx(50.0)
    assert m["hit_at_3"] == pytest.approx(100.0)
    assert m["mrr_at_5"] == pytest.approx(75.0)
    assert m["full_evidence_coverage_at_5"] == pytest.approx(50.0)
    assert m["full_evidence_coverage_at_10"] == pytest.approx(100.0)
    assert m["single_hop_recall_at_5"] == pytest.approx(100.0)
    assert m["multi_hop_recall_at_5"] == pytest.approx(50.0)
    assert m["oos_retrieval_abstention_pct"] == pytest.approx(100.0)
    assert m["false_retrieval_abstention_pct"] == pytest.approx(0.0)
    # Latency separation verified: retrieved_only mean = (60+80)/2 = 70.0 ms, NOT diluted by 0.1 ms!
    assert m["cold_latency_ms"]["retrieved_only"]["mean"] == pytest.approx(70.0)
    assert m["cold_latency_ms"]["early_abstained_only"]["mean"] == pytest.approx(0.1)


def test_aggregate_generation_and_wilson_ci():
    r1 = {
        **evaluate_generation_record(
            hop_type="single_hop",
            answer="Điều 25 quy định 60 ngày.",
            valid=True,
            retrieved_keys=["BLLD:25"],
            gold_keys=["BLLD:25"],
            judge_score=1,
        ),
        "hop_type": "single_hop",
        "e2e_ms": 1000.0,
        "early_abstained": False,
        "llm_calls": 1,
        "prompt_tokens": 500,
        "completion_tokens": 50,
    }
    r2 = {
        **evaluate_generation_record(
            hop_type="multi_hop",
            answer="ABSTAIN",
            valid=True,
            retrieved_keys=["BLLD:107"],
            gold_keys=["BLLD:107", "ND145:61"],
            judge_score=0,
        ),
        "hop_type": "multi_hop",
        "e2e_ms": 1200.0,
        "early_abstained": False,
        "llm_calls": 1,
        "prompt_tokens": 600,
        "completion_tokens": 10,
    }
    r3 = {
        **evaluate_generation_record(
            hop_type="out_of_scope", answer="ABSTAIN", valid=True, retrieved_keys=[], gold_keys=[], judge_score=1
        ),
        "hop_type": "out_of_scope",
        "e2e_ms": 0.2,
        "early_abstained": True,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }
    r4 = {
        **evaluate_generation_record(
            hop_type="out_of_scope", answer="", valid=False, retrieved_keys=[], gold_keys=[], judge_score=None
        ),
        "hop_type": "out_of_scope",
        "e2e_ms": 0.0,
        "early_abstained": False,
        "llm_calls": 1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
    }

    agg = aggregate_generation_metrics([r1, r2, r3, r4])
    assert agg["overall_accuracy"]["count"] == "2/4"
    assert agg["overall_accuracy"]["pct"] == pytest.approx(50.0)
    assert agg["false_refusal_rate"]["count"] == "1/2"
    assert agg["false_refusal_rate"]["pct"] == pytest.approx(50.0)
    assert agg["faithfulness"]["count"] == "2/4"  # r1 + r3 only; r2 false refusal & r4 api fail are NOT faithful!
    assert agg["api_error_rate"]["count"] == "1/4"
    assert agg["valid_response_rate"]["count"] == "3/4"
    lo, hi = wilson_ci95(2, 4)
    assert 10.0 < lo < 20.0 and 80.0 < hi < 90.0


def test_routing_confusion_matrix_and_false_abstention():
    recs = [
        {"expected_route": "early_abstain", "actual_route": "early_abstain", "cold_ms": 0.1},
        {
            "expected_route": "fast_single_hop_locator",
            "actual_route": "fast_single_hop_locator",
            "recall_at_5": 1.0,
            "full_cov_at_5": 1.0,
            "cold_ms": 3.0,
        },
        {
            "expected_route": "balanced_hybrid",
            "actual_route": "early_abstain",
            "recall_at_5": 0.0,
            "full_cov_at_5": 0.0,
            "cold_ms": 0.1,
        },
        {
            "expected_route": "deep_multi_hop",
            "actual_route": "deep_multi_hop",
            "recall_at_5": 1.0,
            "full_cov_at_5": 1.0,
            "cold_ms": 70.0,
        },
    ]
    rm = compute_routing_metrics(recs)
    assert rm["routing_accuracy_count"] == "3/4"
    assert rm["false_abstention_count"] == "1/3"
    assert rm["confusion_matrix"]["balanced_hybrid"]["early_abstain"] == 1

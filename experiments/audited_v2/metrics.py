"""Audited, Unit-Tested Evaluation Metrics Engine for ReguLens-VN & Cross-Domain RAG.

Design guarantees (scientific integrity):
  1. API failures / missing / empty predictions (valid=False) are NEVER treated as
     valid abstentions, NEVER counted as faithful, and always tracked via `api_error_rate`.
  2. False refusals (abstained=True on answerable queries) are NEVER counted as faithful;
     they are tracked explicitly via `false_refusal_rate` (denominator = answerable queries).
  3. Hallucination catches: (a) answering an unanswerable/OOS query, (b) citing any
     article/provision absent from retrieved evidence & gold, or (c) asserting an
     ungrounded/incorrect non-refusal answer on an answerable query.
  4. Latency separates cold-cache vs warm-cache, and separates early-abstained queries
     from retrieved queries (never hiding retrieval latency behind 0ms early abstentions).
  5. Reports exact correct/total counts, Wilson 95% confidence intervals, and computes
     Macro Averages strictly from raw per-query records.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Any

import numpy as np

ARTICLE_NUM_RE = re.compile(r"\bđiều\s+(\d+)\b", re.I)

ABSTENTION_MARKERS = (
    "abstain",
    "unanswerable",
    "cannot be determined",
    "not mentioned",
    "not provided",
    "no information",
    "insufficient information",
    "does not contain",
    "cannot answer",
    "không đủ căn cứ",
    "không đủ thông tin",
    "không có quy định",
    "không có thông tin",
    "ngoài phạm vi",
    "không tìm thấy",
    "không đề cập",
    "không chứa quy định",
    "chưa có quy định",
)


def norm_text(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold().strip()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", norm_text(text), flags=re.UNICODE)


def detect_abstention(answer: str, *, valid: bool) -> bool:
    """Detect explicit model/system abstention.

    CRITICAL RULE: Invalid / failed API responses (`valid=False`) or blank responses
    are NEVER treated as valid abstentions!
    """
    if not valid:
        return False
    t = norm_text(answer)
    if not t:
        return False
    return any(m in t for m in ABSTENTION_MARKERS)


def extract_cited_article_numbers(answer: str, *, valid: bool) -> set[str]:
    if not valid or not answer:
        return set()
    return set(ARTICLE_NUM_RE.findall(norm_text(answer)))


def wilson_ci95(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval in percentage [0, 100]."""
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return (round(lo, 2), round(hi, 2))


def latency_stats(values_ms: list[float]) -> dict[str, float | int | None]:
    if not values_ms:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
    }


def score_short_answer_en(pred: str, gold: str, *, valid: bool, is_unanswerable: bool) -> dict[str, Any]:
    """Standard SQuAD / MultiHop-RAG / LiHuaWorld short-answer scorer with strict invalid handling."""
    if not valid:
        return {"em": 0.0, "f1": 0.0, "acc": 0.0, "abstained": False}
    abstained = detect_abstention(pred, valid=True)
    if is_unanswerable:
        ok = float(abstained or norm_text(pred) in {"null", "none", "unknown", "no information"})
        return {"em": ok, "f1": ok, "acc": ok, "abstained": bool(ok)}
    if abstained:
        return {"em": 0.0, "f1": 0.0, "acc": 0.0, "abstained": True}
    p_toks = tokenize(pred)
    g_toks = tokenize(gold)
    if not p_toks or not g_toks:
        return {"em": 0.0, "f1": 0.0, "acc": 0.0, "abstained": False}
    p_norm = " ".join(p_toks)
    g_norm = " ".join(g_toks)
    em = float(p_norm == g_norm)
    common = Counter(p_toks) & Counter(g_toks)
    n = sum(common.values())
    if n == 0:
        f1 = 0.0
    else:
        prec = n / len(p_toks)
        rec = n / len(g_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
    if g_norm in {"yes", "no"}:
        first_toks = p_toks[:5]
        acc = float(g_norm in first_toks and ({"yes", "no"} - {g_norm}).isdisjoint(first_toks))
    else:
        acc = float((g_norm in p_norm) or (f1 >= 0.50))
    return {"em": round(em, 4), "f1": round(f1, 4), "acc": round(acc, 4), "abstained": False}


def compute_retrieval_metrics(
    records: list[dict[str, Any]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Compute comprehensive retrieval metrics from raw per-query retrieval records.

    Each record requires:
      - hop_type: 'single_hop' | 'multi_hop' | 'out_of_scope' | 'unanswerable'
      - gold_keys: list[str]
      - retrieved_keys: list[str]  (ordered top-10 doc/article keys; deduplicated preserving rank)
      - early_abstained: bool (optional, default len(retrieved_keys)==0)
      - cold_ms: float (optional)
      - warm_ms: float (optional)
    """
    ans_recs = [r for r in records if r["hop_type"] not in ("out_of_scope", "unanswerable") and r.get("gold_keys")]
    sh_recs = [r for r in ans_recs if r["hop_type"] == "single_hop"]
    mh_recs = [r for r in ans_recs if r["hop_type"] == "multi_hop"]
    oos_recs = [r for r in records if r["hop_type"] in ("out_of_scope", "unanswerable") or not r.get("gold_keys")]

    def _dedup(seq: list[str]) -> list[str]:
        out, seen = [], set()
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    rec_at_k: dict[int, list[float]] = {k: [] for k in ks}
    hit_at_k: dict[int, list[float]] = {k: [] for k in ks}
    full_cov_at_5: list[float] = []
    full_cov_at_10: list[float] = []
    mrr_at_5: list[float] = []
    mrr_at_10: list[float] = []
    ndcg_at_5: list[float] = []
    sh_rec5: list[float] = []
    mh_rec5: list[float] = []
    sh_cov5: list[float] = []
    mh_cov5: list[float] = []
    false_ret_abstain = 0

    for r in ans_recs:
        gold = set(r["gold_keys"])
        ranked = _dedup(list(r["retrieved_keys"]))
        if len(ranked) == 0:
            false_ret_abstain += 1
        for k in ks:
            topk = set(ranked[:k])
            hits = gold & topk
            rec_at_k[k].append(len(hits) / len(gold))
            hit_at_k[k].append(1.0 if hits else 0.0)
        top5 = ranked[:5]
        top10 = ranked[:10]
        cov5 = 1.0 if gold.issubset(set(top5)) else 0.0
        cov10 = 1.0 if gold.issubset(set(top10)) else 0.0
        full_cov_at_5.append(cov5)
        full_cov_at_10.append(cov10)
        rk5 = next((i + 1 for i, x in enumerate(top5) if x in gold), None)
        rk10 = next((i + 1 for i, x in enumerate(top10) if x in gold), None)
        mrr_at_5.append(1.0 / rk5 if rk5 else 0.0)
        mrr_at_10.append(1.0 / rk10 if rk10 else 0.0)

        dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(top5) if x in gold)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(5, len(gold))))
        ndcg_at_5.append(dcg / idcg if idcg > 0 else 0.0)

        r5 = len(gold & set(top5)) / len(gold)
        if r["hop_type"] == "single_hop":
            sh_rec5.append(r5)
            sh_cov5.append(cov5)
        elif r["hop_type"] == "multi_hop":
            mh_rec5.append(r5)
            mh_cov5.append(cov5)

    oos_abstained = sum(1 for r in oos_recs if len(r["retrieved_keys"]) == 0)

    def _pct(vals: list[float]) -> float | None:
        return round(float(np.mean(vals)) * 100.0, 2) if vals else None

    # Latency split: ALL vs RETRIEVED (non-abstained) vs EARLY-ABSTAINED
    cold_all = [float(r["cold_ms"]) for r in records if r.get("cold_ms") is not None]
    cold_ret = [
        float(r["cold_ms"])
        for r in records
        if r.get("cold_ms") is not None and not r.get("early_abstained", len(r["retrieved_keys"]) == 0)
    ]
    cold_abs = [
        float(r["cold_ms"])
        for r in records
        if r.get("cold_ms") is not None and r.get("early_abstained", len(r["retrieved_keys"]) == 0)
    ]

    warm_all = [float(r["warm_ms"]) for r in records if r.get("warm_ms") is not None]
    warm_ret = [
        float(r["warm_ms"])
        for r in records
        if r.get("warm_ms") is not None and not r.get("early_abstained", len(r["retrieved_keys"]) == 0)
    ]
    warm_abs = [
        float(r["warm_ms"])
        for r in records
        if r.get("warm_ms") is not None and r.get("early_abstained", len(r["retrieved_keys"]) == 0)
    ]

    return {
        "n_total": len(records),
        "n_answerable": len(ans_recs),
        "n_single_hop": len(sh_recs),
        "n_multi_hop": len(mh_recs),
        "n_oos": len(oos_recs),
        "recall_at_1": _pct(rec_at_k[1]),
        "recall_at_3": _pct(rec_at_k[3]),
        "recall_at_5": _pct(rec_at_k[5]),
        "recall_at_10": _pct(rec_at_k[10]),
        "hit_at_1": _pct(hit_at_k[1]),
        "hit_at_3": _pct(hit_at_k[3]),
        "hit_at_5": _pct(hit_at_k[5]),
        "hit_at_10": _pct(hit_at_k[10]),
        "mrr_at_5": _pct(mrr_at_5),
        "mrr_at_10": _pct(mrr_at_10),
        "ndcg_at_5": _pct(ndcg_at_5),
        "full_evidence_coverage_at_5": _pct(full_cov_at_5),
        "full_evidence_coverage_at_10": _pct(full_cov_at_10),
        "single_hop_recall_at_5": _pct(sh_rec5),
        "multi_hop_recall_at_5": _pct(mh_rec5),
        "single_hop_full_cov_at_5": _pct(sh_cov5),
        "multi_hop_full_cov_at_5": _pct(mh_cov5),
        "oos_retrieval_abstention_pct": round(100.0 * oos_abstained / len(oos_recs), 2) if oos_recs else None,
        "oos_retrieval_abstention_count": f"{oos_abstained}/{len(oos_recs)}",
        "false_retrieval_abstention_pct": round(100.0 * false_ret_abstain / len(ans_recs), 2) if ans_recs else None,
        "false_retrieval_abstention_count": f"{false_ret_abstain}/{len(ans_recs)}",
        "cold_latency_ms": {
            "all": latency_stats(cold_all),
            "retrieved_only": latency_stats(cold_ret),
            "early_abstained_only": latency_stats(cold_abs),
        },
        "warm_latency_ms": {
            "all": latency_stats(warm_all),
            "retrieved_only": latency_stats(warm_ret),
            "early_abstained_only": latency_stats(warm_abs),
        },
    }


def evaluate_generation_record(
    *,
    hop_type: str,
    answer: str,
    valid: bool,
    retrieved_keys: list[str],
    gold_keys: list[str],
    judge_score: int | None = None,
    gold_answer: str = "",
    is_legal_domain: bool = True,
) -> dict[str, Any]:
    """Score a single generation record under strict audited rules.

    Guarantees:
      - `valid=False` => abstained=False, accurate=0, faithful=0, hallucinated=0 (api_error=1).
      - False refusal (`abstained=True` on answerable Q) => accurate=0, faithful=0,
        false_refusal=1, hallucinated=0.
      - Citation Precision & Recall computed on article numbers (for legal domain).
    """
    is_oos = hop_type in ("out_of_scope", "unanswerable") or not gold_keys
    if not valid:
        return {
            "valid": False,
            "api_error": 1,
            "abstained": False,
            "accurate": 0,
            "judge_score": 0,
            "false_refusal": 0,
            "faithful": 0,
            "hallucinated": 0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "em": 0.0,
            "f1": 0.0,
            "cited_articles": [],
        }

    abstained = detect_abstention(answer, valid=True)
    cited_nums = extract_cited_article_numbers(answer, valid=True) if is_legal_domain else set()
    gold_nums = {k.split(":")[1] for k in gold_keys if ":" in k} if is_legal_domain else set()
    ret_nums = {k.split(":")[1] for k in retrieved_keys if ":" in k} if is_legal_domain else set()
    has_gold_ev = bool(set(retrieved_keys) & set(gold_keys)) if not is_oos else True

    if is_oos:
        # Correct OOS refusal requires explicit abstention AND zero fabricated legal citations
        clean_refusal = abstained and (len(cited_nums) == 0)
        accurate = int(clean_refusal)
        faithful = int(clean_refusal)
        hallucinated = int(not clean_refusal)  # answering an OOS question (or citing fake articles) IS hallucination
        j_eff = int(judge_score) if judge_score in (0, 1) else accurate
        return {
            "valid": True,
            "api_error": 0,
            "abstained": abstained,
            "accurate": accurate,
            "judge_score": j_eff,
            "false_refusal": 0,
            "faithful": faithful,
            "hallucinated": hallucinated,
            "citation_precision": None,
            "citation_recall": None,
            "em": float(clean_refusal),
            "f1": float(clean_refusal),
            "cited_articles": sorted(cited_nums),
        }

    # Answerable / in-scope query
    if abstained:
        # CRITICAL RULE: False refusal is NOT faithful and NOT accurate!
        return {
            "valid": True,
            "api_error": 0,
            "abstained": True,
            "accurate": 0,
            "judge_score": 0,
            "false_refusal": 1,
            "faithful": 0,
            "hallucinated": 0,
            "citation_precision": 0.0,
            "citation_recall": 0.0,
            "em": 0.0,
            "f1": 0.0,
            "cited_articles": sorted(cited_nums),
        }

    # Non-refusal answer on answerable query
    if is_legal_domain:
        cit_prec = (len(cited_nums & gold_nums) / len(cited_nums)) if cited_nums else 0.0
        cit_rec = (len(cited_nums & gold_nums) / len(gold_nums)) if gold_nums else 0.0
        fabricated_citation = bool(cited_nums) and (not cited_nums.issubset(ret_nums | gold_nums))
        j_eff = int(judge_score) if judge_score in (0, 1) else 0
        accurate = int(j_eff == 1 and has_gold_ev and not fabricated_citation)
        # Faithful requires grounded retrieved evidence, no fabricated citations, and judge-verified consistency
        faithful = int(has_gold_ev and not fabricated_citation and j_eff == 1)
        # Hallucinated if fabricated citation OR unsupported/wrong non-refusal claim
        hallucinated = int(fabricated_citation or (not has_gold_ev) or (j_eff == 0))
        em_val, f1_val = 0.0, 0.0
    else:
        sa = score_short_answer_en(answer, gold_answer, valid=True, is_unanswerable=False)
        cit_prec, cit_rec = None, None
        em_val, f1_val = sa["em"], sa["f1"]
        j_eff = int(judge_score) if judge_score in (0, 1) else int(sa["acc"] == 1.0)
        accurate = int(sa["acc"] == 1.0 and has_gold_ev)
        faithful = int(has_gold_ev and (sa["acc"] == 1.0))
        hallucinated = int((not has_gold_ev) or (sa["acc"] == 0.0))

    return {
        "valid": True,
        "api_error": 0,
        "abstained": False,
        "accurate": accurate,
        "judge_score": j_eff,
        "false_refusal": 0,
        "faithful": faithful,
        "hallucinated": hallucinated,
        "citation_precision": round(cit_prec, 4) if cit_prec is not None else None,
        "citation_recall": round(cit_rec, 4) if cit_rec is not None else None,
        "em": em_val,
        "f1": f1_val,
        "cited_articles": sorted(cited_nums),
    }


def aggregate_generation_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate generation & efficiency metrics strictly from raw scored records."""
    n = len(records)
    sh = [r for r in records if r["hop_type"] == "single_hop"]
    mh = [r for r in records if r["hop_type"] == "multi_hop"]
    oos = [r for r in records if r["hop_type"] in ("out_of_scope", "unanswerable")]
    ans = sh + mh

    def _rate(subset: list[dict], key: str) -> dict[str, Any]:
        tot = len(subset)
        if tot == 0:
            return {"pct": None, "count": "0/0", "ci95": None}
        c = sum(int(r[key]) for r in subset)
        return {"pct": round(100.0 * c / tot, 2), "count": f"{c}/{tot}", "ci95": wilson_ci95(c, tot)}

    cit_p_vals = [r["citation_precision"] for r in ans if r.get("citation_precision") is not None]
    cit_r_vals = [r["citation_recall"] for r in ans if r.get("citation_recall") is not None]
    cit_p_cond = [
        r["citation_precision"] for r in ans if r.get("citation_precision") is not None and r.get("cited_articles")
    ]

    e2e_all = [float(r["e2e_ms"]) for r in records if r.get("e2e_ms") is not None]
    e2e_ret = [
        float(r["e2e_ms"]) for r in records if r.get("e2e_ms") is not None and not r.get("early_abstained", False)
    ]
    e2e_abs = [float(r["e2e_ms"]) for r in records if r.get("e2e_ms") is not None and r.get("early_abstained", False)]

    return {
        "n_total": n,
        "overall_accuracy": _rate(records, "accurate"),
        "single_hop_accuracy": _rate(sh, "accurate"),
        "multi_hop_accuracy": _rate(mh, "accurate"),
        "oos_refusal_accuracy": _rate(oos, "accurate"),
        "false_refusal_rate": _rate(ans, "false_refusal"),
        "faithfulness": _rate(records, "faithful"),
        "hallucination_rate": _rate(records, "hallucinated"),
        "judge_score": _rate(records, "judge_score"),
        "valid_response_rate": _rate(records, "valid"),
        "api_error_rate": _rate(records, "api_error"),
        "citation_precision_pct": round(float(np.mean(cit_p_vals)) * 100.0, 2) if cit_p_vals else None,
        "citation_precision_given_cited_pct": round(float(np.mean(cit_p_cond)) * 100.0, 2) if cit_p_cond else None,
        "citation_recall_pct": round(float(np.mean(cit_r_vals)) * 100.0, 2) if cit_r_vals else None,
        "em_pct": round(float(np.mean([r["em"] for r in records])) * 100.0, 2) if n else None,
        "f1_pct": round(float(np.mean([r["f1"] for r in records])) * 100.0, 2) if n else None,
        "e2e_latency_ms": {
            "all": latency_stats(e2e_all),
            "retrieved_plus_llm": latency_stats(e2e_ret),
            "early_abstained_only": latency_stats(e2e_abs),
        },
        "llm_calls_total": sum(int(r.get("llm_calls", 0)) for r in records),
        "prompt_tokens_total": sum(int(r.get("prompt_tokens", 0)) for r in records),
        "completion_tokens_total": sum(int(r.get("completion_tokens", 0)) for r in records),
    }


def compute_routing_metrics(
    records: list[dict[str, Any]],
    routes: tuple[str, ...] = ("early_abstain", "fast_single_hop_locator", "balanced_hybrid", "deep_multi_hop"),
) -> dict[str, Any]:
    """Compute routing distribution, confusion matrix, routing accuracy, false abstention,
    and per-route accuracy/recall/latency against independent ground-truth routes."""
    dist = Counter(r["actual_route"] for r in records)
    cm: dict[str, dict[str, int]] = {gt: {pr: 0 for pr in routes} for gt in routes}
    correct = 0
    for r in records:
        gt = r["expected_route"]
        pr = r["actual_route"]
        if gt in cm and pr in cm[gt]:
            cm[gt][pr] += 1
        if gt == pr:
            correct += 1

    in_scope = [r for r in records if r["expected_route"] != "early_abstain"]
    false_abs = sum(1 for r in in_scope if r["actual_route"] == "early_abstain")

    per_route: dict[str, dict[str, Any]] = {}
    for rt in routes:
        sub = [r for r in records if r["actual_route"] == rt]
        ans_sub = [r for r in sub if r.get("recall_at_5") is not None]
        cov_sub = [r for r in sub if r.get("full_cov_at_5") is not None]
        acc_sub = [r for r in sub if r.get("accurate") is not None]
        cold_sub = [float(r["cold_ms"]) for r in sub if r.get("cold_ms") is not None]
        per_route[rt] = {
            "count": len(sub),
            "share_pct": round(100.0 * len(sub) / len(records), 2) if records else 0.0,
            "recall_at_5": round(float(np.mean([r["recall_at_5"] for r in ans_sub])) * 100.0, 2) if ans_sub else None,
            "full_cov_at_5": round(float(np.mean([r["full_cov_at_5"] for r in cov_sub])) * 100.0, 2)
            if cov_sub
            else None,
            "e2e_accuracy": round(float(np.mean([r["accurate"] for r in acc_sub])) * 100.0, 2) if acc_sub else None,
            "cold_ms": latency_stats(cold_sub),
        }

    return {
        "n_total": len(records),
        "routing_accuracy_pct": round(100.0 * correct / len(records), 2) if records else 0.0,
        "routing_accuracy_count": f"{correct}/{len(records)}",
        "false_abstention_rate_pct": round(100.0 * false_abs / len(in_scope), 2) if in_scope else 0.0,
        "false_abstention_count": f"{false_abs}/{len(in_scope)}",
        "distribution": {rt: dist.get(rt, 0) for rt in routes},
        "confusion_matrix": cm,
        "per_route": per_route,
    }

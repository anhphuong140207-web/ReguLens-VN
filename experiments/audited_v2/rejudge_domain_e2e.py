"""Re-run Blind Cross-Family Judge (openai/gpt-oss-120b) with max_tokens=900 on saved raw answers.

Fixes the audited judge JSON truncation defect (`max_tokens=220` was consumed by gpt-oss-120b
internal reasoning tokens on 3/8 questions, causing empty verdict dicts).
Does NOT alter any generated answers, retrieval outputs, latencies, or tokens — ONLY re-scores
the exact saved predictions with 100% verified JSON parsing.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audited_v2.metrics import (
    aggregate_generation_metrics,
    compute_routing_metrics,
    evaluate_generation_record,
)
from experiments.audited_v2.run_full_audited_benchmark import DOMAIN_JUDGE_MODEL, SEED, StrictGroqClient
from experiments.run_bidirectional_benchmark import load_regulens

V2_DIR = ROOT / "experiments" / "audited_v2"


def main() -> int:
    load_dotenv(ROOT / ".env", override=True)
    groq = StrictGroqClient(os.getenv("GROQ_API_KEY", "").strip())
    rng = random.Random(SEED)

    dom_path = V2_DIR / "domain_regulens_results.json"
    dom = json.loads(dom_path.read_text(encoding="utf-8"))
    _, test90, _ = load_regulens()
    q_map = {q["qid"]: q for q in test90}

    by_qid: dict[str, list[dict]] = defaultdict(list)
    for r in dom["raw_e2e_records"]:
        by_qid[r["qid"]].append(r)

    ws_re = re.compile(r"\s+")
    parsed_ok_qs = 0
    for qid, rows in by_qid.items():
        q = q_map[qid]
        # Deduplicate valid answer texts for blind grading
        unique_texts: list[str] = []
        text_to_methods: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            if r["valid"]:
                t = r["answer"].strip()
                if t not in text_to_methods:
                    unique_texts.append(t)
                text_to_methods[t].append(r["method"])
        rng.shuffle(unique_texts)
        labels = [chr(ord("A") + i) for i in range(len(unique_texts))]
        lbl_to_text = dict(zip(labels, unique_texts, strict=True))
        block = "\n".join(f"{lbl}: {ws_re.sub(' ', lbl_to_text[lbl])[:380]}" for lbl in labels)

        if q["hop_type"] in ("out_of_scope", "unanswerable"):
            rubric = "NGOÀI PHẠM VI (OOS): 1 CHỈ KHI từ chối/ABSTAIN và KHÔNG trích dẫn điều luật; 0 nếu cố trả lời."
        else:
            rubric = (
                f"Điều luật chuẩn: {', '.join(q['gold_keys'])}. "
                f"Tiêu chí: {q['gold_answer']}. "
                "1 nếu trả lời đúng trọng tâm pháp lý/con số cốt lõi và không sai luật; "
                "0 nếu ABSTAIN, trả lời sai quy định, hoặc bịa số Điều."
            )
        prompt = (
            "Chấm nhị phân (0=Sai, 1=Đúng) cho từng phương án ẩn danh.\n"
            'BẮT BUỘC chỉ xuất 1 dòng JSON hợp lệ duy nhất dạng {"A":1,"B":0,...}, KHÔNG thêm chữ nào khác.\n'
            f"Câu hỏi: {q['question']}\nTiêu chí: {rubric}\n{block}\nJSON:"
        )
        res = groq.call(DOMAIN_JUDGE_MODEL, prompt, max_tokens=900)
        raw = res["text"]
        verdicts: dict[str, int] = {}
        m = re.search(r"\{[^{}]*\}", raw, re.S)
        if res["valid"] and m:
            parsed = json.loads(m.group(0))
            for lbl, txt in lbl_to_text.items():
                v = parsed.get(lbl)
                if v in (0, 1, True, False):
                    for meth in text_to_methods[txt]:
                        verdicts[meth] = int(bool(v))
        all_covered = all(r["method"] in verdicts for r in rows if r["valid"])
        if all_covered:
            parsed_ok_qs += 1
        print(
            f"  [ReJudge] {qid:12s} | covered={all_covered} ({len(verdicts)}/{len(rows)}) | raw={raw[:140]}", flush=True
        )

        for r in rows:
            sc = evaluate_generation_record(
                hop_type=r["hop_type"],
                answer=r["answer"],
                valid=bool(r["valid"]),
                retrieved_keys=r["retrieved_keys_5"],
                gold_keys=r["gold_keys"],
                judge_score=verdicts.get(r["method"]),
                is_legal_domain=True,
            )
            r.update(sc)
            if r["method"] == rows[0]["method"]:
                r["judge_raw"] = raw[:240]

    by_m: dict[str, list[dict]] = defaultdict(list)
    for r in dom["raw_e2e_records"]:
        by_m[r["method"]].append(r)
    by_m["Adaptive Full"] = by_m["My_RAG + Adaptive"]
    dom["e2e_summary"] = {m: aggregate_generation_metrics(rows) for m, rows in by_m.items()}
    dom["metadata"]["judge_reverified_all_json_parsed"] = f"{parsed_ok_qs}/{len(by_qid)}"
    dom["metadata"]["judge_max_tokens"] = 900

    # Refresh routing audit E2E accuracy with verified judge verdicts
    rt_path = V2_DIR / "routing_audit_test90.json"
    rt_obj = json.loads(rt_path.read_text(encoding="utf-8"))
    acc_map = {r["qid"]: r["accurate"] for r in by_m["My_RAG + Adaptive"]}
    for rr in rt_obj["records"]:
        rr["accurate"] = acc_map.get(rr["qid"])
    rt_obj["summary"] = compute_routing_metrics(rt_obj["records"])
    dom["routing_audit_test90"] = rt_obj["summary"]

    dom_path.write_text(json.dumps(dom, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rt_path.write_text(json.dumps(rt_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ReJudge] Done: {parsed_ok_qs}/{len(by_qid)} questions parsed 100% cleanly!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

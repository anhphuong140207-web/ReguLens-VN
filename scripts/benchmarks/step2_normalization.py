"""Step 2 Benchmark: Normalization & Deduplication on ReguLens VN Corpus + Candidates.

Read-only benchmark against data/legal_corpus.jsonl and data/review/legal_clause_candidates*.jsonl.
Measures noise reduction, legal reference & numeric preservation, duplicate detection,
throughput, and Peak RSS RAM across 4 deterministic pipelines (no LLM rewriting).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "benchmarks" / "step2_normalization.json"

PAGE_MARKER_RE = re.compile(r"=+\s*PAGE\s+\d+\s*=+", re.I)
ISOLATED_PAGE_NUM_RE = re.compile(r"(?m)^\s*[;,._\-]*\s*\d{1,4}\s*$")
CONTROL_CHAR_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u00ad\x00-\x08\x0b\x0c\x0e-\x1f]")
MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
LEGAL_REF_RE = re.compile(r"\b(?:Điều\s+\d+[a-z]?|Khoản\s+\d+|Điểm\s+[a-zđ])\b", re.I)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?\b")
MOJIBAKE_RE = re.compile(
    r"(?:\u00c3[\u0080-\u00bf]|\u00c2[\u0080-\u00bf]|"
    r"\u00c4[\u0080-\u00bf]|\u00e1[\u0080-\u00bf]{1,2}|"
    r"\u00e2[\u0080-\u00bf]{1,2}|\ufffd)"
)


def load_dataset() -> tuple[list[dict], list[dict]]:
    canonical = [
        json.loads(ln)
        for ln in (ROOT / "data/legal_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    candidates: list[dict] = []
    for rel in ("data/review/legal_clause_candidates.jsonl", "data/review/legal_clause_candidates_32.jsonl"):
        p = ROOT / rel
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    candidates.append(json.loads(ln))
    return canonical, candidates


def count_noise(text: str) -> dict[str, int]:
    return {
        "page_markers": len(PAGE_MARKER_RE.findall(text)),
        "isolated_page_nums": len(ISOLATED_PAGE_NUM_RE.findall(text)),
        "control_chars": len(CONTROL_CHAR_RE.findall(text)),
        "multi_spaces": len(MULTI_SPACE_RE.findall(text)),
        "non_nfc": 1 if text != unicodedata.normalize("NFC", text) else 0,
        "mojibake": 1 if MOJIBAKE_RE.search(text) else 0,
    }


def extract_anchors(text: str) -> tuple[list[str], list[str]]:
    refs = sorted(m.casefold() for m in LEGAL_REF_RE.findall(text))
    nums = sorted(NUMBER_RE.findall(text))
    return refs, nums


def p0_raw(text: str) -> str:
    return text


def p1_basic_regex(text: str) -> str:
    t = PAGE_MARKER_RE.sub(" ", text)
    t = MULTI_SPACE_RE.sub(" ", t)
    t = MULTI_NEWLINE_RE.sub("\n\n", t)
    return t.strip()


def p2_regulens_safe_nfc(text: str) -> str:
    t = unicodedata.normalize("NFC", text)
    t = CONTROL_CHAR_RE.sub("", t)
    t = PAGE_MARKER_RE.sub("\n", t)
    t = ISOLATED_PAGE_NUM_RE.sub("", t)
    lines = [MULTI_SPACE_RE.sub(" ", ln).strip() for ln in t.splitlines()]
    t = "\n".join(lines)
    t = MULTI_NEWLINE_RE.sub("\n\n", t)
    return t.strip()


def p3_aggressive_strip(text: str) -> str:
    t = p2_regulens_safe_nfc(text).casefold()
    # Aggressive punctuation/symbol stripping (demonstrates legal-precision risk)
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def shingle_signature(text: str, k: int = 5) -> set[str]:
    tokens = text.casefold().split()
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(0, min(len(tokens) - k + 1, 60))}


def evaluate_pipeline(name: str, fn, records: list[dict], canonical: list[dict], *, near_dedup: bool = False) -> dict:
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss
    t0 = perf_counter()

    raw_noise_total = 0
    clean_noise_total = 0
    mojibake_after = 0
    ref_preserved = 0
    num_preserved = 0
    pct_preserved = 0
    total_pct_records = 0

    same_doc_hashes: set[tuple[str, str]] = set()
    same_doc_dups = 0
    global_hashes: dict[str, set[str]] = defaultdict(set)
    false_cross_doc_merges = 0
    near_dups_removed = 0
    bucket_sigs: dict[str, list[tuple[str, set[str], str]]] = defaultdict(list)

    for rec in records:
        raw = str(rec.get("raw_text") or "")
        doc_id = str(rec.get("document_id") or "")
        loc = str(rec.get("locator") or "")
        rn = count_noise(raw)
        raw_noise_total += (
            rn["page_markers"] + rn["isolated_page_nums"] + rn["control_chars"] + rn["multi_spaces"] + rn["non_nfc"]
        )

        cleaned = fn(raw)
        cn = count_noise(cleaned)
        clean_noise_total += (
            cn["page_markers"] + cn["isolated_page_nums"] + cn["control_chars"] + cn["multi_spaces"] + cn["non_nfc"]
        )
        mojibake_after += cn["mojibake"]

        r_refs, r_nums = extract_anchors(raw)
        c_refs, c_nums = extract_anchors(cleaned)
        # Note: isolated page numbers stripped are expected, so compare legal refs and percentages / multi-digit numbers
        if set(r_refs).issubset(set(c_refs)):
            ref_preserved += 1
        r_key_nums = [n for n in r_nums if len(n) >= 2 or "%" in n]
        c_key_nums = set(c_nums)
        if all(n in c_key_nums for n in r_key_nums):
            num_preserved += 1
        if "%" in raw:
            total_pct_records += 1
            if raw.count("%") == cleaned.count("%"):
                pct_preserved += 1

        h = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        key = (doc_id, h)
        if key in same_doc_hashes:
            same_doc_dups += 1
        else:
            same_doc_hashes.add(key)
        if h in global_hashes and doc_id not in global_hashes[h]:
            false_cross_doc_merges += 1
        global_hashes[h].add(doc_id)

        if near_dedup:
            sig = shingle_signature(cleaned)
            bkey = (doc_id, cleaned[:24])
            merged = False
            for prev_loc, prev_sig, _ in bucket_sigs[str(bkey)]:
                inter = len(sig & prev_sig)
                union = max(1, len(sig | prev_sig))
                if inter / union >= 0.85:
                    near_dups_removed += 1
                    if prev_loc != loc:
                        false_cross_doc_merges += 1
                    merged = True
                    break
            if not merged:
                bucket_sigs[str(bkey)].append((loc, sig, cleaned[:40]))

    # Canonical zero-corruption check
    canonical_exact_semantic_ok = 0
    for rec in canonical:
        raw = rec["raw_text"]
        cleaned = fn(raw)
        r_refs, r_nums = extract_anchors(raw)
        c_refs, c_nums = extract_anchors(cleaned)
        if r_refs == c_refs and r_nums == c_nums and raw.count("%") == cleaned.count("%"):
            canonical_exact_semantic_ok += 1

    elapsed_s = round(perf_counter() - t0, 3)
    rss = proc.memory_info().rss
    if rss > peak_rss:
        peak_rss = rss

    noise_reduction = round(1.0 - (clean_noise_total / max(1, raw_noise_total)), 4)
    return {
        "pipeline": name,
        "records_evaluated": len(records),
        "raw_noise_events": raw_noise_total,
        "remaining_noise_events": clean_noise_total,
        "noise_reduction_rate": noise_reduction,
        "mojibake_records_after": mojibake_after,
        "legal_ref_preservation_rate": round(ref_preserved / max(1, len(records)), 4),
        "key_numeric_preservation_rate": round(num_preserved / max(1, len(records)), 4),
        "percent_symbol_preservation_rate": round(pct_preserved / max(1, total_pct_records), 4),
        "canonical_preservation": f"{canonical_exact_semantic_ok}/{len(canonical)}",
        "same_doc_exact_dups": same_doc_dups,
        "cross_doc_or_cross_locator_collisions": false_cross_doc_merges,
        "near_dups_removed": near_dups_removed,
        "elapsed_s": elapsed_s,
        "docs_per_sec": round(len(records) / max(0.001, elapsed_s), 1),
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 1),
    }


def main() -> int:
    canonical, candidates = load_dataset()
    all_records = canonical + candidates
    results = [
        evaluate_pipeline("P0_raw_baseline", p0_raw, all_records, canonical),
        evaluate_pipeline("P1_basic_regex_exact_dedup", p1_basic_regex, all_records, canonical),
        evaluate_pipeline("P2_regulens_nfc_safe_structural", p2_regulens_safe_nfc, all_records, canonical),
        evaluate_pipeline(
            "P3_aggressive_strip_near_dedup", p3_aggressive_strip, all_records, canonical, near_dedup=True
        ),
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {"step": "step2_normalization", "total_records": len(all_records), "results": results},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for r in results:
        print(
            f"{r['pipeline']:32s} | noise_red={r['noise_reduction_rate'] * 100:5.1f}% "
            f"| ref_pres={r['legal_ref_preservation_rate'] * 100:5.1f}% | pct_pres={r['percent_symbol_preservation_rate'] * 100:5.1f}% "
            f"| canon={r['canonical_preservation']} | same_dups={r['same_doc_exact_dups']} "
            f"| cross_coll={r['cross_doc_or_cross_locator_collisions']} | {r['docs_per_sec']:7.1f} doc/s | {r['peak_rss_mb']} MB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

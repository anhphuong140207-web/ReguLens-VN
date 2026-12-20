"""Paper Step 1 Audit: Exact Dataset Statistics for Datasat_in_my_RAG & Codebase Entry-Points.

Read-only audit that inspects:
1. Datasat_in_my_RAG/ (120 questions: 30 dev + 90 test + ReguLens_expected_evidence.txt)
2. Corpus document/chunk statistics (data/legal_corpus.jsonl + data/review/ candidates)
3. Exact single-hop vs multi-hop vs out-of-scope breakdown, duplicates, near-duplicates,
   and gold provision coverage against canonical corpus vs candidate pool.
4. Non-secret environment configuration (strictly allowlisted non-secret keys only).
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS_DIR = ROOT / "Datasat_in_my_RAG"
OUT_PATH = ROOT / "results" / "benchmarks" / "paper_step1_audit.json"

ALLOW_NON_SECRET_KEYS = {
    "LLM_PROVIDER",
    "GROQ_MODEL",
    "LLM_DEFAULT",
    "LLM_DEFAULT_EVAL",
    "KAGGLE_MODEL",
    "GROQ_MAX_OUTPUT_TOKENS",
    "GROQ_REASONING_EFFORT",
    "REGULENS_PRE_EVAL_PROVIDER",
    "REGULENS_INCLUDE_SURVEY_DRAFTS",
    "GEMINI_MODEL",
}


def art_key(tok: str) -> str:
    t = tok.strip()
    if t.upper().startswith("ND145"):
        m = re.search(r"(\d+)", t[5:])
        return f"ND145:{m.group(1)}" if m else t
    m = re.match(r"^(\d+)", t)
    return f"BLLD:{m.group(1)}" if m else t


def norm_toks(s: str) -> set[str]:
    return set(re.findall(r"\w+", unicodedata.normalize("NFC", s).casefold()))


def main() -> int:
    all_q = [
        ln.strip()
        for ln in (DS_DIR / "ReguLens_all_120_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dev_q = [
        ln.strip()
        for ln in (DS_DIR / "ReguLens_dev_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    test_q = [
        ln.strip()
        for ln in (DS_DIR / "ReguLens_test_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ev_txt = (DS_DIR / "ReguLens_expected_evidence.txt").read_text(encoding="utf-8")

    blocks = re.split(r"\n\s*\n", ev_txt.strip())
    items = []
    for b in blocks:
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if not lines or "|" not in lines[0]:
            continue
        qid, split, cat = [x.strip() for x in lines[0].split("|")]
        inp = next((ln[len("Input:") :].strip() for ln in lines if ln.startswith("Input:")), "")
        gold = next((ln[len("Gold candidate:") :].strip() for ln in lines if ln.startswith("Gold candidate:")), "")
        exp = next((ln[len("Expected:") :].strip() for ln in lines if ln.startswith("Expected:")), "")
        gold_tokens = [g.strip() for g in re.split(r"[,;+]", gold) if g.strip() and g.strip().upper() != "NONE"]
        distinct_arts = sorted(set(art_key(g) for g in gold_tokens))
        is_oos = (gold.strip().upper() == "NONE") or (not gold_tokens)
        is_multihop = (not is_oos) and (len(distinct_arts) >= 2 or len(gold_tokens) >= 2)
        is_cross_doc = len({a.split(":")[0] for a in distinct_arts}) >= 2
        items.append(
            {
                "qid": qid,
                "split": split,
                "cat": cat,
                "input": inp,
                "gold": gold,
                "gold_tokens": gold_tokens,
                "distinct_arts": distinct_arts,
                "expected": exp,
                "is_oos": is_oos,
                "is_multihop": is_multihop,
                "is_cross_doc": is_cross_doc,
                "words": len(inp.split()),
                "approx_toks": int(round(len(inp.split()) * 1.45)),
            }
        )

    # Near-duplicates
    near_dups = []
    for i in range(len(items)):
        ti = norm_toks(items[i]["input"])
        for j in range(i + 1, len(items)):
            tj = norm_toks(items[j]["input"])
            jac = len(ti & tj) / max(1, len(ti | tj))
            if jac >= 0.70:
                near_dups.append(
                    {
                        "q1": items[i]["qid"],
                        "q2": items[j]["qid"],
                        "jaccard": round(jac, 3),
                        "same_split": items[i]["split"] == items[j]["split"],
                    }
                )

    # Split breakdown
    splits = {}
    for sp in ("dev", "test", "all"):
        sub = items if sp == "all" else [x for x in items if x["split"] == sp]
        toks = [x["approx_toks"] for x in sub]
        cats = dict(sorted(Counter(x["cat"] for x in sub).items()))
        splits[sp] = {
            "total": len(sub),
            "single_hop": sum(not x["is_oos"] and not x["is_multihop"] for x in sub),
            "multi_hop_prov": sum(x["is_multihop"] for x in sub),
            "multi_hop_multi_article": sum(len(x["distinct_arts"]) >= 2 for x in sub),
            "multi_hop_cross_doc": sum(x["is_cross_doc"] for x in sub),
            "out_of_scope_none": sum(x["is_oos"] for x in sub),
            "categories": cats,
            "avg_tokens": round(statistics.mean(toks), 1) if toks else 0.0,
            "min_tokens": min(toks) if toks else 0,
            "max_tokens": max(toks) if toks else 0,
        }

    # Check canonical coverage
    canon = [
        json.loads(ln)
        for ln in (ROOT / "data/legal_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    canon_arts = set()
    canon_toks = []
    for r in canon:
        canon_toks.append(int(round(len(str(r.get("raw_text", "")).split()) * 1.45)))
        if r.get("evidence_role") == "provenance_only":
            continue
        pref = "ND145" if r["document_id"] == "ND145_2020" else "BLLD"
        canon_arts.add(f"{pref}:{r['article_number']}")

    needed_arts = Counter(a for x in items for a in x["distinct_arts"])
    missing_from_canon = {a: c for a, c in sorted(needed_arts.items()) if a not in canon_arts}
    in_scope_items = [x for x in items if not x["is_oos"]]
    covered_by_canon = sum(1 for x in in_scope_items if all(a in canon_arts for a in x["distinct_arts"]))

    # Check candidate pool stats + coverage of needed articles
    cand_docs = set()
    cand_toks = []
    cand_count = 0
    cand_art_hits = Counter()
    for rel in ("data/review/legal_clause_candidates.jsonl", "data/review/legal_clause_candidates_32.jsonl"):
        p = ROOT / rel
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cand_count += 1
            did = str(r.get("document_id") or "")
            cand_docs.add(did)
            cand_toks.append(int(round(len(str(r.get("raw_text", "")).split()) * 1.45)))
            art = r.get("article_number")
            if art is not None:
                if "ND145" in did.upper():
                    cand_art_hits[f"ND145:{art}"] += 1
                elif "VBHN18" in did.upper() or "BLLD" in did.upper() or "LAO_DONG" in did.upper():
                    cand_art_hits[f"BLLD:{art}"] += 1

    missing_from_cands = {a: c for a, c in sorted(needed_arts.items()) if cand_art_hits.get(a, 0) == 0}

    # Non-secret env config + key presence flags (no secret values!)
    non_secret_env = {}
    key_presence = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for ln in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ALLOW_NON_SECRET_KEYS:
                non_secret_env[k] = v
            elif any(tok in k.upper() for tok in ("KEY", "TOKEN", "SECRET")):
                key_presence[k] = bool(v)

    # Check installed baseline libs
    pkgs = {
        p: bool(importlib.util.find_spec(p))
        for p in (
            "lightrag",
            "minirag",
            "graphrag",
            "networkx",
            "sentence_transformers",
            "rank_bm25",
            "openai",
            "google.genai",
            "ollama",
            "llama_cpp",
        )
    }

    payload = {
        "actual_dataset_dir": "Datasat_in_my_RAG",
        "requested_dir_exists": (ROOT / "dataset_in_my_RAG").exists(),
        "files": {
            "all_120_count": len(all_q),
            "dev_count": len(dev_q),
            "test_count": len(test_q),
            "expected_evidence_parsed": len(items),
            "dev_plus_test_equals_all_120": (dev_q + test_q) == all_q,
            "dev_test_exact_overlap": len(set(dev_q) & set(test_q)),
            "exact_duplicates_in_all_120": len(all_q) - len(set(all_q)),
        },
        "splits": splits,
        "near_duplicates_jaccard_ge_070": near_dups,
        "corpus_stats": {
            "canonical_records": len(canon),
            "canonical_retrieval_eligible": len(canon_arts),
            "canonical_avg_tokens": round(statistics.mean(canon_toks), 1),
            "canonical_articles": sorted(canon_arts),
            "candidate_documents": len(cand_docs),
            "candidate_chunks": cand_count,
            "candidate_avg_tokens": round(statistics.mean(cand_toks), 1),
            "candidate_median_tokens": round(statistics.median(cand_toks), 1),
        },
        "gold_coverage": {
            "in_scope_total": len(in_scope_items),
            "unique_gold_articles_needed": len(needed_arts),
            "needed_articles": dict(sorted(needed_arts.items())),
            "fully_covered_by_6_canonical": covered_by_canon,
            "missing_from_canonical": missing_from_canon,
            "missing_from_candidate_pool": missing_from_cands,
        },
        "multihop_examples": [
            {"qid": x["qid"], "split": x["split"], "gold": x["gold"], "input": x["input"]}
            for x in items
            if x["is_multihop"]
        ][:10],
        "env_non_secret": non_secret_env,
        "env_key_presence_flags": key_presence,
        "packages": pkgs,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

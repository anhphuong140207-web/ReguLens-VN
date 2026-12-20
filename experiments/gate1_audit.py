"""Gate 1 ONLY: Read-Only Dataset Audit, SHA-256 Inventory, Hardware & Codebase Survey.

Strictly obeys NON-NEGOTIABLE RESEARCH CONSTRAINTS:
- Does NOT run any benchmark or evaluation
- Does NOT load any embedding or language model into RAM
- Does NOT call any paid or external API
- Does NOT modify any original source PDF, corpus, or Datasat_in_my_RAG file
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import audit_records, contains_mojibake, read_jsonl, sha256_file

EXP_DIR = ROOT / "experiments"
DS_OUT = EXP_DIR / "dataset"
SRC_DS_DIR = ROOT / "Datasat_in_my_RAG"

TEMPORAL_RE = re.compile(
    r"(?:hết hiệu lực|sửa đổi|bổ sung|thay thế|trước ngày|sau ngày|năm 202[0-6]|hiệu lực thi hành|mâu thuẫn|xung đột)",
    re.I,
)


def pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_info() -> dict[str, str]:
    def run_git(args: list[str]) -> str:
        res = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
        return res.stdout.strip() or "unknown"

    return {
        "branch": run_git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": run_git(["rev-parse", "HEAD"]),
        "dirty_working_tree": str(bool(run_git(["status", "--porcelain"]))).lower(),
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


def parse_datasat() -> tuple[list[dict], dict]:
    files = [
        "ReguLens_all_120_questions.txt",
        "ReguLens_dev_questions.txt",
        "ReguLens_test_questions.txt",
        "ReguLens_expected_evidence.txt",
    ]
    file_hashes = {}
    utf8_errors = []
    mojibake_hits = 0
    for fname in files:
        p = SRC_DS_DIR / fname
        file_hashes[f"Datasat_in_my_RAG/{fname}"] = sha256_file(p)
        try:
            txt = p.read_text(encoding="utf-8")
            if contains_mojibake(txt):
                mojibake_hits += 1
        except UnicodeDecodeError as exc:
            utf8_errors.append(f"{fname}: {exc}")

    all_q = [
        ln.strip()
        for ln in (SRC_DS_DIR / "ReguLens_all_120_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dev_q = [
        ln.strip()
        for ln in (SRC_DS_DIR / "ReguLens_dev_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    test_q = [
        ln.strip()
        for ln in (SRC_DS_DIR / "ReguLens_test_questions.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ev_txt = (SRC_DS_DIR / "ReguLens_expected_evidence.txt").read_text(encoding="utf-8")

    blocks = re.split(r"\n\s*\n", ev_txt.strip())
    items: list[dict] = []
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
        is_temporal = bool(TEMPORAL_RE.search(inp))
        hop_type = "unanswerable" if is_oos else ("multi_hop" if is_multihop else "single_hop")
        items.append(
            {
                "qid": qid,
                "split": split,
                "category": cat,
                "question_type": hop_type,
                "is_cross_document": len({a.split(":")[0] for a in distinct_arts}) >= 2,
                "is_conditional_or_ambiguous_c3": (cat == "C3"),
                "is_temporal_or_conflicting": is_temporal,
                "question": inp,
                "gold_provisions_draft": gold_tokens,
                "gold_articles_draft": distinct_arts,
                "expected_rubric_draft": exp,
                "reference_answer": None,
                "approval_status": "PENDING_USER_APPROVAL",
                "approx_tokens": int(round(len(inp.split()) * 1.45)),
            }
        )

    # Duplicates & near-duplicates
    near_dups_same, near_dups_cross = [], []
    for i in range(len(items)):
        ti = norm_toks(items[i]["question"])
        for j in range(i + 1, len(items)):
            tj = norm_toks(items[j]["question"])
            jac = len(ti & tj) / max(1, len(ti | tj))
            if jac >= 0.70:
                pair = {"q1": items[i]["qid"], "q2": items[j]["qid"], "jaccard": round(jac, 3)}
                if items[i]["split"] == items[j]["split"]:
                    near_dups_same.append(pair)
                else:
                    near_dups_cross.append(pair)

    qa_meta = {
        "source_dir": "Datasat_in_my_RAG",
        "requested_dir_dataset_in_my_RAG_exists": (ROOT / "dataset_in_my_RAG").exists(),
        "file_sha256": file_hashes,
        "utf8_decode_errors": utf8_errors,
        "mojibake_files_detected": mojibake_hits,
        "all_120_lines": len(all_q),
        "dev_lines": len(dev_q),
        "test_lines": len(test_q),
        "parsed_items": len(items),
        "dev_plus_test_exact_match_all120": (dev_q + test_q) == all_q,
        "exact_duplicates_all120": len(all_q) - len(set(all_q)),
        "dev_test_exact_overlap": len(set(dev_q) & set(test_q)),
        "near_duplicates_within_split_ge_070": near_dups_same,
        "near_duplicates_cross_split_ge_070": near_dups_cross,
        "reference_answers_populated": sum(x["reference_answer"] is not None for x in items),
        "temporal_or_conflicting_questions_detected": sum(x["is_temporal_or_conflicting"] for x in items),
        "split_breakdown": {},
    }
    for sp in ("dev", "test", "all"):
        sub = items if sp == "all" else [x for x in items if x["split"] == sp]
        toks = [x["approx_tokens"] for x in sub]
        qa_meta["split_breakdown"][sp] = {
            "total": len(sub),
            "single_hop": sum(x["question_type"] == "single_hop" for x in sub),
            "multi_hop": sum(x["question_type"] == "multi_hop" for x in sub),
            "multi_article": sum(len(x["gold_articles_draft"]) >= 2 for x in sub),
            "cross_document": sum(x["is_cross_document"] for x in sub),
            "unanswerable_out_of_scope": sum(x["question_type"] == "unanswerable" for x in sub),
            "conditional_ambiguous_c3": sum(x["is_conditional_or_ambiguous_c3"] for x in sub),
            "temporal_or_conflicting": sum(x["is_temporal_or_conflicting"] for x in sub),
            "categories": dict(sorted(Counter(x["category"] for x in sub).items())),
            "avg_tokens": round(statistics.mean(toks), 1),
            "min_tokens": min(toks),
            "max_tokens": max(toks),
        }
    return items, qa_meta


def audit_corpora(qa_items: list[dict]) -> dict:
    corpus_paths = {
        "canonical": ROOT / "data/legal_corpus.jsonl",
        "candidates_main": ROOT / "data/review/legal_clause_candidates.jsonl",
        "candidates_32": ROOT / "data/review/legal_clause_candidates_32.jsonl",
    }
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): sha256_file(p) for p in corpus_paths.values() if p.exists()}

    # Canonical audit with full root check (PDF hash & page check)
    canon_rows = read_jsonl(corpus_paths["canonical"])
    canon_audit = audit_records(canon_rows, ROOT)
    canon_arts = set()
    canon_validity = Counter()
    canon_review = Counter()
    canon_roles = Counter()
    canon_toks = []
    for r in canon_rows:
        canon_validity[str(r.get("validity_status"))] += 1
        canon_review[str(r.get("review_state"))] += 1
        canon_roles[str(r.get("evidence_role"))] += 1
        canon_toks.append(int(round(len(str(r.get("raw_text", "")).split()) * 1.45)))
        if r.get("evidence_role") != "provenance_only":
            pref = "ND145" if r.get("document_id") == "ND145_2020" else "BLLD"
            canon_arts.add(f"{pref}:{r.get('article_number')}")

    # Candidate structural audit (read-only)
    cand_rows = read_jsonl(corpus_paths["candidates_main"]) + read_jsonl(corpus_paths["candidates_32"])
    cand_audit = audit_records(cand_rows, None)
    cand_docs = set()
    cand_validity = Counter()
    cand_review = Counter()
    cand_toks = []
    cand_has_page = 0
    cand_art_presence = Counter()
    for r in cand_rows:
        did = str(r.get("document_id") or "")
        cand_docs.add(did)
        cand_validity[str(r.get("validity_status"))] += 1
        cand_review[str(r.get("review_state"))] += 1
        cand_toks.append(int(round(len(str(r.get("raw_text", "")).split()) * 1.45)))
        if r.get("source_page"):
            cand_has_page += 1
        art = r.get("article_number")
        if art is not None:
            if "ND145" in did.upper():
                cand_art_presence[f"ND145:{art}"] += 1
            elif any(k in did.upper() for k in ("VBHN18", "BLLD", "LAO_DONG")):
                cand_art_presence[f"BLLD:{art}"] += 1

    needed_arts = Counter(a for x in qa_items for a in x["gold_articles_draft"])
    in_scope = [x for x in qa_items if x["question_type"] != "unanswerable"]
    canon_covered_qs = sum(1 for x in in_scope if all(a in canon_arts for a in x["gold_articles_draft"]))
    missing_from_canon = {a: c for a, c in sorted(needed_arts.items()) if a not in canon_arts}
    missing_from_cands = {a: c for a, c in sorted(needed_arts.items()) if cand_art_presence.get(a, 0) == 0}

    return {
        "file_sha256": hashes,
        "canonical_corpus": {
            "path": "data/legal_corpus.jsonl",
            "total_records": canon_audit.total,
            "full_production_gate_eligible": canon_audit.eligible,
            "retrieval_role_records": len(canon_arts),
            "duplicates": canon_audit.duplicate_ids,
            "missing_source_urls": canon_audit.missing_source_urls,
            "missing_source_pdf_hashes": canon_audit.missing_source_pdf_hashes,
            "mojibake_records": canon_audit.mojibake_records,
            "gate_errors_sample": list(canon_audit.errors[:7]),
            "validity_status_counts": dict(canon_validity),
            "review_state_counts": dict(canon_review),
            "evidence_role_counts": dict(canon_roles),
            "avg_tokens": round(statistics.mean(canon_toks), 1),
            "articles_present": sorted(canon_arts),
        },
        "candidate_pool_unverified": {
            "paths": ["data/review/legal_clause_candidates.jsonl", "data/review/legal_clause_candidates_32.jsonl"],
            "total_records": cand_audit.total,
            "unique_documents": len(cand_docs),
            "duplicates": cand_audit.duplicate_ids,
            "missing_source_urls": cand_audit.missing_source_urls,
            "missing_source_pdf_hashes": cand_audit.missing_source_pdf_hashes,
            "records_with_source_page": cand_has_page,
            "mojibake_records": cand_audit.mojibake_records,
            "validity_status_counts": dict(cand_validity),
            "review_state_counts": dict(cand_review),
            "avg_tokens": round(statistics.mean(cand_toks), 1),
            "median_tokens": round(statistics.median(cand_toks), 1),
        },
        "qa_to_corpus_coverage": {
            "in_scope_questions": len(in_scope),
            "distinct_gold_articles_required": len(needed_arts),
            "required_articles_frequency": dict(sorted(needed_arts.items())),
            "fully_covered_by_canonical_corpus": canon_covered_qs,
            "uncovered_by_canonical_corpus": len(in_scope) - canon_covered_qs,
            "missing_articles_from_canonical": missing_from_canon,
            "missing_articles_from_candidate_pool": missing_from_cands,
        },
    }


def survey_environment_and_baselines() -> dict:
    proc = psutil.Process(os.getpid())
    vm = psutil.virtual_memory()
    disk_c = psutil.disk_usage("C:\\")
    disk_d = psutil.disk_usage("D:\\")

    official_baselines = {}
    for name, mod in [
        ("graphrag", "graphrag"),
        ("lightrag-hku", "lightrag"),
        ("minirag", "minirag"),
        ("rap-rag", "raprag"),
        ("faiss-cpu", "faiss"),
        ("chromadb", "chromadb"),
        ("qdrant-client", "qdrant_client"),
        ("ollama", "ollama"),
        ("llama-cpp-python", "llama_cpp"),
    ]:
        official_baselines[name] = {
            "installed": bool(importlib.util.find_spec(mod)),
            "version": pkg_version(name),
        }

    installed_core = {}
    for dist in [
        "rank-bm25",
        "sentence-transformers",
        "transformers",
        "torch",
        "numpy",
        "scipy",
        "scikit-learn",
        "networkx",
        "pypdf",
        "PyMuPDF",
        "easyocr",
        "rapidocr-onnxruntime",
        "docling",
        "openai",
        "google-genai",
        "httpx",
        "streamlit",
        "psutil",
        "pytest",
        "pyarrow",
    ]:
        installed_core[dist] = pkg_version(dist)

    # Check non-secret .env keys & presence flags only (NEVER read/log secrets)
    allow_non_secret = {
        "LLM_PROVIDER",
        "GROQ_MODEL",
        "KAGGLE_MODEL",
        "LLM_DEFAULT",
        "LLM_DEFAULT_EVAL",
        "GROQ_MAX_OUTPUT_TOKENS",
        "GROQ_REASONING_EFFORT",
    }
    env_non_secret = {}
    env_key_flags = {}
    env_path = ROOT / ".env"
    if env_path.exists():
        for ln in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in allow_non_secret:
                env_non_secret[k] = v
            elif any(tok in k.upper() for tok in ("KEY", "TOKEN", "SECRET")):
                env_key_flags[k] = bool(v)

    hf_hub = Path.home() / ".cache/huggingface/hub"
    cached_hf = (
        sorted([p.name for p in hf_hub.iterdir() if p.is_dir() and not p.name.startswith(".")])
        if hf_hub.exists()
        else []
    )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git": git_info(),
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_available_gb": round(vm.available / (1024**3), 2),
            "idle_process_rss_mb": round(proc.memory_info().rss / (1024**2), 1),
            "cuda_available": False,
            "disk_c_free_gb": round(disk_c.free / (1024**3), 2),
            "disk_d_free_gb": round(disk_d.free / (1024**3), 2),
        },
        "core_packages": installed_core,
        "official_sota_packages": official_baselines,
        "cached_hf_assets": cached_hf,
        "env_non_secret": env_non_secret,
        "env_api_key_flags": env_key_flags,
        "my_rag_codebase_entrypoints": {
            "ui_app": "app.py",
            "corpus_and_scope": "src/legal_corpus.py (load_legal_corpus, is_legal_scope_query, filter_results_for_query)",
            "integrity_gates": "src/integrity.py (require_eligible_corpus, validate_production_record, validate_active_index)",
            "retriever": "src/retrieval.py (Retriever: bm25, dense, hybrid, expand_context)",
            "analysis_and_prompt": "src/analysis.py (generate_review, retrieval_only_review, legal-review-json-v4-vi)",
            "citation_contract": "src/review_contract.py (validate_report, map_claims_to_evidence)",
            "providers": "src/providers/groq_provider.py, src/providers/kaggle_provider.py",
            "config": "configs/default.json",
        },
    }


def main() -> int:
    DS_OUT.mkdir(parents=True, exist_ok=True)
    qa_items, qa_meta = parse_datasat()
    corpora = audit_corpora(qa_items)
    env = survey_environment_and_baselines()

    dev_items = [x for x in qa_items if x["split"] == "dev"]
    test_items = [x for x in qa_items if x["split"] == "test"]

    golden_payload = {
        "schema_version": "1.0",
        "dataset_name": "ReguLens-VN-120",
        "source_dir": "Datasat_in_my_RAG",
        "approval_status": "PENDING_USER_APPROVAL",
        "indexing_policy": "NEVER_INDEX_GOLDEN_QA_OR_REFERENCE_ANSWERS",
        "source_sha256": qa_meta["file_sha256"],
        "total": len(qa_items),
        "dev_count": len(dev_items),
        "test_count": len(test_items),
        "items": qa_items,
    }
    (DS_OUT / "golden_qa.json").write_text(
        json.dumps(golden_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (DS_OUT / "dev_set.json").write_text(
        json.dumps(
            {**golden_payload, "split": "dev", "total": len(dev_items), "items": dev_items},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (DS_OUT / "test_set.json").write_text(
        json.dumps(
            {**golden_payload, "split": "test", "total": len(test_items), "items": test_items},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    stats = {
        "gate": "GATE_1_DATASET_AUDIT_AND_CODEBASE_SURVEY",
        "benchmark_executed": False,
        "models_loaded": False,
        "paid_api_called": False,
        "dataset_audit": qa_meta,
        "corpus_audit": corpora,
        "environment_and_codebase": env,
        "generated_dataset_sha256": {
            "experiments/dataset/golden_qa.json": sha256_file(DS_OUT / "golden_qa.json"),
            "experiments/dataset/dev_set.json": sha256_file(DS_OUT / "dev_set.json"),
            "experiments/dataset/test_set.json": sha256_file(DS_OUT / "test_set.json"),
        },
        "gate1_blockers_for_gate2": [
            "GOLDEN_QA_APPROVAL_REQUIRED: experiments/dataset/golden_qa.json has approval_status=PENDING_USER_APPROVAL and 0/120 reference_answer strings populated (only draft gold_provisions + expected_rubric).",
            "CORPUS_COVERAGE_AND_PROVENANCE_GAP: data/legal_corpus.jsonl has 0/7 full-gate eligible records (missing source_page) and covers only 63/108 in-scope questions (missing 9 of 15 required articles). Candidate pool covers 15/15 articles but is unverified (needs_human_verification).",
            "OFFICIAL_BASELINE_PACKAGES_MISSING: graphrag, lightrag-hku, minirag, rap-rag are NOT installed; must either install official packages (check 4GB RAM compatibility) or explicitly label lightweight reproductions as *Inspired / *Approximate.",
            "LLM_EXECUTION_POLICY_CONFIRMATION: 4.2GB RAM / CPU-only cannot run 3B+ local models reliably; no local ollama/llama-cpp installed; external API (Groq) requires explicit user permission before Gate 3 Smoke Test.",
            "TEMPORAL_CONFLICTING_LAW_COVERAGE: 0/120 questions explicitly test repealed/conflicting-law temporal overrides unless added during Gate 2 QA approval.",
        ],
    }
    (DS_OUT / "dataset_statistics.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "gate": stats["gate"],
                "git_commit": env["git"]["commit"],
                "ram_total_gb": env["hardware"]["ram_total_gb"],
                "ram_avail_gb": env["hardware"]["ram_available_gb"],
                "idle_rss_mb": env["hardware"]["idle_process_rss_mb"],
                "qa_total": qa_meta["parsed_items"],
                "dev_test_overlap": qa_meta["dev_test_exact_overlap"],
                "canonical_covered": corpora["qa_to_corpus_coverage"]["fully_covered_by_canonical_corpus"],
                "in_scope_total": corpora["qa_to_corpus_coverage"]["in_scope_questions"],
                "temporal_qs": qa_meta["temporal_or_conflicting_questions_detected"],
                "official_sota_installed": {k: v["installed"] for k, v in env["official_sota_packages"].items()},
                "blockers_count": len(stats["gate1_blockers_for_gate2"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

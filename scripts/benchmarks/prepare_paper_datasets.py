"""Prepare strict-parity datasets for the Paper Benchmark (ReguLens-VN-120 + UIT-ViQuAD2.0).

Outputs:
1. Datasat_in_my_RAG/golden_qa.json — structured 120-question benchmark (30 dev / 90 test)
   parsed directly from ReguLens_expected_evidence.txt without fabricating answers.
2. results/benchmarks/paper_regulens_corpus.jsonl — TECHNICAL_CANDIDATE_BENCHMARK corpus pool
   covering all 15 required articles (6 canonical + 9 digital-text candidate articles + 235
   diverse legal distractor articles = 250 clean article-level chunks) with mined cross-article
   citation links. Never mutates data/legal_corpus.jsonl or immutable PDFs.
3. results/benchmarks/paper_viquad_dataset.json — 60 stratified Vietnamese QA pairs (45 answerable
   + 15 unanswerable) + context chunks from locally cached UIT-ViQuAD2.0 validation parquet.
4. Probes Groq API rate-limit headers (never prints API keys).
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DS_DIR = ROOT / "Datasat_in_my_RAG"
BENCH_DIR = ROOT / "results" / "benchmarks"

CROSS_REF_RE = re.compile(r"\bĐiều\s+(\d+)\b", re.I)


def art_key(tok: str) -> str:
    t = tok.strip()
    if t.upper().startswith("ND145"):
        m = re.search(r"(\d+)", t[5:])
        return f"ND145:{m.group(1)}" if m else t
    m = re.match(r"^(\d+)", t)
    return f"BLLD:{m.group(1)}" if m else t


def build_golden_qa() -> list[dict]:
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
        hop_type = "out_of_scope" if is_oos else ("multi_hop" if is_multihop else "single_hop")
        items.append(
            {
                "qid": qid,
                "split": split,
                "category": cat,
                "hop_type": hop_type,
                "is_cross_doc": len({a.split(":")[0] for a in distinct_arts}) >= 2,
                "question": inp,
                "gold_provisions": gold_tokens,
                "gold_articles": distinct_arts,
                "expected_rubric": exp,
            }
        )
    out = DS_DIR / "golden_qa.json"
    out.write_text(
        json.dumps(
            {
                "dataset": "ReguLens-VN-120",
                "source_dir": "Datasat_in_my_RAG",
                "status": "DRAFT_EVIDENCE_ANNOTATIONS_PARSED",
                "total": len(items),
                "dev_count": sum(x["split"] == "dev" for x in items),
                "test_count": sum(x["split"] == "test" for x in items),
                "items": items,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return items


def build_regulens_corpus_pool(qa_items: list[dict]) -> list[dict]:
    """Assemble 250 clean article-level chunks covering all 15 needed articles + diverse distractors."""
    chunks: list[dict] = []
    covered_arts: set[str] = set()

    # 1. Load 6 canonical current_reference records first
    for ln in (ROOT / "data/legal_corpus.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if r.get("evidence_role") == "provenance_only":
            continue
        pref = "ND145" if r["document_id"] == "ND145_2020" else "BLLD"
        akey = f"{pref}:{r['article_number']}"
        covered_arts.add(akey)
        chunks.append(
            {
                "chunk_id": r["chunk_id"],
                "article_key": akey,
                "document_id": r["document_id"],
                "document_title": r.get("document_title", ""),
                "article_number": r["article_number"],
                "locator": r.get("locator", f"Điều {r['article_number']}"),
                "text": f"{r.get('document_title', '')}\n{r.get('locator', '')}\n{r['raw_text']}",
                "raw_text": r["raw_text"],
                "origin": "canonical_approved",
            }
        )

    # 2. Group clean digital text-layer candidate clauses by (document_id, article_number)
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    cand_path = ROOT / "data/review/legal_clause_candidates.jsonl"
    for ln in cand_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        did = str(r.get("document_id") or "")
        art = r.get("article_number")
        if art is None:
            continue
        grouped[(did, int(art))].append(r)

    def combine_article_rows(rows: list[dict], akey: str, doc_label: str) -> dict:
        # Preserve clause order cleanly and deduplicate identical text snippets
        seen_txt: set[str] = set()
        parts: list[str] = []
        title = str(rows[0].get("document_title") or doc_label)
        art_num = int(rows[0]["article_number"])
        for row in rows:
            t = unicodedata.normalize("NFC", str(row.get("raw_text") or "")).strip()
            t = re.sub(r"\s+", " ", t)
            if t and t not in seen_txt:
                seen_txt.add(t)
                parts.append(t)
        raw = "\n".join(parts)
        return {
            "chunk_id": f"{doc_label}_D{art_num}",
            "article_key": akey,
            "document_id": doc_label,
            "document_title": title,
            "article_number": art_num,
            "locator": f"Điều {art_num}",
            "text": f"{title}\nĐiều {art_num}\n{raw}",
            "raw_text": raw,
            "origin": "candidate_digital_text_layer",
        }

    # Add the remaining 9 required target articles from clean digital Công Báo PDFs
    needed_arts = sorted({a for x in qa_items for a in x["gold_articles"]})
    for akey in needed_arts:
        if akey in covered_arts:
            continue
        pref, num_s = akey.split(":")
        art_num = int(num_s)
        preferred_doc = "VBHN18_2026_PHU_LUC_131" if pref == "BLLD" else "ND145_2020_PHU_LUC_1203_1204"
        rows = grouped.get((preferred_doc, art_num), [])
        if rows:
            doc_label = "BLLD_VBHN_2026" if pref == "BLLD" else "ND145_2020"
            chunks.append(combine_article_rows(rows, akey, doc_label))
            covered_arts.add(akey)

    # 3. Add 235 diverse digital-text distractor articles across BLLD, ND145, BHXH, Công đoàn, ND12, ND283, VBHN15
    distractor_keys = sorted(grouped.keys())
    step = max(1, len(distractor_keys) // 260)
    for idx in range(0, len(distractor_keys), step):
        if len(chunks) >= 250:
            break
        did, art_num = distractor_keys[idx]
        pref = "ND145" if "ND145" in did.upper() else ("BLLD" if "VBHN18" in did.upper() else did)
        akey = f"{pref}:{art_num}"
        if akey in covered_arts:
            continue
        rows = grouped[(did, art_num)]
        rec = combine_article_rows(rows, akey, did)
        if len(rec["raw_text"]) < 120 or len(rec["raw_text"]) > 4500:
            continue
        chunks.append(rec)
        covered_arts.add(akey)

    # 4. Mine deterministic cross-article legal citation edges directly from legal text
    # e.g., if ND145:66 mentions "Điều 113 của Bộ luật Lao động", add bidirectional related_ids!
    id_by_akey = {c["article_key"]: c["chunk_id"] for c in chunks}
    adj: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        src_id = c["chunk_id"]
        src_pref = c["article_key"].split(":")[0]
        raw = c["raw_text"]
        for m in CROSS_REF_RE.finditer(raw):
            ref_num = int(m.group(1))
            window = raw[m.start() : min(len(raw), m.end() + 45)].lower()
            if "bộ luật lao động" in window or "bộ luật này" in window:
                target_key = f"BLLD:{ref_num}"
            elif "nghị định này" in window:
                target_key = f"{src_pref}:{ref_num}"
            else:
                target_key = f"{src_pref}:{ref_num}"
            target_id = id_by_akey.get(target_key)
            if target_id and target_id != src_id:
                adj[src_id].add(target_id)
                adj[target_id].add(src_id)
    for c in chunks:
        c["related_ids"] = sorted(adj.get(c["chunk_id"], set()))

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    out = BENCH_DIR / "paper_regulens_corpus.jsonl"
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks), encoding="utf-8")
    return chunks


def build_viquad_benchmark() -> dict:
    pq = next((Path.home() / ".cache/huggingface/hub/datasets--taidng--UIT-ViQuAD2.0").rglob("validation*.parquet"))
    import pyarrow.parquet as pq_mod

    tbl = pq_mod.read_table(pq)
    rows = tbl.to_pylist()
    # Deterministic stratified sample: 45 answerable + 15 unanswerable across diverse articles
    contexts: dict[str, str] = {}
    ans_qs, unans_qs = [], []
    step = max(1, len(rows) // 400)
    for i in range(0, len(rows), step):
        r = rows[i]
        ctx = str(r.get("context") or "").strip()
        q = str(r.get("question") or "").strip()
        title = str(r.get("title") or "").strip()
        if not ctx or not q:
            continue
        ans_obj = r.get("answers") or {}
        ans_texts = ans_obj.get("text") if isinstance(ans_obj, dict) else []
        is_imp = bool(r.get("is_impossible")) or (not ans_texts)
        if is_imp and len(unans_qs) < 15:
            cid = f"VQ_C_{len(contexts):03d}"
            if ctx not in contexts.values():
                contexts[cid] = ctx
            ctx_id = next(k for k, v in contexts.items() if v == ctx)
            unans_qs.append(
                {
                    "qid": f"VQ_U_{len(unans_qs) + 1:02d}",
                    "title": title,
                    "question": q,
                    "gold_chunk_id": None,
                    "gold_answers": [],
                    "is_impossible": True,
                    "source_ctx_id": ctx_id,
                }
            )
        elif (not is_imp) and len(ans_qs) < 45:
            if ctx not in contexts.values():
                contexts[f"VQ_C_{len(contexts):03d}"] = ctx
            ctx_id = next(k for k, v in contexts.items() if v == ctx)
            ans_qs.append(
                {
                    "qid": f"VQ_A_{len(ans_qs) + 1:02d}",
                    "title": title,
                    "question": q,
                    "gold_chunk_id": ctx_id,
                    "gold_answers": list(ans_texts),
                    "is_impossible": False,
                    "source_ctx_id": ctx_id,
                }
            )
        if len(ans_qs) >= 45 and len(unans_qs) >= 15:
            break
    # Add extra distractor contexts up to 120 total chunks
    for r in rows[:: max(1, len(rows) // 200)]:
        if len(contexts) >= 120:
            break
        ctx = str(r.get("context") or "").strip()
        if ctx and ctx not in contexts.values():
            contexts[f"VQ_C_{len(contexts):03d}"] = ctx

    chunks = [{"chunk_id": cid, "text": txt, "title": cid} for cid, txt in contexts.items()]
    payload = {
        "dataset": "UIT-ViQuAD2.0-Val60",
        "chunk_count": len(chunks),
        "question_count": len(ans_qs) + len(unans_qs),
        "answerable_count": len(ans_qs),
        "unanswerable_count": len(unans_qs),
        "chunks": chunks,
        "questions": ans_qs + unans_qs,
    }
    (BENCH_DIR / "paper_viquad_dataset.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def probe_groq_limits() -> dict:
    load_dotenv(ROOT / ".env", override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return {"status": "NO_KEY"}
    r = httpx.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": "openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": "2+2=?"}],
            "temperature": 0,
            "max_tokens": 128,
            "reasoning_effort": "low",
        },
        timeout=20,
    )
    return {
        "status_code": r.status_code,
        "ratelimit": {k: v for k, v in r.headers.items() if "ratelimit" in k.lower()},
    }


def main() -> int:
    qa = build_golden_qa()
    corpus = build_regulens_corpus_pool(qa)
    viquad = build_viquad_benchmark()
    limits = probe_groq_limits()
    needed = sorted({a for x in qa for a in x["gold_articles"]})
    present = {c["article_key"] for c in corpus}
    summary = {
        "golden_qa_total": len(qa),
        "corpus_chunks": len(corpus),
        "target_articles_covered": f"{sum(a in present for a in needed)}/{len(needed)}",
        "missing_target_articles": [a for a in needed if a not in present],
        "chunks_with_cross_refs": sum(bool(c["related_ids"]) for c in corpus),
        "viquad_chunks": viquad["chunk_count"],
        "viquad_questions": viquad["question_count"],
        "groq_probe": limits,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

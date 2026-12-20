"""Step 3 Benchmark: Chunking Strategies on Vietnamese Legal Documents.

Evaluates 4 chunking strategies on a representative multi-document validation set
from data/manifests/page_text_store.jsonl (both digital and OCR-draft Vietnamese
labour/social-insurance/trade-union laws) without modifying source data.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import unicodedata
from pathlib import Path
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "benchmarks" / "step3_chunking.json"

TARGET_PDFS = [
    r"data\survey\sources\LUAT41_2024_BHXH.pdf",
    r"data\survey\sources\LUAT50_2024_CONG_DOAN.pdf",
    r"data\survey\sources\VBHN15_2026_TRO_CAP_HUU_TRI.pdf",
    r"data\survey\sources\VBHN18_2026_BO_LUAT_LAO_DONG.pdf",
    r"data\survey\sources\ND145_2020_LAO_DONG.pdf",
]

ARTICLE_HEADER_RE = re.compile(r"(?m)^(?:Điều\s+(\d+[a-z]?)\s*[.:]?.*)$")
CHAPTER_HEADER_RE = re.compile(r"(?m)^(?:Chương\s+[IVXLCDM]+.*)$", re.I)
CLAUSE_SPLIT_RE = re.compile(r"(?m)^(?=\d+\.\s+)")
PAGE_TAG_RE = re.compile(r"<<PAGE:(\d+)>>")


def clean_page(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "")
    t = re.sub(r"=+\s*PAGE\s+\d+\s*=+", "", t, flags=re.I)
    t = re.sub(r"(?m)^\s*\d{1,4}\s*$", "", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def approx_tokens(text: str) -> int:
    # Multilingual subword token approximation (~1.45 subwords per Vietnamese whitespace word)
    words = re.findall(r"\S+", text)
    return int(round(len(words) * 1.45))


def load_docs() -> list[dict]:
    by_pdf: dict[str, list[dict]] = {p: [] for p in TARGET_PDFS}
    page_store = ROOT / "data/manifests/page_text_store.jsonl"
    for ln in page_store.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        sp = row["source_pdf"]
        if sp in by_pdf:
            by_pdf[sp].append(row)
    docs = []
    for sp in TARGET_PDFS:
        pages = sorted(by_pdf[sp], key=lambda x: x["pdf_page_index"])
        parts = []
        for p in pages:
            ct = clean_page(p.get("page_text", ""))
            if ct:
                parts.append(f"<<PAGE:{p['pdf_page_index'] + 1}>>\n{ct}")
        docs.append({"source_pdf": sp, "doc_id": Path(sp).stem, "full_text": "\n\n".join(parts), "pages": len(pages)})
    return docs


def extract_pages(chunk_text: str) -> list[int]:
    return [int(m) for m in PAGE_TAG_RE.findall(chunk_text)]


def strip_page_tags(text: str) -> str:
    return re.sub(r"\s*<<PAGE:\d+>>\s*", "\n", text).strip()


def chunk_c1_fixed_words(docs: list[dict], size: int = 320, overlap: int = 48) -> list[dict]:
    chunks = []
    for doc in docs:
        words = doc["full_text"].split()
        step = max(1, size - overlap)
        for i in range(0, len(words), step):
            raw = " ".join(words[i : i + size])
            pages = extract_pages(raw)
            text = strip_page_tags(raw)
            if not text:
                continue
            chunks.append(
                {
                    "doc_id": doc["doc_id"],
                    "text": text,
                    "locator": (
                        ARTICLE_HEADER_RE.search(text).group(0)[:60] if ARTICLE_HEADER_RE.search(text) else None
                    ),
                    "pages": pages,
                    "split_mid_article": not bool(re.match(r"^\s*Điều\s+\d+", text)),
                    "has_parent": False,
                }
            )
    return chunks


def chunk_c2_recursive(docs: list[dict], max_chars: int = 1500, overlap: int = 200) -> list[dict]:
    chunks = []
    for doc in docs:
        paras = [p.strip() for p in re.split(r"\n\n+", doc["full_text"]) if p.strip()]
        buf = ""
        for p in paras:
            if len(buf) + len(p) + 2 <= max_chars:
                buf = (buf + "\n\n" + p).strip()
            else:
                if buf:
                    pages = extract_pages(buf)
                    text = strip_page_tags(buf)
                    chunks.append(
                        {
                            "doc_id": doc["doc_id"],
                            "text": text,
                            "locator": (
                                ARTICLE_HEADER_RE.search(text).group(0)[:60] if ARTICLE_HEADER_RE.search(text) else None
                            ),
                            "pages": pages,
                            "split_mid_article": not bool(re.match(r"^\s*Điều\s+\d+", text)),
                            "has_parent": False,
                        }
                    )
                tail = buf[-overlap:] if overlap and buf else ""
                buf = (tail + "\n\n" + p).strip() if len(p) < max_chars else p
        if buf:
            pages = extract_pages(buf)
            text = strip_page_tags(buf)
            chunks.append(
                {
                    "doc_id": doc["doc_id"],
                    "text": text,
                    "locator": (
                        ARTICLE_HEADER_RE.search(text).group(0)[:60] if ARTICLE_HEADER_RE.search(text) else None
                    ),
                    "pages": pages,
                    "split_mid_article": not bool(re.match(r"^\s*Điều\s+\d+", text)),
                    "has_parent": False,
                }
            )
    return chunks


def chunk_c3_legal_article_hybrid(docs: list[dict], max_tokens: int = 480) -> list[dict]:
    """Legal-structure splitter: split by Điều; only sub-split long Điều by Khoản with parent breadcrumb."""
    chunks = []
    for doc in docs:
        text = doc["full_text"]
        matches = list(ARTICLE_HEADER_RE.finditer(text))
        current_chapter = ""
        current_page = 1
        for idx, m in enumerate(matches):
            prefix = text[matches[idx - 1].end() if idx > 0 else 0 : m.start()]
            ch_matches = list(CHAPTER_HEADER_RE.finditer(prefix))
            if ch_matches:
                current_chapter = strip_page_tags(ch_matches[-1].group(0))
            pg_matches = extract_pages(prefix)
            if pg_matches:
                current_page = pg_matches[-1]
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            raw_article = text[m.start() : end]
            pages = sorted(set([current_page, *extract_pages(raw_article)]))
            if extract_pages(raw_article):
                current_page = extract_pages(raw_article)[-1]
            art_clean = strip_page_tags(raw_article)
            header = m.group(0).strip()
            breadcrumb = f"{doc['doc_id']} | {current_chapter} | {header}".strip(" |")
            full_chunk = f"{breadcrumb}\n{art_clean}"
            if approx_tokens(full_chunk) <= max_tokens:
                chunks.append(
                    {
                        "doc_id": doc["doc_id"],
                        "text": full_chunk,
                        "locator": header[:80],
                        "pages": pages,
                        "split_mid_article": False,
                        "has_parent": False,
                    }
                )
            else:
                clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(art_clean) if c.strip()]
                if len(clauses) <= 1:
                    chunks.append(
                        {
                            "doc_id": doc["doc_id"],
                            "text": full_chunk,
                            "locator": header[:80],
                            "pages": pages,
                            "split_mid_article": False,
                            "has_parent": False,
                        }
                    )
                else:
                    # Group clauses up to max_tokens while preserving parent breadcrumb
                    cur = clauses[0]
                    for cl in clauses[1:]:
                        if approx_tokens(f"{breadcrumb}\n{cur}\n{cl}") <= max_tokens:
                            cur = cur + "\n" + cl
                        else:
                            chunks.append(
                                {
                                    "doc_id": doc["doc_id"],
                                    "text": f"{breadcrumb}\n{cur}",
                                    "locator": header[:80],
                                    "pages": pages,
                                    "split_mid_article": False,
                                    "has_parent": True,
                                }
                            )
                            cur = cl
                    chunks.append(
                        {
                            "doc_id": doc["doc_id"],
                            "text": f"{breadcrumb}\n{cur}",
                            "locator": header[:80],
                            "pages": pages,
                            "split_mid_article": False,
                            "has_parent": True,
                        }
                    )
    return chunks


def chunk_c4_clause_micro(docs: list[dict]) -> list[dict]:
    chunks = []
    for doc in docs:
        text = doc["full_text"]
        matches = list(ARTICLE_HEADER_RE.finditer(text))
        current_page = 1
        for idx, m in enumerate(matches):
            prefix = text[matches[idx - 1].end() if idx > 0 else 0 : m.start()]
            pg_matches = extract_pages(prefix)
            if pg_matches:
                current_page = pg_matches[-1]
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            raw_article = text[m.start() : end]
            pages = sorted(set([current_page, *extract_pages(raw_article)]))
            if extract_pages(raw_article):
                current_page = extract_pages(raw_article)[-1]
            art_clean = strip_page_tags(raw_article)
            header = m.group(0).strip()
            clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(art_clean) if c.strip()]
            for cl in clauses:
                chunks.append(
                    {
                        "doc_id": doc["doc_id"],
                        "text": f"{doc['doc_id']} | {header}\n{cl}",
                        "locator": header[:80],
                        "pages": pages,
                        "split_mid_article": False,
                        "has_parent": True,
                    }
                )
    return chunks


def percentile(vals: list[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def evaluate_strategy(name: str, fn, docs: list[dict]) -> dict:
    proc = psutil.Process(os.getpid())
    t0 = perf_counter()
    chunks = fn(docs)
    elapsed_ms = round((perf_counter() - t0) * 1000, 2)
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    toks = [approx_tokens(c["text"]) for c in chunks]
    # Check if canonical probe articles (Điều 25, 107, 113 in VBHN18; Điều 60, 61, 66 in ND145) stay intact
    probes = [
        ("VBHN18_2026_BO_LUAT_LAO_DONG", "Điều 25", ["180 ngày", "60 ngày", "30 ngày"]),
        ("VBHN18_2026_BO_LUAT_LAO_DONG", "Điều 107", ["200 giờ", "300 giờ", "40 giờ"]),
        ("VBHN18_2026_BO_LUAT_LAO_DONG", "Điều 113", ["12 ngày", "14 ngày", "16 ngày"]),
        ("ND145_2020_LAO_DONG", "Điều 60", ["50%", "12 giờ"]),
        ("ND145_2020_LAO_DONG", "Điều 61", ["200 giờ", "300 giờ"]),
        ("ND145_2020_LAO_DONG", "Điều 66", ["12 tháng", "50%"]),
    ]
    probe_intact = 0
    for doc_id, art, terms in probes:
        doc_chunks = [c for c in chunks if c["doc_id"] == doc_id]
        if any(
            art.casefold() in c["text"].casefold() and all(t.casefold() in c["text"].casefold() for t in terms)
            for c in doc_chunks
        ):
            probe_intact += 1

    return {
        "strategy": name,
        "chunk_count": len(chunks),
        "tok_min": min(toks) if toks else 0,
        "tok_p50": int(statistics.median(toks)) if toks else 0,
        "tok_p90": percentile(toks, 90),
        "tok_p95": percentile(toks, 95),
        "tok_max": max(toks) if toks else 0,
        "pct_over_512_tok": round(sum(t > 512 for t in toks) / max(1, len(toks)), 4),
        "pct_under_40_tok": round(sum(t < 40 for t in toks) / max(1, len(toks)), 4),
        "article_boundary_integrity": round(sum(not c["split_mid_article"] for c in chunks) / max(1, len(chunks)), 4),
        "locator_completeness": round(sum(bool(c["locator"]) for c in chunks) / max(1, len(chunks)), 4),
        "page_traceability": round(sum(bool(c["pages"]) for c in chunks) / max(1, len(chunks)), 4),
        "canonical_probe_single_chunk_intact": f"{probe_intact}/{len(probes)}",
        "build_ms_total": elapsed_ms,
        "peak_rss_mb": rss_mb,
    }


def main() -> int:
    docs = load_docs()
    results = [
        evaluate_strategy("C1_fixed_320w_ov48", chunk_c1_fixed_words, docs),
        evaluate_strategy("C2_recursive_1500c_ov200", chunk_c2_recursive, docs),
        evaluate_strategy("C3_legal_article_hybrid_480tok", chunk_c3_legal_article_hybrid, docs),
        evaluate_strategy("C4_clause_micro_parent_child", chunk_c4_clause_micro, docs),
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "step": "step3_chunking",
                "docs": [d["doc_id"] for d in docs],
                "total_pages": sum(d["pages"] for d in docs),
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for r in results:
        print(
            f"{r['strategy']:30s} | n={r['chunk_count']:4d} | tok(p50/p90/max)={r['tok_p50']:3d}/{r['tok_p90']:3d}/{r['tok_max']:4d} "
            f"| >512={r['pct_over_512_tok'] * 100:4.1f}% | intact={r['article_boundary_integrity'] * 100:5.1f}% "
            f"| loc={r['locator_completeness'] * 100:5.1f}% | probe={r['canonical_probe_single_chunk_intact']} | {r['build_ms_total']:6.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

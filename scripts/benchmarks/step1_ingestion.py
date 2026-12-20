"""Step 1 Benchmark: Ingestion & OCR on Digital + Scan Vietnamese Legal PDFs.

Measures isolated subprocess Peak RSS RAM, per-page latency, valid page rate,
Vietnamese diacritic ratio, legal structure hit rate, and Character Error Rate (CER)
against canonical human-approved articles on scan PDF pages.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path
from time import perf_counter

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = ROOT / "results" / "benchmarks" / "step1_ingestion.json"

VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
LEGAL_STRUCT_RE = re.compile(r"(?:Điều\s+\d+|Chương\s+[IVXLCDM]+|Khoản\s+\d+|NGHỊ\s+ĐỊNH|LUẬT)", re.I)


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def diacritic_ratio(text: str) -> float:
    letters = [ch for ch in unicodedata.normalize("NFC", text or "") if ch.isalpha()]
    if not letters:
        return 0.0
    vi_chars = len(VI_DIACRITIC_RE.findall("".join(letters)))
    return round(vi_chars / len(letters), 4)


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def best_substring_cer(hyp_page: str, ref_text: str) -> tuple[float, float]:
    h = norm_text(hyp_page).casefold()
    r = norm_text(ref_text).casefold()
    if not r:
        return 0.0, 1.0
    if not h:
        return 1.0, 0.0
    sm = difflib.SequenceMatcher(None, h, r, autojunk=False)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 4]
    if not blocks:
        return 1.0, round(sm.ratio(), 4)
    start = max(0, blocks[0].a - 20)
    end = min(len(h), blocks[-1].a + blocks[-1].size + 20)
    span = h[start:end]
    if len(span) > len(r) * 2 + 120:
        span = span[: len(r) + 120]
    dist = levenshtein_distance(span, r)
    cer = min(1.0, dist / max(1, len(r)))
    sim = difflib.SequenceMatcher(None, span, r, autojunk=False).ratio()
    return round(cer, 4), round(sim, 4)


def get_samples() -> list[dict]:
    corpus_rows = {
        json.loads(ln)["chunk_id"]: json.loads(ln)
        for ln in (ROOT / "data/legal_corpus.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    return [
        {
            "id": "digital_bhxh_p1",
            "kind": "digital",
            "pdf": "data/survey/sources/LUAT41_2024_BHXH.pdf",
            "page_idx": 0,
            "legacy_draft": None,
            "ref_chunk_id": None,
            "ref_text": None,
        },
        {
            "id": "digital_cd_p1",
            "kind": "digital",
            "pdf": "data/survey/sources/LUAT50_2024_CONG_DOAN.pdf",
            "page_idx": 0,
            "legacy_draft": None,
            "ref_chunk_id": None,
            "ref_text": None,
        },
        {
            "id": "scan_vbhn18_p11_D25",
            "kind": "scan",
            "pdf": "data/raw/18-vbhn-vpqh.pdf",
            "page_idx": 10,  # 1-based Page 11 contains Điều 25
            "legacy_draft": "data/survey/extracted_32/VBHN18_2026_BO_LUAT_LAO_DONG_OCR_DRAFT.txt",
            "ref_chunk_id": "BLLD_VBHN_2026_D25",
            "ref_text": corpus_rows["BLLD_VBHN_2026_D25"]["raw_text"],
        },
        {
            "id": "scan_nd145_p45_D60",
            "kind": "scan",
            "pdf": "data/raw/145.signed.pdf",
            "page_idx": 44,  # 1-based Page 45 contains Điều 60
            "legacy_draft": "data/survey/extracted_32/ND145_2020_LAO_DONG_OCR_DRAFT.txt",
            "ref_chunk_id": "ND145_2020_D60",
            "ref_text": corpus_rows["ND145_2020_D60"]["raw_text"],
        },
    ]


def extract_legacy_draft_page(rel_path: str, page_1based: int) -> str:
    txt = (ROOT / rel_path).read_text(encoding="utf-8")
    parts = re.split(r"=+\s*PAGE\s+(\d+)\s*=+", txt)
    for i in range(1, len(parts), 2):
        if int(parts[i]) == page_1based:
            return parts[i + 1].strip()
    return ""


def run_worker(engine: str, samples: list[dict]) -> dict:
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss

    def bump() -> None:
        nonlocal peak_rss
        r = proc.memory_info().rss
        if r > peak_rss:
            peak_rss = r

    init_t0 = perf_counter()
    ocr_obj = None
    if engine == "hybrid_pymupdf_rapidocr_default":
        from rapidocr_onnxruntime import RapidOCR

        ocr_obj = RapidOCR()
    elif engine == "hybrid_pymupdf_rapidocr_latin":
        from rapidocr_onnxruntime import RapidOCR

        ocr_obj = RapidOCR(
            rec_model_path=str(ROOT / "models/ocr/latin_PP-OCRv3_rec_mobile.onnx"),
            rec_keys_path=str(ROOT / "models/ocr/latin_dict.txt"),
        )
    elif engine == "hybrid_pymupdf_easyocr_vi":
        import easyocr

        ocr_obj = easyocr.Reader(
            ["vi"],
            gpu=False,
            model_storage_directory=str(ROOT / ".tmp/easyocr-models"),
            download_enabled=False,
            verbose=False,
        )
    init_s = round(perf_counter() - init_t0, 3)
    bump()

    import numpy as np
    import pymupdf
    from pypdf import PdfReader

    per_page = []
    for sample in samples:
        pdf_path = ROOT / sample["pdf"]
        page_idx = sample["page_idx"]
        t0 = perf_counter()
        text = ""
        method_used = engine
        if engine == "pypdf":
            text = PdfReader(str(pdf_path)).pages[page_idx].extract_text() or ""
        elif engine == "pymupdf":
            with pymupdf.open(str(pdf_path)) as doc:
                text = doc[page_idx].get_text("text") or ""
        elif engine == "legacy_extracted32_draft":
            if sample["kind"] == "digital":
                with pymupdf.open(str(pdf_path)) as doc:
                    text = doc[page_idx].get_text("text") or ""
                method_used = "pymupdf_digital"
            else:
                text = extract_legacy_draft_page(sample["legacy_draft"], page_idx + 1)
                method_used = "existing_extracted32_ocr_draft"
        else:
            with pymupdf.open(str(pdf_path)) as doc:
                text = doc[page_idx].get_text("text") or ""
                if len(norm_text(text)) >= 40:
                    method_used = "pymupdf_text_layer"
                else:
                    pix = doc[page_idx].get_pixmap(dpi=120)
                    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    if pix.n == 4:
                        img = img[:, :, :3]
                    if engine == "hybrid_pymupdf_easyocr_vi":
                        method_used = "easyocr_vi_cpu_120dpi"
                        text = "\n".join(ocr_obj.readtext(img, detail=0, paragraph=False))
                    else:
                        method_used = f"{engine}_120dpi"
                        res, _ = ocr_obj(img)
                        text = "\n".join(item[1] for item in (res or []))
        elapsed_s = round(perf_counter() - t0, 3)
        bump()

        ntext = norm_text(text)
        cer = sim = None
        if sample.get("ref_text"):
            cer, sim = best_substring_cer(ntext, sample["ref_text"])
        per_page.append(
            {
                "id": sample["id"],
                "kind": sample["kind"],
                "pdf": sample["pdf"],
                "page_1based": page_idx + 1,
                "method_used": method_used,
                "elapsed_s": elapsed_s,
                "char_count": len(ntext),
                "valid_page": len(ntext) >= 50,
                "diacritic_ratio": diacritic_ratio(ntext),
                "legal_struct_hit": bool(LEGAL_STRUCT_RE.search(ntext)),
                "cer_vs_canonical": cer,
                "sim_vs_canonical": sim,
                "preview": ntext[:180],
            }
        )

    digital = [p for p in per_page if p["kind"] == "digital"]
    scan = [p for p in per_page if p["kind"] == "scan"]
    cers = [p["cer_vs_canonical"] for p in scan if p["cer_vs_canonical"] is not None]
    sims = [p["sim_vs_canonical"] for p in scan if p["sim_vs_canonical"] is not None]
    return {
        "engine": engine,
        "init_s": init_s,
        "peak_rss_mb": round(peak_rss / (1024 * 1024), 1),
        "valid_page_rate": round(sum(p["valid_page"] for p in per_page) / len(per_page), 4),
        "digital_valid_rate": round(sum(p["valid_page"] for p in digital) / len(digital), 4),
        "scan_valid_rate": round(sum(p["valid_page"] for p in scan) / len(scan), 4),
        "digital_diacritic_ratio": round(sum(p["diacritic_ratio"] for p in digital) / len(digital), 4),
        "scan_diacritic_ratio": round(sum(p["diacritic_ratio"] for p in scan) / len(scan), 4),
        "legal_struct_hit_rate": round(sum(p["legal_struct_hit"] for p in per_page) / len(per_page), 4),
        "scan_mean_cer": round(sum(cers) / len(cers), 4) if cers else None,
        "scan_mean_similarity": round(sum(sims) / len(sims), 4) if sims else None,
        "digital_s_per_page": round(sum(p["elapsed_s"] for p in digital) / len(digital), 3),
        "scan_s_per_page": round(sum(p["elapsed_s"] for p in scan) / len(scan), 3),
        "per_page": per_page,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", default=None)
    parser.add_argument("--samples-json", default=None)
    args = parser.parse_args()
    if args.worker:
        samples = json.loads(Path(args.samples_json).read_text(encoding="utf-8"))
        print(json.dumps(run_worker(args.worker, samples), ensure_ascii=False))
        return 0

    samples = get_samples()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_samples = OUT_PATH.parent / "_step1_samples.json"
    tmp_samples.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    engines = [
        "pypdf",
        "pymupdf",
        "legacy_extracted32_draft",
        "hybrid_pymupdf_rapidocr_default",
        "hybrid_pymupdf_rapidocr_latin",
        "hybrid_pymupdf_easyocr_vi",
    ]
    results = []
    for eng in engines:
        print(f"[Step1] Running {eng}...", flush=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--worker", eng, "--samples-json", str(tmp_samples)]
        try:
            proc = subprocess.run(
                cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180
            )
            if proc.returncode != 0:
                results.append({"engine": eng, "status": "FAILED", "stderr": proc.stderr[-400:]})
                print(f"  -> {eng}: FAILED", flush=True)
            else:
                r = json.loads([ln for ln in proc.stdout.splitlines() if ln.strip()][-1])
                results.append(r)
                print(
                    f"  -> {r['engine']:32s} | dig={r['digital_valid_rate'] * 100:5.1f}% scan={r['scan_valid_rate'] * 100:5.1f}% "
                    f"| diac(scan)={r['scan_diacritic_ratio'] * 100:4.1f}% | CER={r['scan_mean_cer']} | sim={r['scan_mean_similarity']} "
                    f"| dig_s={r['digital_s_per_page']:5.3f} scan_s={r['scan_s_per_page']:6.2f} | RAM={r['peak_rss_mb']:5.1f}MB",
                    flush=True,
                )
        except subprocess.TimeoutExpired:
            results.append({"engine": eng, "status": "TIMEOUT_180S"})
            print(f"  -> {eng}: TIMEOUT_180S", flush=True)
    tmp_samples.unlink(missing_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {
                "step": "step1_ingestion",
                "samples": [{k: v for k, v in s.items() if k != "ref_text"} for s in samples],
                "results": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

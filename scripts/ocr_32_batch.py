"""OCR the 32 remaining survey PDFs into a separate review directory."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "survey" / "sources"
OUTPUT = ROOT / "data" / "survey" / "extracted_32"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
SCRIPT = ROOT / "scripts" / "ocr_tesseract_pdf.py"
DONE = {
    "LUAT41_2024_BHXH",
    "LUAT50_2024_CONG_DOAN",
    "ND12_2022_PHU_LUC_199_200",
    "ND145_2020_PHU_LUC_1203_1204",
    "ND145_2020_PHU_LUC_1205_1206",
    "ND274_2025_PHU_LUC_1515_1516",
    "ND283_2026_PHU_LUC_448",
    "VBHN15_2026_TRO_CAP_HUU_TRI",
    "VBHN18_2026_PHU_LUC_131",
}


def run(pdf: Path) -> tuple[str, int, str]:
    output = OUTPUT / f"{pdf.stem}_OCR_DRAFT.txt"
    command = [str(PYTHON), str(SCRIPT), str(pdf), str(output), "--dpi", "100"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return pdf.name, result.returncode, result.stdout[-500:]


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pdfs = [p for p in sorted(SOURCE.glob("*.pdf")) if p.stem not in DONE]
    failures = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run, pdf): pdf for pdf in pdfs}
        for future in as_completed(futures):
            name, code, tail = future.result()
            print(f"{('DONE' if code == 0 else 'FAILED')} {name} exit={code}\n{tail}", flush=True)
            failures += code != 0
    print(f"FILES={len(pdfs)} FAILURES={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

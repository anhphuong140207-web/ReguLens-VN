"""Build a reusable immutable-source inventory without changing source files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.integrity import sha256_file


def pdf_info(path: Path) -> dict:
    item = {
        "path": str(path.relative_to(ROOT)),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "readable": False,
        "page_count": None,
        "has_text_layer": None,
    }
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        item["page_count"] = len(reader.pages)
        item["readable"] = True
        sample = "".join((page.extract_text() or "") for page in reader.pages[: min(3, len(reader.pages))])
        item["has_text_layer"] = bool(sample.strip())
    except Exception as exc:
        item["error"] = f"{type(exc).__name__}: {exc}"
    return item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/survey/sources")
    parser.add_argument("--output", type=Path, default=ROOT / "data/manifests/source_inventory.json")
    args = parser.parse_args()
    source_dir = args.source_dir if args.source_dir.is_absolute() else ROOT / args.source_dir
    files = sorted(path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() in {".pdf", ".txt"})
    items = []
    for path in files:
        items.append(
            pdf_info(path)
            if path.suffix.lower() == ".pdf"
            else {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                "readable": True,
                "artifact_type": "text_artifact",
            }
        )
    by_hash: dict[str, list[str]] = {}
    for item in items:
        by_hash.setdefault(item["sha256"], []).append(item["path"])
    for item in items:
        item["duplicate_paths"] = by_hash[item["sha256"]] if len(by_hash[item["sha256"]]) > 1 else []
        item["provenance_status"] = "source_artifact_hash_recorded" if item["readable"] else "unreadable"
    payload = {
        "inventory_version": "1.0",
        "source_dir": str(source_dir.relative_to(ROOT)),
        "file_count": len(items),
        "pdf_count": sum(1 for item in items if item["path"].lower().endswith(".pdf")),
        "items": items,
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "file_count": len(items),
                "pdf_count": payload["pdf_count"],
                "unreadable": sum(1 for item in items if not item["readable"]),
                "output": str(output.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

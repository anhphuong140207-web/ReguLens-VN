"""Build a lightweight PDF copy of the ReguLens method note."""
from pathlib import Path

import fitz


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "REGULENS_METHOD.md"
OUTPUT = ROOT / "docs" / "REGULENS_METHOD.pdf"


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    y = 42
    for line in text.splitlines():
        if y > 805:
            page = document.new_page(width=595, height=842)
            y = 42
        if line.startswith("#"):
            value = line.lstrip("# ")
            size = 15 if line.startswith("# ") else 11
        else:
            value = line.replace("`", "")
            size = 8.5
        if value:
            page.insert_text((42, y), value[:115], fontsize=size, fontname="helv")
        y += 15 if size > 10 else 11
    document.save(OUTPUT)
    document.close()
    print(OUTPUT)


if __name__ == "__main__":
    main()

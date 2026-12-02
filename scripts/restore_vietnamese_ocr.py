from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRACTED = ROOT / "data" / "survey" / "extracted"
REFERENCE_DIRS = [ROOT / "data" / "survey" / "sources", ROOT / "docs" / "reference", EXTRACTED]
WORD_RE = re.compile(r"[A-Za-zÀ-ỹĐđ]+")


def plain(word: str) -> str:
    text = unicodedata.normalize("NFD", word)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("Đ", "D").replace("đ", "d").lower()


def case_like(value: str, original: str) -> str:
    if original.isupper():
        return value.upper()
    if original[:1].isupper():
        return value[:1].upper() + value[1:]
    return value


def build_dictionary() -> dict[str, str]:
    candidates: dict[str, Counter[str]] = defaultdict(Counter)
    plain_forms: set[str] = set()
    for folder in REFERENCE_DIRS:
        for path in folder.glob("*.txt"):
            # OCR drafts are evidence to repair, not dictionary sources.
            if path.name.endswith("_OCR_DRAFT.txt"):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for match in WORD_RE.finditer(text):
                word = match.group(0)
                has_marks = any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", word))
                if not has_marks:
                    plain_forms.add(plain(word))
                    continue
                candidates[plain(word)][word] += 1
    result = {}
    for key, counts in candidates.items():
        best, count = counts.most_common(1)[0]
        total = sum(counts.values())
        # Only restore a form when the corpus gives a strong signal.
        if len(key) >= 3 and len(counts) == 1 and key not in plain_forms:
            result[key] = best
    return result


def repair_text(text: str, dictionary: dict[str, str]) -> tuple[str, int]:
    changed = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal changed
        word = match.group(0)
        if any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", word)):
            return word
        replacement = dictionary.get(plain(word))
        if replacement and replacement != word:
            changed += 1
            return case_like(replacement, word)
        return word

    return WORD_RE.sub(replace, text), changed


def main() -> None:
    dictionary = build_dictionary()
    total = 0
    files = 0
    for path in sorted(EXTRACTED.glob("*_OCR_DRAFT.txt")):
        text = path.read_text(encoding="utf-8")
        repaired, count = repair_text(text, dictionary)
        if count:
            path.with_suffix(path.suffix + ".pre_spellcheck.bak").write_text(text, encoding="utf-8")
            path.write_text(repaired, encoding="utf-8", newline="")
            files += 1
            total += count
            print(f"{path.name}\t{count}")
    print(f"FILES={files} WORDS={total} DICTIONARY={len(dictionary)}")


if __name__ == "__main__":
    main()

"""Load and validate the small versioned Markdown corpus."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    title: str
    text: str
    source: dict[str, Any]
    parent_id: str | None = None
    related_ids: list[str] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


META_RE = re.compile(r"^> \*\*(.+?):\*\*\s*(.+)$", re.MULTILINE)


def load_corpus(corpus_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(corpus_dir).glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        raw = path.read_text(encoding="utf-8")
        headings = list(re.finditer(r"^##?\s+(.+)$", raw, re.MULTILINE))
        if not headings:
            continue
        document_id = path.stem
        meta = {m.group(1).strip().lower().replace(" ", "_"): m.group(2).strip() for m in META_RE.finditer(raw)}
        # Planning/README Markdown is not evidence. A source identifier is
        # required before a file can enter the retrieval index.
        if not meta.get("source_id"):
            continue
        for idx, heading in enumerate(headings):
            start = heading.end()
            end = headings[idx + 1].start() if idx + 1 < len(headings) else len(raw)
            body = raw[start:end].strip()
            if heading.group(0).startswith("# "):
                section_id = "0"
            else:
                section_id = str(idx)
            source_id = meta.get("source_id", document_id).split()[0]
            chunk_id = f"{source_id}::{section_id}"
            title = heading.group(1).strip()
            chunks.append(Chunk(chunk_id, document_id, title, body, meta, related_ids=[]))
    for chunk in chunks:
        if chunk.chunk_id.endswith("::1"):
            parent = next((c for c in chunks if c.document_id == chunk.document_id and c.chunk_id.endswith("::0")), None)
            chunk.parent_id = parent.chunk_id if parent else None
    if not chunks:
        raise ValueError(f"No corpus Markdown files found in {corpus_dir}")
    return chunks

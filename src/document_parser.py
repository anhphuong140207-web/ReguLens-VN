"""Structure-aware parser for Vietnamese policy TXT documents.

All offsets are offsets into the original Python string. ``raw_text`` is an
exact slice; ``structured_text`` is display/evaluation text and may only add
spacing between recognized units.
"""

from __future__ import annotations

import re
from typing import Any

ARTICLE_RE = re.compile(r"(?<!\S)(Điều\s+(?P<number>\d+)\s*[.:)])", re.IGNORECASE)
CLAUSE_RE = re.compile(r"(?<!\S)(Khoản\s+(?P<number>\d+)\s*[.:)])", re.IGNORECASE)
POINT_RE = re.compile(r"(?<!\S)(Điểm\s+(?P<letter>[A-Za-zĐđ])\s*[.)])", re.IGNORECASE)
TAIL_RE = re.compile(
    r"(?im)^\s*(?P<marker>Phụ lục|Nơi nhận|Ghi chú|Cơ sở đối chiếu|Căn cứ đối chiếu|"
    r"Nguồn tham khảo|Nguồn đối chiếu|Trang\s+\d+|Footer)\b"
)


def _slice(text: str, start: int, end: int, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "type": kind,
        "start": start,
        "end": end,
        "raw_text": text[start:end],
        **extra,
    }


def _first_line(text: str) -> tuple[int, int, str] | None:
    match = re.search(r"[^\r\n]+", text)
    if not match:
        return None
    return match.start(), match.end(), match.group(0)


def _accepted_matches(text: str, pattern: re.Pattern[str]) -> list[re.Match[str]]:
    """Accept headings at line starts, or inline after clear punctuation."""
    accepted: list[re.Match[str]] = []
    for match in pattern.finditer(text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        before = text[line_start : match.start()]
        if not before.strip():
            accepted.append(match)
            continue
        previous_non_space = before.rstrip()[-1:] or ""
        if previous_non_space in ".;:)":
            accepted.append(match)
    return accepted


def _structured_article(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    markers = _accepted_matches(raw_text, CLAUSE_RE) + _accepted_matches(raw_text, POINT_RE)
    markers.sort(key=lambda match: match.start())
    if not markers:
        return raw_text, []
    parts: list[str] = []
    clauses: list[dict[str, Any]] = []
    boundaries = [0] + [match.start() for match in markers] + [len(raw_text)]
    for index, match in enumerate(markers):
        start = match.start()
        end = boundaries[index + 2]
        kind = "clause" if match.group(0).lstrip().lower().startswith("khoản") else "point"
        clauses.append(_slice(raw_text, start, end, kind, marker=match.group(0)))
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        parts.append(raw_text[start:end].strip())
    return "\n\n".join(part for part in parts if part), clauses


def parse_document(text: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("document text must be a string")
    articles = _accepted_matches(text, ARTICLE_RE)
    first_line = _first_line(text)
    title = None
    title_end = 0
    if first_line:
        line_start, line_end, line_text = first_line
        if not articles or line_start < articles[0].start():
            title = _slice(text, line_start, line_end, "title")
            title_end = line_end

    preamble_end = articles[0].start() if articles else len(text)
    preamble_start = title_end
    preamble = _slice(text, preamble_start, preamble_end, "preamble") if preamble_end > preamble_start else None

    tail_start = len(text)
    tail_match = None
    if articles:
        tail_match = TAIL_RE.search(text, articles[-1].end())
        if tail_match:
            tail_start = tail_match.start()

    parsed_articles: list[dict[str, Any]] = []
    for index, match in enumerate(articles):
        start = match.start()
        end = articles[index + 1].start() if index + 1 < len(articles) else tail_start
        raw_text = text[start:end]
        structured_text, clauses = _structured_article(raw_text)
        parsed_articles.append(
            _slice(
                text,
                start,
                end,
                "article",
                article_number=int(match.group("number")),
                marker=match.group(0),
                structured_text=structured_text,
                clauses=clauses,
            )
        )

    tail = None
    if tail_match:
        marker_lower = tail_match.group("marker").lower()
        if marker_lower.startswith("phụ lục"):
            tail_type = "appendix"
        elif any(marker_lower.startswith(prefix) for prefix in ("cơ sở", "căn cứ", "nguồn")):
            tail_type = "source_note"
        else:
            tail_type = "footer"
        tail = _slice(text, tail_start, len(text), tail_type, marker=tail_match.group("marker"))

    return {
        "title": title,
        "preamble": preamble,
        "articles": parsed_articles,
        "tail": tail,
        "has_article_structure": bool(parsed_articles),
        "raw_text": text,
    }


def article_units_for_analysis(text: str) -> list[str]:
    """Return only article units; unstructured documents remain one unit."""
    parsed = parse_document(text)
    if not parsed["articles"]:
        return [text]
    return [article["structured_text"] for article in parsed["articles"]]

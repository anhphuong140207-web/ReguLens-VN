"""Evidence assembly, optional LLM generation, and output validation."""
from __future__ import annotations

import json
import os
from typing import Any

from .prepare import Chunk


def expand_context(results: list[dict[str, Any]], chunks: list[Chunk], include_parent: bool = True) -> list[dict[str, Any]]:
    by_id = {c.chunk_id: c for c in chunks}
    output = list(results)
    present = {x["chunk_id"] for x in output}
    if include_parent:
        for item in results:
            parent_id = item.get("parent_id")
            if parent_id and parent_id not in present and parent_id in by_id:
                parent = by_id[parent_id]
                output.append({"chunk_id": parent.chunk_id, "title": parent.title, "text": parent.text, "score": 0.0, "source": parent.source, "parent_id": None})
                present.add(parent_id)
    return output


def empty_analysis(reason: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return {"status": "insufficient_evidence", "assessment": None, "citations": [], "missing_context": [reason], "next_questions": [], "evidence_ids": [x["chunk_id"] for x in evidence]}


def validate_analysis(value: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    allowed = {x["chunk_id"] for x in evidence}
    citations = value.get("citations", [])
    if not isinstance(citations, list):
        citations = []
    value["citations"] = [c for c in citations if isinstance(c, dict) and c.get("chunk_id") in allowed]
    value.setdefault("status", "review")
    value.setdefault("assessment", None)
    value.setdefault("missing_context", [])
    value.setdefault("next_questions", [])
    return value


def generate_review(selected_text: str, known_facts: dict[str, Any], evidence: list[dict[str, Any]]) -> dict[str, Any]:
    if not evidence:
        return empty_analysis("Không tìm thấy evidence trong corpus hiện tại.", evidence)
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL")
    if not api_key or not model:
        return {"status": "retrieval_only", "assessment": "Đã tìm thấy evidence; chưa cấu hình LLM để sinh nhận xét.", "citations": [{"chunk_id": x["chunk_id"], "quote": x["text"][:240]} for x in evidence[:3]], "missing_context": [], "next_questions": [], "evidence_ids": [x["chunk_id"] for x in evidence]}
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    schema = {"type": "object", "properties": {"status": {"type": "string"}, "assessment": {"type": ["string", "null"]}, "citations": {"type": "array"}, "missing_context": {"type": "array"}, "next_questions": {"type": "array"}}, "required": ["status", "assessment", "citations", "missing_context", "next_questions"], "additionalProperties": False}
    evidence_text = "\n\n".join(f"[{x['chunk_id']}] {x['text']}" for x in evidence)
    prompt = f"""Bạn là trợ lý rà soát chính sách lao động tiếng Việt. Chỉ dùng selected_text, facts và evidence dưới đây. Không tự thêm dữ kiện pháp lý. Nếu evidence không đủ, dùng status insufficient_evidence và nêu missing_context. Mỗi citation phải dùng đúng chunk_id và quote ngắn có trong evidence. Đây là công cụ nghiên cứu, không đưa lời khuyên pháp lý.\n\nselected_text: {selected_text}\nknown_facts: {json.dumps(known_facts, ensure_ascii=False)}\nevidence:\n{evidence_text}"""
    response = client.responses.create(model=model, input=prompt, text={"format": {"type": "json_schema", "name": "regulens_review", "schema": schema, "strict": True}})
    return validate_analysis(json.loads(response.output_text), evidence)


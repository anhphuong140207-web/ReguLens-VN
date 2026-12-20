"""Load, validate, split and tokenize Vietnamese multi-turn conversations.

The module intentionally keeps raw records separate from rendered/tokenized data.
It can run without Hugging Face dependencies for inspection and split validation.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DATASET_ID = "5CD-AI/Vietnamese-Multi-turn-Chat-Alpaca"
BASE_MODEL_ID = "unsloth/Llama-3.2-1B-Instruct-bnb-4bit"
SYSTEM_PROMPT = "Bạn là trợ lý AI hữu ích, trung thực và trả lời bằng tiếng Việt."
ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}


@dataclass
class DatasetConfig:
    source: str = DATASET_ID
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    max_seq_length: int = 2048
    seed: int = 42
    validation_ratio: float = 0.05
    test_ratio: float = 0.05
    system_prompt: str = SYSTEM_PROMPT


def _records_from_object(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in ("data", "train", "examples"):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if isinstance(x, dict)]
    raise ValueError("Dataset must be a list of records or an object containing a list")


def load_raw_records(source: str, raw_dir: str = "data/raw") -> tuple[list[dict[str, Any]], str]:
    """Load a local JSON/JSONL file or a HF dataset split, returning revision metadata."""
    path = Path(source)
    if path.exists():
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            records = _records_from_object(json.loads(path.read_text(encoding="utf-8")))
        return records, f"local:{path.resolve()}"

    try:
        from datasets import load_dataset  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise RuntimeError("Install datasets to download the Hugging Face source, or pass a local JSON file") from exc
    dataset = load_dataset(source, split="train")
    records = [dict(row) for row in dataset]
    revision = getattr(dataset.info, "version", None) or "main"
    return records, f"hf:{source}@{revision}"


def normalize_record(
    record: dict[str, Any], system_prompt: str = SYSTEM_PROMPT
) -> tuple[dict[str, Any] | None, str | None]:
    turns = record.get("conversations")
    if not isinstance(turns, list) or not turns:
        return None, "missing_or_empty_conversations"
    messages = [{"role": "system", "content": system_prompt}]
    for turn in turns:
        if not isinstance(turn, dict):
            return None, "turn_is_not_object"
        raw_role, value = turn.get("from"), turn.get("value")
        if raw_role not in ROLE_MAP:
            return None, f"unknown_role:{raw_role}"
        if not isinstance(value, str) or not value.strip():
            return None, "empty_turn"
        role = ROLE_MAP[raw_role]
        if role == "system" and len(messages) > 1:
            return None, "system_turn_after_conversation_start"
        messages.append({"role": role, "content": value})
    if not any(m["role"] == "user" for m in messages) or not any(m["role"] == "assistant" for m in messages):
        return None, "missing_user_or_assistant"
    return {"messages": messages}, None


def split_records(records: list[dict[str, Any]], cfg: DatasetConfig) -> dict[str, list[dict[str, Any]]]:
    indices = list(range(len(records)))
    random.Random(cfg.seed).shuffle(indices)
    n_test = max(1, round(len(indices) * cfg.test_ratio)) if len(indices) > 2 else 0
    n_val = max(1, round(len(indices) * cfg.validation_ratio)) if len(indices) > 2 else 0
    return {
        "test": [records[i] for i in indices[:n_test]],
        "validation": [records[i] for i in indices[n_test : n_test + n_val]],
        "train": [records[i] for i in indices[n_test + n_val :]],
    }


def prepare_dataset(cfg: DatasetConfig) -> dict[str, Any]:
    raw, revision = load_raw_records(cfg.source, cfg.raw_dir)
    Path(cfg.raw_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.processed_dir).mkdir(parents=True, exist_ok=True)
    raw_path = Path(cfg.raw_dir) / "vietnamese_multi_turn_chat_alpaca.json"
    if not raw_path.exists() and cfg.source.startswith(("http://", "https://")) is False and Path(cfg.source).exists():
        raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    normalized, rejected = [], Counter()
    for record in raw:
        item, reason = normalize_record(record, cfg.system_prompt)
        if item is None:
            rejected[reason or "unknown"] += 1
        else:
            normalized.append(item)
    splits = split_records(normalized, cfg)
    for name, rows in splits.items():
        (Path(cfg.processed_dir) / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8"
        )
    manifest = {
        "dataset": cfg.source,
        "revision": revision,
        "config": asdict(cfg),
        "raw_count": len(raw),
        "accepted_count": len(normalized),
        "rejected": dict(rejected),
        "splits": {k: len(v) for k, v in splits.items()},
        "roles": ["system", "user", "assistant"],
        "loss_scope": "all non-padding tokens; assistant-only masking is not enabled",
        "notes": "Split occurs before rendering/tokenization; all records are conversation-level.",
    }
    (Path(cfg.processed_dir) / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {"splits": splits, "manifest": manifest}


def tokenize_split(
    rows: Iterable[dict[str, Any]], tokenizer: Any, max_seq_length: int = 2048
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    output, stats = [], Counter()
    for row in rows:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        encoded = tokenizer(
            text, truncation=True, max_length=max_seq_length, padding="max_length", add_special_tokens=False
        )
        ids = encoded["input_ids"]
        stats["examples"] += 1
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) > max_seq_length:
            stats["truncated"] += 1
        pad_id = tokenizer.pad_token_id
        labels = [(-100 if pad_id is not None and token == pad_id else token) for token in ids]
        output.append({"input_ids": ids, "attention_mask": encoded["attention_mask"], "labels": labels, "text": text})
    return output, dict(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DATASET_ID)
    parser.add_argument("--processed-dir", default="data/processed")
    args = parser.parse_args()
    result = prepare_dataset(DatasetConfig(source=args.source, processed_dir=args.processed_dir))
    print(json.dumps(result["manifest"], ensure_ascii=False, indent=2))

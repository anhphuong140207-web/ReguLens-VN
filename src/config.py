"""Shared, lightweight application configuration."""
from __future__ import annotations

import json
import hashlib
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def load_config(path: str | Path = ROOT / "configs" / "default.json") -> dict[str, Any]:
    """Load the versioned config once per process."""
    config_path = Path(path)
    return json.loads(config_path.read_text(encoding="utf-8"))


def dense_model_name() -> str:
    return str(load_config().get("dense_model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))


def dense_device() -> str:
    """Return the requested dense-retrieval device, with an automatic default."""
    configured = os.getenv("REGULENS_DENSE_DEVICE") or load_config().get("dense_device", "auto")
    return str(configured).strip().lower() or "auto"


def dense_batch_size() -> int:
    """Keep embedding work bounded on small deployments while allowing tuning."""
    configured = os.getenv("REGULENS_DENSE_BATCH_SIZE") or load_config().get("dense_batch_size", 32)
    try:
        return max(1, min(256, int(configured)))
    except (TypeError, ValueError):
        return 32


def default_top_k() -> int:
    return max(1, int(load_config().get("top_k", 5)))


def file_fingerprint(path: str | Path) -> str:
    """Return a stable content fingerprint for cache invalidation."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

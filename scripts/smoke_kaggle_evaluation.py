"""Run one real upload pre-evaluation through Kaggle Model Proxy."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env.kaggle", override=False)
load_dotenv(ROOT / ".env", override=True)
os.environ["REGULENS_PRE_EVAL_PROVIDER"] = "kaggle"
os.environ["REGULENS_PRE_EVAL_FAST"] = "false"

from src.ingest import evaluate_chunk

evaluation, provider, errors = evaluate_chunk(
    "Người lao động làm việc đủ 12 tháng được nghỉ hằng năm theo quy định của pháp luật."
)
print(
    {
        "provider": provider,
        "classification": evaluation.get("classification"),
        "has_summary": bool(evaluation.get("summary")),
        "errors": errors,
    }
)
if provider != "kaggle" or errors:
    raise SystemExit(1)

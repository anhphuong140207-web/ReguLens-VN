"""Safety guard for the retired unsafe in-place index builder."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import dense_model_name

MODEL = dense_model_name()
QUERY = "Người lao động được làm thêm tối đa bao nhiêu giờ trong một ngày?"


def main() -> int:
    print("Refusing unsafe in-place RAG rebuild. Use:")
    print("  python scripts/build_corpus_snapshot.py --snapshot-id <snapshot_id>")
    print("  python scripts/build_retrieval_artifacts.py --snapshot-id <snapshot_id>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

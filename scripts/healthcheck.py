"""Validate local ReguLens dependencies and optionally probe Gemini."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv


def run_checks(require_gemini: bool = False) -> tuple[dict[str, object], bool]:
    checks: dict[str, object] = {
        "gemini_sdk": False,
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "gemini_model": os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
        "config": False,
        "legal_corpus": False,
    }
    healthy = True
    try:
        from google import genai  # noqa: F401

        checks["gemini_sdk"] = True
    except Exception as exc:
        checks["gemini_error"] = f"{type(exc).__name__}: {exc}"
        healthy = False

    try:
        from src.config import load_config

        load_config()
        checks["config"] = True
    except Exception as exc:
        checks["config_error"] = f"{type(exc).__name__}: {exc}"
        healthy = False

    try:
        from src.integrity import validate_active_index
        from src.legal_corpus import load_legal_corpus

        corpus = ROOT / "data" / "legal_corpus.jsonl"
        load_legal_corpus(corpus)
        validate_active_index(ROOT)
        checks["legal_corpus"] = True
    except Exception as exc:
        checks["legal_corpus_error"] = f"{type(exc).__name__}: {exc}"
        healthy = False

    if require_gemini and not checks["gemini_key_configured"]:
        checks["gemini_required_error"] = "GEMINI_API_KEY is not configured"
        healthy = False
    return checks, healthy


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description="Validate ReguLens runtime dependencies and data.")
    parser.add_argument("--require-gemini", action="store_true", help="Fail when GEMINI_API_KEY is missing.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()
    checks, healthy = run_checks(args.require_gemini)
    print(json.dumps(checks, ensure_ascii=False) if args.json else checks)
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())

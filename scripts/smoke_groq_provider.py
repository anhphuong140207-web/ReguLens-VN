"""Live smoke test for Groq only (no retrieval/RAG)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=False)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

from src.providers.groq_provider import GroqProvider

print(GroqProvider().generate("Chỉ trả lời: OK"))

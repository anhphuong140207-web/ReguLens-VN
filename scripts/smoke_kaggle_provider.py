"""Live smoke test for Kaggle Model Proxy only."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env.kaggle", override=False)
load_dotenv(ROOT / ".env", override=True)

from src.providers.kaggle_provider import KaggleProvider

provider = KaggleProvider(model=os.getenv("KAGGLE_MODEL") or os.getenv("LLM_DEFAULT"))
response = provider.generate('Return ONLY this JSON: {"ok": true}')
print(response)

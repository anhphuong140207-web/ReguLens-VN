"""Print a concise, repository-relative ReguLens memory status."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "docs" / "memory"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read(name: str) -> str:
    return (MEMORY / name).read_text(encoding="utf-8")


def git_status() -> str:
    try:
        return subprocess.run(
            ["git", "status", "--short"], cwd=ROOT, text=True, capture_output=True, check=False
        ).stdout.strip()
    except OSError:
        return "git unavailable"


def corpus_summary() -> str:
    path = ROOT / "data" / "legal_corpus.jsonl"
    if not path.exists():
        return "missing"
    total = approved = candidates = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        row = json.loads(line)
        if row.get("review_state") == "approved":
            approved += 1
        if str(row.get("snapshot_id", "")).startswith("candidate"):
            candidates += 1
    try:
        from src.integrity import require_eligible_corpus

        _, audit = require_eligible_corpus(path, ROOT)
        gate = f"full_gate_eligible={audit.eligible}"
    except Exception as exc:
        gate = f"full_gate=FAIL({type(exc).__name__})"
    return f"records={total} approved_field={approved} candidate_snapshot={candidates} {gate}"


def main() -> int:
    handoff = read("HANDOFF.md")
    tasks = read("TASKS.md")
    active = re.search(r"Active task:\s*`([^`]+)`", handoff)
    next_action = re.search(r"Exact next action:\s*(.+)", handoff)
    pending = re.findall(r"^##\s+([A-Z]+-\d+)\s+—", tasks, re.M)
    blocked = len(re.findall(r"^- Status: BLOCKED", tasks, re.M))
    index = ROOT / "data" / "index" / "active.json"
    index_text = index.read_text(encoding="utf-8") if index.exists() else "missing"
    print("ReguLens VN memory status")
    print(f"active_task={active.group(1) if active else 'unknown'}")
    print(f"task_ids={','.join(pending)} blocked={blocked}")
    print(f"corpus={corpus_summary()}")
    print(f"index_manifest={index_text.replace(chr(10), ' ')[:220]}")
    print(f"next_action={next_action.group(1).strip() if next_action else 'unknown'}")
    print(f"git_changes={'yes' if git_status() else 'no'}")
    print("memory_check=run python scripts/memory_check.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

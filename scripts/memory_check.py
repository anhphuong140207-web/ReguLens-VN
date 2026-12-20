"""Read-only structural checks for the ReguLens persistent project memory."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "docs" / "memory"
REQUIRED = [
    ROOT / "AGENTS.md",
    ROOT / "PLANS.md",
    MEMORY / "INDEX.md",
    MEMORY / "PROJECT_CONTEXT.md",
    MEMORY / "CURRENT_STATE.md",
    MEMORY / "ARCHITECTURE.md",
    MEMORY / "DATA_CONTRACT.md",
    MEMORY / "DATA_STATUS.md",
    MEMORY / "DECISIONS.md",
    MEMORY / "TASKS.md",
    MEMORY / "HANDOFF.md",
    MEMORY / "LESSONS_LEARNED.md",
    MEMORY / "RESEARCH.md",
    MEMORY / "BENCHMARKS.md",
    MEMORY / "ENVIRONMENT.md",
    MEMORY / "USER_PREFERENCES.md",
    MEMORY / "CHANGELOG.md",
]
TASK_RE = re.compile(r"^##\s+([A-Z]+-\d+)\s+—", re.M)
DECISION_RE = re.compile(r"^##\s+(ADR-\d+)\s+—", re.M)
SECRET_RE = re.compile(r"(?i)(api[_-]?key|password|access[_-]?token)\s*[:=]\s*['\"]?\S{12,}")


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    texts: dict[Path, str] = {}
    for path in REQUIRED:
        if not path.exists():
            errors.append(f"missing required file: {path.relative_to(ROOT)}")
        else:
            texts[path] = path.read_text(encoding="utf-8")
    task_text = texts.get(MEMORY / "TASKS.md", "")
    tasks = TASK_RE.findall(task_text)
    if len(tasks) != len(set(tasks)):
        errors.append("duplicate task IDs in TASKS.md")
    decisions = DECISION_RE.findall(texts.get(MEMORY / "DECISIONS.md", ""))
    if len(decisions) != len(set(decisions)):
        errors.append("duplicate decision IDs in DECISIONS.md")
    handoff = texts.get(MEMORY / "HANDOFF.md", "")
    active = re.findall(r"Active task:\s*`([^`]+)`", handoff)
    if not active or active[0] not in tasks:
        errors.append("HANDOFF active task does not resolve to TASKS.md")
    for path, content in texts.items():
        if SECRET_RE.search(content):
            errors.append(f"possible secret pattern in {path.relative_to(ROOT)}")
        for ref in re.findall(r"`((?:docs|data|src|scripts|eval|tests|configs)/[^`]+)`", content):
            if any(ch in ref for ch in "*<>"):
                continue
            candidate = ROOT / ref.replace("/", "\\")
            if not candidate.exists() and not ref.endswith(("/", ".md")):
                warnings.append(f"unresolved repository reference: {ref} ({path.relative_to(ROOT)})")
    required_headings = {
        MEMORY / "CURRENT_STATE.md": ["# Current state", "## Active task"],
        MEMORY / "HANDOFF.md": ["# Handoff", "Exact next action"],
        MEMORY / "TASKS.md": ["# Persistent task registry"],
        MEMORY / "DATA_CONTRACT.md": ["# Data contract"],
    }
    for path, headings in required_headings.items():
        content = texts.get(path, "")
        for heading in headings:
            if heading not in content:
                errors.append(f"missing heading/content marker {heading!r} in {path.relative_to(ROOT)}")
    for item in warnings:
        print(f"WARNING: {item}")
    for item in errors:
        print(f"ERROR: {item}")
    print(
        f"memory_files={len(texts)} tasks={len(tasks)} decisions={len(decisions)} warnings={len(warnings)} errors={len(errors)}"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

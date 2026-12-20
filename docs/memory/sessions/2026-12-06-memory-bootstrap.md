# Session: 2026-12-06 memory bootstrap

- Task: `MEM-001`.
- Initial state: no root `AGENTS.md` found; existing docs and source code were present; worktree had pre-existing OCR/requirements/manifest changes.
- Actions: inspected repository structure, Git state, architecture, schemas, tests, manifests, corpus/index metadata, and disk; created persistent memory files and utilities; did not run OCR, download models, approve candidates, mutate corpus, or rebuild index.
- Significant discoveries: 5,713 candidate-derived corpus records are marked approved/effective; candidate manifest says candidate-only; 41-entry extraction manifest is stale; queue empty; index reports 5,719 chunks and dense null; 1,104 missing URLs; possible mojibake.
- Decisions: repository-backed lightweight memory; candidate data remains quarantined until a separate authorized recovery task.
- Verification: `python scripts/memory_check.py` passed with `memory_files=17 tasks=7 decisions=2 warnings=0 errors=0`; `python scripts/memory_status.py` reported `records=5720 approved_field=5720 candidate_snapshot=5713` and index `chunk_count=5719`. Static fresh-session recovery review passed; no independent Codex session was available.
- Unresolved: DATA-001 through DATA-003; no clean production corpus/index.

# Persistent project memory index

This directory is the durable, selective memory for ReguLens VN. Actual code, manifests, tests, and reproducible command output take precedence over prose.

| File | Purpose | Read when | Update when | Related implementation |
|---|---|---|---|---|
| `PROJECT_CONTEXT.md` | Stable goals, scope, success definition | Starting a new project area | Scope or objectives change | `README.md`, `docs/REGULENS_PLAN_V2.md` |
| `CURRENT_STATE.md` | Compact verified snapshot | Every substantive task | Any meaningful state change | `src/`, `data/`, `data/index/` |
| `ARCHITECTURE.md` | Current/proposed/deprecated architecture | Changing components or data flow | Architecture changes | `app.py`, `src/`, `scripts/`, `eval/` |
| `DATA_CONTRACT.md` | Data invariants and promotion gates | Touching corpus, OCR, review, index | Schema or safety rule changes | `scripts/validate_legal_json.py`, `src/legal_corpus.py` |
| `DATA_STATUS.md` | Verified inventory and incident | Touching data or manifests | After inventory/validation | `data/`, `scripts/sync_survey_manifests.py` |
| `DECISIONS.md` | Append-only architectural decisions | Making or revisiting a significant choice | Every significant decision | `src/`, `scripts/`, `configs/` |
| `TASKS.md` | Persistent task registry | Beginning/ending substantive work | Task progress or verification | All task files |
| `HANDOFF.md` | Exact continuation state | Every new/continued session | At checkpoints and end of work | Current task files |
| `LESSONS_LEARNED.md` | Incidents, causes, prevention | Debugging similar failures | After confirmed failure/fix | Tests and scripts |
| `RESEARCH.md` | Papers, hypotheses, reproduction status | Research/design work | New sourced research or reproduction | `eval/`, `src/retrieval.py` |
| `BENCHMARKS.md` | Measured and planned evaluation | Benchmark work | Only with actual configs/results | `eval/`, `data/eval/` |
| `ENVIRONMENT.md` | Runtime, disk, commands, secrets policy | Setup, deployment, performance work | Environment changes | `requirements*.txt`, `configs/` |
| `USER_PREFERENCES.md` | Explicit durable user preferences | Planning priorities | User changes preferences | Project-wide |
| `CHANGELOG.md` | Meaningful memory/project changes | Auditing history | Meaningful changes | All memory files |
| `sessions/` | Substantial session checkpoints | Recovering historical work | Substantial work only | Session-specific |
| `archive/` | Superseded memory with references | Historical audit | When consolidating | Archived records |

Run `python scripts/memory_check.py` for structural checks and `python scripts/memory_status.py` for a concise status report.

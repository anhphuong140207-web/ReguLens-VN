# Project context

## Evidence status

- `VERIFIED`: repository inspection on 2026-12-06, branch `data`.
- `REPORTED`: prior audit statements are preserved separately where not rechecked.

## Identity and objectives

ReguLens VN is a Vietnamese legal-intelligence research/demo system for evidence-grounded review of employment policies. Primary objectives are retrieval accuracy, legal correctness, citation reliability, temporal validity, low latency, computational efficiency, reproducibility, and comparison with relevant research methods.

## Users and domain

Target users are people reviewing Vietnamese employment policies. The domain is Vietnamese labour law and related social insurance, penalties, wages, tax, retirement, and foreign-worker material when explicitly in scope. The system is not legal advice.

## Functional requirements

- Retrieve eligible legal clauses with provenance.
- Expand context where configured.
- Produce retrieval-only or optional LLM analysis.
- Validate structured analysis and exact citations.
- Expose uncertainty/no-evidence results.
- Preserve current and historical legal status separately.

## Non-functional requirements

Reproducible snapshots, auditable source hashes and locators, low-overhead BM25 default, optional dense/hybrid retrieval, safe failure, portable Windows operation, and no secrets in Git.

## Scope and exclusions

Current implementation is a Streamlit RAG application. GraphRAG, knowledge-graph construction, and reranking are research directions, not verified current capabilities. Raw legal text, OCR outputs, model weights, embeddings, and large logs do not belong in this memory directory.

## Success definition

Success requires a verified corpus and index snapshot, eligible exact citations, temporal filtering, explicit abstention for unsupported questions, frozen evaluation data, reproducible commands, and disclosed performance/cost measurements.

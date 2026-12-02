# Legal clause candidates

`legal_clause_candidates.jsonl` contains article/clause/point candidates extracted
from the locally restored UTF-8 text files. Every record is marked
`needs_human_verification` and `candidate_only`; none is part of the approved
legal index yet.

Use `source_pdf`, `locator`, and `raw_text` to compare each record with the
official PDF in `data/survey/sources`. After a record is confirmed, it may be
copied into `data/legal_corpus.jsonl` with the required approval metadata.

Generated records: 5,713
Structured source files: 9

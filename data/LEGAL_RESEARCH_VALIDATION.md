# ReguLens VN — Vietnamese Labour Law Research Validation

**Review date:** 2026-10-06  
**Reference date for the next snapshot:** 2026-10-05  
**Input reviewed:** `docs/reference/ReGuLens_Survey_luat_va_nghi_dinh_lao_dong.pdf`  
**Conclusion:** The survey is a strong scope and provenance plan, but it is not itself an approved legal corpus. It should become the registry and review checklist for article-level extraction.

## 1. Validation status

The statuses below refer to source metadata found on the official Government legal portal. They do not mean that every article has already been extracted, checked against amendments, or approved for current-law generation.

| Domain | Primary/current source candidate | Official metadata validation | Corpus recommendation |
|---|---|---|---|
| Labour code | 45/2019/QH14 | Verified: issued 2019-11-20; effective 2021-01-01 | Preserve as provenance; use consolidated text for current reading |
| Consolidated labour code | 18/VBHN-VPQH | Verified: issued 2026-02-12 | Core current-reference layer; retain links to underlying instruments |
| Labour relations and working conditions | 145/2020/NĐ-CP | Verified: issued 2020-12-14; effective 2021-02-01 | Core; extract only scoped articles first |
| Minimum wage | 293/2025/NĐ-CP | Verified: issued 2025-11-10; effective 2026-01-01 | Add if salary review is in scope |
| Employment and unemployment insurance | 74/2025/QH15 | Verified: effective 2026-01-01 | Extended; add with its implementation decrees |
| Social insurance | 41/2024/QH15 | Verified: effective 2025-07-01 | Extended-high; link implementing instruments and transitional rules |
| Occupational safety and health | 84/2015/QH13 | Verified: effective 2016-07-01 | Extended-high; detailed technical requirements may require circulars/standards |
| Trade unions | 50/2024/QH15 | Verified: effective 2025-07-01 | Extended; use for collective representation and union obligations |
| Foreign workers in Vietnam | 219/2025/NĐ-CP | Verified: issued/effective 2025-08-07 | Extended-high only if the user’s policy covers foreign workers |
| Retirement age | 135/2020/NĐ-CP | Verified: issued 2020-11-18; effective 2021-01-01 | Extended; preserve year-dependent age schedule |
| Administrative penalties | 283/2026/NĐ-CP | Verified: issued 2026-07-15; effective 2026-09-10 | Separate enforcement corpus; do not mix with obligation evidence |
| Vietnamese workers overseas | 69/2020/QH14 + 112/2021/NĐ-CP | 69/2020/QH14 verified; 112 needs amendment-chain review | Specialized; include Decree 372/2025/NĐ-CP for the 2026 snapshot |

## 2. Official sources checked

- [45/2019/QH14 — Bộ luật Lao động](https://vanban.chinhphu.vn/?classid=1&docid=198540&pageid=27160)
- [18/VBHN-VPQH — consolidated Labour Code](https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160)
- [145/2020/NĐ-CP — working conditions and labour relations](https://vanban.chinhphu.vn/?classid=1&docid=201967&pageid=27160)
- [293/2025/NĐ-CP — minimum wage](https://vanban.chinhphu.vn/?docid=215832&pageid=27160)
- [74/2025/QH15 — Employment Law](https://vanban.chinhphu.vn/?classid=1&docid=214560&pageid=27160)
- [41/2024/QH15 — Social Insurance Law](https://vanban.chinhphu.vn/?classid=1&docid=211199&orggroupid=1&pageid=27160)
- [84/2015/QH13 — Occupational Safety and Health Law](https://vanban.chinhphu.vn/?classid=1&docid=180606&pageid=27160)
- [50/2024/QH15 — Trade Union Law](https://vanban.chinhphu.vn/?docid=212478&pageid=27160)
- [219/2025/NĐ-CP — foreign workers](https://vanban.chinhphu.vn/?docid=214840&pageid=27160)
- [135/2020/NĐ-CP — retirement age](https://vanban.chinhphu.vn/%3Fpageid%3D27160%26docid%3D201650)
- [283/2026/NĐ-CP — administrative penalties](https://vanban.chinhphu.vn/?docid=218871&pageid=27160&typegroupid=4)
- [69/2020/QH14 — Vietnamese workers overseas](https://vanban.chinhphu.vn/?docid=202610&pageid=27160)
- [372/2025/NĐ-CP — amendment to Decree 112/2021/NĐ-CP](https://vanban.chinhphu.vn/?classid=1&docid=216433&pageid=27160)

## 3. Expanded labour-law domain map

ReguLens should treat these as separate topic families with explicit scope labels:

1. Employment contract and trial employment
2. Recruitment, employment services, and unemployment insurance
3. Wages, minimum wages, allowances, payroll evidence
4. Working time, rest time, overtime, public holidays, annual leave
5. Labour discipline, internal labour rules, material responsibility
6. Contract termination, severance, redundancy, dispute resolution
7. Female workers, maternity, young workers, older workers
8. Foreign workers in Vietnam and work permits
9. Social insurance, sickness, maternity, retirement, survivorship
10. Occupational safety, occupational disease, workplace accidents
11. Trade unions, employee representative organizations, dialogue, collective bargaining, strikes
12. Vietnamese workers working overseas under contract
13. Administrative enforcement and penalties
14. Historical and transitional law, explicitly separated from current law

The first MVP should still index only domains 1 and 4, with domain 3 optional. Expanding all domains before establishing article-level review and evaluation would reduce auditability.

## 4. Data quality findings in the survey

### Strengths

- It distinguishes Core, Extended, and Specialized material.
- It proposes the right provenance fields: effective date, legal status, source URL, hash, parent/related IDs, review state, and snapshot ID.
- It explicitly warns that a file download does not prove that a document is currently effective.
- It recognizes that consolidated texts, amendments, repeals, and historical documents must not be mixed without legal-status metadata.

### Gaps to fix

- The survey summarizes documents but does not provide article-level extracted text.
- Several entries need direct official PDF links, SHA-256 hashes, amendment links, and verification records.
- The overseas-worker chain must include Decree 372/2025/NĐ-CP when evaluating a 2026 snapshot.
- Circulars, technical regulations, and specialized instruments are intentionally excluded; the UI must disclose that this creates coverage limits.
- Penalty provisions should be a separate evidence type. A penalty rule is not the same as a general labour obligation.
- Current consolidated text and historical source text require separate retrieval policies.

## 5. Approval gate before indexing

A source may move from `candidate` to `approved` only when all checks are complete:

- exact document number and title confirmed;
- issuing authority confirmed;
- official HTML/PDF URL stored;
- downloaded source hash stored;
- issue and effective dates confirmed;
- amendment, replacement, repeal, and transition chain checked;
- relevant article/paragraph/point locator recorded;
- text transcribed without silent normalization;
- reviewer and verification date recorded;
- source assigned to a snapshot and topic family;
- at least one retrieval query and citation audit case created.

## 6. Recommended next snapshot

Create `corpus_2026-10-06_core_v1` containing:

- 18/VBHN-VPQH as the current reading reference;
- 45/2019/QH14 as provenance and original-law reference;
- 145/2020/NĐ-CP for detailed labour relations;
- 293/2025/NĐ-CP only if salary questions are included;
- manually reviewed article-level chunks for trial employment, overtime, and annual leave;
- a qrels file with at least 30 development cases and a separate test set;
- explicit no-answer cases where the selected corpus cannot support a conclusion.

## 7. Quality target

Do not label the corpus “perfect” based on the number of documents. A defensible quality target is:

- 100% of indexed chunks have valid source IDs and locators;
- 100% of citations resolve to stored chunks;
- 100% of current-law answers filter out `repealed`, `replaced`, and `unknown` sources;
- all reported retrieval metrics are computed on a frozen, separately labeled test set;
- unsupported questions produce an explicit insufficient-evidence result;
- every corpus change creates a new snapshot and an append-only log entry.


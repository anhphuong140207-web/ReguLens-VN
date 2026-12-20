# Security Policy / Chính sách Bảo mật

## Supported Versions / Phiên bản được hỗ trợ

| Version | Supported |
| --- | --- |
| `0.2.x` (`data` / `main`) | Yes |

## Secret & Credential Handling / Quản lý khóa bí mật

- **Never** commit `.env`, `.env.*` (other than `.env.example`), API keys (Groq, Gemini, Kaggle), or OAuth tokens.
- All runtime credentials are loaded strictly from environment variables via `python-dotenv` (`src/providers/llm_router.py`, `src/analysis.py`, `app.py`).
- Pre-push secret hygiene is enforced via `.gitignore` and automated regex scanning (`gsk_`, `AIza`, `sk-`, `ghp_`).

## Legal & Data Governance Safety / An toàn dữ liệu pháp lý

- Official source PDFs are immutable source artifacts.
- Production corpus/index loading fails closed (`src/integrity.py`) when mandatory provenance (`source_url`, `source_pdf_sha256`, `source_page`, UTF-8 integrity, approved human review state) is missing.
- Unverified research benchmark corpora are explicitly isolated from production gates.

## Reporting a Vulnerability / Báo cáo lỗ hổng

If you discover a security vulnerability, leaked credential, or data-integrity bypass, please report it privately to the repository maintainer via GitHub Security Advisories or email (`anhphuong140207@gmail.com`) rather than opening a public issue.

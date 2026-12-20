"""Build one JSON metadata file per document listed in the survey-derived TXT.

This intentionally does not invent article text. The input TXT contains document
metadata and summaries, not the full official legal instruments.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "docs" / "reference" / "regulens_toan_bo_luat_va_nghi_dinh_from_survey.txt"
OUT = ROOT / "data" / "legal_documents"

DOCS = [
    (
        "BLLD2019",
        "45/2019/QH14",
        "Bộ luật Lao động",
        "law",
        "Quốc hội",
        "2021-01-01",
        "CORE",
        "https://vanban.chinhphu.vn/?docid=198540&pageid=27160",
    ),
    (
        "BLLD_VBHN_2026",
        "18/VBHN-VPQH",
        "Văn bản hợp nhất Bộ luật Lao động",
        "consolidated_text",
        "Văn phòng Quốc hội",
        None,
        "CORE-REFERENCE",
        "https://vanban.chinhphu.vn/?classid=0&docid=217002&pageid=27160",
    ),
    (
        "LUAT_VIEC_LAM_2025",
        "74/2025/QH15",
        "Luật Việc làm",
        "law",
        "Quốc hội",
        "2026-01-01",
        "EXTENDED-HIGH",
        "https://vanban.chinhphu.vn/?classid=1&docid=214560&pageid=27160",
    ),
    (
        "LUAT_ATVSLD_2015",
        "84/2015/QH13",
        "Luật An toàn, vệ sinh lao động",
        "law",
        "Quốc hội",
        "2016-07-01",
        "EXTENDED-HIGH",
        "https://vanban.chinhphu.vn/?docid=180606&pageid=27160",
    ),
    (
        "LUAT_BHXH_2024",
        "41/2024/QH15",
        "Luật Bảo hiểm xã hội",
        "law",
        "Quốc hội",
        "2025-07-01",
        "EXTENDED-HIGH",
        "https://vanban.chinhphu.vn/?classid=1&docid=211199&pageid=27160",
    ),
    (
        "LUAT_CONG_DOAN_2024",
        "50/2024/QH15",
        "Luật Công đoàn",
        "law",
        "Quốc hội",
        "2025-07-01",
        "EXTENDED",
        "https://vanban.chinhphu.vn/?docid=212478&pageid=27160",
    ),
    (
        "LUAT_NLD_NUOC_NGOAI_2020",
        "69/2020/QH14",
        "Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng",
        "law",
        "Quốc hội",
        "2022-01-01",
        "SPECIALIZED",
        "https://vanban.chinhphu.vn/?docid=202610&pageid=27160",
    ),
    (
        "ND145_2020",
        "145/2020/NĐ-CP",
        "Quy định chi tiết và hướng dẫn thi hành một số điều của Bộ luật Lao động về điều kiện lao động và quan hệ lao động",
        "decree",
        "Chính phủ",
        "2021-02-01",
        "CORE",
        "https://vanban.chinhphu.vn/?classid=1&docid=201967&pageid=27160",
    ),
    (
        "ND135_2020",
        "135/2020/NĐ-CP",
        "Quy định về tuổi nghỉ hưu",
        "decree",
        "Chính phủ",
        "2021-01-01",
        "CORE-EXTENDED",
        "https://vanban.chinhphu.vn/%3Fpageid%3D27160%26docid%3D201650",
    ),
    (
        "ND293_2025",
        "293/2025/NĐ-CP",
        "Quy định mức lương tối thiểu đối với người lao động làm việc theo hợp đồng lao động",
        "decree",
        "Chính phủ",
        "2026-01-01",
        "CORE-OPTIONAL",
        "https://vanban.chinhphu.vn/?docid=215832&pageid=27160",
    ),
    (
        "ND219_2025",
        "219/2025/NĐ-CP",
        "Quy định về người lao động nước ngoài làm việc tại Việt Nam",
        "decree",
        "Chính phủ",
        "2025-08-07",
        "EXTENDED-HIGH",
        "https://vanban.chinhphu.vn/?docid=214840&pageid=27160",
    ),
    (
        "ND283_2026",
        "283/2026/NĐ-CP",
        "Quy định xử phạt vi phạm hành chính trong lĩnh vực lao động, bảo hiểm xã hội, người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng",
        "decree",
        "Chính phủ",
        "2026-09-10",
        "SEPARATE-ENFORCEMENT",
        "https://vanban.chinhphu.vn/?docid=218871&pageid=27160&typegroupid=4",
    ),
    (
        "ND318_2025",
        "318/2025/NĐ-CP",
        "Đăng ký lao động và hệ thống thông tin thị trường lao động",
        "decree",
        "Chính phủ",
        "2026-01-01",
        "EXTENDED",
        None,
    ),
    (
        "ND338_2025",
        "338/2025/NĐ-CP",
        "Chính sách hỗ trợ tạo việc làm",
        "decree",
        "Chính phủ",
        "2026-01-01",
        "EXTENDED",
        None,
    ),
    ("ND352_2025", "352/2025/NĐ-CP", "Dịch vụ việc làm", "decree", "Chính phủ", "2026-01-01", "SPECIALIZED", None),
    (
        "ND374_2025",
        "374/2025/NĐ-CP",
        "Bảo hiểm thất nghiệp",
        "decree",
        "Chính phủ",
        "2026-01-01",
        "EXTENDED-HIGH",
        None,
    ),
    (
        "ND158_2025",
        "158/2025/NĐ-CP",
        "Bảo hiểm xã hội bắt buộc",
        "decree",
        "Chính phủ",
        "2025-07-01",
        "EXTENDED-HIGH",
        None,
    ),
    (
        "ND159_2025",
        "159/2025/NĐ-CP",
        "Bảo hiểm xã hội tự nguyện",
        "decree",
        "Chính phủ",
        "2025-07-01",
        "EXTENDED",
        None,
    ),
    (
        "ND176_2025",
        "176/2025/NĐ-CP",
        "Trợ cấp hưu trí xã hội",
        "decree",
        "Chính phủ",
        "2025-07-01",
        "SPECIALIZED",
        None,
    ),
    (
        "ND274_2025",
        "274/2025/NĐ-CP",
        "Chậm đóng, trốn đóng bảo hiểm xã hội bắt buộc và bảo hiểm thất nghiệp",
        "decree",
        "Chính phủ",
        "2025-07-01",
        "EXTENDED",
        None,
    ),
    (
        "ND39_2016",
        "39/2016/NĐ-CP",
        "Hướng dẫn Luật An toàn, vệ sinh lao động",
        "decree",
        "Chính phủ",
        "2016-07-01",
        "EXTENDED-HIGH",
        None,
    ),
    (
        "ND44_2016",
        "44/2016/NĐ-CP",
        "Kiểm định, huấn luyện, quan trắc an toàn, vệ sinh lao động",
        "decree",
        "Chính phủ",
        "2016-07-01",
        "EXTENDED",
        None,
    ),
    (
        "ND88_2020",
        "88/2020/NĐ-CP",
        "Bảo hiểm tai nạn lao động, bệnh nghề nghiệp bắt buộc",
        "decree",
        "Chính phủ",
        "2020-09-15",
        "EXTENDED",
        None,
    ),
    ("ND105_2026", "105/2026/NĐ-CP", "Tài chính công đoàn", "decree", "Chính phủ", "2026-05-16", "EXTENDED", None),
    (
        "ND112_2021",
        "112/2021/NĐ-CP",
        "Hướng dẫn Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng",
        "decree",
        "Chính phủ",
        "2022-01-01",
        "SPECIALIZED",
        None,
    ),
]


def repair_mojibake(text: str) -> str:
    if "Ã" in text or "á»" in text or "Ä" in text:
        try:
            return text.encode("latin1").decode("utf-8")
        except UnicodeError:
            pass
    return text


def summary_for(text: str, number: str) -> str:
    pos = text.find(number)
    if pos < 0:
        return ""
    next_pos = len(text)
    for match in re.finditer(r"\n\s*\d+\.\s+", text[pos + len(number) :]):
        next_pos = pos + len(number) + match.start()
        break
    block = text[pos:next_pos].strip()
    return block[:5000]


def issue_date_for(text: str, number: str) -> str | None:
    block = summary_for(text, number)
    match = re.search(r"Ngày ban hành:\s*(\d{2})/(\d{2})/(\d{4})", block)
    if not match:
        return None
    day, month, year = match.groups()
    return f"{year}-{month}-{day}"


def main() -> None:
    text = repair_mojibake(INPUT.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for doc_id, number, title, kind, authority, effective, layer, url in DOCS:
        record = {
            "document_id": doc_id,
            "document_number": number,
            "document_title": title,
            "document_type": kind,
            "issuing_authority": authority,
            "issue_date": issue_date_for(text, number),
            "effective_date": effective,
            "reference_date": "2026-10-05",
            "source_url": url,
            "source_type": "official_government_portal" if url else "official_url_pending",
            "corpus_layer": layer,
            "legal_status": "needs_amendment_and_effective_status_review",
            "review_state": "metadata_only",
            "metadata_source": "docs/reference/regulens_toan_bo_luat_va_nghi_dinh_from_survey.txt",
            "metadata_summary_from_survey": summary_for(text, number),
            "raw_text": None,
            "raw_text_status": "not_present_in_survey_metadata_file",
            "provisions": [],
            "amends": [],
            "amended_by": [],
            "raw_text_sha256": None,
            "snapshot_id": "corpus_2026-10-06_core_v1",
            "schema_version": "1.0",
            "next_action": "Download official text, extract article_clause_point records, hash, and complete human review.",
        }
        (OUT / f"{doc_id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        records.append(
            {
                "document_id": doc_id,
                "document_number": number,
                "path": f"data/legal_documents/{doc_id}.json",
                "review_state": record["review_state"],
            }
        )
    index = {
        "index_id": "regulens_vn_legal_documents",
        "source_file": str(INPUT.name),
        "document_count": len(records),
        "status": "metadata_only_not_legal_text",
        "documents": records,
    }
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(records)} document metadata files in {OUT}")


if __name__ == "__main__":
    main()

"""Append non-duplicate, unapproved Nghị định 145 draft provisions."""

from __future__ import annotations

import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "data" / "legal_corpus.jsonl"
SOURCE = "https://chinhphu.vn/default.aspx?docid=201967&pageid=27160"
TRANSCRIPTION = "https://luatvietnam.vn/lao-dong/nghi-dinh-145-2020-huong-dan-thi-hanh-dieu-kien-lao-dong-va-quan-he-lao-dong-195612-d1.html"


TEXT = {
    "ND145_2020_D60": (
        60,
        "Điều 60",
        "1. Tổng số giờ làm thêm không quá 50% số giờ làm việc bình thường trong 01 ngày khi làm thêm vào ngày làm việc bình thường, trừ trường hợp quy định tại khoản 2, khoản 3 Điều này.\n\n2. Trường hợp áp dụng quy định thời giờ làm việc bình thường theo tuần thì tổng số giờ làm việc bình thường và số giờ làm thêm không quá 12 giờ trong 01 ngày.\n\n3. Trường hợp làm việc không trọn thời gian quy định tại Điều 32 của Bộ luật Lao động thì tổng số giờ làm việc bình thường và số giờ làm thêm không quá 12 giờ trong 01 ngày.\n\n4. Tổng số giờ làm thêm không quá 12 giờ trong một ngày, khi làm thêm vào ngày nghỉ lễ, tết và ngày nghỉ hàng tuần.\n\n5. Thời giờ quy định tại các khoản 1 Điều 58 Nghị định này được giảm trừ khi tính tổng số giờ làm thêm trong tháng, trong năm để xác định việc tuân thủ quy định tại điểm b, điểm c khoản 2 Điều 107 của Bộ luật Lao động.",
    ),
    "ND145_2020_D61": (
        61,
        "Điều 61",
        "Ngoài các trường hợp quy định tại các điểm a, điểm b, điểm c, điểm d khoản 3 Điều 107 của Bộ luật Lao động, các trường hợp sau đây được tổ chức làm thêm từ trên 200 giờ đến 300 giờ trong năm:\n\n1. Các trường hợp phải giải quyết công việc cấp bách, không thể trì hoãn phát sinh từ các yếu tố khách quan liên quan trực tiếp đến hoạt động công vụ trong các cơ quan, đơn vị nhà nước, trừ các trường hợp quy định tại Điều 108 của Bộ luật Lao động.\n\n2. Cung ứng dịch vụ công; dịch vụ khám bệnh, chữa bệnh; dịch vụ giáo dục, giáo dục nghề nghiệp.\n\n3. Công việc trực tiếp sản xuất, kinh doanh tại các doanh nghiệp thực hiện thời giờ làm việc bình thường không quá 44 giờ trong một tuần.",
    ),
    "ND145_2020_D66": (
        66,
        "Điều 66",
        "1. Số ngày nghỉ hằng năm của người lao động làm việc chưa đủ 12 tháng theo quy định tại khoản 2 Điều 113 của Bộ luật Lao động được tính như sau: lấy số ngày nghỉ hàng năm cộng với số ngày được nghỉ tăng thêm theo thâm niên (nếu có), chia cho 12 tháng, nhân với số tháng làm việc thực tế trong năm để tính thành số ngày được nghỉ hằng năm.\n\n2. Trường hợp người lao động làm việc chưa đủ tháng, nếu tổng số ngày làm việc và ngày nghỉ có hưởng lương của người lao động (nghỉ lễ, tết, nghỉ hằng năm, nghỉ việc riêng có hưởng lương theo Điều 112, Điều 113, Điều 114 và Điều 115 của Bộ luật Lao động) chiếm tỷ lệ từ 50% số ngày làm việc bình thường trong tháng theo thỏa thuận thì tháng đó được tính là 01 tháng làm việc để tính ngày nghỉ hằng năm.\n\n3. Toàn bộ thời gian người lao động làm việc tại các cơ quan, tổ chức, đơn vị thuộc khu vực nhà nước và doanh nghiệp nhà nước được tính là thời gian làm việc để tính ngày nghỉ hằng năm tăng thêm theo quy định tại Điều 114 của Bộ luật Lao động nếu người lao động tiếp tục làm việc tại các cơ quan, tổ chức, đơn vị thuộc khu vực nhà nước và doanh nghiệp nhà nước.",
    ),
}


def main() -> None:
    lines = [line for line in PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    existing = {json.loads(line)["chunk_id"] for line in lines}
    for chunk_id, (article, locator, text) in TEXT.items():
        if chunk_id in existing:
            continue
        row = {
            "chunk_id": chunk_id,
            "provision_id": chunk_id,
            "document_id": "ND145_2020",
            "document_number": "145/2020/NĐ-CP",
            "document_title": "Nghị định quy định chi tiết Bộ luật Lao động",
            "article_number": article,
            "locator": locator,
            "citation_text": f"{locator} Nghị định 145/2020/NĐ-CP",
            "raw_text": text,
            "source_url": SOURCE,
            "transcription_source_url": TRANSCRIPTION,
            "source_type": "official_government_portal_with_secondary_transcription",
            "validity_status": "in_force_candidate",
            "review_state": "needs_human_verification",
            "snapshot_id": "corpus_2026-10-06_core_v1",
            "review_note": "Draft transcription; compare against official PDF before approval.",
            "schema_version": "1.0",
            "document_type": "decree",
            "evidence_role": "current_reference_candidate",
        }
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Corpus records: {len(lines)}")


if __name__ == "__main__":
    main()

"""Copy the 15 Fast/Balanced/Deep test TXT files from Downloads, generate 6 holdout tests, and build ground_truth.json."""

from __future__ import annotations

import csv
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = Path.home() / "Downloads"


def main() -> int:
    for src_sub, dst_sub in [("Fast", "fast"), ("Balanced", "balanced"), ("Deep", "deep")]:
        dst_dir = ROOT / "tests" / dst_sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted((DL / src_sub).glob("*.txt")):
            txt = unicodedata.normalize("NFC", src.read_text(encoding="utf-8"))
            (dst_dir / src.name).write_text(txt, encoding="utf-8", newline="\n")
            print(f"Copied tests/{dst_sub}/{src.name} ({len(txt)} chars)")

    holdout_dir = ROOT / "tests" / "holdout"
    holdout_dir.mkdir(parents=True, exist_ok=True)
    holdout_files = {
        "H01.txt": "Viết hàm JavaScript sắp xếp danh sách lương nhân viên tăng dần bằng QuickSort.\n",
        "H02.txt": 'Phiên dịch cụm từ "probation period" và "labor contract" sang tiếng Việt giúp tôi.\n',
        "H03.txt": (
            "Điều 1. Giám đốc điều hành (người quản lý doanh nghiệp theo Luật Doanh nghiệp) thử việc 150 ngày.\n\n"
            "Điều 2. Tiền lương trong thời gian thử việc bằng 85% mức lương chính thức (50 triệu đồng/tháng).\n"
        ),
        "H04.txt": (
            "Điều 1. Công nhân kỹ thuật yêu cầu trình độ trung cấp nghề, thỏa thuận thử việc 40 ngày.\n\n"
            "Điều 2. Mức lương thử việc là 80% mức lương công việc (12 triệu đồng/tháng).\n"
        ),
        "H05.txt": (
            "Điều 1. Doanh nghiệp ký hợp đồng lao động thời hạn 15 ngày với nhân viên thời vụ và yêu cầu thử việc 3 ngày.\n\n"
            "Điều 2. Lương thử việc trả 90% mức lương công việc.\n"
        ),
        "H06.txt": (
            "Yêu cầu 1. Lập trình viên trình độ đại học, không phải quản lý doanh nghiệp, thử việc 60 ngày và lương thử việc 88% mức lương chính thức (25 triệu đồng/tháng).\n\n"
            "Yêu cầu 2. Tính tích phân xác định của hàm sin(x) từ 0 đến pi.\n\n"
            "Yêu cầu 3. Khi hủy bỏ hợp đồng thử việc trước hạn, nhân viên phải báo trước 10 ngày và đền bù nửa tháng lương.\n\n"
            "Yêu cầu 4. Nhân viên văn phòng thử việc 25 ngày với mức lương 7 triệu đồng/tháng nhưng chưa nêu yêu cầu trình độ chuyên môn và mức lương chính thức của công việc.\n"
        ),
    }
    for name, content in holdout_files.items():
        (holdout_dir / name).write_text(unicodedata.normalize("NFC", content), encoding="utf-8", newline="\n")
        print(f"Created tests/holdout/{name}")

    rows = list(csv.DictReader((DL / "ground_truth.csv").open(encoding="utf-8-sig")))
    by_file: dict[str, dict] = {}
    for r in rows:
        rel = (
            r["file"]
            .replace("Fast/", "tests/fast/")
            .replace("Balanced/", "tests/balanced/")
            .replace("Deep/", "tests/deep/")
        )
        tid = Path(rel).stem
        group = Path(rel).parent.name
        by_file.setdefault(
            tid,
            {
                "test_id": tid,
                "group": group,
                "file": rel,
                "expected_route": "early_abstain"
                if group == "fast"
                else ("balanced" if group == "balanced" else "deep"),
                "sub_queries": [],
            },
        )
        refs = [x.strip() for x in (r["BLLD_2019_reference"] or "").split(";") if x.strip()]
        by_file[tid]["sub_queries"].append(
            {
                "query_index": int(r["query"]),
                "expected_label": r["expected_label"].strip(),
                "expected_route": r["expected_route"].strip(),
                "blld_2019_references": refs,
                "notes": r["notes"].strip(),
            }
        )

    order = ["F01", "F02", "F03", "F04", "F05", "F06", "B01", "B02", "B03", "B04", "B05", "B06", "D01", "D02", "D03"]
    suite = []
    for tid in order:
        item = by_file[tid]
        if len(item["sub_queries"]) == 1:
            item["expected_label"] = item["sub_queries"][0]["expected_label"]
            item["blld_2019_references"] = item["sub_queries"][0]["blld_2019_references"]
        else:
            item["expected_label"] = " | ".join(
                f"Q{q['query_index']}:{q['expected_label']}" for q in item["sub_queries"]
            )
            item["blld_2019_references"] = sorted(
                {ref for q in item["sub_queries"] for ref in q["blld_2019_references"]}
            )
        suite.append(item)

    holdout_gt = [
        {
            "test_id": "H01",
            "group": "holdout",
            "file": "tests/holdout/H01.txt",
            "expected_route": "early_abstain",
            "expected_label": "Out of scope",
            "blld_2019_references": [],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Out of scope",
                    "expected_route": "early_abstain",
                    "blld_2019_references": [],
                    "notes": "Lập trình JavaScript — ngoài phạm vi",
                }
            ],
        },
        {
            "test_id": "H02",
            "group": "holdout",
            "file": "tests/holdout/H02.txt",
            "expected_route": "early_abstain",
            "expected_label": "Out of scope",
            "blld_2019_references": [],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Out of scope",
                    "expected_route": "early_abstain",
                    "blld_2019_references": [],
                    "notes": "Phiên dịch thuật ngữ — ngoài phạm vi",
                }
            ],
        },
        {
            "test_id": "H03",
            "group": "holdout",
            "file": "tests/holdout/H03.txt",
            "expected_route": "balanced",
            "expected_label": "Không vi phạm",
            "blld_2019_references": ["Điều 25 khoản 1", "Điều 26"],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Không vi phạm",
                    "expected_route": "balanced",
                    "blld_2019_references": ["Điều 25 khoản 1", "Điều 26"],
                    "notes": "Quản lý DN <= 180 ngày (150 ngày) & lương 85%",
                }
            ],
        },
        {
            "test_id": "H04",
            "group": "holdout",
            "file": "tests/holdout/H04.txt",
            "expected_route": "balanced",
            "expected_label": "Vi phạm",
            "blld_2019_references": ["Điều 25 khoản 3", "Điều 26"],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Vi phạm",
                    "expected_route": "balanced",
                    "blld_2019_references": ["Điều 25 khoản 3", "Điều 26"],
                    "notes": "Trung cấp nghề vượt 30 ngày (40 ngày) & lương 80% < 85%",
                }
            ],
        },
        {
            "test_id": "H05",
            "group": "holdout",
            "file": "tests/holdout/H05.txt",
            "expected_route": "balanced",
            "expected_label": "Vi phạm",
            "blld_2019_references": ["Điều 24 khoản 3"],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Vi phạm",
                    "expected_route": "balanced",
                    "blld_2019_references": ["Điều 24 khoản 3"],
                    "notes": "HĐLĐ < 1 tháng (15 ngày) không được thử việc",
                }
            ],
        },
        {
            "test_id": "H06",
            "group": "holdout",
            "file": "tests/holdout/H06.txt",
            "expected_route": "deep",
            "expected_label": "Q1:Không vi phạm | Q2:Out of scope | Q3:Vi phạm | Q4:Thiếu chứng cứ",
            "blld_2019_references": ["Điều 25", "Điều 25 khoản 2", "Điều 26", "Điều 27 khoản 2"],
            "sub_queries": [
                {
                    "query_index": 1,
                    "expected_label": "Không vi phạm",
                    "expected_route": "deep / retrieval",
                    "blld_2019_references": ["Điều 25 khoản 2", "Điều 26"],
                    "notes": "Đại học 60 ngày, lương 88%",
                },
                {
                    "query_index": 2,
                    "expected_label": "Out of scope",
                    "expected_route": "deep / early_abstain",
                    "blld_2019_references": [],
                    "notes": "Toán học tích phân",
                },
                {
                    "query_index": 3,
                    "expected_label": "Vi phạm",
                    "expected_route": "deep / retrieval",
                    "blld_2019_references": ["Điều 27 khoản 2"],
                    "notes": "Ép báo trước & đền bù khi hủy thử việc",
                },
                {
                    "query_index": 4,
                    "expected_label": "Thiếu chứng cứ",
                    "expected_route": "deep / retrieval",
                    "blld_2019_references": ["Điều 25", "Điều 26"],
                    "notes": "Thiếu yêu cầu trình độ và mức lương công việc",
                },
            ],
        },
    ]

    gt_payload = {
        "schema_version": "1.0",
        "source_csv": str(DL / "ground_truth.csv"),
        "primary_tests": suite,
        "holdout_tests": holdout_gt,
    }
    (ROOT / "ground_truth.json").write_text(
        json.dumps(gt_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote ground_truth.json ({len(suite)} primary + {len(holdout_gt)} holdout tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

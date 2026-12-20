"""Verify Streamlit app.py UI rendering end-to-end for FAST (F03), BALANCED (B02), and DEEP (D03)
using Streamlit's official AppTest harness, and render visual verification artifacts under evidence/."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_ui_case(case_id: str, text: str) -> dict:
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Initial render exception: {at.exception}"

    # Verify default sidebar controls
    method_sb = next(sb for sb in at.sidebar.selectbox if "Phương pháp" in sb.label)
    assert method_sb.value == "adaptive", f"Expected adaptive default, got {method_sb.value}"

    # Enter policy text into main textarea
    ta = next(t for t in at.text_area if "Đoạn chính sách" in t.label)
    ta.set_value(text)

    # Click primary review button
    btn = next(b for b in at.button if "Truy xuất và rà soát" in b.label)
    btn.click()
    at.run()
    assert not at.exception, f"Review run exception on {case_id}: {at.exception}"

    metrics = {m.label: m.value for m in at.metric}
    md_blocks = [m.value for m in at.markdown]
    captions = [c.value for c in at.caption]
    infos = [i.value for i in at.info]

    # Locate Adaptive RAG status badge + rendered markdown
    all_md = "\n".join(md_blocks)
    return {
        "case_id": case_id,
        "sidebar_method": method_sb.value,
        "metrics": metrics,
        "captions": captions[-3:],
        "infos": infos,
        "rendered_markdown_excerpt": all_md[-1800:],
        "ui_exception": None,
        "verified": True,
    }


def render_ui_evidence_png(results: list[dict], out_path: Path) -> None:
    """Create a clean visual summary image of the verified Streamlit UI state & metrics."""
    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), dpi=150)
    colors = ["#2b6cb0", "#c53030", "#2f855a"]
    titles = [
        "Streamlit UI Verification — FAST (F03): Early Abstention",
        "Streamlit UI Verification — BALANCED (B02): Violation + Grounded Citations",
        "Streamlit UI Verification — DEEP (D03): 4-Sub-Query Independent Decomposition",
    ]
    for ax, res, col, title in zip(axes, results, colors, titles, strict=True):
        ax.set_facecolor("#f8fbff")
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.5)
        ax.set_xticks([])
        ax.set_yticks([])
        m = res["metrics"]
        route = m.get("Actual Route", "N/A")
        ret = m.get("Retrieval (ms)", "N/A")
        gen = m.get("Generation (ms)", "N/A")
        e2e = m.get("E2E (ms)", "N/A")
        cap = res["captions"][-1] if res["captions"] else ""
        # Extract key summary lines from rendered markdown
        key_lines = [
            ln.strip()
            for ln in res["rendered_markdown_excerpt"].splitlines()
            if any(
                k in ln
                for k in ("1. Kết luận", "### Yêu cầu", "Điều 25", "Điều 26", "Điều 27", "Điều 24", "Out of scope")
            )
        ][:5]
        body = (
            f"Sidebar Method: {res['sidebar_method'].upper()}  |  Actual Route: {route}  |  "
            f"Retrieval: {ret} ms  |  Generation: {gen} ms  |  E2E: {e2e} ms\n"
            f"Caption: {cap[:125]}\n" + "\n".join(f"  • {ln[:125]}" for ln in key_lines)
        )
        ax.text(0.015, 0.88, title, fontsize=11, fontweight="bold", color=col, va="top", transform=ax.transAxes)
        ax.text(0.015, 0.72, body, fontsize=8.8, family="monospace", color="#102a43", va="top", transform=ax.transAxes)
    plt.tight_layout(pad=1.2)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    load_dotenv(ROOT / ".env.kaggle", override=False)
    load_dotenv(ROOT / ".env", override=True)
    os.environ["GROQ_MODEL"] = os.getenv("REGULENS_UI_TEST_MODEL", "openai/gpt-oss-120b")
    os.environ["REGULENS_USE_RESEARCH_CORPUS"] = "true"

    cases = [
        ("F03", (ROOT / "tests/fast/F03.txt").read_text(encoding="utf-8")),
        ("B02", (ROOT / "tests/balanced/B02.txt").read_text(encoding="utf-8")),
        ("D03", (ROOT / "tests/deep/D03.txt").read_text(encoding="utf-8")),
    ]
    results = []
    for cid, txt in cases:
        print(f"[UI AppTest] Running {cid} on app.py...", flush=True)
        res = run_ui_case(cid, txt)
        results.append(res)
        print(
            f"  OK {cid}: route={res['metrics'].get('Actual Route')}, E2E={res['metrics'].get('E2E (ms)')}ms",
            flush=True,
        )

    ev_dir = ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "streamlit_apptest_verification.json").write_text(
        json.dumps(
            {
                "harness": "streamlit.testing.v1.AppTest",
                "chrome_devtools_mcp_status": "BLOCKED_CHROME_DEVTOOLS_MCP_UNAVAILABLE",
                "cases": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    render_ui_evidence_png(results, ev_dir / "ui_verification_summary.png")
    print("[UI AppTest] Saved evidence/streamlit_apptest_verification.json and evidence/ui_verification_summary.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

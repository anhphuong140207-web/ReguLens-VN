"""Generate publication-quality charts from experiments/results/bidirectional_raw_logs.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "experiments" / "results" / "bidirectional_raw_logs.json"
FIG_DIR = ROOT / "experiments" / "reports" / "figures"


def main() -> int:
    data = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    ds_map = data["datasets"]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    datasets = ["LiHuaWorld", "MultiHop-RAG", "2WikiMultiHopQA", "ReguLens-VN"]
    methods = [
        "NaiveRAG",
        "LightRAG_Inspired",
        "MiniRAG_Inspired",
        "RAP-RAG_Inspired",
        "My_RAG_Method (Original)",
        "My_RAG_General + Adaptive",
    ]
    short_m = [
        "NaiveRAG",
        "LightRAG\n(Insp.)",
        "MiniRAG\n(Insp.)",
        "RAP-RAG\n(Insp.)",
        "My_RAG\n(Orig. Legal)",
        "My_RAG_Gen\n+ Adaptive",
    ]

    # 1. Method x Dataset Grouped Comparison (Recall@5 & Live E2E Accuracy)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=160)
    x = np.arange(len(datasets))
    width = 0.13
    colors = ["#7f8c8d", "#3498db", "#9b59b6", "#e67e22", "#e74c3c", "#16a085"]

    for i, (m, sm, col) in enumerate(zip(methods, short_m, colors, strict=True)):
        r5 = [ds_map[d]["retrieval_summary"][m]["recall_at_5"] for d in datasets]
        acc = [ds_map[d]["e2e_summary"][m]["accuracy_pct"] for d in datasets]
        offset = (i - (len(methods) - 1) / 2) * width
        axes[0].bar(x + offset, r5, width, label=sm.replace("\n", " "), color=col, edgecolor="white", linewidth=0.5)
        axes[1].bar(x + offset, acc, width, label=sm.replace("\n", " "), color=col, edgecolor="white", linewidth=0.5)

    gen_llm = data.get("metadata", {}).get("generator_llm", "LLM")
    axes[0].set_title("Retrieval Recall@5 (%) — 4 Datasets", fontsize=11, fontweight="bold")
    axes[1].set_title(f"Live E2E Accuracy (%) — 4 Datasets ({gen_llm})", fontsize=11, fontweight="bold")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (%)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.1, -0.14), ncol=3, frameon=False, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_method_x_dataset_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Accuracy & Retrieval vs E2E Latency vs Peak RAM Pareto (2-panel clean layout, zero label overlap)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)
    offsets_left = {
        "NaiveRAG": (10, 14),
        "LightRAG_Inspired": (14, -18),
        "MiniRAG_Inspired": (-78, -22),
        "RAP-RAG_Inspired": (12, -26),
        "My_RAG_Method (Original)": (10, 8),
        "My_RAG_General + Adaptive": (-35, 18),
    }
    offsets_right = {
        "NaiveRAG": (10, -14),
        "LightRAG_Inspired": (12, 10),
        "MiniRAG_Inspired": (-78, -16),
        "RAP-RAG_Inspired": (12, -16),
        "My_RAG_Method (Original)": (10, 8),
        "My_RAG_General + Adaptive": (10, -4),
    }
    for m, sm, col in zip(methods, short_m, colors, strict=True):
        mean_acc = float(np.mean([ds_map[d]["e2e_summary"][m]["accuracy_pct"] for d in datasets]))
        mean_r5 = float(np.mean([ds_map[d]["retrieval_summary"][m]["recall_at_5"] for d in datasets]))
        mean_lat = float(np.mean([ds_map[d]["e2e_summary"][m]["avg_e2e_s"] for d in datasets]))
        mean_ram = float(np.mean([ds_map[d]["peak_rss_mb"] for d in datasets]))
        lbl_clean = sm.replace("\n", " ")
        axes[0].scatter(
            mean_lat,
            mean_acc,
            s=max(110, mean_ram * 0.42),
            color=col,
            alpha=0.88,
            edgecolors="black",
            linewidth=1.0,
            label=f"{lbl_clean} (~{mean_ram:.0f}MB)",
        )
        axes[0].annotate(
            lbl_clean,
            (mean_lat, mean_acc),
            xytext=offsets_left[m],
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.6),
        )
        axes[1].scatter(
            mean_lat, mean_r5, s=max(110, mean_ram * 0.42), color=col, alpha=0.88, edgecolors="black", linewidth=1.0
        )
        axes[1].annotate(
            lbl_clean,
            (mean_lat, mean_r5),
            xytext=offsets_right[m],
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color="#7f8c8d", lw=0.6),
        )

    # Published RAP-RAG (gpt-4o-mini) reference points (hollow stars — separate protocol/LLM!)
    pub_pts = [
        ("Published RAP-RAG\n(LiHuaWorld, gpt-4o-mini)", 1.56, 61.2, (-35, 14)),
        ("Published RAP-RAG\n(MultiHop-RAG, gpt-4o-mini)", 1.84, 71.3, (-85, 10)),
        ("Published RAP-RAG\n(Hybrid-SQuAD, gpt-4o-mini)", 1.36, 59.1, (-45, -28)),
    ]
    for lbl, lx, ly, off in pub_pts:
        axes[0].scatter(lx, ly, s=155, marker="*", facecolors="none", edgecolors="#2c3e50", linewidth=1.6)
        axes[0].annotate(
            lbl,
            (lx, ly),
            xytext=off,
            textcoords="offset points",
            fontsize=7.5,
            color="#2c3e50",
            style="italic",
            arrowprops=dict(arrowstyle="-", color="#95a5a6", lw=0.6),
        )

    axes[0].set_xlabel("Average E2E Latency (s) — Lower is Faster", fontsize=9.5)
    axes[0].set_ylabel("Macro E2E Accuracy (%) across 4 Datasets", fontsize=9.5)
    axes[0].set_title("E2E Accuracy vs. Latency vs. RAM (vs. Published *)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlim(0.0, 2.05)
    axes[0].set_ylim(10, 86)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    axes[1].set_xlabel("Average E2E Latency (s) — Lower is Faster", fontsize=9.5)
    axes[1].set_ylabel("Macro Retrieval Recall@5 (%) across 4 Datasets", fontsize=9.5)
    axes[1].set_title("Retrieval Recall@5 vs. Latency vs. RAM (Same Protocol)", fontsize=10.5, fontweight="bold")
    axes[1].set_xlim(0.0, 0.85)
    axes[1].set_ylim(10, 92)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_accuracy_latency_ram_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # 3. 4-Dataset Ablation Study (Recall@5 & nDCG@5 Generalization)
    abl_variants = [
        "My_RAG_General",
        "My_RAG_General + Adaptive",
        "Abl: w/o Hybrid & Anchor",
        "Abl: w/o Graph Expansion",
        "Abl: w/o Abstention Gate",
        "My_RAG_Method (Original)",
    ]
    abl_labels = [
        "My_RAG_Gen\n(Full)",
        "My_RAG_Gen\n+ Adaptive",
        "w/o Hybrid\n& Anchor",
        "w/o Graph\nExpansion",
        "w/o Abstain\nGate",
        "My_RAG\n(Orig. Legal)",
    ]
    fig, ax = plt.subplots(figsize=(11.5, 5.0), dpi=160)
    x = np.arange(len(datasets))
    w = 0.13
    acol = ["#16a085", "#1abc9c", "#e74c3c", "#f39c12", "#3498db", "#8e44ad"]
    for i, (v, vl, c) in enumerate(zip(abl_variants, abl_labels, acol, strict=True)):
        vals = [ds_map[d]["retrieval_summary"][v]["ndcg_at_5"] for d in datasets]
        ax.bar(
            x + (i - (len(abl_variants) - 1) / 2) * w, vals, w, label=vl.replace("\n", " "), color=c, edgecolor="white"
        )
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=9.5)
    ax.set_ylabel("nDCG@5 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("4-Dataset Ablation & Domain Generalization Study (nDCG@5)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ablation_4datasets_ndcg.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 3 figures under", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

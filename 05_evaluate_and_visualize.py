"""
05_evaluate_and_visualize.py

Final evaluation and visualizations comparing all three stages:
  Stage 1: BM25
  Stage 2: Bi-encoder (msmarco-MiniLM-L-6-v2)
  Stage 3: Cross-encoder (ms-marco-MiniLM-L-6-v2)

Figures:
  fig1_mrr_comparison.png    - MRR@10 bar chart across stages
  fig2_latency_tradeoff.png  - Latency vs MRR@10 scatter (speed/quality tradeoff)
  fig3_recall_funnel.png     - Recall funnel: how relevant docs survive each stage
"""

import os
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load_all():
    with open(os.path.join(RESULTS_DIR, "stage_metrics.json")) as f:
        metrics = json.load(f)
    with open(os.path.join(DATA_DIR, "qrels.json")) as f:
        qrels = json.load(f)
    with open(os.path.join(RESULTS_DIR, "bm25_top1000.json")) as f:
        bm25 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "biencoder_top100.json")) as f:
        bienc = json.load(f)
    with open(os.path.join(RESULTS_DIR, "crossencoder_top10.json")) as f:
        crossenc = json.load(f)
    return metrics, qrels, bm25, bienc, crossenc


def compute_recall_at_k(results, qrels, k):
    scores = []
    for qid, ranked in results.items():
        relevant = set(qrels.get(qid, []))
        if not relevant:
            continue
        retrieved = {pid for pid, _ in ranked[:k]}
        scores.append(len(relevant & retrieved) / len(relevant))
    return np.mean(scores)


def main():
    print("Loading results...")
    metrics, qrels, bm25, bienc, crossenc = load_all()

    # ── Figure 1: MRR@10 comparison ───────────────────────────────────────────
    stages = ["BM25\n(Stage 1)", "Bi-Encoder\n(Stage 2)", "Cross-Encoder\n(Stage 3)"]
    mrr_vals = [
        metrics["bm25"]["mrr10"],
        metrics["biencoder"]["mrr10"],
        metrics["crossencoder"]["mrr10"],
    ]
    colors = ["#adb5bd", "#4361ee", "#f72585"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        stages, mrr_vals, color=colors, width=0.5, edgecolor="white", linewidth=1.5
    )
    for bar, val in zip(bars, mrr_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_ylim(0, max(mrr_vals) * 1.25)
    ax.set_ylabel("MRR@10", fontsize=12)
    ax.set_title(
        "MS MARCO: MRR@10 Across Retrieval Stages", fontsize=13, fontweight="bold"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(
        os.path.join(RESULTS_DIR, "fig1_mrr_comparison.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("Saved fig1_mrr_comparison.png")

    # ── Figure 2: Latency vs Quality tradeoff ─────────────────────────────────
    latencies = [
        metrics["bm25"]["avg_latency_ms"],
        metrics["biencoder"]["avg_latency_ms"],
        metrics["crossencoder"]["avg_latency_ms"],
    ]
    labels = ["BM25", "Bi-Encoder", "Cross-Encoder"]

    fig, ax = plt.subplots(figsize=(7, 5))
    for x, y, label, color in zip(latencies, mrr_vals, labels, colors):
        ax.scatter(x, y, s=200, color=color, zorder=5)
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=(10, 5),
            fontsize=11,
            fontweight="bold",
            color=color,
        )

    ax.set_xlabel("Average Latency per Query (ms)", fontsize=12)
    ax.set_ylabel("MRR@10", fontsize=12)
    ax.set_title("Speed vs Quality Tradeoff", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(
        os.path.join(RESULTS_DIR, "fig2_latency_tradeoff.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("Saved fig2_latency_tradeoff.png")

    # ── Figure 3: Recall funnel ────────────────────────────────────────────────
    r1000 = compute_recall_at_k(bm25, qrels, 1000)
    r100 = compute_recall_at_k(bienc, qrels, 100)
    r10 = compute_recall_at_k(crossenc, qrels, 10)

    funnel_labels = ["BM25 @1000", "Bi-Encoder @100", "Cross-Encoder @10"]
    funnel_vals = [r1000, r100, r10]
    funnel_colors = ["#adb5bd", "#4361ee", "#f72585"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(
        funnel_labels[::-1],
        funnel_vals[::-1],
        color=funnel_colors[::-1],
        edgecolor="white",
        linewidth=1.5,
    )
    for bar, val in zip(bars, funnel_vals[::-1]):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Recall (fraction of relevant docs retrieved)", fontsize=12)
    ax.set_title(
        "Recall Funnel: Relevant Docs Surviving Each Stage",
        fontsize=13,
        fontweight="bold",
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(
        os.path.join(RESULTS_DIR, "fig3_recall_funnel.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()
    print("Saved fig3_recall_funnel.png")

    # ── Save final metrics CSV ────────────────────────────────────────────────
    rows = [
        {
            "stage": "BM25 (Stage 1)",
            "mrr10": metrics["bm25"]["mrr10"],
            "recall": round(r1000, 4),
            "recall_k": 1000,
            "avg_latency_ms": metrics["bm25"]["avg_latency_ms"],
            "candidates_out": 1000,
        },
        {
            "stage": "Bi-Encoder (Stage 2)",
            "mrr10": metrics["biencoder"]["mrr10"],
            "recall": round(r100, 4),
            "recall_k": 100,
            "avg_latency_ms": metrics["biencoder"]["avg_latency_ms"],
            "candidates_out": 100,
        },
        {
            "stage": "Cross-Encoder (Stage 3)",
            "mrr10": metrics["crossencoder"]["mrr10"],
            "recall": round(r10, 4),
            "recall_k": 10,
            "avg_latency_ms": metrics["crossencoder"]["avg_latency_ms"],
            "candidates_out": 10,
        },
    ]
    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "final_metrics.csv"), index=False
    )

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print(f"{'Stage':<25} {'MRR@10':>8} {'Recall':>10} {'Latency(ms)':>13} {'Out':>6}")
    print("=" * 65)
    for r in rows:
        recall_str = "@" + str(r["recall_k"]) + ":" + f"{r['recall']:.3f}"
        print(
            f"{r['stage']:<25} {r['mrr10']:>8.4f} "
            f"{recall_str:>10} "
            f"{r['avg_latency_ms']:>13.2f} {r['candidates_out']:>6}"
        )
    print("=" * 65)

    bm25_mrr = metrics["bm25"]["mrr10"]
    ce_mrr = metrics["crossencoder"]["mrr10"]
    gain = (ce_mrr - bm25_mrr) / bm25_mrr * 100
    print(f"\nCross-encoder improves MRR@10 over BM25 by +{gain:.1f}% relative")


if __name__ == "__main__":
    main()

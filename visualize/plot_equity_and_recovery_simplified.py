"""Simplified Figure 1 (Split into Top & Bottom PNGs):
  1. visualize/fig1_top_discrimination_ranking.png  (Panels a & b)
  2. visualize/fig1_bottom_error_equity.png         (Panels c & d)

Compares only:
  1. Data-Rich Oracle CNN
  2. Cold-Start CNN (Masked MSE)
  3. Inductive GAT-GRU (Masked Poisson)

Uses MSE (RMSE^2) instead of WAPE for error comparison.

Reads directly from:
  - forecasting/Results/phase3_all_metrics.csv
  - forecasting/Results/phase3_equity_audit.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "forecasting", "Results")
OUT_TOP = os.path.join(REPO_ROOT, "visualize", "fig1_top_discrimination_ranking.png")
OUT_BOT = os.path.join(REPO_ROOT, "visualize", "fig1_bottom_error_equity.png")


def main():
    metrics_df = pd.read_csv(os.path.join(RESULTS_DIR, "phase3_all_metrics.csv"), index_col=0)
    equity_df = pd.read_csv(os.path.join(RESULTS_DIR, "phase3_equity_audit.csv"), index_col=0)

    metric_keys = [
        ("1. Data-Rich Oracle (Chrono Split 3D CNN + MSE)", "Data-Rich\nOracle CNN"),
        ("2. Transductive Cold-Start (Spatial CV + Masked MSE)", "Cold-Start\nCNN (MSE)"),
        ("6. Inductive Demographic-Graph GAT-GRU (Masked Poisson)", "Inductive\nGAT-GRU"),
    ]
    eq_keys = [
        ("1. Data-Rich Oracle (3D CNN)", "Data-Rich\nOracle CNN"),
        ("2. Cold-Start CNN (Masked MSE)", "Cold-Start\nCNN (MSE)"),
        ("6. Inductive GAT-GRU (Masked Poisson)", "Inductive\nGAT-GRU"),
    ]

    naive_auroc1 = float(metrics_df.loc["0. Naive Baseline (Cell x Shift Mean)", "AUROC (≥1)"])
    naive_rho = float(metrics_df.loc["0. Naive Baseline (Cell x Shift Mean)", "Spearman ρ"])

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    labels = [lbl for _, lbl in metric_keys]
    x = np.arange(len(labels))
    bar_colors = ["#4c78a8", "#d62728", "#1b7837"]

    # ==================================================================
    # TOP ROW PNG: Panels (a) & (b)
    # ==================================================================
    fig_top, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    plt.subplots_adjust(wspace=0.24, top=0.84, bottom=0.14)

    # PANEL (a): Global & Surge Discrimination (AUROC)
    w_a = 0.25
    auroc_1 = [metrics_df.loc[k, "AUROC (≥1)"] for k, _ in metric_keys]
    auroc_2 = [metrics_df.loc[k, "AUROC (≥2)"] for k, _ in metric_keys]
    auroc_3 = [metrics_df.loc[k, "AUROC (≥3)"] for k, _ in metric_keys]

    b1 = ax_a.bar(x - w_a, auroc_1, w_a, label="Global AUROC (≥1)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = ax_a.bar(x, auroc_2, w_a, label="Surge AUROC (≥2)", color="#ff7f0e", edgecolor="black", linewidth=0.6)
    b3 = ax_a.bar(x + w_a, auroc_3, w_a, label="Severe Surge AUROC (≥3)", color="#d62728", edgecolor="black", linewidth=0.6)

    ax_a.axhline(0.50, color="gray", linestyle="--", linewidth=1.1, label="Chance (0.50)")

    for rects in [b1, b2, b3]:
        for rect in rects:
            h = rect.get_height()
            ax_a.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax_a.set_title("(a) Event & Surge Discrimination (AUROC)", fontsize=12, fontweight="bold", pad=10)
    ax_a.set_ylabel("AUROC Score", fontsize=10.5, fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=9.5)
    ax_a.set_ylim(0.0, 1.32)
    ax_a.legend(loc="upper center", fontsize=8.0, frameon=True, ncol=2)

    # PANEL (b): Overall Prediction Error (MSE = RMSE^2)
    mse_vals = [float(metrics_df.loc[k, "RMSE"]) ** 2 for k, _ in metric_keys]
    b_mse = ax_b.bar(x, mse_vals, width=0.45, color=bar_colors, edgecolor="black", linewidth=0.7, alpha=0.9)

    for rect in b_mse:
        h = rect.get_height()
        ax_b.annotate(
            f"{h:.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

    ax_b.set_title("(b) Overall Prediction Error (MSE)", fontsize=12, fontweight="bold", pad=10)
    ax_b.set_ylabel("Mean Squared Error (MSE) — Lower is Better", fontsize=10.5, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=9.5)
    ax_b.set_ylim(0, max(mse_vals) * 1.22)

    fig_top.suptitle(
        "Cold-Start Predictive Recovery: Discrimination & Error (Seattle 8h Shifts)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig_top.savefig(OUT_TOP, dpi=300, bbox_inches="tight")
    plt.close(fig_top)
    print(f"Saved Top Row Figure -> {OUT_TOP}")

    # ==================================================================
    # BOTTOM ROW PNG: Panels (c) & (d)
    # ==================================================================
    fig_bot, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)
    plt.subplots_adjust(wspace=0.24, top=0.84, bottom=0.16)

    # PANEL (c): Continuous Ranking (Spearman's rho)
    spearman = [metrics_df.loc[k, "Spearman ρ"] for k, _ in metric_keys]
    b_rho = ax_c.bar(x, spearman, width=0.45, color=bar_colors, edgecolor="black", linewidth=0.7, alpha=0.9)

    ax_c.axhline(0.0, color="black", linewidth=0.9)

    for rect in b_rho:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 3 if h >= 0 else -4
        ax_c.annotate(
            f"{h:+.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=9.0,
            fontweight="bold",
        )

    ax_c.set_title("(c) Continuous Spatial-Temporal Ranking (Spearman ρ)", fontsize=12, fontweight="bold", pad=10)
    ax_c.set_ylabel("Spearman Rank Correlation (ρ)", fontsize=10.5, fontweight="bold")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=9.5)
    ax_c.set_ylim(-0.16, 0.50)
    ax_c.legend(loc="upper right", fontsize=9, frameon=True)

    # PANEL (d): Shortfall vs. Signed Bias (Calls / 8h Shift)
    w_d = 0.25
    q1_def = [equity_df.loc[k, "Low Vuln (Q1) Mean Deficit"] for k, _ in eq_keys]
    q4_def = [equity_df.loc[k, "High Vuln (Q4) Mean Deficit"] for k, _ in eq_keys]
    q4_bias = [equity_df.loc[k, "High Vuln (Q4) Mean Bias (y-yhat)"] for k, _ in eq_keys]

    bd1 = ax_d.bar(x - w_d, q1_def, w_d, label="Q1 Shortfall  max(0, y - ŷ)", color="#72b7b2", edgecolor="black", linewidth=0.6)
    bd4 = ax_d.bar(x, q4_def, w_d, label="Q4 Shortfall  max(0, y - ŷ)", color="#f58518", edgecolor="black", linewidth=0.6)
    bb4 = ax_d.bar(x + w_d, q4_bias, w_d, label="Q4 Signed Bias  (y - ŷ)", color="#8c564b", edgecolor="black", linewidth=0.6, hatch="//")

    ax_d.axhline(0.0, color="black", linewidth=1.0)

    for rect in bd1:
        h = rect.get_height()
        ax_d.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.0)
    for rect in bd4:
        h = rect.get_height()
        ax_d.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    for rect in bb4:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 2 if h >= 0 else -3
        ax_d.annotate(f"{h:+.2f}", (rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, offset), textcoords="offset points", ha="center", va=va, fontsize=8.0, fontweight="bold", color="#5c332b")

    ax_d.set_title("(d) Unmet Shortfall vs. Signed Bias (Calls / 8h Shift)", fontsize=12, fontweight="bold", pad=10)
    ax_d.set_ylabel("Calls / 8h Shift", fontsize=10.5, fontweight="bold")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels, fontsize=9.5)
    ax_d.set_ylim(-0.08, 0.34)
    ax_d.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig_bot.suptitle(
        "Cold-Start Ranking & SVI Equity Audit (Seattle 8h Shifts)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig_bot.text(
        0.5,
        0.02,
        "Note: Cold-Start CNN & Inductive GAT-GRU evaluated strictly on 4 held-out spatial quadrants. "
        "In (d), +Bias = under-prediction, -Bias = over-prediction, 0.00 = volume-calibrated.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#444444",
    )
    fig_bot.savefig(OUT_BOT, dpi=300, bbox_inches="tight")
    plt.close(fig_bot)
    print(f"Saved Bottom Row Figure -> {OUT_BOT}")


if __name__ == "__main__":
    main()

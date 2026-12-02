"""Figure 1: Cold-Start Predictive Recovery & CDC/ATSDR SVI Subgroup Equity Audit.

2x2 Layout:
  (a) Global & Surge Discrimination (AUROC >= 1, >= 2)
  (b) Spatial Ranking (Spearman rho — separated out)
  (c) Subgroup WAPE (%) by CDC/ATSDR SVI (Q1 Low vs. Q4 High Vulnerability)
  (d) Under-Prediction Shortfall & Directional Bias (Q1 vs. Q4)

Reads directly from:
  - forecasting/Results/phase3_all_metrics.csv
  - forecasting/Results/phase3_equity_audit.csv

Outputs:
  - visualize/fig1_cold_start_equity_audit.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "forecasting", "Results")
OUT_PATH = os.path.join(REPO_ROOT, "visualize", "fig1_cold_start_equity_audit.png")


def main():
    metrics_df = pd.read_csv(os.path.join(RESULTS_DIR, "phase3_all_metrics.csv"), index_col=0)
    equity_df = pd.read_csv(os.path.join(RESULTS_DIR, "phase3_equity_audit.csv"), index_col=0)

    metric_keys = [
        ("1. Data-Rich Oracle (Chrono Split 3D CNN + MSE)", "Data-Rich\nOracle CNN"),
        ("2. Transductive Cold-Start (Spatial CV + Masked MSE)", "Cold-Start\nCNN (MSE)"),
        ("4. Inductive Tabular (Poisson GBDT, CDC PLACES)", "Inductive\nPoisson GBDT"),
        ("5. Inductive Shared MLP (Poisson, CDC PLACES)", "Inductive\nShared MLP"),
        ("6. Inductive Demographic-Graph GAT-GRU (Masked Poisson)", "Inductive\nGAT-GRU"),
    ]
    eq_keys = [
        ("1. Data-Rich Oracle (3D CNN)", "Data-Rich\nOracle CNN"),
        ("2. Cold-Start CNN (Masked MSE)", "Cold-Start\nCNN (MSE)"),
        ("4. Inductive Poisson GBDT", "Inductive\nPoisson GBDT"),
        ("5. Inductive Shared MLP (Poisson)", "Inductive\nShared MLP"),
        ("6. Inductive GAT-GRU (Masked Poisson)", "Inductive\nGAT-GRU"),
    ]

    naive_auroc1 = float(metrics_df.loc["0. Naive Baseline (Cell x Shift Mean)", "AUROC (≥1)"])
    naive_rho = float(metrics_df.loc["0. Naive Baseline (Cell x Shift Mean)", "Spearman ρ"])

    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=300)
    plt.subplots_adjust(wspace=0.22, hspace=0.34, top=0.90, bottom=0.09)

    labels = [lbl for _, lbl in metric_keys]
    x = np.arange(len(labels))

    # ------------------------------------------------------------------
    # PANEL (a): Global & Surge Discrimination (AUROC)
    # ------------------------------------------------------------------
    ax_a = axes[0, 0]
    w_a = 0.34
    auroc_1 = [metrics_df.loc[k, "AUROC (≥1)"] for k, _ in metric_keys]
    auroc_2 = [metrics_df.loc[k, "AUROC (≥2)"] for k, _ in metric_keys]

    b1 = ax_a.bar(x - w_a / 2, auroc_1, w_a, label="Global AUROC (≥1)", color="#1f77b4", edgecolor="black", linewidth=0.6)
    b2 = ax_a.bar(x + w_a / 2, auroc_2, w_a, label="Surge AUROC (≥2)", color="#ff7f0e", edgecolor="black", linewidth=0.6)

    ax_a.axhline(0.50, color="gray", linestyle="--", linewidth=1.1, label="Chance (0.50)")
    ax_a.axhline(naive_auroc1, color="#1f77b4", linestyle=":", linewidth=1.3, alpha=0.85, label=f"Naive Lookup AUROC ({naive_auroc1:.2f})")

    for rects in [b1, b2]:
        for rect in rects:
            h = rect.get_height()
            ax_a.annotate(
                f"{h:.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    ax_a.set_title("(a) Event & Surge Discrimination (AUROC)", fontsize=12, fontweight="bold", pad=10)
    ax_a.set_ylabel("AUROC Score", fontsize=10.5, fontweight="bold")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels, fontsize=9)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.legend(loc="upper center", fontsize=8.5, frameon=True, ncol=2)

    # ------------------------------------------------------------------
    # PANEL (b): Continuous Ranking (Spearman's rho — Separated Out)
    # ------------------------------------------------------------------
    ax_b = axes[0, 1]
    spearman = [metrics_df.loc[k, "Spearman ρ"] for k, _ in metric_keys]
    bar_colors = ["#4c78a8", "#d62728", "#2ca02c", "#2ca02c", "#1b7837"]
    b_rho = ax_b.bar(x, spearman, width=0.50, color=bar_colors, edgecolor="black", linewidth=0.7, alpha=0.9)

    ax_b.axhline(0.0, color="black", linewidth=0.9)
    ax_b.axhline(naive_rho, color="#1f77b4", linestyle=":", linewidth=1.3, label=f"Naive Lookup ρ ({naive_rho:.2f})")

    for rect in b_rho:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 3 if h >= 0 else -4
        ax_b.annotate(
            f"{h:+.3f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold",
        )

    ax_b.set_title("(b) Continuous Spatial-Temporal Ranking (Spearman ρ)", fontsize=12, fontweight="bold", pad=10)
    ax_b.set_ylabel("Spearman Rank Correlation (ρ)", fontsize=10.5, fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels, fontsize=9)
    ax_b.set_ylim(-0.16, 0.50)
    ax_b.legend(loc="upper right", fontsize=9, frameon=True)

    # ------------------------------------------------------------------
    # PANEL (c): Subgroup Equity Audit — WAPE (Q1 Low vs Q4 High Vuln)
    # ------------------------------------------------------------------
    ax_c = axes[1, 0]
    w_c = 0.36
    q1_wape = [equity_df.loc[k, "Low Vuln (Q1) WAPE (%)"] for k, _ in eq_keys]
    q4_wape = [equity_df.loc[k, "High Vuln (Q4) WAPE (%)"] for k, _ in eq_keys]
    gaps = [equity_df.loc[k, "WAPE Gap (Q4 - Q1)"] for k, _ in eq_keys]

    bq1 = ax_c.bar(x - w_c / 2, q1_wape, w_c, label="Low Vulnerability (Q1)", color="#4c78a8", edgecolor="black", linewidth=0.6)
    bq4 = ax_c.bar(x + w_c / 2, q4_wape, w_c, label="High Vulnerability (Q4)", color="#e45756", edgecolor="black", linewidth=0.6)

    for i, (r1, r4, gap) in enumerate(zip(bq1, bq4, gaps)):
        ax_c.annotate(f"{r1.get_height():.1f}%", (r1.get_x() + r1.get_width() / 2, r1.get_height()),
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
        ax_c.annotate(f"{r4.get_height():.1f}%", (r4.get_x() + r4.get_width() / 2, r4.get_height()),
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        top_y = max(r1.get_height(), r4.get_height()) + 12
        ax_c.text(x[i], top_y, f"Δ={gap:+.1f}pp", ha="center", va="bottom", fontsize=8.0,
                  color="#9e1b1b" if gap > 0 else "#333333", fontweight="bold")

    ax_c.set_title("(c) Subgroup Error by CDC/ATSDR SVI (SES)", fontsize=12, fontweight="bold", pad=10)
    ax_c.set_ylabel("Subgroup WAPE (%) — Lower is Better", fontsize=10.5, fontweight="bold")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=9)
    ax_c.set_ylim(0, 250)
    ax_c.legend(loc="upper right", fontsize=8.5, frameon=True, ncol=2)

    # ------------------------------------------------------------------
    # PANEL (d): Shortfall vs. Signed Bias (Visualizing Bias Directly)
    # ------------------------------------------------------------------
    ax_d = axes[1, 1]
    w_d = 0.26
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
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2)
    for rect in bd4:
        h = rect.get_height()
        ax_d.annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for rect in bb4:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        offset = 2 if h >= 0 else -3
        ax_d.annotate(f"{h:+.2f}", (rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, offset), textcoords="offset points", ha="center", va=va, fontsize=7.2, fontweight="bold", color="#5c332b")

    ax_d.set_title("(d) Unmet Shortfall vs. Signed Bias (Calls / 8h Shift)", fontsize=12, fontweight="bold", pad=10)
    ax_d.set_ylabel("Calls / 8h Shift", fontsize=10.5, fontweight="bold")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(labels, fontsize=9)
    ax_d.set_ylim(-0.18, 0.34)
    ax_d.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Closing the EMS Data Divide: Inductive Cold-Start Recovery & SVI Equity Audit (Seattle 8h Shifts)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.02,
        "Note: Cold-Start models evaluated strictly on 4 held-out spatial quadrants with zero local 911 history. "
        "In (d), +Bias = systematic under-prediction, -Bias = over-prediction, and 0.00 = volume-calibrated.",
        ha="center",
        fontsize=8.5,
        style="italic",
        color="#444444",
    )

    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    print(f"Saved Figure 1 -> {OUT_PATH}")


if __name__ == "__main__":
    main()

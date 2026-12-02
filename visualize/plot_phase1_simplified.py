"""Simplified Phase 1 Benchmark: Top two panels comparing Baseline (Temporal Split)
vs. Spatial CV (Masked MSE).

Outputs:
  - visualize/phase1_simplified_benchmark.png
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

conditions = [
    "Baseline\n(Temporal Split, transductive)",
    "Held-out test\n(Spatial CV Split, inductive)",
]

# (a) Threshold AUROC Scores
auroc_1 = [0.839, 0.530]
auroc_2 = [0.921, 0.518]
auroc_3 = [0.969, 0.509]

# (b) Continuous Ranking (Spearman rho)
spearman_rho = [0.394, 0.036]

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
plt.subplots_adjust(wspace=0.26)

x = np.arange(len(conditions))

# PANEL A: Multi-Threshold AUROCs
width = 0.24
r1 = ax_a.bar(x - width, auroc_1, width, label="AUROC (≥1 Call)", color="#1f77b4")
r2 = ax_a.bar(x, auroc_2, width, label="AUROC (≥2 Calls)", color="#ff7f0e")
r3 = ax_a.bar(x + width, auroc_3, width, label="AUROC (≥3 Calls)", color="#d62728")

ax_a.axhline(0.50, color="gray", linestyle="--", linewidth=1.2, label="Chance (0.50)")
ax_a.set_ylabel("AUROC Score", fontsize=11, fontweight="bold")
ax_a.set_title("(a) Discrimination Across Severity Thresholds", fontsize=12, fontweight="bold")
ax_a.set_xticks(x)
ax_a.set_xticklabels(conditions, fontsize=10.5)
ax_a.set_ylim(0.0, 1.12)
ax_a.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=2)

for rects in [r1, r2, r3]:
    for rect in rects:
        h = rect.get_height()
        ax_a.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

# PANEL B: Continuous Ranking (Spearman's Rho)
bars_rho = ax_b.bar(
    x,
    spearman_rho,
    width=0.42,
    color=["#2b5c8f", "#d95f02"],
    edgecolor="black",
    alpha=0.85,
)
ax_b.axhline(0.0, color="gray", linestyle="-", linewidth=1.0)
ax_b.set_ylabel("Spearman Rank Correlation (ρ)", fontsize=11, fontweight="bold")
ax_b.set_title("(b) Continuous Monotonic Demand Ranking", fontsize=12, fontweight="bold")
ax_b.set_xticks(x)
ax_b.set_xticklabels(conditions, fontsize=10.5)
ax_b.set_ylim(-0.05, 0.55)

for bar in bars_rho:
    h = bar.get_height()
    ax_b.annotate(
        f"{h:.3f}",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
    )

ax_b.annotate(
    "Complete loss of\nranking ability",
    xy=(1, spearman_rho[1]),
    xytext=(0.75, 0.28),
    arrowprops=dict(facecolor="crimson", shrink=0.08, width=1.5, headwidth=6),
    fontsize=9,
    color="crimson",
    fontweight="bold",
    ha="center",
)

out_path = Path(__file__).resolve().parent / "phase1_simplified_benchmark.png"
plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved simplified Phase 1 benchmark to {out_path}")

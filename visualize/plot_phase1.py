import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATA INPUT (Populate with your results from run_phase1.py)
# ==============================================================================
conditions = [
    "Baseline\n(Temporal Split)",
    "Spatial CV\n(Masked MSE)",
    "Spatial CV\n(Masked WAPE)"
]

# (a) Threshold AUROC Scores
auroc_1 = [0.839, 0.530, 0.427]
auroc_2 = [0.921, 0.518, 0.330]
auroc_3 = [0.969, 0.509, 0.248]   # Replace with your actual >=3 value
cell_auroc = [0.589, 0.489, 0.524]

# (b) Continuous Ranking (Spearman rho)
spearman_rho = [0.394, 0.036, -0.088]  # Replace with your actual rho values

# (c) Continuous Error (WAPE % and Active-Only WAPE %)
overall_wape = [128.1, 109.2, 457.4]
active_wape  = [67.5, 98.7, 56.7]    # Replace with your actual active-only values

# (d) Regional / Quadrant Aggregation WAPE (%)
regional_wape = [50.5, 95.3, 351.6]   # Replace with your actual regional values

# ==============================================================================
# 2. FIGURE SETUP (2x2 Grid)
# ==============================================================================
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
plt.subplots_adjust(wspace=0.28, hspace=0.35)

x = np.arange(len(conditions))

# ------------------------------------------------------------------------------
# PANEL A: Multi-Threshold AUROCs
# ------------------------------------------------------------------------------
ax_a = axes[0, 0]
width = 0.18
r1 = ax_a.bar(x - 1.5 * width, auroc_1, width, label="AUROC (≥1 Call)", color="#1f77b4")
r2 = ax_a.bar(x - 0.5 * width, auroc_2, width, label="AUROC (≥2 Calls)", color="#ff7f0e")
r3 = ax_a.bar(x + 0.5 * width, auroc_3, width, label="AUROC (≥3 Calls)", color="#d62728")
r4 = ax_a.bar(x + 1.5 * width, cell_auroc, width, label="Within-Cell AUROC", color="#2ca02c")

ax_a.axhline(0.50, color="gray", linestyle="--", linewidth=1.2, label="Chance (0.50)")
ax_a.set_ylabel("AUROC Score", fontsize=11, fontweight="bold")
ax_a.set_title("(a) Discrimination Across Severity Thresholds", fontsize=12, fontweight="bold")
ax_a.set_xticks(x)
ax_a.set_xticklabels(conditions, fontsize=10)
ax_a.set_ylim(0.0, 1.08)
ax_a.legend(loc="upper right", frameon=True, fontsize=8.5, ncol=2)

# Value annotations
for rects in [r1, r2, r3, r4]:
    for rect in rects:
        h = rect.get_height()
        if not np.isnan(h):
            ax_a.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                          xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

# ------------------------------------------------------------------------------
# PANEL B: Continuous Ranking (Spearman's Rho)
# ------------------------------------------------------------------------------
ax_b = axes[0, 1]
bars_rho = ax_b.bar(x, spearman_rho, width=0.45, color=["#2b5c8f", "#d95f02", "#7570b3"], edgecolor="black", alpha=0.85)
ax_b.axhline(0.0, color="gray", linestyle="-", linewidth=1.0)
ax_b.set_ylabel("Spearman Rank Correlation (ρ)", fontsize=11, fontweight="bold")
ax_b.set_title("(b) Continuous Monotonic Demand Ranking", fontsize=12, fontweight="bold")
ax_b.set_xticks(x)
ax_b.set_xticklabels(conditions, fontsize=10)
ax_b.set_ylim(-0.1, 0.65)

for bar in bars_rho:
    h = bar.get_height()
    ax_b.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                  xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

# Callout annotation
ax_b.annotate("Complete loss of\nranking ability",
             xy=(1, spearman_rho[1]), xytext=(1.2, 0.35),
             arrowprops=dict(facecolor="crimson", shrink=0.08, width=1.5, headwidth=6),
             fontsize=9, color="crimson", fontweight="bold", ha="center")

# ------------------------------------------------------------------------------
# PANEL C: Fine-Grained Error (Overall WAPE vs. Active-Only WAPE)
# ------------------------------------------------------------------------------
ax_c = axes[1, 0]
width_c = 0.3
r_w1 = ax_c.bar(x[:2] - width_c/2, overall_wape[:2], width_c, label="Overall WAPE (%)", color="#3182bd")
r_w2 = ax_c.bar(x[:2] + width_c/2, active_wape[:2], width_c, label="Active-Only WAPE (y > 0)", color="#e6550d")

ax_c.set_ylabel("Error (%)", fontsize=11, fontweight="bold")
ax_c.set_title("(c) Fine-Grained (Cell-Level) Demand Error", fontsize=12, fontweight="bold")
ax_c.set_xticks(x[:2])
ax_c.set_xticklabels(conditions[:2], fontsize=10)
ax_c.set_ylim(0, 160)
ax_c.legend(loc="upper right", frameon=True, fontsize=9)

for rects in [r_w1, r_w2]:
    for rect in rects:
        h = rect.get_height()
        ax_c.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                      xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

# ------------------------------------------------------------------------------
# PANEL D: Regional / Quadrant Aggregation WAPE (%)
# ------------------------------------------------------------------------------
ax_d = axes[1, 1]
bars_reg = ax_d.bar(x[:2], regional_wape[:2], width=0.45, color=["#31a354", "#de2d26"], edgecolor="black", alpha=0.85)

ax_d.set_ylabel("Regional WAPE (%)", fontsize=11, fontweight="bold")
ax_d.set_title("(d) Macro Regional Capacity Error (Quadrant Sums)", fontsize=12, fontweight="bold")
ax_d.set_xticks(x[:2])
ax_d.set_xticklabels(conditions[:2], fontsize=10)
ax_d.set_ylim(0, 120)

for bar in bars_reg:
    h = bar.get_height()
    ax_d.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                  xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, fontweight="bold")

plt.tight_layout()
plt.savefig("phase1_comprehensive_benchmark.png", dpi=300)
print("Saved comprehensive benchmark plot to 'phase1_comprehensive_benchmark.png'")
plt.show()
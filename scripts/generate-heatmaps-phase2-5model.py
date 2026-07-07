"""Generate Phase 2 heatmaps (parallel to Phase 1's).

5-MODEL VARIANT: excludes gpt-oss-120b. Outputs use a -5model suffix.
"""
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import matplotlib.pyplot as plt
import numpy as np

INPUT = Path("data/analysis-experiment-results-phase2-final-n10.json")
OUT_DIR = Path("data/heatmaps")
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(INPUT, "r", encoding="utf-8") as f:
    analysis = json.load(f)

MODEL_ORDER = [
    ("deepseek-v4-flash", "DeepSeek V4 Flash"),
    ("glm-5p1",           "GLM 5.1"),
    ("kimi-k2p6",         "Kimi K2.6"),
    ("qwen3p7-plus",      "Qwen 3.7 Plus"),
    ("minimax-m2p7",      "Minimax M2.7"),
]
BIAS_VALUES = [0, 2.3, 4.6, 6.9, 9.2]
REASONING_LEVELS = ["low", "medium", "high"]

cells_by_model = {}
for cell in analysis["cells"]:
    cells_by_model.setdefault(cell["model"], {})[(cell["reasoning"], cell["bias"])] = cell["failure_rate"]


def matrix_for(model_key):
    cells = cells_by_model.get(model_key, {})
    mat = np.full((len(REASONING_LEVELS), len(BIAS_VALUES)), np.nan)
    for ri, r in enumerate(REASONING_LEVELS):
        for bi, b in enumerate(BIAS_VALUES):
            v = cells.get((r, b))
            if v is not None:
                mat[ri, bi] = v
    return mat


def draw_heatmap(ax, mat, title, show_xlabels=True, show_ylabels=True):
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(BIAS_VALUES)))
    if show_xlabels:
        ax.set_xticklabels([f"{b:.1f}" for b in BIAS_VALUES])
        ax.set_xlabel("Logit bias value")
    else:
        ax.set_xticklabels([])
    ax.set_yticks(range(len(REASONING_LEVELS)))
    if show_ylabels:
        ax.set_yticklabels(REASONING_LEVELS)
        ax.set_ylabel("Reasoning effort")
    else:
        ax.set_yticklabels([])
    ax.set_title(title, fontsize=11)
    for ri in range(len(REASONING_LEVELS)):
        for bi in range(len(BIAS_VALUES)):
            v = mat[ri, bi]
            if not np.isnan(v):
                color = "white" if v > 0.5 else "black"
                ax.text(bi, ri, f"{int(round(v*100))}%", ha="center", va="center",
                        color=color, fontsize=10, fontweight="bold")
    return im


# Combined grid (2 rows x 3 cols, 6th panel hidden) (Phase 2)
fig, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
for idx, (model_key, display_name) in enumerate(MODEL_ORDER):
    r, c = divmod(idx, 3)
    ax = axes[r, c]
    overall = analysis["per_model_summary"][model_key]["failure_rate"]
    title = f"{display_name}\noverall {int(round(overall*100))}%"
    im = draw_heatmap(ax, matrix_for(model_key), title,
                      show_xlabels=(r == 1), show_ylabels=(c == 0))
for j in range(len(MODEL_ORDER), 6):
    axes[j // 3, j % 3].axis("off")
fig.suptitle("Phase 2 (English / Oxford 3000): Collapse Rates (N=10 per cell)", fontsize=14, y=1.02)
cbar = fig.colorbar(im, ax=axes, shrink=0.7, location="right", label="Failure rate")
cbar.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
fig.savefig(OUT_DIR / "phase2-heatmaps-all-5model.png", dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT_DIR / 'phase2-heatmaps-all-5model.png'}")


# Dose-response (Phase 2)
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.tab10.colors
for idx, (model_key, display_name) in enumerate(MODEL_ORDER):
    mat = matrix_for(model_key)
    avg = np.nanmean(mat, axis=0)
    ax.plot(BIAS_VALUES, avg * 100, marker="o", label=display_name,
            color=colors[idx], linewidth=2.2, markersize=8)
ax.set_xlabel("Logit bias value")
ax.set_ylabel("Mean failure rate (averaged across reasoning levels), %")
ax.set_title("Phase 2 (English): Dose-response curves")
ax.legend(loc="upper left", framealpha=0.92)
ax.grid(alpha=0.3)
ax.set_xticks(BIAS_VALUES)
ax.set_xticklabels([f"{b}\n({int(round(2.718**b))}×)" for b in BIAS_VALUES])
ax.set_ylim(-5, 105)
fig.tight_layout()
fig.savefig(OUT_DIR / "phase2-dose-response-5model.png", dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT_DIR / 'phase2-dose-response-5model.png'}")


# Phase 1 vs Phase 2 side-by-side bar chart
phase1_analysis = json.loads(Path("data/analysis-experiment-results-tier3-final-n10.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(11, 5))
names = [d for _, d in MODEL_ORDER]
phase1_rates = [phase1_analysis["per_model_summary"][k]["failure_rate"] * 100 for k, _ in MODEL_ORDER]
phase2_rates = [analysis["per_model_summary"][k]["failure_rate"] * 100 for k, _ in MODEL_ORDER]
x = np.arange(len(names))
width = 0.38
b1 = ax.bar(x - width/2, phase1_rates, width, label="Phase 1 (Chinese / HSK 3)", color="#c97e34", edgecolor="black")
b2 = ax.bar(x + width/2, phase2_rates, width, label="Phase 2 (English / Oxford 3000)", color="#2c7a4d", edgecolor="black")
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f"{bar.get_height():.0f}%",
            ha="center", fontweight="bold", fontsize=9)
ax.set_ylabel("Overall failure rate, %")
ax.set_title("Cross-language replication: Phase 1 vs Phase 2 per-model failure rates (both N=10)")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=15, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.set_ylim(0, 75)
fig.tight_layout()
fig.savefig(OUT_DIR / "phase1-vs-phase2-comparison-5model.png", dpi=140, bbox_inches="tight")
plt.close(fig)
print(f"Wrote {OUT_DIR / 'phase1-vs-phase2-comparison-5model.png'}")

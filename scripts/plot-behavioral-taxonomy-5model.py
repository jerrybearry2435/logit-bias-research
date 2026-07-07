"""Plot per-model behavioral failure taxonomy as a two-panel stacked bar chart.

5-MODEL VARIANT: excludes gpt-oss-120b. Output uses a -5model suffix.

Left panel: Phase 1 (Chinese / HSK 3). Right panel: Phase 2 (English / Oxford 3000).
Each model gets one bar summing to 100% of its outputs. Segments are colored by
behavioral category (clean, repetition, silent_degradation, refusal, truncation).

Uses the length-corrected analysis JSONs so the silent_degradation label is
applied consistently.

Outputs data/heatmaps/failure-taxonomy-per-model-5model.png.
"""
import json
import sys
from pathlib import Path

try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

import matplotlib.pyplot as plt
import numpy as np


P1 = json.loads(Path('data/analysis-experiment-results-tier3-final-n10-length-corrected.json').read_text(encoding='utf-8'))
P2 = json.loads(Path('data/analysis-experiment-results-phase2-final-n10-length-corrected.json').read_text(encoding='utf-8'))

EXCLUDE = {'gpt-oss-120b'}

CATEGORIES = [
    ('clean',              '#2ecc71'),  # green
    ('repetition',         '#c0392b'),  # deep red
    ('silent_degradation', '#8e44ad'),  # purple
    ('refusal',            '#7f8c8d'),  # gray
    ('truncation',         '#f39c12'),  # amber
]

NAMES = {
    'kimi-k2p6':         'Kimi K2.6',
    'deepseek-v4-flash': 'DeepSeek V4 Flash',
    'glm-5p1':           'GLM 5.1',
    'qwen3p7-plus':      'Qwen 3.7 Plus',
    'minimax-m2p7':      'Minimax M2.7',
}


def compute_matrix(analysis):
    """Return (models_ordered, matrix, totals)."""
    per_model = analysis['per_model_summary']
    keys = [m for m in per_model.keys() if m not in EXCLUDE]
    models_ordered = sorted(keys, key=lambda m: per_model[m]['failure_rate'])
    matrix = np.zeros((len(CATEGORIES), len(models_ordered)))
    totals = []
    for j, m in enumerate(models_ordered):
        breakdown = per_model[m]['mode_breakdown']
        total = per_model[m]['n']
        totals.append(total)
        for i, (cat, _) in enumerate(CATEGORIES):
            matrix[i, j] = breakdown.get(cat, 0) / total * 100
    return models_ordered, matrix, totals


def draw_panel(ax, analysis, phase_label):
    models_ordered, matrix, totals = compute_matrix(analysis)
    x = np.arange(len(models_ordered))
    bottom = np.zeros(len(models_ordered))

    for i, (cat, color) in enumerate(CATEGORIES):
        bars = ax.bar(x, matrix[i], bottom=bottom, label=cat, color=color, edgecolor='white', linewidth=0.6)
        for j, bar in enumerate(bars):
            h = bar.get_height()
            if h >= 6:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_y() + h / 2,
                        f'{h:.0f}%',
                        ha='center', va='center',
                        color='white' if cat != 'clean' else '#0d3d1f',
                        fontsize=8, fontweight='bold')
        bottom += matrix[i]

    labels = [f'{NAMES[m]}\n(n={t})' for m, t in zip(models_ordered, totals)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Percentage of outputs (%)', fontsize=10)
    ax.set_ylim(0, 100)
    ax.set_title(phase_label, fontsize=11)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
draw_panel(ax1, P1, 'Phase 1 (Chinese / HSK 3)')
draw_panel(ax2, P2, 'Phase 2 (English / Oxford 3000)')

# Shared legend
handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.10, 0.5),
           fontsize=10, framealpha=0.95)

fig.suptitle('Behavioral failure taxonomy: per-model output category distribution\n'
             'Models ordered by overall failure rate (most robust on left)',
             fontsize=12, y=1.02)

fig.tight_layout()

out = Path('data/heatmaps/failure-taxonomy-per-model-5model.png')
fig.savefig(out, dpi=140, bbox_inches='tight')
plt.close(fig)
print(f'Wrote {out}')

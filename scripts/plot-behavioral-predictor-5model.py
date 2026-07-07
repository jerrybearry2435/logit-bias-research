"""Plot the behavioral predictor finding: mean_baseline_completion_tokens_low_reasoning
vs averaged Phase 1 + Phase 2 failure rate, one dot per model.

5-MODEL VARIANT: excludes gpt-oss-120b. All 5 models use their low-reasoning
baseline token count (which is nearly identical to the pooled count for these
5, whose reasoning levels are inert). The fit r is recomputed on 5 points.
"""
import json
import sys
from pathlib import Path

try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

import matplotlib.pyplot as plt
import numpy as np


mp = json.loads(Path('data/model-properties.json').read_text(encoding='utf-8'))
p1 = json.loads(Path('data/analysis-experiment-results-tier3-final-n10-length-corrected.json').read_text(encoding='utf-8'))
p2 = json.loads(Path('data/analysis-experiment-results-phase2-final-n10-length-corrected.json').read_text(encoding='utf-8'))

MODELS = ['kimi-k2p6','deepseek-v4-flash','glm-5p1','qwen3p7-plus','minimax-m2p7']
NAMES = {
    'kimi-k2p6': 'Kimi K2.6',
    'deepseek-v4-flash': 'DeepSeek V4 Flash',
    'glm-5p1': 'GLM 5.1',
    'qwen3p7-plus': 'Qwen 3.7 Plus',
    'minimax-m2p7': 'Minimax M2.7',
}
COLORS = {
    'kimi-k2p6': '#c0392b',
    'deepseek-v4-flash': '#2c7a4d',
    'glm-5p1': '#8e44ad',
    'qwen3p7-plus': '#d35400',
    'minimax-m2p7': '#34495e',
}

def failrate(m):
    return (p1['per_model_summary'][m]['failure_rate'] + p2['per_model_summary'][m]['failure_rate']) / 2 * 100

xs, ys, labels, colors = [], [], [], []
for m in MODELS:
    tokens = mp[m].get('mean_baseline_completion_tokens_low_reasoning')
    if tokens is None: continue
    xs.append(tokens); ys.append(failrate(m)); labels.append(m); colors.append(COLORS[m])

fig, ax = plt.subplots(figsize=(9, 6))
ax.scatter(xs, ys, s=180, c=colors, edgecolor='black', linewidth=1.5, zorder=5)

# Best-fit line (5 models)
xs_a = np.array(xs); ys_a = np.array(ys)
slope, intercept = np.polyfit(xs_a, ys_a, 1)
fit_r = np.corrcoef(xs_a, ys_a)[0, 1]
x_line = np.linspace(0, max(xs_a) * 1.1, 100)
ax.plot(x_line, slope * x_line + intercept, '--', color='gray', alpha=0.6, lw=1.5,
        label=f'fit: y = {slope:.3f}x + {intercept:.1f}')

for x, y, m in zip(xs, ys, labels):
    if m == 'kimi-k2p6':
        ax.annotate(NAMES[m], (x, y), xytext=(8, 4), textcoords='offset points',
                    fontsize=10, fontweight='bold')
    elif m == 'deepseek-v4-flash':
        ax.annotate(NAMES[m], (x, y), xytext=(10, -16), textcoords='offset points',
                    fontsize=10, fontweight='bold')
    else:
        ax.annotate(NAMES[m], (x, y), xytext=(8, -8), textcoords='offset points',
                    fontsize=10, fontweight='bold')

ax.set_xlabel('Mean completion tokens at baseline (bias=0, reasoning=low)', fontsize=11)
ax.set_ylabel('Per-model failure rate, % (Phase 1 + Phase 2 averaged)', fontsize=11)
ax.set_title('Behavioral predictor: chattier models are more bias-fragile\n'
             f'(raw r={fit_r:+.2f}; n=5, excluding GPT-OSS 120B)',
             fontsize=11)
ax.grid(alpha=0.3)
ax.legend(loc='upper left', fontsize=9)
ax.set_xlim(0, max(xs_a) * 1.15)
ax.set_ylim(0, max(ys_a) * 1.15)

fig.tight_layout()
out = Path('data/heatmaps/behavioral-predictor-scatter-5model.png')
fig.savefig(out, dpi=140, bbox_inches='tight')
plt.close(fig)
print(f"Wrote {out}  (fit r={fit_r:+.4f})")

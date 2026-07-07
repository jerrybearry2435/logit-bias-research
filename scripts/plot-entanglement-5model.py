"""Entanglement figure for 6.1 — architecture predicts failure only via length.

5-MODEL VARIANT: excludes gpt-oss-120b from M. meta-r is recomputed on 5 models.

Each point is an architectural property. x = its correlation with generation
length; y = its correlation with failure. The near-perfect diagonal (meta-r)
shows a property predicts failure only to the extent it co-varies with length.
"""
import json, sys
from pathlib import Path
try: sys.stdout.reconfigure(encoding='utf-8')
except: pass
import matplotlib.pyplot as plt
import numpy as np

mp = json.load(open('data/model-properties.json', encoding='utf-8'))
p1 = json.load(open('data/analysis-experiment-results-tier3-final-n10-length-corrected.json', encoding='utf-8'))
p2 = json.load(open('data/analysis-experiment-results-phase2-final-n10-length-corrected.json', encoding='utf-8'))
M = ['kimi-k2p6','deepseek-v4-flash','glm-5p1','qwen3p7-plus','minimax-m2p7']
N_FULL = len(M)
def fail(m): return (p1['per_model_summary'][m]['failure_rate']+p2['per_model_summary'][m]['failure_rate'])/2*100
length = lambda m: mp[m]['mean_baseline_completion_tokens_low_reasoning']

def corr(key, target):
    xs=[];ys=[]
    for m in M:
        v = mp[m].get(key)
        if v is not None: xs.append(v); ys.append(target(m))
    if len(xs) < 4: return None, len(xs)
    if len(set(xs)) < 2: return None, len(xs)  # constant property -> undefined corr
    r = np.corrcoef(xs, ys)[0,1]
    if np.isnan(r): return None, len(xs)
    return r, len(xs)

PROPS = [
    ('params/active expert','params_per_active_expert_b'),
    ('MoE experts/token','moe_active_experts_per_token'),
    ('quantization bits','quantization_bits'),
    ('num layers','num_layers'),
    ('release year','release_year'),
    ('total params','total_params_b'),
    ('tokenizer vocab','tokenizer_vocab_size'),
    ('bias-map % vocab','bias_map_pct_of_vocab'),
]

xs, ys, labels, ns = [], [], [], []
for lbl, key in PROPS:
    rf, nf = corr(key, fail)
    rl, nl = corr(key, length)
    if rf is None or rl is None: continue
    xs.append(rl); ys.append(rf); labels.append(lbl); ns.append(nf)

xs_a = np.array(xs); ys_a = np.array(ys)
meta = np.corrcoef(xs_a, ys_a)[0,1]

# Per-label offsets to avoid collisions in the crowded clusters.
OFFSETS = {
    'params/active expert': (10, 8),
    'MoE experts/token':    (-6, 16),
    'quantization bits':    (12, -14),
    'num layers':           (8, 12),
    'release year':         (-10, -18),
    'tokenizer vocab':      (10, -14),
    'total params':         (10, 10),
    'bias-map % vocab':     (10, -6),
}

fig, ax = plt.subplots(figsize=(9, 7))
for x, y, lbl, n in zip(xs, ys, labels, ns):
    marker = 'o' if n == N_FULL else 's'
    ax.scatter(x, y, s=160, color='#95a5a6', edgecolor='black', linewidth=1.2,
               marker=marker, zorder=5)
    tag = lbl + (f' (n={n})' if n < N_FULL else '')
    dx, dy = OFFSETS.get(lbl, (8, 6))
    ha = 'right' if dx < 0 else 'left'
    ax.annotate(tag, (x, y), xytext=(dx, dy), textcoords='offset points',
                fontsize=9, fontweight='bold', ha=ha)

# trend line
slope, intercept = np.polyfit(xs_a, ys_a, 1)
xl = np.linspace(-0.7, 1.0, 100)
ax.plot(xl, slope*xl + intercept, '--', color='#2c7a4d', lw=2, alpha=0.8,
        label=f'trend (meta-r = {meta:+.2f})')

ax.axhline(0, color='gray', lw=0.6); ax.axvline(0, color='gray', lw=0.6)
ax.set_xlabel("Property's correlation with generation length", fontsize=11)
ax.set_ylabel("Property's correlation with failure rate", fontsize=11)
ax.set_title('Architecture predicts failure only through generation length\n'
             'Each point = an architectural property. Prediction of failure tracks entanglement with length.',
             fontsize=12)
ax.grid(alpha=0.3); ax.set_axisbelow(True)
ax.legend(loc='upper left', fontsize=10)
ax.set_xlim(-0.7, 1.0); ax.set_ylim(-0.45, 1.0)
# note about marker shape
ax.text(0.99, 0.02, f'circle = full data (n={N_FULL});  square = incomplete (n<{N_FULL})',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8, style='italic', color='gray')

fig.tight_layout()
out = Path('data/heatmaps/architecture-length-entanglement-5model.png')
fig.savefig(out, dpi=140, bbox_inches='tight')
plt.close(fig)
print(f'Wrote {out}  (meta-r={meta:+.2f})')

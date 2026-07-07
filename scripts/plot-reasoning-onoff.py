"""4-panel OFF-vs-ON dose-response for the 4 toggleable models (Phase 1).

Shows reasoning=none vs reasoning=on collapse rate per bias. Demonstrates that
reasoning dramatically lowers the bias threshold for most models (GLM, Qwen,
Kimi) but not DeepSeek.
"""
import json, glob, os, sys
from pathlib import Path
try: sys.stdout.reconfigure(encoding='utf-8')
except: pass
import matplotlib.pyplot as plt
import numpy as np

def rc(t, n=20):
    if not t or len(t) < 200: return 0.0
    c = {}
    for i in range(len(t)-n+1):
        g = t[i:i+n]; c[g] = c.get(g, 0) + 1
    return (max(c.values())*n)/len(t) if c else 0.0
def is_collapse(r):
    c = r.get('content','') or ''
    if len(c) < 20: return True
    if len(c) > 1000: return True
    return rc(c) > 0.10

BIAS = [0, 2.3, 4.6, 6.9, 9.2]
MODELS = [('deepseek-v4-flash','DeepSeek V4 Flash'), ('kimi-k2p6','Kimi K2.6'),
          ('glm-5p1','GLM 5.1'), ('qwen3p7-plus','Qwen 3.7 Plus')]

def rate(rows, m, b, thresh):
    sub = [r for r in rows if r['model']==m and r['bias_value']==b]
    return sum(1 for r in sub if is_collapse2(r, thresh))/len(sub)*100 if sub else np.nan

def is_collapse2(r, thresh):
    c = r.get('content','') or ''
    if len(c) < 20: return True
    if len(c) > thresh: return True
    return rc(c) > 0.10

PHASES = [
    ('phase1', 'Phase 1 (Chinese)', 'data/experiment-results-tier3-final-n10.jsonl', 1000),
    ('phase2', 'Phase 2 (English)', 'data/experiment-results-phase2-final-n10.jsonl', 4000),
]

for tag, plabel, onfile, thresh in PHASES:
    nf = sorted(glob.glob(f'data/experiment-results-reasoning-none-{tag}-*.jsonl'), key=os.path.getmtime)[-1]
    none = [json.loads(l) for l in open(nf, encoding='utf-8') if l.strip()]
    none = [r for r in none if not r.get('error')]
    on = [json.loads(l) for l in open(onfile, encoding='utf-8') if l.strip()]
    on = [r for r in on if not r.get('error')]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), sharey=True)
    for ax, (mk, label) in zip(axes, MODELS):
        off = [rate(none, mk, b, thresh) for b in BIAS]
        onv = [rate(on, mk, b, thresh) for b in BIAS]
        ax.plot(BIAS, onv, 'o-', color='#c0392b', lw=2.5, markersize=7, label='reasoning ON')
        ax.plot(BIAS, off, 's--', color='#2980b9', lw=2.5, markersize=7, label='reasoning OFF (none)')
        ax.fill_between(BIAS, off, onv, where=[o>=f for o,f in zip(onv,off)], color='#c0392b', alpha=0.12)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel('bias value', fontsize=10)
        ax.set_ylim(-5, 105)
        ax.grid(alpha=0.3, linestyle='--'); ax.set_axisbelow(True)
        if ax is axes[0]:
            ax.set_ylabel('collapse rate (%)', fontsize=11)
            ax.legend(loc='upper left', fontsize=9)
    fig.suptitle(f'Reasoning ON vs OFF — collapse rate by bias ({plabel}, toggleable models)\n'
                 'Reasoning lowers the collapse threshold for GLM, Qwen, Kimi — but not DeepSeek',
                 fontsize=13, y=1.06)
    fig.tight_layout()
    out = Path(f'data/heatmaps/reasoning-onoff-{tag}.png')
    fig.savefig(out, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {out}')

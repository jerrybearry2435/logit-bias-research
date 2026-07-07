"""Correlation-ranking figure for 6.1 — the 'elimination' story.

5-MODEL VARIANT: excludes gpt-oss-120b from the model list M.

Every candidate predictor vs P1+P2 failure, ranked by |r|, color-coded by
category. Shows baseline generation length (chattiness) on top, with every
other property visibly weaker and flagged (architectural confound / n<5
unreliable / behavioral style that doesn't predict).
"""
import json, sys, re, math
from pathlib import Path
from collections import Counter
try: sys.stdout.reconfigure(encoding='utf-8')
except: pass
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

mp = json.load(open('data/model-properties.json', encoding='utf-8'))
p1 = json.load(open('data/analysis-experiment-results-tier3-final-n10-length-corrected.json', encoding='utf-8'))
p2 = json.load(open('data/analysis-experiment-results-phase2-final-n10-length-corrected.json', encoding='utf-8'))
M = ['kimi-k2p6','deepseek-v4-flash','glm-5p1','qwen3p7-plus','minimax-m2p7']
N_FULL = len(M)
def fail(m): return (p1['per_model_summary'][m]['failure_rate']+p2['per_model_summary'][m]['failure_rate'])/2*100
Y = {m: fail(m) for m in M}

# Derive baseline style variables from bias=0 outputs
rows = [json.loads(l) for l in open('data/experiment-results-tier3-final-n10.jsonl', encoding='utf-8') if l.strip()]
rows = [r for r in rows if not r.get('error') and r['bias_value']==0]
def char_entropy(t):
    if not t: return 0
    c = Counter(t); n = len(t)
    return -sum((v/n)*math.log2(v/n) for v in c.values())
derived = {}
for m in M:
    outs = [r.get('content','') or '' for r in rows if r['model']==m and 20 <= len(r.get('content','') or '') <= 1000]
    if not outs: continue
    ttr=[];sl=[];pd=[];en=[]
    for t in outs:
        ch=list(t); ttr.append(len(set(ch))/len(ch) if ch else 0)
        sents=[s for s in re.split(r'[。！？]',t) if s.strip()]; sl.append(len(t)/max(len(sents),1))
        pd.append(sum(1 for c in t if c in '，。！？、；：')/len(t) if t else 0); en.append(char_entropy(t))
    derived[m] = {'type_token_ratio':np.mean(ttr),'mean_sentence_len':np.mean(sl),
                  'punct_density':np.mean(pd),'char_entropy':np.mean(en)}

def corr(getter):
    xs=[];ys=[]
    for m in M:
        v = getter(m)
        if v is not None: xs.append(v); ys.append(Y[m])
    if len(xs) < 3 or len(set(xs)) < 2: return None, 0
    return np.corrcoef(xs, ys)[0,1], len(xs)

# (label, getter, category)  category: LENGTH / style / arch
CANDIDATES = [
    ('Baseline generation length',      lambda m: mp[m]['mean_baseline_completion_tokens_low_reasoning'], 'LENGTH'),
    ('quantization bits',               lambda m: mp[m].get('quantization_bits'), 'arch'),
    ('params per active expert',        lambda m: mp[m].get('params_per_active_expert_b'), 'arch'),
    ('MoE active experts/token',        lambda m: mp[m].get('moe_active_experts_per_token'), 'arch'),
    ('num layers',                      lambda m: mp[m].get('num_layers'), 'arch'),
    ('release year',                    lambda m: mp[m].get('release_year'), 'arch'),
    ('total params',                    lambda m: mp[m].get('total_params_b'), 'arch'),
    ('tokenizer vocab size',            lambda m: mp[m].get('tokenizer_vocab_size'), 'arch'),
    ('bias-map % of vocab',             lambda m: mp[m].get('bias_map_pct_of_vocab'), 'arch'),
    ('context window',                  lambda m: mp[m].get('context_window'), 'arch'),
    ('FLOPs per token',                 lambda m: mp[m].get('flops_per_token_estimate_gflops'), 'arch'),
    ('punctuation density',             lambda m: derived[m]['punct_density'], 'style'),
    ('vocab diversity (TTR)',           lambda m: derived[m]['type_token_ratio'], 'style'),
    ('char entropy',                    lambda m: derived[m]['char_entropy'], 'style'),
    ('mean sentence length',            lambda m: derived[m]['mean_sentence_len'], 'style'),
]

items = []
for label, getter, cat in CANDIDATES:
    r, n = corr(getter)
    if r is None: continue
    items.append((abs(r), r, label, cat, n))
items.sort()  # ascending so largest ends up at top of horizontal bars

COLORS = {'LENGTH':'#2c7a4d', 'style':'#8fd4a8', 'arch':'#95a5a6'}
fig, ax = plt.subplots(figsize=(10, 7))
ylabels = []
for i, (ar, r, label, cat, n) in enumerate(items):
    color = COLORS[cat]
    hatch = '////' if n < N_FULL else None
    ax.barh(i, r, color=color, edgecolor='black', linewidth=0.8, hatch=hatch, zorder=3)
    tag = f'{label}' + (f'  (n={n})' if n < N_FULL else '')
    ylabels.append(tag)
    ax.text(r + (0.02 if r>=0 else -0.02), i, f'{r:+.2f}',
            va='center', ha='left' if r>=0 else 'right', fontsize=9, fontweight='bold')

ax.set_yticks(range(len(items)))
ax.set_yticklabels(ylabels, fontsize=10)
ax.axvline(0, color='black', lw=0.8)
ax.set_xlim(-0.8, 1.15)
ax.set_xlabel('Correlation with per-model failure rate (Phase 1 + Phase 2)', fontsize=11)
ax.set_title('Only baseline generation length reliably predicts fragility\n'
             f'Every measured property vs failure (n={N_FULL} unless noted; hatched = data not available for all models)',
             fontsize=12)
ax.grid(axis='x', alpha=0.3)
ax.set_axisbelow(True)

legend = [mpatches.Patch(color=COLORS['LENGTH'], label='Behavioral: generation length'),
          mpatches.Patch(color=COLORS['style'], label='Behavioral: output style/diversity'),
          mpatches.Patch(color=COLORS['arch'], label='Architectural'),
          mpatches.Patch(facecolor='white', edgecolor='black', hatch='////', label='Data not available for all models')]
ax.legend(handles=legend, loc='lower right', fontsize=9, framealpha=0.95)

fig.tight_layout()
out = Path('data/heatmaps/correlation-ranking-5model.png')
fig.savefig(out, dpi=140, bbox_inches='tight')
plt.close(fig)
print(f'Wrote {out}')

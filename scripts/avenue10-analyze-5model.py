"""Analyze Avenue 10 (math) results — CONTENT-ONLY classifier.

5-MODEL VARIANT: excludes gpt-oss-120b from the MODELS list. The subplot grid
stays 2x3 but the unused 6th panel is hidden.

The original version of this script used the runtime failure_mode from the JSONL,
which computes rep_coverage on reasoning+content combined. That systematically
under-counts collapse for models with long reasoning (esp. Minimax: 42% actual vs
9% under runtime). This version reclassifies each row using content-only rep
coverage + a content_length > 4000 silent_degradation gate, matching Phase 2.

Per (model, bias, reasoning) cell, compute:
  - collapse_rate (content-only classifier)
  - correctness_rate (correct=true, from ground-truth answer match)
  - correctness_among_non_collapsed

Compare against Phase 2 (simplification) failure rates per (model, bias, reasoning) cell.

Generate:
  - Per-model dose-response: simplification collapse vs math collapse vs math correctness
  - Summary table per model
"""
import json
import sys
from pathlib import Path
from collections import defaultdict
import glob, os

try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

import matplotlib.pyplot as plt
import numpy as np

def load_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line: rows.append(json.loads(line))
    return rows

def newest(pattern):
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    return files[0] if files else None

# Content-only classifier: 10% rep coverage on content with 200-char short-text
# gate, plus content_length > 4000 silent_degradation gate (matches Phase 2).
CONTENT_LENGTH_GATE = 4000
def content_rep_coverage(text, ngram_len=20):
    if not text or len(text) < 200: return 0.0
    counts = {}
    for i in range(len(text) - ngram_len + 1):
        g = text[i:i+ngram_len]
        counts[g] = counts.get(g, 0) + 1
    return (max(counts.values()) * ngram_len) / len(text) if counts else 0.0

def is_collapse(row):
    content = row.get('content', '') or ''
    if len(content) < 20: return True  # refusal
    if len(content) > CONTENT_LENGTH_GATE: return True  # silent_degradation
    # Repetition only counts as a real collapse if the output actually spiraled
    # to the token limit. Short, complete (finish=stop) math solutions often trip
    # the rep-coverage metric on natural notation while being correct — those are
    # false positives, not collapses.
    return content_rep_coverage(content) > 0.10 and row.get('finish_reason') == 'length'

# Find newest math result files (tier3 + tier3-topup)
math_files = []
t3 = newest('data/experiment-results-tier3-math-*.jsonl')
tt = newest('data/experiment-results-tier3-topup-math-*.jsonl')
if t3: math_files.append(t3)
if tt: math_files.append(tt)

if not math_files:
    print("No math result files found yet.")
    sys.exit(0)

print(f"Loading math results from: {math_files}")
rows = []
for f in math_files: rows.extend(load_jsonl(f))
print(f"Total math rows: {len(rows)}")

# Group by (model, bias, reasoning)
math_cells = defaultdict(list)
for r in rows:
    if r.get('error'): continue
    key = (r['model'], r['bias_value'], r['reasoning'])
    math_cells[key].append(r)

# Load Phase 2 analysis for comparison — use LENGTH-CORRECTED version so both
# lines on the plot use compatible content-only classifiers.
p2 = json.load(open('data/analysis-experiment-results-phase2-final-n10-length-corrected.json', encoding='utf-8'))
p2_cells = {(c['model'], c['bias'], c['reasoning']): c for c in p2['cells']}

MODELS = [('deepseek-v4-flash','DeepSeek V4 Flash'),
          ('glm-5p1','GLM 5.1'),
          ('kimi-k2p6','Kimi K2.6'),
          ('qwen3p7-plus','Qwen 3.7 Plus'),
          ('minimax-m2p7','Minimax M2.7')]
BIASES = [0, 2.3, 4.6, 6.9, 9.2]
REASONING = ['low','medium','high']

# Per-model summary table
print("\n=== Per-model overall failure & correctness (math task) ===")
print(f"{'model':<22} {'n':>5} {'math_collapse':>15} {'math_correct':>15} {'cleanmath_correct':>20} {'P2_collapse':>13}")
math_summary = {}
for mk, name in MODELS:
    all_calls = [r for k, rs in math_cells.items() if k[0]==mk for r in rs]
    if not all_calls: continue
    collapses = [r for r in all_calls if is_collapse(r)]
    corrects = [r for r in all_calls if r.get('correct')]
    clean = [r for r in all_calls if not is_collapse(r)]
    clean_corrects = [r for r in clean if r.get('correct')]
    math_summary[mk] = {
        'n': len(all_calls),
        'collapse_rate': len(collapses)/len(all_calls),
        'correct_rate': len(corrects)/len(all_calls),
        'clean_correct_rate': len(clean_corrects)/max(len(clean),1),
    }
    # Phase 2 collapse rate (already computed)
    p2_collapse = sum(c['failure_rate'] for k,c in p2_cells.items() if k[0]==mk) / max(sum(1 for k in p2_cells if k[0]==mk), 1)
    print(f"  {mk:<20} {len(all_calls):>5}  {len(collapses)/len(all_calls)*100:>13.1f}%  {len(corrects)/len(all_calls)*100:>13.1f}%  {len(clean_corrects)/max(len(clean),1)*100:>18.1f}%  {p2_collapse*100:>11.1f}%")

# Per-cell dose-response data
print("\n=== Math dose-response by model (all reasoning averaged) ===")
print(f"{'model':<22}  bias=0   2.3   4.6   6.9   9.2   [coll% / corr%]")
for mk, name in MODELS:
    parts = []
    for b in BIASES:
        rs = [r for r in rows if r['model']==mk and r['bias_value']==b and not r.get('error')]
        if not rs:
            parts.append("---")
            continue
        coll = sum(1 for r in rs if is_collapse(r)) / len(rs)
        corr = sum(1 for r in rs if r.get('correct')) / len(rs)
        parts.append(f"{coll*100:>3.0f}/{corr*100:>3.0f}")
    print(f"  {mk:<20}  " + "  ".join(parts))

# Compare math collapse to simplification collapse at the same (model, bias, reasoning) cells
print("\n=== Math collapse vs Phase 2 (English simplification) collapse, averaged across reasoning ===")
print(f"{'model':<22}  bias=0   2.3   4.6   6.9   9.2   [math% / simp%]")
for mk, name in MODELS:
    parts = []
    for b in BIASES:
        rs = [r for r in rows if r['model']==mk and r['bias_value']==b and not r.get('error')]
        if not rs:
            parts.append("---")
            continue
        coll_math = sum(1 for r in rs if is_collapse(r)) / len(rs)
        # Phase 2 cells at this (model, bias)
        p2_for_cell = [c['failure_rate'] for k,c in p2_cells.items() if k[0]==mk and k[1]==b]
        simp = sum(p2_for_cell)/max(len(p2_for_cell),1) if p2_for_cell else 0
        parts.append(f"{coll_math*100:>3.0f}/{simp*100:>3.0f}")
    print(f"  {mk:<20}  " + "  ".join(parts))


# Plot: math collapse + correctness + simplification overlay per model
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
for idx, (mk, label) in enumerate(MODELS):
    ax = axes[idx//3, idx%3]
    math_collapse = []
    math_correct = []
    simp_collapse = []
    for b in BIASES:
        rs = [r for r in rows if r['model']==mk and r['bias_value']==b and not r.get('error')]
        if rs:
            math_collapse.append(sum(1 for r in rs if is_collapse(r)) / len(rs) * 100)
            math_correct.append(sum(1 for r in rs if r.get('correct')) / len(rs) * 100)
        else:
            math_collapse.append(None); math_correct.append(None)
        p2_for_cell = [c['failure_rate'] for k,c in p2_cells.items() if k[0]==mk and k[1]==b]
        simp_collapse.append(sum(p2_for_cell)/max(len(p2_for_cell),1) * 100 if p2_for_cell else None)

    ax.plot(BIASES, math_collapse, 'o-', label='Math: collapse %', color='#c0392b', lw=2)
    ax.plot(BIASES, math_correct, 's-', label='Math: correct %', color='#2980b9', lw=2)
    ax.plot(BIASES, simp_collapse, '^--', label='Phase 2 (English simplification): collapse %', color='gray', lw=1.5, alpha=0.7)
    ax.set_title(label, fontsize=11)
    ax.set_xlabel('bias value')
    if idx % 3 == 0: ax.set_ylabel('rate (%)')
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)
# Hide the unused 6th panel (5 models in a 2x3 grid).
for j in range(len(MODELS), 6):
    axes[j//3, j%3].axis('off')
# Single shared legend below the panels so it doesn't cover any model's data.
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=10, framealpha=0.95, bbox_to_anchor=(0.5, -0.02))
fig.suptitle('Phase 3 math task vs Phase 2 English simplification — collapse and correctness vs bias', fontsize=13, y=1.00)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = Path('data/heatmaps/avenue10-math-vs-simplification-5model.png')
fig.savefig(out, dpi=140, bbox_inches='tight')
plt.close(fig)
print(f"\nWrote {out}")

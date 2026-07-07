# Logit-bias-induced collapse in reasoning models

Research artifacts for the study *"Logit-bias-induced collapse is predicted by a reasoning model's verbosity."*

This repo contains the experiment runners, raw output logs, analysis scripts, and
figures behind the paper ([`paper-draft.md`](paper-draft.md)). It is provided for
transparency and reference — see the note on dependencies below before attempting to
re-run.

## What the study tested

Positive `logit_bias` was applied to a curated vocabulary class (HSK 1–3 for Chinese,
Oxford 3000 for English) across 5 open-source reasoning models served by Fireworks AI,
swept over 5 bias values × reasoning settings, N=10. Three phases:

- **Phase 1** — Chinese explanation prompts, HSK 1–3 bias map
- **Phase 2** — English explanation prompts, Oxford 3000 bias map
- **Phase 3** — AMC-level math problems, Oxford 3000 bias map

**Model panel:** GLM 5.1, Kimi K2.6, Minimax M2.7, Qwen 3.7 Plus, and DeepSeek V4 Flash.

GPT-OSS 120B was also run but is **excluded from the final panel and from this repo's
data**: it is the only model with functional (non-toggle) reasoning modes, which makes it
non-comparable in the single-point cross-model analysis. Some runner scripts still list
it in their model config, but no GPT-OSS data is included here. The `-5model` variants of
the plot/analysis scripts (e.g. `plot-entanglement-5model.py`) generate the figures used
in the paper.

## Repository layout

```
scripts/    experiment runners, analysis, and figure-generation code
data/       bias maps, raw result logs (JSONL), per-cell analysis (JSON), input topics
data/heatmaps/   all figures referenced by the paper
paper-draft.md   the paper
```

### Scripts

| File | Role |
|---|---|
| `experiment-runner.js` | Main runner (Phase 1 Chinese / Phase 2 English) |
| `experiment-runner-math.js` | Phase 3 math runner |
| `reasoning-none-control.js` | Reasoning-off control (4 toggleable models) |
| `analyze-results.js` | Per-cell failure-rate analysis |
| `avenue10-analyze.py` | Phase 3 math analysis (content-only collapse classifier) |
| `build-oxford-bias-map.py` | Per-tokenizer Oxford 3000 bias-map construction |
| `extract-hsk-tokens.py` | Per-tokenizer HSK 1–3 bias-map construction |
| `plot-behavioral-predictor.py` | Baseline verbosity vs failure scatter |
| `plot-correlation-ranking.py` | Every measured property vs failure |
| `plot-entanglement.py` | Architecture-predicts-failure-only-through-length figure |
| `plot-reasoning-onoff.py` | Reasoning on/off dose-response |

### Canonical data files

The full run produced many intermediate tiers (pilots, top-ups). The files the paper's
final numbers come from are:

- `data/experiment-results-tier3-final-n10.jsonl` — Phase 1 (Chinese), final N=10
- `data/experiment-results-phase2-final-n10.jsonl` — Phase 2 (English), final N=10
- `data/experiment-results-tier3-math-*.jsonl` (+ `-topup-`) — Phase 3 (math)
- `data/experiment-results-reasoning-none-phase{1,2}-*.jsonl` — reasoning-off control
- `data/analysis-experiment-results-*-final-n10-length-corrected.json` — analyzed cells

Earlier `tier1`/`tier2` files are pilot runs kept for the full data trail.

## Re-running

The runners read a Fireworks API key from the environment:

```bash
export FIREWORKS_API_KEY=...     # never committed; see .gitignore
node scripts/experiment-runner.js
```

**Dependency note:** the runners were executed inside a larger parent project and import
a helper (`../dist/hsk-checker`) for HSK vocabulary scoring that is not included here.
The scripts are provided as-is for reference and to document exact prompts, parameters,
bias-map construction, and the failure classifier — not as a one-command reproduction.
The raw logs in `data/` cover the 5-model panel (GPT-OSS excluded, as noted above).

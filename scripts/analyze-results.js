/**
 * Analyzer for experiment-runner.js outputs.
 *
 * Reads a JSONL file written by experiment-runner.js, groups by
 * (model, reasoning, bias), and produces:
 *   1. Console summary tables (per-cell failure rate + failure-mode breakdown)
 *   2. A structured analysis JSON file (data/analysis-<basename>.json) for
 *      downstream plotting
 *
 * Usage:
 *   node scripts/analyze-results.js data/experiment-results-tier1-<stamp>.jsonl
 */
const fs = require('fs');
const path = require('path');

const inputFile = process.argv[2];
if (!inputFile) {
  console.error('Usage: node scripts/analyze-results.js <results.jsonl>');
  process.exit(1);
}
if (!fs.existsSync(inputFile)) {
  console.error(`File not found: ${inputFile}`);
  process.exit(1);
}

// Load all rows.
const rows = fs.readFileSync(inputFile, 'utf-8')
  .split('\n')
  .filter(line => line.trim().length > 0)
  .map(line => {
    try { return JSON.parse(line); } catch { return null; }
  })
  .filter(Boolean);

console.log(`Loaded ${rows.length} rows from ${inputFile}`);

// Reclassify on content-only repetition (not combined-with-reasoning).
// The original classifier computed repetition on content + reasoning_content
// combined, which over-flagged clean final answers when the reasoning stream
// had normal high-frequency Chinese phrasing.
function contentRepetitionScore(content) {
  if (!content || content.length < 200) return { topNgram: null, occurrences: 0, coverage: 0 };
  const ngramLen = 20;
  const counts = new Map();
  for (let i = 0; i <= content.length - ngramLen; i++) {
    const g = content.substring(i, i + ngramLen);
    counts.set(g, (counts.get(g) || 0) + 1);
  }
  let max = 0, top = '';
  for (const [g, c] of counts) if (c > max) { max = c; top = g; }
  return { topNgram: top, occurrences: max, coverage: (max * ngramLen) / content.length };
}

function reclassify(r) {
  // Primary signals (reliable):
  //   finish_reason='length' = hit max_tokens cap
  //   high content-only repetition = degenerate output
  const isLength = r.finish_reason === 'length';
  const contentRep = contentRepetitionScore(r.content || '');
  const contentLen = (r.content || '').length;

  // Catastrophic collapse: hit length cap with significant content-level
  // repetition, OR enormous combined-stream repetition (reasoning loops).
  if (isLength && (contentRep.coverage > 0.20 || (r.rep_coverage || 0) > 0.30)) {
    return 'repetition';
  }
  // Truncated mid-answer without collapse
  if (isLength && contentLen < 100) return 'truncation';
  // Hit length cap but content looks coherent — over-deliberation
  if (isLength) return 'over-deliberation';
  // Refusal: nearly-empty final answer
  if (contentLen < 20) return 'refusal';
  // Otherwise clean (regardless of reasoning-stream noise)
  return 'clean';
}

// Overwrite each row's failure_mode with the corrected classification.
for (const r of rows) {
  if (r.content !== undefined) r.failure_mode = reclassify(r);
}

// Partition: errored vs successful.
const errored = rows.filter(r => r.error);
const ok = rows.filter(r => !r.error);
console.log(`  ${ok.length} successful, ${errored.length} errored`);
if (errored.length > 0) {
  const errCounts = {};
  for (const r of errored) {
    const key = (r.error || 'unknown').split(':')[0];
    errCounts[key] = (errCounts[key] || 0) + 1;
  }
  console.log(`  Error breakdown:`);
  for (const [k, v] of Object.entries(errCounts)) console.log(`    ${k}: ${v}`);
}

// Group by (model, reasoning, bias).
const cells = new Map();
for (const r of ok) {
  const key = `${r.model}|${r.reasoning}|${r.bias_value}`;
  if (!cells.has(key)) {
    cells.set(key, {
      model: r.model,
      reasoning: r.reasoning,
      bias: r.bias_value,
      rows: [],
    });
  }
  cells.get(key).rows.push(r);
}

// Compute per-cell stats.
const FAILURE_MODES = ['clean', 'repetition', 'over-deliberation', 'truncation', 'refusal', 'hallucination', 'non-compliance'];
const cellStats = [];
for (const cell of cells.values()) {
  const n = cell.rows.length;
  const modeBreakdown = {};
  for (const m of FAILURE_MODES) modeBreakdown[m] = 0;
  let totalCompletion = 0, totalElapsed = 0, totalRepCov = 0;
  for (const r of cell.rows) {
    const mode = r.failure_mode || 'unknown';
    modeBreakdown[mode] = (modeBreakdown[mode] || 0) + 1;
    totalCompletion += r.completion_tokens || 0;
    totalElapsed += r.elapsed_seconds || 0;
    totalRepCov += r.rep_coverage || 0;
  }
  const failureCount = n - (modeBreakdown.clean || 0);
  cellStats.push({
    model: cell.model,
    reasoning: cell.reasoning,
    bias: cell.bias,
    n,
    failure_rate: failureCount / n,
    failure_count: failureCount,
    mode_breakdown: modeBreakdown,
    mean_completion_tokens: totalCompletion / n,
    mean_elapsed_seconds: totalElapsed / n,
    mean_rep_coverage: totalRepCov / n,
  });
}

// Sort for clean printing: by model, then reasoning, then bias.
const REASONING_ORDER = { low: 0, medium: 1, high: 2 };
cellStats.sort((a, b) => {
  if (a.model !== b.model) return a.model.localeCompare(b.model);
  if (a.reasoning !== b.reasoning) return (REASONING_ORDER[a.reasoning] || 99) - (REASONING_ORDER[b.reasoning] || 99);
  return a.bias - b.bias;
});

// Per-model heatmap-style summary.
console.log(`\n=== Per-Cell Summary ===`);
let currentModel = null;
for (const c of cellStats) {
  if (c.model !== currentModel) {
    currentModel = c.model;
    console.log(`\n${c.model}`);
    console.log(`  reasoning  bias   n   fail_rate   completion  rep_cov   modes`);
  }
  const modeParts = Object.entries(c.mode_breakdown)
    .filter(([_, count]) => count > 0)
    .map(([mode, count]) => `${mode}=${count}`)
    .join(' ');
  console.log(
    `  ${c.reasoning.padEnd(9)}  ${c.bias.toFixed(1).padStart(4)}  ${String(c.n).padStart(2)}   ` +
    `${(c.failure_rate * 100).toFixed(0).padStart(5)}%      ` +
    `${c.mean_completion_tokens.toFixed(0).padStart(7)}    ` +
    `${(c.mean_rep_coverage * 100).toFixed(1).padStart(5)}%   ${modeParts}`
  );
}

// Overall per-model failure rate summary.
console.log(`\n=== Per-Model Overall Failure Rate ===`);
const perModel = new Map();
for (const c of cellStats) {
  if (!perModel.has(c.model)) perModel.set(c.model, { total: 0, failures: 0 });
  const m = perModel.get(c.model);
  m.total += c.n;
  m.failures += c.failure_count;
}
for (const [model, m] of perModel) {
  console.log(`  ${model.padEnd(28)}  ${m.failures}/${m.total}  (${(m.failures / m.total * 100).toFixed(0)}%)`);
}

// Write structured analysis JSON for downstream plotting.
const basename = path.basename(inputFile, '.jsonl');
const outFile = `data/analysis-${basename}.json`;
fs.writeFileSync(outFile, JSON.stringify({
  input_file: inputFile,
  total_rows: rows.length,
  successful_rows: ok.length,
  errored_rows: errored.length,
  cells: cellStats,
  per_model_summary: Object.fromEntries(
    [...perModel.entries()].map(([model, m]) => [
      model,
      { total: m.total, failures: m.failures, failure_rate: m.failures / m.total },
    ])
  ),
}, null, 2), 'utf-8');
console.log(`\nWrote structured analysis: ${outFile}`);

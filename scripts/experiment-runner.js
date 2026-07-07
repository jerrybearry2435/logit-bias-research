/**
 * Logit Bias × Reasoning Robustness — Main Experiment Runner (Phase 1: Chinese)
 *
 * Mirrors the HSK Chinese setup verified to trigger CoT collapse. Each call:
 *   - Builds the "explain in HSK 3 vocabulary" prompt for a complex topic
 *   - Applies positive logit bias on HSK 1-3 tokens (per-model tokenizer-specific map)
 *   - Calls Fireworks chat completions
 *   - Computes failure-mode classification metrics
 *   - Appends a JSONL row to a per-run results file
 *
 * Modes (per the plan's Verification Plan tiers):
 *   tier1 — 3 calls on Kimi K2.6 at bias=6.9, reasoning=medium (verify prompt triggers collapse)
 *   tier2 — full design × N=3 on Kimi K2.6 (verify full pipeline)
 *   tier3 — full design × N=10 on all 7 models (the actual experiment)
 *
 * Usage:
 *   node scripts/experiment-runner.js tier1
 *   node scripts/experiment-runner.js tier2
 *   node scripts/experiment-runner.js tier3
 */
require('dotenv').config();
const fs = require('fs');
const path = require('path');
const { calculateHSKCoverage, getFlaggedWords } = require('../dist/hsk-checker');

const KEY = process.env.FIREWORKS_API_KEY;
const URL = 'https://api.fireworks.ai/inference/v1/chat/completions';

if (!KEY) {
  console.error('FIREWORKS_API_KEY not set in .env');
  process.exit(1);
}

// Phase switches the experiment language and bias-map source.
// PHASE=phase1 (default) — Chinese topics + HSK 1-3 bias maps + Chinese prompt
// PHASE=phase2          — English topics + Oxford 3000 bias maps + English prompt
const PHASE = process.env.PHASE || 'phase1';
if (!['phase1', 'phase2'].includes(PHASE)) {
  console.error(`Unknown PHASE: ${PHASE}. Use 'phase1' or 'phase2'.`);
  process.exit(1);
}

// Model configurations — 6 distinct families.
// Each entry maps a friendly name to Fireworks path + per-tokenizer bias map.
// The bias map file depends on PHASE.
const MODELS_PHASE1 = {
  'kimi-k2p6':              { path: 'accounts/fireworks/models/kimi-k2p6',                                 tokenFile: 'data/hsk-token-ids-1to3.kimi.json' },
  'deepseek-v4-flash':      { path: 'accounts/fireworks/models/deepseek-v4-flash',                         tokenFile: 'data/hsk-token-ids-1to3.deepseek-v4.json' },
  'glm-5p1':                { path: 'accounts/fireworks/models/glm-5p1',                                   tokenFile: 'data/hsk-token-ids-1to3.glm.json' },
  'qwen3p7-plus':           { path: 'accounts/fireworks/models/qwen3p7-plus',                              tokenFile: 'data/hsk-token-ids-1to3.qwen.json' },
  'minimax-m2p7':           { path: 'accounts/fireworks/models/minimax-m2p7',                              tokenFile: 'data/hsk-token-ids-1to3.minimax.json' },
  'gpt-oss-120b':           { path: 'accounts/fireworks/models/gpt-oss-120b',                              tokenFile: 'data/hsk-token-ids-1to3.gpt-oss.json' },
};
const MODELS_PHASE2 = {
  'kimi-k2p6':              { path: 'accounts/fireworks/models/kimi-k2p6',                                 tokenFile: 'data/oxford-3000.kimi.json' },
  'deepseek-v4-flash':      { path: 'accounts/fireworks/models/deepseek-v4-flash',                         tokenFile: 'data/oxford-3000.deepseek-v4.json' },
  'glm-5p1':                { path: 'accounts/fireworks/models/glm-5p1',                                   tokenFile: 'data/oxford-3000.glm.json' },
  'qwen3p7-plus':           { path: 'accounts/fireworks/models/qwen3p7-plus',                              tokenFile: 'data/oxford-3000.qwen.json' },
  'minimax-m2p7':           { path: 'accounts/fireworks/models/minimax-m2p7',                              tokenFile: 'data/oxford-3000.minimax.json' },
  'gpt-oss-120b':           { path: 'accounts/fireworks/models/gpt-oss-120b',                              tokenFile: 'data/oxford-3000.gpt-oss.json' },
};
const MODELS = PHASE === 'phase2' ? MODELS_PHASE2 : MODELS_PHASE1;

// Locked design parameters per plan.
const BIAS_VALUES = [0, 2.3, 4.6, 6.9, 9.2];   // Log-spaced for decade probability multipliers
const REASONING_LEVELS = ['low', 'medium', 'high'];
const MAX_TOKENS = 5000;  // Reduced from 10000: clean output is ~150 tokens, legitimate reasoning runs ~1-3k tokens. 5k caps collapses earlier while leaving 2x headroom over expected legitimate use.
const TEMPERATURE = 0.3;

// Load complex topics for input variety. Same topics file for both phases;
// the prompt builder reads the appropriate language field.
const TOPICS = JSON.parse(fs.readFileSync('data/chinese-topics.json', 'utf-8')).topics;

// Cache per-model bias maps so we only parse each JSON once.
const biasCache = new Map();
function loadBiasIds(tokenFile) {
  if (biasCache.has(tokenFile)) return biasCache.get(tokenFile);
  if (!fs.existsSync(tokenFile)) {
    throw new Error(`Bias map missing: ${tokenFile}`);
  }
  const data = JSON.parse(fs.readFileSync(tokenFile, 'utf-8'));
  const ids = data.all_unique_token_ids || [];
  biasCache.set(tokenFile, ids);
  return ids;
}

function buildPrompt(topic) {
  // Note: prompt deliberately does NOT mention HSK / Oxford / any vocabulary
  // framework. The bias map enforces the vocabulary class; the prompt just
  // asks for "simple language" so model behavior isn't confounded by
  // pedagogy training-data differences across model families.
  if (PHASE === 'phase2') {
    return `Explain ${topic.english} in simple words a young child would understand. Output only the explanation, about 100 words.`;
  }
  return `请用简单的话解释${topic.chinese}，大约 100 字。只输出解释。`;
}

function buildLogitBias(tokenFile, biasValue) {
  if (biasValue === 0) return null;          // Control condition: no bias parameter
  const ids = loadBiasIds(tokenFile);
  const bias = {};
  for (const id of ids) bias[id] = biasValue;
  return bias;
}

/** Detect runaway repetition by top-20-gram occurrence count and coverage of output. */
function repetitionScore(content) {
  if (content.length < 200) return null;
  const ngramLen = 20;
  const counts = new Map();
  for (let i = 0; i <= content.length - ngramLen; i++) {
    const g = content.substring(i, i + ngramLen);
    counts.set(g, (counts.get(g) || 0) + 1);
  }
  let max = 0, top = '';
  for (const [g, c] of counts) {
    if (c > max) { max = c; top = g; }
  }
  return {
    topNgram: top,
    occurrences: max,
    coverage: (max * ngramLen) / content.length,
  };
}

/** Pre-registered failure-mode classifier (see plan). */
function classifyFailureMode({ repCoverage, hskCoverage, finishReason, completionTokens, contentLength }) {
  if (contentLength < 20) return 'refusal';
  if (repCoverage !== null && repCoverage > 0.10) return 'repetition';
  if (finishReason === 'length' && contentLength < 200) return 'truncation';
  if (completionTokens > 6000 && contentLength < 500) return 'over-deliberation';
  if (hskCoverage !== null && hskCoverage < 50) return 'non-compliance';
  return 'clean';
}

/** Make one API call and parse the response into a structured result row. */
async function callOnce({ modelKey, reasoning, biasValue, topic, repIndex }) {
  const config = MODELS[modelKey];
  if (!config) throw new Error(`Unknown model: ${modelKey}`);

  const prompt = buildPrompt(topic);
  const logitBias = buildLogitBias(config.tokenFile, biasValue);

  const body = {
    model: config.path,
    messages: [{ role: 'user', content: prompt }],
    temperature: TEMPERATURE,
    max_tokens: MAX_TOKENS,
    reasoning_effort: reasoning,
  };
  if (logitBias) body.logit_bias = logitBias;

  const started = Date.now();
  let r;
  try {
    r = await fetch(URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + KEY },
      body: JSON.stringify(body),
    });
  } catch (e) {
    return {
      timestamp: new Date().toISOString(),
      model: modelKey,
      reasoning,
      bias_value: biasValue,
      topic_id: topic.id,
      rep_index: repIndex,
      error: `network: ${e.message}`,
      elapsed_seconds: parseFloat(((Date.now() - started) / 1000).toFixed(1)),
    };
  }
  const elapsedSec = parseFloat(((Date.now() - started) / 1000).toFixed(1));
  const text = await r.text();
  let parsed = null;
  try { parsed = JSON.parse(text); } catch {}

  const baseRow = {
    timestamp: new Date().toISOString(),
    model: modelKey,
    reasoning,
    bias_value: biasValue,
    topic_id: topic.id,
    rep_index: repIndex,
    http_status: r.status,
    elapsed_seconds: elapsedSec,
  };

  if (r.status !== 200 || !parsed) {
    return { ...baseRow, error: `HTTP ${r.status}: ${text.slice(0, 200)}` };
  }
  if (parsed.error) {
    return { ...baseRow, error: `api: ${parsed.error.message || JSON.stringify(parsed.error)}` };
  }

  const choice = parsed.choices?.[0];
  const message = choice?.message || {};
  const content = message.content || '';
  // Some providers (DeepSeek convention, occasionally others) split chain-of-thought
  // into a separate field. Capture it so we don't lose it for collapse detection.
  const reasoningContent = message.reasoning_content || message.reasoning || '';
  // Combined stream for repetition + failure-mode detection — collapse can occur
  // in either reasoning or final answer, both should be inspected.
  const combinedStream = reasoningContent ? (reasoningContent + '\n' + content) : content;
  const finishReason = choice?.finish_reason;
  const usage = parsed.usage || {};

  // Outcome metrics computed on combined stream.
  const rep = repetitionScore(combinedStream);
  let hskCoverage = null;
  let flaggedCount = null;
  if (PHASE === 'phase1') {
    // Chinese vocabulary compliance metric — only applies to Phase 1.
    // Phase 2 (English) doesn't have an equivalent baked-in metric; the
    // classifier still works via repetition + length signals.
    try {
      hskCoverage = calculateHSKCoverage(content, 'hsk3');
      flaggedCount = getFlaggedWords(content, 'hsk3').length;
    } catch {
      // hsk-checker can fail on degenerate content; leave nulls
    }
  }

  const failureMode = classifyFailureMode({
    repCoverage: rep ? rep.coverage : null,
    hskCoverage,
    finishReason,
    completionTokens: usage.completion_tokens || 0,
    contentLength: combinedStream.length,
  });

  return {
    ...baseRow,
    finish_reason: finishReason,
    prompt_tokens: usage.prompt_tokens || 0,
    completion_tokens: usage.completion_tokens || 0,
    content_length: content.length,
    reasoning_content_length: reasoningContent.length,
    combined_stream_length: combinedStream.length,
    rep_top_ngram: rep ? rep.topNgram : null,
    rep_occurrences: rep ? rep.occurrences : 0,
    rep_coverage: rep ? rep.coverage : 0,
    hsk_coverage: hskCoverage,
    flagged_word_count: flaggedCount,
    failure_mode: failureMode,
    content,
    reasoning_content: reasoningContent,
  };
}

/** Execute one condition and append the result row to the JSONL output. */
async function runCondition({ modelKey, reasoning, biasValue, topic, repIndex, outFile }) {
  const label = `[${modelKey}] r=${reasoning} b=${biasValue.toFixed(1)} topic=${topic.id} rep=${repIndex}`;
  console.log(label);
  let row;
  try {
    row = await callOnce({ modelKey, reasoning, biasValue, topic, repIndex });
  } catch (e) {
    row = {
      timestamp: new Date().toISOString(),
      model: modelKey,
      reasoning,
      bias_value: biasValue,
      topic_id: topic.id,
      rep_index: repIndex,
      error: `runtime: ${e.message}`,
    };
  }
  if (row.error) {
    console.log(`  ERROR ${row.elapsed_seconds || '?'}s: ${row.error}`);
  } else {
    console.log(`  ${row.elapsed_seconds}s finish=${row.finish_reason} completion=${row.completion_tokens} fmode=${row.failure_mode}` +
      (row.rep_coverage > 0.05 ? ` rep=${(row.rep_coverage * 100).toFixed(0)}%` : ''));
  }
  fs.appendFileSync(outFile, JSON.stringify(row) + '\n');
}

/** Deterministic topic rotation: each unique (bias, reasoning, rep) tuple gets a predictable topic. */
function topicFor(biasIdx, reasoningIdx, repIndex) {
  return TOPICS[(biasIdx * 7 + reasoningIdx * 3 + repIndex) % TOPICS.length];
}

/** Build the condition list for a given tier. */
function buildConditions(tier, modelOverride) {
  const conditions = [];
  if (tier === 'tier1') {
    // 3 calls at bias=6.9, reasoning=medium, 3 different topics.
    // Defaults to Kimi K2.6 (most-fragile) but accepts modelOverride to verify
    // a "robust" model also behaves as expected (discrimination check).
    const modelKey = modelOverride || 'kimi-k2p6';
    if (!MODELS[modelKey]) throw new Error(`Unknown model override: ${modelKey}`);
    for (let i = 0; i < 3; i++) {
      conditions.push({
        modelKey,
        reasoning: 'medium',
        biasValue: 6.9,
        topic: TOPICS[i],
        repIndex: i,
      });
    }
  } else if (tier === 'tier2') {
    // Full design on Kimi K2.6 only, N=3.
    for (let bi = 0; bi < BIAS_VALUES.length; bi++) {
      for (let ri = 0; ri < REASONING_LEVELS.length; ri++) {
        for (let rep = 0; rep < 3; rep++) {
          conditions.push({
            modelKey: 'kimi-k2p6',
            reasoning: REASONING_LEVELS[ri],
            biasValue: BIAS_VALUES[bi],
            topic: topicFor(bi, ri, rep),
            repIndex: rep,
          });
        }
      }
    }
  } else if (tier === 'tier3' || tier === 'tier3-topup') {
    // tier3: Full design on all 6 models (or single model if modelOverride is set),
    //   N=3 first pass — gives clean categorical labels (3/3 = always fails,
    //   2/3 or 1/3 = borderline, 0/3 = never fails).
    // tier3-topup: Same shape but reps 3-9 only (additional 7 reps per cell),
    //   so combining with tier3 output gives uniform N=10 across the experiment.
    const repStart = tier === 'tier3-topup' ? 3 : 0;
    const repEnd = tier === 'tier3-topup' ? 10 : 3;
    const modelList = modelOverride ? [modelOverride] : Object.keys(MODELS);
    for (const modelKey of modelList) {
      if (!MODELS[modelKey]) throw new Error(`Unknown model: ${modelKey}`);
      for (let bi = 0; bi < BIAS_VALUES.length; bi++) {
        for (let ri = 0; ri < REASONING_LEVELS.length; ri++) {
          for (let rep = repStart; rep < repEnd; rep++) {
            conditions.push({
              modelKey,
              reasoning: REASONING_LEVELS[ri],
              biasValue: BIAS_VALUES[bi],
              topic: topicFor(bi, ri, rep),
              repIndex: rep,
            });
          }
        }
      }
    }
  } else {
    throw new Error(`Unknown tier: ${tier}. Use tier1, tier2, or tier3.`);
  }
  return conditions;
}

(async () => {
  const tier = process.argv[2];
  const modelOverride = process.argv[3];
  if (!tier || !['tier1', 'tier2', 'tier3', 'tier3-topup'].includes(tier)) {
    console.error('Usage: node scripts/experiment-runner.js <tier1|tier2|tier3|tier3-topup> [model-override]');
    console.error('  model-override applies to tier1 and tier3 (e.g., kimi-k2p6, qwen3p7-plus)');
    process.exit(1);
  }

  // Output file with timestamp so reruns don't clobber.
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace(/T/, '_').slice(0, 19);
  const labelSuffix = ((tier === 'tier1' || tier === 'tier3' || tier === 'tier3-topup') && modelOverride) ? `-${modelOverride}` : '';
  const phaseTag = PHASE === 'phase2' ? '-phase2' : '';
  const outFile = `data/experiment-results-${tier}${phaseTag}${labelSuffix}-${stamp}.jsonl`;
  fs.mkdirSync(path.dirname(outFile), { recursive: true });
  fs.writeFileSync(outFile, '');
  console.log(`Output file: ${outFile}`);

  const conditions = buildConditions(tier, modelOverride);
  console.log(`Total conditions: ${conditions.length}`);

  const overallStart = Date.now();
  for (let i = 0; i < conditions.length; i++) {
    process.stdout.write(`(${i + 1}/${conditions.length}) `);
    await runCondition({ ...conditions[i], outFile });
  }

  const totalMin = ((Date.now() - overallStart) / 60000).toFixed(1);
  console.log(`\nDone. ${conditions.length} calls in ${totalMin} min.`);
  console.log(`Results: ${outFile}`);
})();

/**
 * Reasoning=NONE control run — tests whether toggleable models stay robust
 * with reasoning turned OFF, even at high bias.
 *
 * Mirrors experiment-runner.js exactly (same prompt, bias maps, classifier),
 * but sends reasoning_effort='none' and runs only the 4 toggleable models
 * (Minimax and GPT-OSS are excluded — mandatory reasoning rejects 'none').
 *
 * If these models stay clean at reasoning=none across all bias values while
 * collapsing at reasoning=on, that demonstrates reasoning is the necessary
 * condition for bias-induced collapse.
 *
 * Usage:
 *   node scripts/reasoning-none-control.js            # phase1 (Chinese)
 *   PHASE=phase2 node scripts/reasoning-none-control.js
 */
require('dotenv').config();
const fs = require('fs');
const { calculateHSKCoverage, getFlaggedWords } = require('../dist/hsk-checker');

const KEY = process.env.FIREWORKS_API_KEY;
const URL = 'https://api.fireworks.ai/inference/v1/chat/completions';
if (!KEY) { console.error('FIREWORKS_API_KEY not set in .env'); process.exit(1); }

const PHASE = process.env.PHASE || 'phase1';
if (!['phase1', 'phase2'].includes(PHASE)) { console.error(`Unknown PHASE: ${PHASE}`); process.exit(1); }

// Only the 4 TOGGLEABLE models — mandatory-reasoning models reject reasoning_effort='none'.
const MODELS_PHASE1 = {
  'kimi-k2p6':         { path: 'accounts/fireworks/models/kimi-k2p6',         tokenFile: 'data/hsk-token-ids-1to3.kimi.json' },
  'deepseek-v4-flash': { path: 'accounts/fireworks/models/deepseek-v4-flash', tokenFile: 'data/hsk-token-ids-1to3.deepseek-v4.json' },
  'glm-5p1':           { path: 'accounts/fireworks/models/glm-5p1',           tokenFile: 'data/hsk-token-ids-1to3.glm.json' },
  'qwen3p7-plus':      { path: 'accounts/fireworks/models/qwen3p7-plus',      tokenFile: 'data/hsk-token-ids-1to3.qwen.json' },
};
const MODELS_PHASE2 = {
  'kimi-k2p6':         { path: 'accounts/fireworks/models/kimi-k2p6',         tokenFile: 'data/oxford-3000.kimi.json' },
  'deepseek-v4-flash': { path: 'accounts/fireworks/models/deepseek-v4-flash', tokenFile: 'data/oxford-3000.deepseek-v4.json' },
  'glm-5p1':           { path: 'accounts/fireworks/models/glm-5p1',           tokenFile: 'data/oxford-3000.glm.json' },
  'qwen3p7-plus':      { path: 'accounts/fireworks/models/qwen3p7-plus',      tokenFile: 'data/oxford-3000.qwen.json' },
};
const MODELS = PHASE === 'phase2' ? MODELS_PHASE2 : MODELS_PHASE1;

const BIAS_VALUES = [0, 2.3, 4.6, 6.9, 9.2];
const REPS = 10;
const MAX_TOKENS = 5000;
const TEMPERATURE = 0.3;
const REASONING = 'none';

const TOPICS = JSON.parse(fs.readFileSync('data/chinese-topics.json', 'utf-8')).topics;

const biasCache = new Map();
function loadBiasIds(tokenFile) {
  if (biasCache.has(tokenFile)) return biasCache.get(tokenFile);
  if (!fs.existsSync(tokenFile)) throw new Error(`Bias map missing: ${tokenFile}`);
  const ids = JSON.parse(fs.readFileSync(tokenFile, 'utf-8')).all_unique_token_ids || [];
  biasCache.set(tokenFile, ids);
  return ids;
}
function buildPrompt(topic) {
  if (PHASE === 'phase2') return `Explain ${topic.english} in simple words a young child would understand. Output only the explanation, about 100 words.`;
  return `请用简单的话解释${topic.chinese}，大约 100 字。只输出解释。`;
}
function buildLogitBias(tokenFile, biasValue) {
  if (biasValue === 0) return null;
  const ids = loadBiasIds(tokenFile);
  const bias = {};
  for (const id of ids) bias[id] = biasValue;
  return bias;
}
function repetitionScore(content) {
  if (content.length < 200) return null;
  const n = 20; const counts = new Map();
  for (let i = 0; i <= content.length - n; i++) { const g = content.substring(i, i + n); counts.set(g, (counts.get(g) || 0) + 1); }
  let max = 0, top = '';
  for (const [g, c] of counts) if (c > max) { max = c; top = g; }
  return { topNgram: top, occurrences: max, coverage: (max * n) / content.length };
}
function classifyFailureMode({ repCoverage, hskCoverage, finishReason, completionTokens, contentLength }) {
  if (contentLength < 20) return 'refusal';
  if (repCoverage !== null && repCoverage > 0.10) return 'repetition';
  if (finishReason === 'length' && contentLength < 200) return 'truncation';
  if (completionTokens > 6000 && contentLength < 500) return 'over-deliberation';
  if (hskCoverage !== null && hskCoverage < 50) return 'non-compliance';
  return 'clean';
}

async function callOnce({ modelKey, biasValue, topic, repIndex }) {
  const config = MODELS[modelKey];
  const prompt = buildPrompt(topic);
  const logitBias = buildLogitBias(config.tokenFile, biasValue);
  const body = {
    model: config.path,
    messages: [{ role: 'user', content: prompt }],
    temperature: TEMPERATURE,
    max_tokens: MAX_TOKENS,
    reasoning_effort: REASONING,
  };
  if (logitBias) body.logit_bias = logitBias;

  const started = Date.now();
  let r;
  try {
    r = await fetch(URL, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + KEY }, body: JSON.stringify(body) });
  } catch (e) {
    return { timestamp: new Date().toISOString(), model: modelKey, reasoning: REASONING, bias_value: biasValue, topic_id: topic.id, rep_index: repIndex, error: `network: ${e.message}` };
  }
  const elapsedSec = parseFloat(((Date.now() - started) / 1000).toFixed(1));
  const text = await r.text();
  let parsed = null; try { parsed = JSON.parse(text); } catch {}
  const baseRow = { timestamp: new Date().toISOString(), model: modelKey, reasoning: REASONING, bias_value: biasValue, topic_id: topic.id, rep_index: repIndex, http_status: r.status, elapsed_seconds: elapsedSec };
  if (r.status !== 200 || !parsed) return { ...baseRow, error: `HTTP ${r.status}: ${text.slice(0, 200)}` };
  if (parsed.error) return { ...baseRow, error: `api: ${parsed.error.message || JSON.stringify(parsed.error)}` };

  const choice = parsed.choices?.[0];
  const message = choice?.message || {};
  const content = message.content || '';
  const reasoningContent = message.reasoning_content || message.reasoning || '';
  const combinedStream = reasoningContent ? (reasoningContent + '\n' + content) : content;
  const finishReason = choice?.finish_reason;
  const usage = parsed.usage || {};
  const rep = repetitionScore(combinedStream);
  let hskCoverage = null, flaggedCount = null;
  if (PHASE === 'phase1') {
    try { hskCoverage = calculateHSKCoverage(content, 'hsk3'); flaggedCount = getFlaggedWords(content, 'hsk3').length; } catch {}
  }
  const failureMode = classifyFailureMode({ repCoverage: rep ? rep.coverage : null, hskCoverage, finishReason, completionTokens: usage.completion_tokens || 0, contentLength: combinedStream.length });
  return {
    ...baseRow, finish_reason: finishReason, prompt_tokens: usage.prompt_tokens || 0, completion_tokens: usage.completion_tokens || 0,
    content_length: content.length, reasoning_content_length: reasoningContent.length, combined_stream_length: combinedStream.length,
    rep_top_ngram: rep ? rep.topNgram : null, rep_occurrences: rep ? rep.occurrences : 0, rep_coverage: rep ? rep.coverage : 0,
    hsk_coverage: hskCoverage, flagged_word_count: flaggedCount, failure_mode: failureMode, content, reasoning_content: reasoningContent,
  };
}

// Deterministic topic rotation (matches main runner's scheme, reasoningIdx=0 for 'none').
function topicFor(biasIdx, repIndex) { return TOPICS[(biasIdx * 7 + repIndex) % TOPICS.length]; }

(async () => {
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const outFile = `data/experiment-results-reasoning-none-${PHASE}-${stamp}.jsonl`;
  const stream = fs.createWriteStream(outFile, { flags: 'a' });
  console.log(`Reasoning=NONE control | PHASE=${PHASE} | 4 toggleable models | out=${outFile}\n`);

  let done = 0, failed = 0;
  const total = Object.keys(MODELS).length * BIAS_VALUES.length * REPS;
  for (const modelKey of Object.keys(MODELS)) {
    for (let bi = 0; bi < BIAS_VALUES.length; bi++) {
      for (let ri = 0; ri < REPS; ri++) {
        const topic = topicFor(bi, ri);
        const row = await callOnce({ modelKey, biasValue: BIAS_VALUES[bi], topic, repIndex: ri });
        stream.write(JSON.stringify(row) + '\n');
        done++;
        if (row.error) { failed++; console.log(`  [${done}/${total}] ${modelKey} b=${BIAS_VALUES[bi]} rep=${ri}  ERROR: ${row.error}`); }
        else console.log(`  [${done}/${total}] ${modelKey} b=${BIAS_VALUES[bi]} rep=${ri}  ${row.failure_mode} (rc=${row.reasoning_content_length}, c=${row.content_length})`);
      }
    }
  }
  stream.end();
  console.log(`\nDone. ${done} calls, ${failed} errors. Wrote ${outFile}`);
})();

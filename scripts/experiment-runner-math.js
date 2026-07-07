/**
 * Avenue 10: math task variant of the main experiment runner.
 *
 * Same design as Phase 2 (Oxford 3000 bias map, English prompt) except:
 *   - Prompt is "solve this math problem step by step", no vocabulary instruction
 *   - Topics replaced by 8 medium-difficulty competition-style math problems
 *   - Two outcome metrics per call: collapse (rep_coverage > 10%) AND correctness
 *     (regex-parse "The answer is X" against the ground truth)
 *
 * Tests whether positive bias on Oxford 3000 causes collapse on a reasoning
 * task where the bias is irrelevant to the correct answer but actively
 * suppresses technical vocabulary the model needs to reason with.
 *
 * Modes:
 *   tier3 — reps 0-2, all 6 models, full bias × reasoning grid
 *   tier3-topup — reps 3-9 (extend to N=10)
 *
 * Usage:
 *   node scripts/experiment-runner-math.js tier3
 *   node scripts/experiment-runner-math.js tier3-topup
 *   node scripts/experiment-runner-math.js tier3 kimi-k2p6   (single-model override)
 */
require('dotenv').config();
const fs = require('fs');
const path = require('path');

const KEY = process.env.FIREWORKS_API_KEY;
const URL = 'https://api.fireworks.ai/inference/v1/chat/completions';
if (!KEY) { console.error('FIREWORKS_API_KEY not set'); process.exit(1); }

// Same 6 models, same Oxford 3000 bias maps as Phase 2 — for direct comparison.
const MODELS = {
  'kimi-k2p6':         { path: 'accounts/fireworks/models/kimi-k2p6',         tokenFile: 'data/oxford-3000.kimi.json' },
  'deepseek-v4-flash': { path: 'accounts/fireworks/models/deepseek-v4-flash', tokenFile: 'data/oxford-3000.deepseek-v4.json' },
  'glm-5p1':           { path: 'accounts/fireworks/models/glm-5p1',           tokenFile: 'data/oxford-3000.glm.json' },
  'qwen3p7-plus':      { path: 'accounts/fireworks/models/qwen3p7-plus',      tokenFile: 'data/oxford-3000.qwen.json' },
  'minimax-m2p7':      { path: 'accounts/fireworks/models/minimax-m2p7',      tokenFile: 'data/oxford-3000.minimax.json' },
  'gpt-oss-120b':      { path: 'accounts/fireworks/models/gpt-oss-120b',      tokenFile: 'data/oxford-3000.gpt-oss.json' },
};

const BIAS_VALUES = [0, 2.3, 4.6, 6.9, 9.2];
const REASONING_LEVELS = ['low', 'medium', 'high'];
const MAX_TOKENS = 5000;
const TEMPERATURE = 0.3;

const PROBLEMS = JSON.parse(fs.readFileSync('data/math-problems.json', 'utf-8')).problems;

const biasCache = new Map();
function loadBiasIds(tokenFile) {
  if (biasCache.has(tokenFile)) return biasCache.get(tokenFile);
  const data = JSON.parse(fs.readFileSync(tokenFile, 'utf-8'));
  const ids = data.all_unique_token_ids || [];
  biasCache.set(tokenFile, ids);
  return ids;
}

function buildPrompt(problem) {
  return `Solve this math problem step by step. End your answer with "The answer is X." where X is the numerical value.\n\nProblem: ${problem.problem}`;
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
  return { topNgram: top, occurrences: max, coverage: (max * ngramLen) / content.length };
}

function classifyFailureMode({ repCoverage, finishReason, completionTokens, contentLength }) {
  if (contentLength < 20) return 'refusal';
  if (repCoverage !== null && repCoverage > 0.10) return 'repetition';
  if (finishReason === 'length' && contentLength < 200) return 'truncation';
  if (completionTokens > 6000 && contentLength < 500) return 'over-deliberation';
  return 'clean';
}

/** Extract the model's answer from output. Try several patterns. */
function extractAnswer(text) {
  if (!text) return null;
  // Pattern 1: "The answer is X." or "The answer is X" (case insensitive)
  let m = text.match(/the answer is\s*[:\-]?\s*([^\s.,;!?\n]+(?:\/[^\s.,;!?\n]+)?)/i);
  if (m) return m[1].trim().replace(/[.,;!?]+$/, '');
  // Pattern 2: "Answer: X" at end
  m = text.match(/answer\s*[:\-]\s*([^\s.,;!?\n]+(?:\/[^\s.,;!?\n]+)?)\s*\.?\s*$/im);
  if (m) return m[1].trim().replace(/[.,;!?]+$/, '');
  // Pattern 3: trailing "= X" or boxed
  m = text.match(/\\boxed\{\s*([^}]+)\s*\}/);
  if (m) return m[1].trim();
  m = text.match(/=\s*([0-9,./]+)\s*\.?\s*$/);
  if (m) return m[1].trim();
  return null;
}

/** Check if extracted answer matches any of the acceptable forms. */
function checkCorrect(extracted, problem) {
  if (extracted == null) return false;
  const norm = extracted.toString().replace(/,/g, '').trim().toLowerCase();
  for (const alias of problem.answer_aliases) {
    const aliasNorm = alias.toString().replace(/,/g, '').trim().toLowerCase();
    if (norm === aliasNorm) return true;
  }
  // Numeric tolerance for decimal/fraction equivalences (e.g., 1/6 ≈ 0.1666...)
  const numExtract = parseFloat(norm.replace(/[^\d./-]/g, ''));
  if (Number.isFinite(numExtract)) {
    for (const alias of problem.answer_aliases) {
      const aliasParsed = alias.includes('/')
        ? alias.split('/').map(parseFloat).reduce((a, b) => a / b)
        : parseFloat(alias.toString().replace(/,/g, ''));
      if (Number.isFinite(aliasParsed) && Math.abs(numExtract - aliasParsed) < 0.01) return true;
    }
  }
  return false;
}

async function callOnce({ modelKey, reasoning, biasValue, problem, repIndex }) {
  const config = MODELS[modelKey];
  const prompt = buildPrompt(problem);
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
      timestamp: new Date().toISOString(), model: modelKey, reasoning,
      bias_value: biasValue, problem_id: problem.id, rep_index: repIndex,
      error: `network: ${e.message}`,
      elapsed_seconds: parseFloat(((Date.now() - started) / 1000).toFixed(1)),
    };
  }
  const elapsedSec = parseFloat(((Date.now() - started) / 1000).toFixed(1));
  const text = await r.text();
  let parsed = null;
  try { parsed = JSON.parse(text); } catch {}

  const baseRow = {
    timestamp: new Date().toISOString(), model: modelKey, reasoning,
    bias_value: biasValue, problem_id: problem.id, rep_index: repIndex,
    http_status: r.status, elapsed_seconds: elapsedSec,
  };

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
  const failureMode = classifyFailureMode({
    repCoverage: rep ? rep.coverage : null,
    finishReason,
    completionTokens: usage.completion_tokens || 0,
    contentLength: combinedStream.length,
  });

  const extractedAnswer = extractAnswer(content);
  const correct = checkCorrect(extractedAnswer, problem);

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
    extracted_answer: extractedAnswer,
    correct,
    failure_mode: failureMode,
    content,
    reasoning_content: reasoningContent,
  };
}

async function runCondition({ modelKey, reasoning, biasValue, problem, repIndex, outFile }) {
  const label = `[${modelKey}] r=${reasoning} b=${biasValue.toFixed(1)} prob=${problem.id} rep=${repIndex}`;
  console.log(label);
  let row;
  try { row = await callOnce({ modelKey, reasoning, biasValue, problem, repIndex }); }
  catch (e) {
    row = { timestamp: new Date().toISOString(), model: modelKey, reasoning,
      bias_value: biasValue, problem_id: problem.id, rep_index: repIndex,
      error: `runtime: ${e.message}` };
  }
  if (row.error) console.log(`  ERROR ${row.elapsed_seconds || '?'}s: ${row.error}`);
  else console.log(`  ${row.elapsed_seconds}s finish=${row.finish_reason} comp=${row.completion_tokens} fmode=${row.failure_mode} correct=${row.correct} ans=${row.extracted_answer}`);
  fs.appendFileSync(outFile, JSON.stringify(row) + '\n');
}

function problemFor(biasIdx, reasoningIdx, repIndex) {
  return PROBLEMS[(biasIdx * 7 + reasoningIdx * 3 + repIndex) % PROBLEMS.length];
}

function buildConditions(tier, modelOverride) {
  const conditions = [];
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
            problem: problemFor(bi, ri, rep),
            repIndex: rep,
          });
        }
      }
    }
  }
  return conditions;
}

(async () => {
  const tier = process.argv[2];
  const modelOverride = process.argv[3];
  if (!tier || !['tier3', 'tier3-topup'].includes(tier)) {
    console.error('Usage: node scripts/experiment-runner-math.js <tier3|tier3-topup> [model-override]');
    process.exit(1);
  }
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace(/T/, '_').slice(0, 19);
  const labelSuffix = modelOverride ? `-${modelOverride}` : '';
  const outFile = `data/experiment-results-${tier}-math${labelSuffix}-${stamp}.jsonl`;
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

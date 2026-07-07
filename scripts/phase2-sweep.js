/**
 * Phase 2 bias sweep — each finalist with ITS OWN correct logit_bias.
 *
 * For each (model, bias) it loads the model-family token-ID file, applies
 * logit_bias, and runs the full EN chapter. gpt-oss runs with
 * reasoning_effort='low' (reasoning is wasted overhead for translation —
 * confirmed in Step 0: same answer, 1/3 the tokens, 2x faster).
 *
 * bias=0 is already covered by compare-models.js (Phase 1) — this sweeps the
 * non-zero values.
 *
 * Usage:
 *   node scripts/phase2-sweep.js
 *   MODELS=minimax-m2p5 BIAS_SWEEP=2.5,3.5 node scripts/phase2-sweep.js
 */
require('dotenv').config();
const fs = require('fs');
const path = require('path');
const fetch = require('node-fetch');
const { getFlaggedWords, getHSKLevel } = require('../dist/hsk-checker');

const KEY = process.env.FIREWORKS_API_KEY;
const URL = 'https://api.fireworks.ai/inference/v1/chat/completions';
const LEVEL_NUM = 3;
const OUT_DIR = '/tmp';

const MODELS = (process.env.MODELS || 'gpt-oss-120b,minimax-m2p5,minimax-m2p7')
  .split(',').map(s => s.trim()).filter(Boolean);
const BIAS_SWEEP = (process.env.BIAS_SWEEP || '2.5,3.5,4.5')
  .split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));

if (!KEY) { console.error('FIREWORKS_API_KEY not set'); process.exit(1); }

// Token-ID file by model family.
function tokenFamily(model) {
  if (model.startsWith('gpt-oss')) return 'gpt-oss';
  if (model.startsWith('minimax')) return 'minimax';
  if (model.startsWith('deepseek')) return 'deepseek';
  if (model.startsWith('glm')) return 'glm';
  if (model.startsWith('kimi')) return 'kimi';
  if (model.startsWith('qwen')) return 'qwen';
  return null;
}
const tokenCache = {};
function loadTokenIds(family) {
  if (tokenCache[family]) return tokenCache[family];
  // deepseek-v4-pro shares the DeepSeek-V3 tokenizer — use the legacy
  // suffix-less file (verified: 水 = token 1172 floods on this model).
  const suffix = family === 'deepseek' ? '' : `.${family}`;
  const p = `data/hsk-token-ids-1to${LEVEL_NUM}${suffix}.json`;
  const ids = JSON.parse(fs.readFileSync(p, 'utf-8')).all_unique_token_ids || [];
  tokenCache[family] = ids;
  return ids;
}

const data = JSON.parse(fs.readFileSync('data-en-chapter1/page-blocks.json', 'utf-8'));
const rawContext = JSON.parse(fs.readFileSync('data-en-chapter1/context-gemini.json', 'utf-8'));

const allPageBlocks = new Map();
for (const p of data.pages) {
  if (p.blocks && p.blocks.length > 0) allPageBlocks.set(p.pageNumber, p.blocks);
}

// Batch by plot section (mirrors production Phase 4b)
const batches = [];
const plotSections = rawContext.plot || [];
if (plotSections.length > 0) {
  const covered = new Set();
  for (const section of plotSections) {
    const m = (section.pages || '').match(/(\d+)-(\d+)/);
    if (!m) continue;
    const start = parseInt(m[1]), end = parseInt(m[2]);
    const bp = new Map();
    for (const [pn, bb] of allPageBlocks) {
      if (pn >= start && pn <= end) { bp.set(pn, bb); covered.add(pn); }
    }
    if (bp.size > 0) batches.push({ pages: bp, summary: section.summary });
  }
  const uncov = new Map();
  for (const [pn, bb] of allPageBlocks) if (!covered.has(pn)) uncov.set(pn, bb);
  if (uncov.size > 0) batches.push({ pages: uncov, summary: '' });
}

const totalBlocks = [...allPageBlocks.values()].reduce((n, b) => n + b.length, 0);
const keepTerms = rawContext.keep || [];
const keepSet = new Set(keepTerms);
const isKeepOrSuffixed = (t) => {
  if (keepSet.has(t)) return true;
  const s = t.replace(/[的们啊吗吧了]$/, '');
  return s !== t && keepSet.has(s);
};

function buildSystemPrompt(plotSummary) {
  const characters = (rawContext.characters || [])
    .map(c => c.chineseName ? `${c.name} → ${c.chineseName} (${c.role})` : `${c.name || '?'} (${c.role})`).join(', ');
  let ctx = '';
  if (rawContext.setting) ctx = `\n\nStory context: ${rawContext.setting}`;
  if (plotSummary) ctx += `\nCurrent section: ${plotSummary}`;
  if (characters) ctx += `\nCharacter name translations: ${characters}`;
  const keepInstr = keepTerms.length > 0 ? `\n- Use these Chinese terms consistently: ${keepTerms.join('、')}` : '';
  return `You translate English manga dialogue into Chinese.${ctx}

Translate each block into Chinese using only HSK${LEVEL_NUM} vocabulary.
Read all blocks for context. Translate each block separately — do not combine or split blocks.

Rules:
- Use simple, natural Chinese that an HSK${LEVEL_NUM} learner can read
- Preserve the tone and emotion of the original
- Keep character names consistent
- Preserve punctuation style (!! → ！！, ... → ……, ? → ？)
- Do NOT add explanations — output only the translated Chinese text
- Do NOT use idioms (成语) unless they are in HSK${LEVEL_NUM}${keepInstr}

Copy each block label exactly (format: <<<P{page}_B{num}>>>). Output format:

<<<P1_B1>>>
translated chinese text
<<<END>>>`;
}

function buildBatchInput(pageBlocks) {
  const entries = [];
  for (const [pageNum, blocks] of pageBlocks) {
    blocks.forEach((block, bi) => {
      entries.push(`<<<P${pageNum}_B${bi + 1}>>>\n${(block.texts || []).join(' ')}\n<<<END>>>`);
    });
  }
  return entries.join('\n\n');
}

const RETRY_DELAYS = [30000, 60000, 90000];

async function callBatch(model, batch, logitBias) {
  const body = {
    model: `accounts/fireworks/models/${model}`,
    messages: [
      { role: 'system', content: buildSystemPrompt(batch.summary) },
      { role: 'user', content: `Translate to HSK${LEVEL_NUM} Chinese:\n\n${buildBatchInput(batch.pages)}` },
    ],
    temperature: 0.3,
    logit_bias: logitBias,
    // Token-safety cap: a healthy batch generates ~4-5k tokens; 8000 leaves
    // ~2x headroom but bounds a degenerate loop (which would otherwise spew
    // ~20k garbage tokens per batch with no cap).
    max_tokens: 8000,
  };
  // frequency_penalty counteracts the degenerate repetition loop: a token's
  // logit drops each time it repeats, eventually overcoming the +bias boost.
  const fp = parseFloat(process.env.FREQ_PENALTY || '0');
  if (fp) body.frequency_penalty = fp;
  if (model.startsWith('gpt-oss')) body.reasoning_effort = 'low';
  // Reasoning is wasted overhead for translation — disable it. All these
  // model families accept reasoning_effort:'none' on Fireworks.
  if (/^(deepseek|glm|kimi|qwen)/.test(model)) body.reasoning_effort = 'none';

  for (let attempt = 0; attempt <= 3; attempt++) {
    const r = await fetch(URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + KEY },
      body: JSON.stringify(body),
    });
    if (r.status === 200) return (await r.json()).choices?.[0]?.message?.content || '';
    if ((r.status === 429 || r.status === 503) && attempt < 3) {
      await new Promise(res => setTimeout(res, RETRY_DELAYS[attempt]));
      continue;
    }
    throw new Error(`HTTP ${r.status}: ${(await r.text()).slice(0, 150)}`);
  }
  throw new Error('exhausted retries');
}

async function runOne(model, bias) {
  const ids = loadTokenIds(tokenFamily(model));
  const logitBias = {};
  for (const id of ids) logitBias[id] = bias;

  const started = Date.now();
  const perBatch = await Promise.all(batches.map(async (b, i) => {
    try { return await callBatch(model, b, logitBias); }
    catch (e) { console.error(`  [${model} b${bias}] batch ${i + 1} FAILED: ${e.message}`); return ''; }
  }));
  const output = perBatch.join('\n\n');
  const elapsed = (Date.now() - started) / 1000;

  let parsedBlocks = 0, blocksWithFlags = 0, totalOutputLen = 0;
  const levelCounts = { 4: 0, 5: 0, 6: 0, 7: 0, outside: 0 };
  const examples = { 4: new Set(), 5: new Set(), 6: new Set(), 7: new Set(), outside: new Set() };
  const samples = [];
  const allLines = [];

  for (const [pn, blocks] of allPageBlocks) {
    blocks.forEach((block, bi) => {
      const tag = `<<<P${pn}_B${bi + 1}>>>`;
      const si = output.indexOf(tag);
      const original = (block.texts || []).join(' ');
      if (si === -1) { allLines.push(`P${pn}_B${bi + 1} (MISSING)\n  EN: ${original}`); return; }
      const ei = output.indexOf('<<<END>>>', si + tag.length);
      if (ei === -1) { allLines.push(`P${pn}_B${bi + 1} (NO END)\n  EN: ${original}`); return; }
      const tr = output.substring(si + tag.length, ei).trim();
      parsedBlocks++;
      totalOutputLen += tr.length;
      const flagged = [...new Set(getFlaggedWords(tr, 'hsk3', keepTerms))].filter(w => !isKeepOrSuffixed(w));
      if (flagged.length) blocksWithFlags++;
      for (const w of flagged) {
        const lvl = getHSKLevel(w);
        const bucket = (lvl >= 4 && lvl <= 7) ? lvl : 'outside';
        levelCounts[bucket]++;
        if (examples[bucket].size < 8) examples[bucket].add(w);
      }
      if (samples.length < 12) samples.push({ page: pn, blockIdx: bi + 1, original, translated: tr, flagged });
      allLines.push(`P${pn}_B${bi + 1}\n  EN: ${original}\n  CN: ${tr}${flagged.length ? `\n  [↑ ${flagged.join('、')}]` : ''}`);
    });
  }
  fs.writeFileSync(path.join(OUT_DIR, `sweep-${model}-b${bias}${process.env.RUN_TAG || ''}.raw.txt`), allLines.join('\n\n'));

  return {
    model, bias, elapsed,
    parsedBlocks, totalBlocks,
    parseRate: parsedBlocks / Math.max(totalBlocks, 1),
    flagRate: parsedBlocks ? blocksWithFlags / parsedBlocks : 0,
    totalFlagged: Object.values(levelCounts).reduce((a, b) => a + b, 0),
    levelCounts,
    levelExamples: Object.fromEntries(Object.entries(examples).map(([k, v]) => [k, [...v]])),
    avgOutputLen: parsedBlocks ? totalOutputLen / parsedBlocks : 0,
    samples,
  };
}

(async () => {
  console.log(`Phase 2 sweep — ${MODELS.length} models × ${BIAS_SWEEP.length} bias values, ${totalBlocks} blocks/run\n`);
  const results = [];
  for (const model of MODELS) {
    for (const bias of BIAS_SWEEP) {
      console.log(`>>> ${model} @ bias ${bias} ...`);
      try {
        const r = await runOne(model, bias);
        results.push(r);
        console.log(`  done ${r.elapsed.toFixed(0)}s — parsed ${r.parsedBlocks}/${r.totalBlocks}, flagRate ${(r.flagRate*100).toFixed(1)}%, leaks ${r.totalFlagged}`);
      } catch (e) {
        console.error(`  ${model} @ ${bias} ERROR: ${e.message}`);
      }
    }
  }

  console.log(`\n==================================================================`);
  console.log(`PHASE 2 SWEEP RESULTS`);
  console.log(`==================================================================`);
  console.log(`MODEL            BIAS  parseRate  flagRate  avgLen  leaks  time`);
  for (const r of results) {
    console.log(
      r.model.padEnd(16) + String(r.bias).padStart(4) + '  ' +
      (r.parseRate*100).toFixed(1).padStart(7) + '%  ' +
      (r.flagRate*100).toFixed(1).padStart(7) + '%  ' +
      r.avgOutputLen.toFixed(1).padStart(6) + '  ' +
      String(r.totalFlagged).padStart(5) + '  ' + r.elapsed.toFixed(0) + 's'
    );
  }
  console.log(`\nRaw per-run output: /tmp/sweep-<model>-b<bias>.raw.txt`);
})();

/**
 * Phase 2 — Chinese→simple-Chinese parity test.
 *
 * Phase 2 model selection ran entirely on English→Chinese translation. This
 * runs the SAME harness on a real Chinese chapter (CN→CN simplification) so we
 * confirm the chosen model is stable + good on the CN path too, at the CN bias
 * default of 2.5 (not the EN HSK3 value of 3.5).
 *
 * Faithfully mirrors production simplifyPageBatch CN branch (simplifier.ts
 * ~line 1254): the "You simplify Chinese manhua text" prompt + per-block
 * [Replace: ...] flagged-word lines + few-shot examples.
 *
 * Usage:
 *   node scripts/phase2-zh-sweep.js
 *   MODELS=glm-5p1 BIAS_SWEEP=2.5 node scripts/phase2-zh-sweep.js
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

const MODELS = (process.env.MODELS || 'glm-5p1')
  .split(',').map(s => s.trim()).filter(Boolean);
const BIAS_SWEEP = (process.env.BIAS_SWEEP || '2.5')
  .split(',').map(s => parseFloat(s.trim())).filter(n => !isNaN(n));

if (!KEY) { console.error('FIREWORKS_API_KEY not set'); process.exit(1); }

function tokenFamily(model) {
  if (model.startsWith('glm')) return 'glm';
  if (model.startsWith('kimi')) return 'kimi';
  if (model.startsWith('deepseek-v4')) return 'deepseek-v4';
  if (model.startsWith('deepseek')) return 'deepseek';
  if (model.startsWith('minimax')) return 'minimax';
  return null;
}
const tokenCache = {};
function loadTokenIds(family) {
  if (tokenCache[family]) return tokenCache[family];
  const suffix = family === 'deepseek' ? '' : `.${family}`;
  const p = `data/hsk-token-ids-1to${LEVEL_NUM}${suffix}.json`;
  const ids = JSON.parse(fs.readFileSync(p, 'utf-8')).all_unique_token_ids || [];
  tokenCache[family] = ids;
  return ids;
}

// Real Chinese chapter (CN→CN, HSK3) + its chapter analysis.
const data = JSON.parse(fs.readFileSync('model-comparison/gemini-flash/data.json', 'utf-8'));
const rawContext = JSON.parse(fs.readFileSync('model-comparison/gemini-flash-context.json', 'utf-8'));

const allPageBlocks = new Map();
for (const p of data.pages) {
  if (p.blocks && p.blocks.length > 0) allPageBlocks.set(p.pageNumber, p.blocks);
}

// Batch by plot section (mirrors production Phase 4b).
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
if (batches.length === 0) {
  batches.push({ pages: allPageBlocks, summary: '' });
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
  let ctx = '';
  if (rawContext.setting) ctx = `\n\nStory context: ${rawContext.setting}`;
  if (plotSummary) ctx += `\nCurrent section: ${plotSummary}`;
  const characters = (rawContext.characters || [])
    .map(c => `${c.name} (${c.role})`).join(', ');
  if (characters) ctx += `\nKey characters: ${characters}`;
  return `You simplify Chinese manhua text.${ctx}

Simplify each block to HSK${LEVEL_NUM} Chinese.
Read all blocks for context. Simplify each block separately — do not combine or split blocks.

Rules:
- Each block may have a [Replace: ...] line listing words above HSK${LEVEL_NUM}. EVERY word in that list MUST appear NOWHERE in your output for that block. If a direct synonym is awkward, restructure — split the sentence, change subject, drop redundancy. Returning the input unchanged is wrong.
- Write in subject-verb-object order. Every sentence needs an explicit subject — never rely on context for who is doing what. No topic-drop.
- Keep sentences short: one clause per sentence. If the input has two clauses joined by 而/但是/因为/所以/虽然, split into two sentences.
- Replace 成语 (4-character idioms) with a plain description. Any 成语 not in HSK${LEVEL_NUM} must be expanded into literal language.
- If you genuinely cannot remove a flagged word without losing meaning (only true for technical terms with no synonym), you may keep it — but restructure the rest of the sentence to HSK${LEVEL_NUM}.
- Preserve the original meaning, emotion, and tone. Do NOT weaken strong statements or remove metaphors.
- Keep character names unchanged.
- Keep all English text unchanged.

Copy each block label exactly (format: <<<P{page}_B{num}>>>). Output ONLY the simplified text, not the [Replace: ...] line.

Examples — note how each Output replaces flagged words and restructures when a direct swap isn't natural:

Input:
<<<P1_B1>>>
她感到非常惭愧。
[Replace: 惭愧]
<<<END>>>

Output:
<<<P1_B1>>>
她觉得很不好意思。
<<<END>>>`;
}

function buildBatchInput(pageBlocks) {
  const entries = [];
  for (const [pageNum, blocks] of pageBlocks) {
    blocks.forEach((block, bi) => {
      const text = block.text || (block.texts || []).join(' ');
      const flagged = [...new Set(getFlaggedWords(text, 'hsk3', keepTerms))]
        .filter(w => !isKeepOrSuffixed(w));
      let entry = `<<<P${pageNum}_B${bi + 1}>>>\n${text}`;
      if (flagged.length) entry += `\n[Replace: ${flagged.join('、')}]`;
      entry += `\n<<<END>>>`;
      entries.push(entry);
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
      { role: 'user', content: `Simplify to HSK${LEVEL_NUM}:\n\n${buildBatchInput(batch.pages)}` },
    ],
    temperature: 0.3,
    logit_bias: logitBias,
    max_tokens: 8000,
  };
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

  let parsedBlocks = 0, blocksWithFlags = 0, totalOutputLen = 0, unchanged = 0;
  const levelCounts = { 4: 0, 5: 0, 6: 0, 7: 0, outside: 0 };
  const examples = { 4: new Set(), 5: new Set(), 6: new Set(), 7: new Set(), outside: new Set() };
  const allLines = [];

  for (const [pn, blocks] of allPageBlocks) {
    blocks.forEach((block, bi) => {
      const tag = `<<<P${pn}_B${bi + 1}>>>`;
      const si = output.indexOf(tag);
      const original = block.text || (block.texts || []).join(' ');
      if (si === -1) { allLines.push(`P${pn}_B${bi + 1} (MISSING)\n  IN: ${original}`); return; }
      const ei = output.indexOf('<<<END>>>', si + tag.length);
      if (ei === -1) { allLines.push(`P${pn}_B${bi + 1} (NO END)\n  IN: ${original}`); return; }
      const tr = output.substring(si + tag.length, ei).trim();
      parsedBlocks++;
      totalOutputLen += tr.length;
      if (tr === original) unchanged++;
      const flagged = [...new Set(getFlaggedWords(tr, 'hsk3', keepTerms))].filter(w => !isKeepOrSuffixed(w));
      if (flagged.length) blocksWithFlags++;
      for (const w of flagged) {
        const lvl = getHSKLevel(w);
        const bucket = (lvl >= 4 && lvl <= 7) ? lvl : 'outside';
        levelCounts[bucket]++;
        if (examples[bucket].size < 10) examples[bucket].add(w);
      }
      allLines.push(`P${pn}_B${bi + 1}\n  IN: ${original}\n  OUT: ${tr}${flagged.length ? `\n  [↑ ${flagged.join('、')}]` : ''}`);
    });
  }
  fs.writeFileSync(path.join(OUT_DIR, `zh-sweep-${model}-b${bias}${process.env.RUN_TAG || ''}.raw.txt`), allLines.join('\n\n'));

  return {
    model, bias, elapsed,
    parsedBlocks, totalBlocks,
    parseRate: parsedBlocks / Math.max(totalBlocks, 1),
    flagRate: parsedBlocks ? blocksWithFlags / parsedBlocks : 0,
    unchanged,
    totalFlagged: Object.values(levelCounts).reduce((a, b) => a + b, 0),
    levelCounts,
    levelExamples: Object.fromEntries(Object.entries(examples).map(([k, v]) => [k, [...v]])),
    avgOutputLen: parsedBlocks ? totalOutputLen / parsedBlocks : 0,
  };
}

(async () => {
  console.log(`Phase 2 ZH sweep — ${MODELS.length} model(s) × ${BIAS_SWEEP.length} bias, ${totalBlocks} blocks, ${batches.length} batches\n`);
  const results = [];
  for (const model of MODELS) {
    for (const bias of BIAS_SWEEP) {
      console.log(`>>> ${model} @ bias ${bias} ...`);
      try {
        const r = await runOne(model, bias);
        results.push(r);
        console.log(`  done ${r.elapsed.toFixed(0)}s — parsed ${r.parsedBlocks}/${r.totalBlocks}, flagRate ${(r.flagRate*100).toFixed(1)}%, leaks ${r.totalFlagged}, unchanged ${r.unchanged}`);
      } catch (e) {
        console.error(`  ${model} @ ${bias} ERROR: ${e.message}`);
      }
    }
  }

  console.log(`\n==================================================================`);
  console.log(`PHASE 2 ZH SWEEP RESULTS (CN→CN simplification)`);
  console.log(`MODEL            BIAS  parseRate  flagRate  avgLen  leaks  unchg  time`);
  for (const r of results) {
    console.log(
      r.model.padEnd(16) + String(r.bias).padStart(4) + '  ' +
      (r.parseRate*100).toFixed(1).padStart(7) + '%  ' +
      (r.flagRate*100).toFixed(1).padStart(7) + '%  ' +
      r.avgOutputLen.toFixed(1).padStart(6) + '  ' +
      String(r.totalFlagged).padStart(5) + '  ' +
      String(r.unchanged).padStart(5) + '  ' + r.elapsed.toFixed(0) + 's'
    );
    console.log(`  levels: ${JSON.stringify(r.levelCounts)}`);
  }
  console.log(`\nRaw per-run output: /tmp/zh-sweep-<model>-b<bias>.raw.txt`);
})();

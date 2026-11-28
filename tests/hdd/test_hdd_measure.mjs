/**
 * Hard defence diagnostic, measurement driver build tests (card revision 4, items 15-24). FAKE inference only
 * (tests/hdd/hdd_measure_fake.mjs): no model session is created and no weights are loaded. The real artifact is
 * hashed (verifyHardPin) but never loaded. Outputs go to temporary directories, never to the evidence tree.
 *
 *   node --test tests/hdd/test_hdd_measure.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import * as M from './hdd_measure.mjs';
import { FakeInference, FAKE_MODEL } from './hdd_measure_fake.mjs';
import { MirrorAveragingInference, mirrorBoardHWC, mirrorMoves } from '../../server/mirror_inference.js';
import { protocolMove } from '../../server/protocol_move.js';
import { sampleByTemperature } from '../../server/protocol_mcts.js';
import { PyRandom } from '../../server/py_random.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { replay } from './hdd_verify.mjs';
import * as realManifest from '../../server/model_manifest.js';

const FIX = M.loadFixtures();
const POS = M.positions(FIX);
const OPEN = { HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED: true, HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED: true };
const CLOSED = { HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED: false, HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED: false };
const tmp = () => mkdtempSync(join(tmpdir(), 'hdd-measure-'));
const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
const ctxOf = (base = new FakeInference()) => {
  const mirror = new MirrorAveragingInference(base);
  return { base, mirror, inference: M.finiteGuard(mirror), policy };
};
const Aof = (pos) => new Set(pos.rec.A.map(([r, c]) => `${r},${c}`));
const fakeDeps = (extra = {}) => ({
  gate: OPEN, verifyHardPin: async () => FAKE_MODEL, loadBase: async () => new FakeInference(), outDir: join(tmp(), 'out'), ...extra,
});

// ------------------------------------------------------------------------------------------------ plan and pricing

test('the plan is derived from the 194 committed records: 1,552 shipped, 1,536 M4, 10 + 10 fixed draws', () => {
  const pl = M.plan(FIX);
  assert.equal(pl.positions, 194);
  assert.equal(pl.shipped_searches, 1552);
  assert.equal(pl.m4_positions, 192);
  assert.equal(pl.m4_searches, 1536);
  assert.deepEqual([pl.determinism_m1, pl.determinism_shipped_searches, pl.determinism_m4_searches], [10, 80, 80]);
  const strata = new Set(FIX.items.map((it) => it.id));
  for (const ids of [pl.smoke_ids, pl.determinism_ids]) {
    assert.equal(new Set(ids).size, 10);
    assert.ok(ids.every((id) => strata.has(id)));
  }
  assert.deepEqual(POS.slice(0, 192).map((p) => p.id), FIX.items.map((it) => it.id));
  assert.deepEqual(POS.slice(192).map((p) => [p.id, p.m4]), [[FIX.pairs[0].P.id, false], [FIX.pairs[0].P2.id, false]]);
  assert.ok(POS.every((p) => p.rec.ply >= 20));                       // the shipped arm is always halving
  const est = M.preSmokeEstimate(pl);
  assert.equal(est.searches, 3248);
  assert.ok(Math.abs(est.projection_s - 4189.92) < 1e-6 && est.launch_estimate_s <= M.KILL_S.run);
});

test('the eight seed pairs depend on the seed index only: the same at every position and in both arms', () => {
  const pairs = Array.from({ length: 8 }, (_, s) => M.seedPair(s));
  assert.equal(new Set(pairs.map((p) => `${p.search}/${p.readout}`)).size, 8);
  for (const p of pairs) for (const v of Object.values(p)) assert.ok(Number.isSafeInteger(v) && v >= 0 && v < 2 ** 48);
  assert.equal(M.seedPair.length, 1);
  assert.throws(() => M.seedPair(8));
});

const smokeRecord = (t) => ({
  status: 'COMPLETED', stage: 'smoke', startup_seconds: t.startup, load_seconds: t.load,
  m1_seconds: Array(10).fill(t.m1), shipped_seconds: Array(80).fill(t.shipped), m4_seconds: Array(80).fill(t.m4),
});

test('pricing: P = startup + load + 204 t_M1 + 1,632 t_shipped + 1,616 t_M4; LAUNCH_OK iff 1.5 P <= 14,400 s', () => {
  const pl = M.plan(FIX);
  const t = M.timingFrom(smokeRecord({ startup: 10, load: 2, m1: 0.05, shipped: 1.3, m4: 1.2 }), pl);
  assert.deepEqual(t.counts, { m1: 204, shipped: 1632, m4: 1616 });
  assert.ok(Math.abs(t.projection_s - (12 + 204 * 0.05 + 1632 * 1.3 + 1616 * 1.2)) < 1e-9);
  assert.equal(t.verdict, 'LAUNCH_OK');
  // exactly at the cap, then just above it
  const edge = (14400 / 1.5 - 8) / (1632 + 1616);
  assert.equal(M.timingFrom(smokeRecord({ startup: 8, load: 0, m1: 0, shipped: edge, m4: edge }), pl).launch_estimate_s <= 14400, true);
  const over = M.timingFrom(smokeRecord({ startup: 8, load: 0, m1: 0, shipped: edge * 1.001, m4: edge * 1.001 }), pl);
  assert.equal(over.verdict, 'REVIEW');
  assert.throws(() => M.timingFrom({ ...smokeRecord({ startup: 1, load: 1, m1: 1, shipped: 1, m4: 1 }), status: 'VOID' }, pl));
  assert.throws(() => M.timingFrom({ ...smokeRecord({ startup: 1, load: 1, m1: 1, shipped: 1, m4: 1 }), m4_seconds: [1] }, pl));
});

// ------------------------------------------------------------------------------------------- verification, no load

const BUILD = 'docs/superpowers/evidence/hard-defence-diag-build/checks';
const runs = () => ({
  first: JSON.parse(readFileSync(join(M.REPO_ROOT, BUILD, 'c2js.json'))),
  continuation: JSON.parse(readFileSync(join(M.REPO_ROOT, BUILD, 'c2js_continuation.json'))),
  final: JSON.parse(readFileSync(join(M.REPO_ROOT, BUILD, 'c2js_final.json'))),
});
const combined = () => JSON.parse(readFileSync(join(M.REPO_ROOT, BUILD, 'c2js_combined_final.json')));

test('coverage is recomputed from the three run records: 194 ids, each exactly once, each verified', () => {
  const ids = POS.map((p) => p.id);
  assert.deepEqual(M.coverageProblems(runs(), combined(), ids), []);
  let r = runs();
  r.final.results.push(r.first.results[0]);
  assert.match(M.coverageProblems(r, combined(), ids).join(';'), /verified in first and final/);
  r = runs();
  r.continuation.results[3] = { ...r.continuation.results[3], partition_equal: false };
  assert.match(M.coverageProblems(r, combined(), ids).join(';'), /is not a verified record/);
  r = runs();
  const gone = r.final.results.pop().id;
  assert.ok(M.coverageProblems(r, combined(), ids).some((x) => x === `${gone} is not verified`));
  r = runs();
  r.final.results.push({ ...r.final.results[0], id: 'black/game 0/L9' });
  assert.match(M.coverageProblems(r, combined(), ids).join(';'), /is not a fixture record/);
  assert.match(M.coverageProblems(runs(), { ...combined(), status: 'INCOMPLETE' }, ids).join(';'), /not PASS over 194/);
  assert.match(M.coverageProblems(runs(), { ...combined(), unverified: ['x'] }, ids).join(';'), /unverified is not empty/);
});

test('the committed inputs verify for the smoke; the run refuses without committed smoke evidence', () => {
  const v = M.verifyInputs('smoke', { 'kill-s': '3600' }, { gate: OPEN });
  assert.equal(v.positions.length, 194);
  assert.throws(() => M.verifyInputs('smoke', { 'kill-s': '3600' }, { gate: CLOSED }), /SMOKE_AUTHORIZED is closed/);
  assert.throws(() => M.verifyInputs('smoke', { 'kill-s': '3590' }, { gate: OPEN }), /is not the card's 3600/);
  assert.throws(() => M.verifyInputs('run', { 'kill-s': '14400' }, { gate: { HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED: true } }), /MEASURE_AUTHORIZED is closed/);
  assert.throws(() => M.verifyInputs('run', { 'kill-s': '14400' }, { gate: OPEN }), /smoke evidence: .*record\.json is not committed/);
});

test('a tampered record or a replay mismatch refuses', () => {
  const rec = structuredClone(FIX.items[5]);
  assert.deepEqual(M.replayProblems(rec), []);
  rec.pegs = rec.pegs.slice(1);
  assert.match(M.replayProblems(rec)[0], /does not give the stored position/);
  assert.match(M.replayProblems({ ...FIX.items[5], A: [] }).join(';'), /empty A/);
});

test('the deployed Hard pin verifies without loading a session, and every pin miss refuses', async () => {
  const m = await M.verifyHardPin();
  assert.equal(m.manifest.model_id, '627c8d774df838a8');
  assert.equal(m.ort, '1.23.2');
  await assert.rejects(M.verifyHardPin(M.REPO_ROOT, { ...realManifest, HARD_MODEL_ID: '78c16a31c3dba37f' }), /HARD_MODEL_ID is 78c16a31c3dba37f/);
  // a copy of the artifact whose weights are tampered: the product resolver refuses
  const d = tmp();
  cpSync(join(M.REPO_ROOT, 'models', '627c8d774df838a8'), d, { recursive: true });
  const data = readFileSync(join(d, 'model.onnx.data'));
  data[100] ^= 1;
  writeFileSync(join(d, 'model.onnx.data'), data);
  const via = (dir) => ({ ...realManifest, resolveHardModel: (env, cwd) => realManifest.resolveHardModel({ HARD_MODEL_MANIFEST: join(dir, 'manifest.json') }, cwd) });
  await assert.rejects(M.verifyHardPin(M.REPO_ROOT, via(d)), /resolver refuses the Hard artifact: DATA_HASH_MISMATCH/);
  // a manifest that still validates but is not the pinned bytes
  const e = tmp();
  cpSync(join(M.REPO_ROOT, 'models', '627c8d774df838a8'), e, { recursive: true });
  writeFileSync(join(e, 'manifest.json'), `${readFileSync(join(e, 'manifest.json'), 'utf8')}\n`);
  await assert.rejects(M.verifyHardPin(M.REPO_ROOT, via(e)), /manifest is not the pinned one/);
});

test('nothing loads, and nothing is written, until every verification has passed', async () => {
  for (const deps of [
    fakeDeps({ gate: CLOSED }),
    fakeDeps({ verifyHardPin: async () => { throw new M.MeasureRefusal('pin'); } }),
  ]) {
    let loaded = 0;
    deps.loadBase = async () => { loaded += 1; return new FakeInference(); };
    await assert.rejects(M.run('smoke', { 'kill-s': '3600' }, deps), M.MeasureRefusal);
    assert.equal(loaded, 0);
    assert.equal(existsSync(deps.outDir), false);
  }
  // and the order when everything passes: gate and inputs, then the pin, then the load
  const order = [];
  const deps = fakeDeps({ limit: 1 });
  deps.verifyHardPin = async () => { order.push('pin'); return FAKE_MODEL; };
  deps.loadBase = async () => { order.push('load'); return new FakeInference(); };
  await M.run('smoke', { 'kill-s': '3600' }, deps);
  assert.deepEqual(order, ['pin', 'load']);
});

// ------------------------------------------------------------------------------------------------ the measurements

test('the readout probabilities are exactly the intervals sampleByTemperature assigns', () => {
  const counts = new Map([['1,1', 120], ['2,2', 0], ['3,3', 50], ['4,4', 29], ['5,5', 1]]);
  const probs = M.readoutProbabilities(counts, 1.0);
  assert.ok(Math.abs([...probs.values()].reduce((a, b) => a + b, 0) - 1) < 1e-12);
  // the cumulative boundaries: r at a boundary takes that move, the next double above it the next move
  let cum = 0;
  const keys = [...counts.keys()];
  keys.forEach((k, i) => {
    cum += probs.get(k);
    if (i === keys.length - 1 || probs.get(k) === 0) return;
    assert.equal(sampleByTemperature(counts, 1.0, { random: () => cum - 1e-15 }), k);
    assert.equal(sampleByTemperature(counts, 1.0, { random: () => cum + 1e-12 }), keys[i + 1]);
  });
  assert.equal(probs.get('2,2') < 1e-9, true);
  // and empirically, over the real readout stream
  const freq = new Map();
  const n = 20000;
  for (let s = 0; s < n; s++) {
    const m = sampleByTemperature(counts, 1.0, new PyRandom(s));
    freq.set(m, (freq.get(m) ?? 0) + 1);
  }
  for (const k of keys) assert.ok(Math.abs((freq.get(k) ?? 0) / n - probs.get(k)) < 0.012, k);
  assert.equal(M.exactQ(counts, 1.0, new Set(['3,3', '5,5'])), probs.get('3,3') + probs.get('5,5'));
});

test('M1: both orientations raw and softmaxed, the mirror mapped back by index, the shipped prior checked', async () => {
  const pos = POS[7];
  const base = new FakeInference();
  const row = await M.measureM1(base, new MirrorAveragingInference(base), pos);
  const s = replay(pos.rec.moves);
  const legal = s.legalMoves();
  assert.deepEqual(row.legal, legal.map(([r, c]) => [r, c]));
  const hwc = s.toTensorHWC();
  const direct = await new FakeInference().evaluateRaw(mirrorBoardHWC(hwc), mirrorMoves(legal));
  assert.deepEqual(row.raw.mirror, direct.logits);
  assert.equal(row.shipped_check, true);
  const f32 = Math.fround;
  row.shipped.forEach((p, j) => assert.equal(p, f32(f32(f32(row.softmax.original[j]) + f32(row.softmax.mirror[j])) / 2)));
  const broken = { evaluate: async (h, m) => { const o = await new MirrorAveragingInference(base).evaluate(h, m); o.priors.set(`${m[0][0]},${m[0][1]}`, 0.5); return o; } };
  await assert.rejects(M.measureM1(base, broken, pos), (e) => e instanceof M.MeasureVoid && e.step === 'M1');
  const nan = new FakeInference({ nonFinite: true });
  await assert.rejects(M.measureM1(nan, new MirrorAveragingInference(nan), pos), (e) => e instanceof M.MeasureVoid);
});

test('the shipped arm is protocolMove itself: halving rounds 16-8-4-2, 200 visits, the same choice', async () => {
  const pos = POS[3];
  const ctx = ctxOf();
  const row = await M.measureShipped(ctx.inference, policy, pos, 2, Aof(pos));
  assert.equal(row.path, 'halving');
  assert.deepEqual(row.rounds.map((r) => r.length), [16, 8, 4, 2]);
  assert.ok(row.rounds[3].some(([r, c]) => r === row.choice[0] && c === row.choice[1]));
  assert.equal(Object.values(row.visits).reduce((a, b) => a + b, 0), 200);
  assert.deepEqual(row.seeds, M.seedPair(2));
  const direct = await protocolMove({ gameState: replay(pos.rec.moves), policy, inference: ctxOf().inference, seeds: M.seedPair(2) });
  assert.equal(direct.moveKey, row.choice.join(','));
});

test('M4 is the plies-0-19 branch: PUCT 200 visits, the readout sample, q from the visit counts', async () => {
  const pos = POS[11];
  const A = Aof(pos);
  const row = await M.measureM4(ctxOf().inference, policy, pos, 5, A);
  assert.equal(row.path, 'puct');
  assert.equal(row.counterfactual, true);
  assert.equal(Object.values(row.visits).reduce((a, b) => a + b, 0), 200);
  const counts = new Map(replay(pos.rec.moves).legalMoves().map(([r, c]) => [`${r},${c}`, row.visits[`${r},${c}`] ?? 0]));
  assert.equal(row.q, M.exactQ(counts, 1.0, A));
  assert.ok(row.q >= 0 && row.q <= 1);
  assert.equal(sampleByTemperature(counts, 1.0, new PyRandom(M.seedPair(5).readout)), row.choice.join(','));
});

// ---------------------------------------------------------------------------------------------------- the stages

const readJsonl = (f) => readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

test('the run on fake inference: rows in the analyser format, determinism PASS on a fresh session', async () => {
  const deps = fakeDeps({ checkSmoke: false, limit: 3, determinismIds: [POS[0].id, POS[2].id] });
  let loads = 0;
  deps.loadBase = async () => { loads += 1; return new FakeInference(); };
  const rec = await M.run('run', { 'kill-s': '14400' }, deps);
  assert.equal(loads, 2);                                                  // the repeat has its own session
  assert.equal(rec.status, 'COMPLETED');
  assert.deepEqual(rec.rows, { M1: 3, shipped: 24, M4: 24 });
  const rows = readJsonl(join(deps.outDir, 'rows.jsonl'));
  assert.equal(rows.length, 51);
  for (const r of rows) {
    if (r.kind === 'M1') assert.ok(Array.isArray(r.legal) && r.raw.original.length === r.legal.length && r.shipped_check === true);
    else {
      assert.ok(['shipped', 'M4'].includes(r.arm) && r.seed >= 0 && r.seed < 8 && Array.isArray(r.choice));
      assert.ok(r.arm === 'shipped' ? r.path === 'halving' && r.rounds.length === 4 : r.path === 'puct' && typeof r.q === 'number');
    }
  }
  const det = JSON.parse(readFileSync(join(deps.outDir, 'determinism.json')));
  assert.equal(det.status, 'PASS');
  assert.equal(det.rows_compared, 2 * 17);
  for (const l of readJsonl(join(deps.outDir, 'progress.jsonl'))) for (const k of Object.keys(l)) assert.ok(['t', 'done', 'of', 'seconds', 'determinism_rows'].includes(k));
});

test('a repeat that is not byte-equal makes the run VOID', async () => {
  const deps = fakeDeps({ checkSmoke: false, limit: 1, determinismIds: [POS[0].id], loadBaseRepeat: async () => new FakeInference({ offset: 0.25 }) });
  await assert.rejects(M.run('run', { 'kill-s': '14400' }, deps), (e) => e instanceof M.MeasureVoid && e.step === 'determinism');
  const rec = JSON.parse(readFileSync(join(deps.outDir, 'record.json')));
  assert.equal(rec.status, 'VOID');
  assert.ok(JSON.parse(readFileSync(join(deps.outDir, 'determinism.json'))).mismatches.length > 0);
});

const allKeys = (x, out = new Set()) => {
  if (Array.isArray(x)) x.forEach((y) => allKeys(y, out));
  else if (x && typeof x === 'object') for (const [k, v] of Object.entries(x)) { out.add(k); allKeys(v, out); }
  return out;
};

test('the smoke writes timing only: no move, round, visit, logit, prior, q or choice', async () => {
  const deps = fakeDeps({ limit: 2 });
  const rec = await M.run('smoke', { 'kill-s': '3600' }, deps);
  assert.deepEqual(readdirSync(deps.outDir).sort(), ['progress.jsonl', 'record.json']);
  const text = readFileSync(join(deps.outDir, 'record.json'), 'utf8');
  for (const k of allKeys(JSON.parse(text))) assert.ok(M.SMOKE_KEYS.includes(k), k);
  for (const w of ['choice', 'rounds', 'visits', '"q"', 'raw', 'shipped"', 'legal', 'logits', 'prior']) assert.equal(text.includes(w), false, w);
  assert.equal(rec.m1_seconds.length, 2);
  assert.equal(rec.shipped_seconds.length, 16);
  assert.equal(rec.m4_seconds.length, 16);
  assert.deepEqual(rec.ids, POS.filter((p) => M.plan(FIX).smoke_ids.includes(p.id)).slice(0, 2).map((p) => p.id));
  for (const l of readJsonl(join(deps.outDir, 'progress.jsonl'))) assert.deepEqual(Object.keys(l).sort(), ['done', 'of', 'seconds', 't']);
});

test('the CLI passes no test seams, and with the committed closed gate it refuses before anything', () => {
  const src = readFileSync(join(M.REPO_ROOT, 'tests/hdd/hdd_measure.mjs'), 'utf8');
  assert.equal((src.match(/await run\(/g) ?? []).length, 1);
  assert.ok(src.includes('await run(a.stage, a.opts);'));
  const r = spawnSync(process.execPath, ['tests/hdd/hdd_measure.mjs', 'run', 'smoke', '--kill-s', '3600'], { cwd: M.REPO_ROOT, encoding: 'utf8' });
  assert.equal(r.status, 4);
  assert.match(r.stderr, /REFUSED: HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED is closed/);
  assert.equal(existsSync(join(M.REPO_ROOT, M.RUN_REL.smoke)), false);
  const u = spawnSync(process.execPath, ['tests/hdd/hdd_measure.mjs', 'run', 'match'], { cwd: M.REPO_ROOT, encoding: 'utf8' });
  assert.equal(u.status, 2);
});

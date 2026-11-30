/**
 * Hard one-move-loss check, model-free build tests (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md,
 * revision 0, §7 stage 2). FAKE inference only (tests/hdd/hdd_d2trace_fake.mjs): no model session is created and no
 * weights are loaded. Outputs go to temporary directories, never to the evidence tree.
 *
 *   node --test tests/hdd/test_hdd_oneloss.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import * as O from './hdd_oneloss.mjs';
import * as V from './hdd_oneloss_verify.mjs';
import * as D from './hdd_oneloss_driver.mjs';
import * as T from './hdd_d2trace_tracer.mjs';
import { SaltedFake } from './hdd_d2trace_fake.mjs';
import { FAKE_MODEL } from './hdd_measure_fake.mjs';
import { finiteGuard, seedPair, sha256 } from './hdd_measure.mjs';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { replay } from './hdd_verify.mjs';

const ROOT = V.REPO_ROOT;
const rd = (rel) => readFileSync(join(ROOT, rel), 'utf8');
const B = V.BUILD_REL;
const INPUTS = V.committedInputs();
const FIX = new Map(INPUTS.items.map((it) => [it.id, it]));
const CONTROLS = JSON.parse(rd(`${B}/controls.json`)).items;
const TESTCASES = JSON.parse(rd(`${B}/testcases.json`)).items;
const REGRESSION = JSON.parse(rd(`${B}/regression.json`));
const inf = (base = new SaltedFake()) => finiteGuard(new MirrorAveragingInference(base));
const tmp = () => mkdtempSync(join(tmpdir(), 'hdd-oneloss-'));
const SERVER = ['server/root_halving.js', 'server/protocol_mcts.js', 'server/mcts.js', 'server/protocol_move.js',
  'server/gameLogic.js', 'server/mirror_inference.js', 'server/inference.js'];
const serverUnchanged = () => SERVER.every((f) => {
  const head = spawnSync('git', ['show', `HEAD:${f}`], { cwd: ROOT, encoding: 'buffer' }).stdout;
  return head.length > 0 && Buffer.compare(head, readFileSync(join(ROOT, f))) === 0;
});

/** Card §2's table, typed in from the card: id -> [c, rule's move, step]. */
const CARD_TABLE = {
  'black/game 34/L1': ['22,8', '18,10', 'REPLACED_P'],
  'black/game 95/L1': ['9,23', '15,9', 'REPLACED_P'],
  'red/game 123/L1': ['14,22', '14,21', 'REPLACED_P'],
  'red/game 137/L1': ['21,21', '19,21', 'REPLACED_P'],
  'red/game 33/L1': ['13,9', '17,10', 'REPLACED_P'],
  'black/game 71/L1': ['17,23', '7,7', 'REPLACED_R'],
  'black/game 75/L1': ['11,10', '13,10', 'REPLACED_R'],
  'black/game 93/L1': ['16,18', '15,14', 'REPLACED_R'],
  'black/game 101/L1': ['9,7', '7,9', 'REPLACED_R'],
  'red/game 26/L1': ['13,10', '12,9', 'REPLACED_R'],
  'red/game 99/L1': ['5,15', '11,11', 'REPLACED_R'],
};

/** The rule on a committed (fixture, seed), with the committed priors. */
function committedCheck(id, seed = 0, mutate = {}, scan = O.fastWins) {
  const it = FIX.get(id);
  const r = INPUTS.shipped.get(`${id}/${seed}`);
  return O.oneMoveLossCheck({ state: replay(it.moves), choice: r.choice, rounds: JSON.parse(JSON.stringify(r.rounds)),
    priors: V.committedPriors(INPUTS.m1.get(id)), scan, mutate });
}

/** A synthetic search result on a real position: P = `top` in the given order as one round, uniform priors. */
function synthetic(state, choice, top) {
  const legal = state.legalMoves().map(O.keyOf);
  return { state, choice, rounds: [top ?? legal.slice(0, 16)], priors: new Map(legal.map((k) => [k, 1 / legal.length])) };
}

// ---------------------------------------------------------------------------------------------- before anything

test('BEFORE: the shipped search and rules files are byte-equal to HEAD', () => {
  assert.ok(serverUnchanged());
});

// ------------------------------------------------------------------------------------------------- the orders

test('P is the recorded round-entry order: the last round first, each round in entry order, each move once', () => {
  const rounds = [['1,1', '2,2', '3,3', '4,4'], ['3,3', '1,1'], ['1,1']];
  assert.deepEqual(O.preferenceOrder(rounds), ['1,1', '3,3', '2,2', '4,4']);
  assert.deepEqual(O.preferenceOrder([[[5, 6], [1, 2]], [[1, 2]]]), ['1,2', '5,6']);
});

test('R is the shipped prior order: descending prior, ties by (row, col); a legal move with no prior is refused', () => {
  const pr = new Map([['3,4', 0.2], ['1,9', 0.5], ['1,2', 0.2], ['0,0', 0.1]]);
  assert.deepEqual(O.priorOrder(['0,0', '3,4', '1,9', '1,2'], pr), ['1,9', '1,2', '3,4', '0,0']);
  assert.throws(() => O.priorOrder(['9,9'], pr), /no root prior/);
});

// ------------------------------------------------------------------------------------------------- regression

test('REGRESSION (model-free): the exact replacement move at all 11 frozen regressions, every seed, in A', () => {
  assert.deepEqual(REGRESSION.items.map((x) => x.id).sort(), Object.keys(CARD_TABLE).sort());
  for (const [id, [c, move, step]] of Object.entries(CARD_TABLE)) {
    const A = new Set(FIX.get(id).A.map(O.keyOf));
    for (let s = 0; s < 8; s++) {
      const d = committedCheck(id, s);
      assert.equal(d.original, c, `${id} seed ${s}`);
      assert.equal(d.move, move, `${id} seed ${s}`);
      assert.equal(d.step, step, `${id} seed ${s}`);
      assert.ok(d.fired && A.has(d.move), `${id} seed ${s}`);
    }
    const x = REGRESSION.items.find((y) => y.id === id);
    assert.deepEqual([x.c, x.move, x.step, x.in_A, x.seed_invariant, x.fired_seeds], [c, move, step, true, true, 8]);
  }
});

test('the other 181 diagnostic positions keep their recorded moves at every seed', () => {
  const dec = V.committedDecisions(INPUTS);
  assert.equal(dec.length, 192 * 8);
  for (const d of dec) {
    if (CARD_TABLE[d.id]) continue;
    assert.equal(d.fired, false, `${d.id} seed ${d.seed}`);
    assert.equal(d.move, d.recorded, `${d.id} seed ${d.seed}`);
    assert.equal(d.step, 'SAFE', `${d.id} seed ${d.seed}`);
  }
  const committed = JSON.parse(rd(`${B}/committed.json`));
  assert.deepEqual(committed.rows, dec);
});

test('the rule with the EXHAUSTIVE scan decides exactly as with the fast scan at three regressions (P, R, R at 143)', () => {
  for (const id of ['red/game 123/L1', 'black/game 71/L1', 'red/game 99/L1']) {
    assert.deepEqual(committedCheck(id, 0, {}, O.exhaustiveWins), committedCheck(id, 0));
  }
});

// ----------------------------------------------------------------------------------------------- every step

test('WIN_KEPT: a winning choice is kept (W control and mutual-threat case)', () => {
  for (const pos of [CONTROLS.find((c) => c.class === 'W'), TESTCASES[0]]) {
    const s = replay(pos.moves);
    const w = O.keyOf(pos.wins_hard[0]);
    const d = O.oneMoveLossCheck(synthetic(s, w));
    assert.equal(d.step, 'WIN_KEPT');
    assert.equal(d.move, w);
    assert.equal(d.fired, false);
  }
});

test('SAFE: with no opponent threat (every Q control) any choice is kept after one scan', () => {
  for (const c of CONTROLS.filter((x) => x.class === 'Q')) {
    const s = replay(c.moves);
    const choice = O.keyOf(s.legalMoves()[7]);
    const d = O.oneMoveLossCheck(synthetic(s, choice));
    assert.equal(d.step, 'SAFE', c.id);
    assert.equal(d.scanned, 1, c.id);
  }
});

test('REPLACED_WIN: facing a threat with a losing choice, Hard plays its own immediate win', () => {
  for (const tc of TESTCASES) {
    const s = replay(tc.moves);
    const wins = new Set(tc.wins_hard.map(O.keyOf));
    const losing = s.legalMoves().map(O.keyOf).find((k) => !wins.has(k) && O.losesInOne(s, k));
    const d = O.oneMoveLossCheck(synthetic(s, losing));
    assert.equal(d.step, 'REPLACED_WIN', tc.id);
    assert.ok(wins.has(d.move), tc.id);
  }
});

test('REPLACED_P and REPLACED_R: the committed regressions, P skipping c and R scanned past the top 16', () => {
  const p = committedCheck('red/game 123/L1');
  assert.equal(p.step, 'REPLACED_P');
  assert.deepEqual(p.examined.map((e) => e.in), ['c', 'P', 'P']);
  const r = committedCheck('red/game 99/L1');
  assert.equal(r.step, 'REPLACED_R');
  assert.equal(r.examined.filter((e) => e.in === 'P').length, 15);
  assert.ok(r.examined.filter((e) => e.in !== 'c').slice(0, -1).every((e) => e.loses === true));
});

test('UNDEFENDABLE: no safe move at a U control keeps c, recorded, unchanged', () => {
  for (const c of CONTROLS.filter((x) => x.class === 'U').slice(0, 4)) {
    const s = replay(c.moves);
    const choice = O.keyOf(s.legalMoves()[0]);
    const d = O.oneMoveLossCheck(synthetic(s, choice));
    assert.equal(d.step, 'UNDEFENDABLE', c.id);
    assert.equal(d.move, choice);
    assert.equal(d.fired, false);
    assert.equal(d.scanned, s.legalMoves().length, c.id);
  }
});

test('the ply-600 draw: a losing choice that draws the game is SAFE', () => {
  const it = FIX.get('red/game 123/L1');
  const s = replay(it.moves);
  s.ply = 599;
  const r = INPUTS.shipped.get('red/game 123/L1/0');
  const d = O.oneMoveLossCheck({ state: s, choice: r.choice, rounds: r.rounds, priors: V.committedPriors(INPUTS.m1.get(it.id)) });
  assert.equal(d.step, 'SAFE');
});

test('NOT_HALVING: below ply 20, or with no choice, the check does nothing', () => {
  const s = replay(FIX.get('red/game 123/L1').moves.slice(0, 10));
  assert.equal(O.oneMoveLossCheck(synthetic(s, '0,5')).step, 'NOT_HALVING');
  const t = replay(FIX.get('red/game 123/L1').moves);
  assert.equal(O.oneMoveLossCheck({ ...synthetic(t, null) }).step, 'NOT_HALVING');
});

// ------------------------------------------------------------------------------------------- mutation controls

test('MUTATION: ignoring the ply-600 draw is caught', () => {
  const it = FIX.get('red/game 123/L1');
  const s = replay(it.moves);
  s.ply = 599;
  const r = INPUTS.shipped.get('red/game 123/L1/0');
  const d = O.oneMoveLossCheck({ state: s, choice: r.choice, rounds: r.rounds, priors: V.committedPriors(INPUTS.m1.get(it.id)), mutate: { ignoreDraw: true } });
  assert.notEqual(d.step, 'SAFE');
});

test('MUTATION: a check that replaces a winning c is caught', () => {
  let caught = 0;
  for (const tc of TESTCASES) {
    const s = replay(tc.moves);
    const w = O.keyOf(tc.wins_hard[0]);
    const d = O.oneMoveLossCheck({ ...synthetic(s, w), mutate: { replaceWin: true } });
    if (d.step !== 'WIN_KEPT') caught += 1;
  }
  assert.equal(caught, TESTCASES.length);
});

test('the committed regressions do not distinguish P by rounds from P by prior (recorded; the next test does)', () => {
  const differ = Object.entries(CARD_TABLE).filter(([id, [, move]]) => committedCheck(id, 0, { pByPrior: true }).move !== move);
  assert.equal(differ.length, 0);
});

test('MUTATION: ordering P by prior instead of the recorded rounds is caught (hand-built rounds on red/game 33/L1)', () => {
  // A = four defences at shipped prior ranks 5, 6, 13 and 69. Round 1 holds the top 16 by prior (ranks 5, 6, 13
  // among them); the final round is [c, the rank-6 defence]. Round-entry order tries the rank-6 defence first; prior
  // order would try the rank-5 one.
  const id = 'red/game 33/L1';
  const it = FIX.get(id);
  const s = replay(it.moves);
  const priors = V.committedPriors(INPUTS.m1.get(id));
  const byPrior = O.priorOrder(s.legalMoves().map(O.keyOf), priors);
  const A = new Set(it.A.map(O.keyOf));
  const aRanked = byPrior.filter((k) => A.has(k));
  const c = INPUTS.shipped.get(`${id}/0`).choice.join(',');
  const top16 = byPrior.slice(0, 16);
  assert.ok(top16.includes(aRanked[0]) && top16.includes(aRanked[1]) && top16.includes(c));
  const rounds = [top16, [c, aRanked[1]]];
  const good = O.oneMoveLossCheck({ state: s, choice: c, rounds, priors });
  assert.equal(good.step, 'REPLACED_P');
  assert.equal(good.move, aRanked[1]);
  const bad = O.oneMoveLossCheck({ state: s, choice: c, rounds, priors, mutate: { pByPrior: true } });
  assert.equal(bad.move, aRanked[0]);
});

test('MUTATION: stopping at the top 16 when all 16 lose is caught (the six REPLACED_R regressions)', () => {
  for (const [id, [, , step]] of Object.entries(CARD_TABLE)) {
    if (step !== 'REPLACED_R') continue;
    assert.equal(committedCheck(id, 0, { stopAt16: true }).step, 'UNDEFENDABLE', id);
  }
});

// ------------------------------------------------------------------------------------------- fake inference

const FAKE_IDS = ['red/game 123/L1', 'black/game 71/L1', 'black/game 13/L1', 'red/game 168/L3'];

test('FAKE: the check leaves the search fingerprint and the evaluation count unchanged; priors are the search root\'s', async () => {
  for (const salt of [0, 3]) {
    const inference = inf(new SaltedFake({ salt }));
    for (const id of FAKE_IDS) {
      const state = replay(FIX.get(id).moves);
      const seed = seedPair(0).search;
      const { inference: counted, counter } = O.countingInference(inference);
      const ref = T.dedicatedSearch(counted, 200, seed);
      const refOut = await ref.search(state);
      const r = await O.searchWithCheck({ inference, gameState: state, nSims: 200, searchSeed: seed });
      assert.ok(r.selfcheck.ok, r.selfcheck.failures.join('; '));
      assert.equal(r.fingerprint, T.searchFingerprint(ref), id);
      assert.equal(r.evaluations, counter.calls, id);
      assert.equal(r.choice, refOut.choice);
      assert.deepEqual(r.rounds, ref.lastRounds);
      assert.equal(r.priors, r.mcts.lastRoot.priors);
      assert.deepEqual([...r.priors.keys()].sort(), state.legalMoves().map(O.keyOf).sort());
      const again = O.oneMoveLossCheck({ state, choice: r.choice, rounds: r.rounds, priors: r.priors });
      assert.deepEqual(again, r.check);
    }
  }
});

test('FAKE: the search inside searchWithCheck equals protocolMove (move, root visits, rounds)', async () => {
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  const inference = inf();
  for (const id of FAKE_IDS) {
    const state = replay(FIX.get(id).moves);
    const pm = await protocolMove({ gameState: state, policy, inference, seeds: seedPair(0) });
    const r = await O.searchWithCheck({ inference, gameState: state, nSims: 200, searchSeed: seedPair(0).search });
    assert.equal(r.choice, pm.moveKey, id);
    assert.deepEqual([...r.visitCounts], [...pm.visitCounts], id);
    assert.deepEqual(r.rounds, pm.rounds, id);
  }
});

test('MUTATION (fake): a check that draws from the search stream, or makes an extra evaluation, is caught', async () => {
  const state = replay(FIX.get('red/game 123/L1').moves);
  const a = await O.searchWithCheck({ inference: inf(), gameState: state, nSims: 200, searchSeed: 7, mutate: { consumeDraw: true } });
  assert.equal(a.selfcheck.ok, false);
  assert.match(a.selfcheck.failures.join(';'), /fingerprint/);
  const b = await O.searchWithCheck({ inference: inf(), gameState: state, nSims: 200, searchSeed: 7, mutate: { extraEval: true } });
  assert.equal(b.selfcheck.ok, false);
  assert.match(b.selfcheck.failures.join(';'), /evaluation count/);
});

// ------------------------------------------------------------------------------------------------- the driver

const POS = D.positions(REGRESSION, { items: INPUTS.items }, { items: CONTROLS });
const OPEN = { HARD_ONELOSS_RUN_AUTHORIZED: true };
const committedSeed0 = () => D.committedRows(rd(V.ROWS_REL), POS.filter((p) => p.set === 'regression').map((p) => p.id));

test('the plan: 171 positions (11 regressions then 160 controls), seed pair 0, 8 determinism positions', () => {
  const pl = D.plan(POS);
  assert.equal(pl.positions, 171);
  assert.equal(pl.regression, 11);
  assert.equal(pl.controls, 160);
  assert.equal(pl.determinism.length, 8);
  assert.deepEqual(pl.determinism, D.pick(POS.map((p) => p.id), 'determinism', 8));
  assert.deepEqual(POS.slice(0, 11).map((p) => p.id), REGRESSION.items.map((x) => x.id));
});

test('the driver refuses with the gate closed or the wrong ceiling, before reading anything else', () => {
  assert.throws(() => D.verifyInputs({ 'kill-s': '1800' }, { gate: { HARD_ONELOSS_RUN_AUTHORIZED: false } }), /is closed/);
  assert.throws(() => D.verifyInputs({ 'kill-s': '3600' }, { gate: OPEN }), /not the card's 1800/);
});

test('with the gate open, the driver verifies every frozen input: committed, pinned, replaying (needs the build committed)', () => {
  const v = D.verifyInputs({ 'kill-s': '1800' }, { gate: OPEN });
  assert.equal(v.positions.length, 171);
  assert.equal(v.committed.size, 11);
  assert.deepEqual(v.plan, D.plan(POS));
});

const fakeDeps = (extra = {}) => ({ gate: OPEN, verifyHardPin: async () => FAKE_MODEL, loadBase: async () => new SaltedFake(),
  verified: { positions: POS, plan: D.plan(POS), committed: committedSeed0(), head: 'f'.repeat(40) }, outDir: join(tmp(), 'run'), ...extra });

test('a fake run is VOID at the first regression that does not reproduce its committed row', async () => {
  const deps = fakeDeps({ limit: 3 });
  await assert.rejects(D.run({ 'kill-s': '1800' }, deps), (e) => e instanceof D.MeasureVoid && e.step === 'regression-reproduction');
});

test('a fake run with reproducing regressions writes rows, determinism and a COMPLETED record', async () => {
  const sub = POS.filter((p) => p.set === 'control').slice(0, 2).concat(POS.slice(0, 1));
  const inference = inf();
  const committed = new Map();
  const p0 = sub[2];
  const r0 = await O.searchWithCheck({ inference, gameState: replay(p0.moves), nSims: 200, searchSeed: seedPair(0).search });
  const f0 = D.searchFields(r0);
  committed.set(p0.id, { choice: f0.choice, visits: f0.visits, rounds: f0.rounds });
  const deps = fakeDeps({ verified: { positions: sub, plan: D.plan(sub), committed, head: 'f'.repeat(40) },
    determinism: sub.map((p) => p.id) });
  const rec = await D.run({ 'kill-s': '1800' }, deps);
  assert.equal(rec.status, 'COMPLETED');
  assert.equal(rec.regression_reproduced, 1);
  const rows = readFileSync(join(deps.outDir, 'rows.jsonl'), 'utf8').trim().split('\n').map(JSON.parse);
  assert.equal(rows.length, 3);
  for (const r of rows) {
    assert.equal(r.check_seconds.length, D.CHECK_REPEATS + 1);
    assert.equal(r.evaluations > 0, true);
    assert.equal(r.check.original, `${r.choice[0]},${r.choice[1]}`);
  }
  assert.equal(rec.rows_sha256, sha256(readFileSync(join(deps.outDir, 'rows.jsonl'))));
  assert.equal(JSON.parse(readFileSync(join(deps.outDir, 'determinism.json'))).status, 'PASS');
  await assert.rejects(D.run({ 'kill-s': '1800' }, { ...deps }), /one-shot/);
});

// ----------------------------------------------------------------------------------------------- after all

test('AFTER: the shipped search and rules files are still byte-equal to HEAD', () => {
  assert.ok(serverUnchanged());
  assert.equal(existsSync(join(ROOT, D.RUN_REL)), false);
});

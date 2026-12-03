/**
 * Build tests for the deeper-network card's Stage T Node driver (card revision 1, §6). FAKE inference only: no model,
 * no ONNX session, no gate opened. Run: node --test tests/hdd/test_hdn_timing.mjs
 */
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { SaltedFake } from './hdd_d2trace_fake.mjs';
import { FakeInference } from './hdd_measure_fake.mjs';
import {
  BOARDS_REL, CARD_REL, CARD_SHA256, GATE_REL, LADDER, PINS_REL, SCHEDULE_REL, TimingRefusal, TimingVoid, checkSearch,
  expectedHalvingVisits, gateOpen, replay, run, sha256,
} from './hdn_timing.mjs';
import { REPO_ROOT } from './hsp_common.mjs';

const boardsDoc = JSON.parse(readFileSync(join(REPO_ROOT, BOARDS_REL), 'utf8'));
const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
const OPEN = boardsDoc.boards.filter((b) => b.phase === 'opening');
const HALV = boardsDoc.boards.filter((b) => b.phase === 'halving');

class DriftFake extends SaltedFake {
  /** A session whose output changes on every call: two repetitions cannot agree. */
  _logits(hwc, moves) {
    this.salt += 1;
    return super._logits(hwc, moves);
  }
}

function small({ boards = [OPEN[0], OPEN[1], HALV[0], HALV[1]], cells } = {}) {
  const cs = cells ?? [['LAT', 'H', null], ['LAT', 'G9', null], ['SEARCH', 'H', 200], ['SEARCH', 'G6', 200], ['SEARCH', 'G9', 200],
    ['SEARCH', 'G9', 120], ['SEARCH', 'G9', 80], ['SEARCH', 'G12', 104], ['SEARCH', 'G12id', 200]];
  const timed = [];
  for (const rep of [0, 1]) for (const b of (rep ? [...boards].reverse() : boards)) for (const [kind, graph, budget] of cs) timed.push({ rep, board: b.index, kind, graph, budget });
  return {
    boards: { boards, warmup: [boardsDoc.warmup[0]] },
    schedule: { base_sims: 200, latency_evals: 3, warmup_evals: 2, warmup: ['H', 'G6', 'G9', 'G12', 'G12id'].map((graph) => ({ graph, board: 0 })), timed },
  };
}

function fakes(over = {}) {
  return async () => ({
    bases: { H: new FakeInference(), G6: new FakeInference(), G9: new SaltedFake({ salt: 9 }), G12: new SaltedFake({ salt: 12 }), G12id: new FakeInference(), ...over },
    ort: 'fake',
  });
}

function tmpOut() {
  const d = mkdtempSync(join(tmpdir(), 'hdn-'));
  return { dir: d, out: join(d, 'timing') };
}

test('the gate is closed in the committed tree, and a closed gate refuses before anything is written', async () => {
  assert.equal(gateOpen(), false);
  assert.match(readFileSync(join(REPO_ROOT, GATE_REL), 'utf8'), /^HDN_TIMING_AUTHORIZED = False$/m);
  const { dir, out } = tmpOut();
  await assert.rejects(run({ graphs: 'unused', out }), TimingRefusal);
  assert.equal(existsSync(out), false);
  rmSync(dir, { recursive: true });
});

test('the driver pins the card revision and the committed build files', () => {
  assert.equal(sha256(readFileSync(join(REPO_ROOT, CARD_REL))), CARD_SHA256);
  const pins = JSON.parse(readFileSync(join(REPO_ROOT, PINS_REL), 'utf8'));
  for (const rel of [BOARDS_REL, SCHEDULE_REL]) assert.equal(sha256(readFileSync(join(REPO_ROOT, rel))), pins[rel]);
});

test('root halving does exactly its schedule at every ladder budget (fake inference), read from the root visits', async () => {
  const inference = new MirrorAveragingInference(new FakeInference());
  for (const b of HALV.slice(0, 2)) {
    for (const n of LADDER) {
      const out = await protocolMove({ gameState: replay(b.moves), policy: { ...policy, nSims: n }, inference, seeds: b.seeds });
      const c = checkSearch(out, n, b.ply);
      assert.equal(c.total, n);
      assert.ok(c.rounds.length >= 1 && c.rounds[0] <= 16);
    }
  }
});

test('the opening path (plies < 20) searches exactly the budget and returns no rounds, at every ladder budget', async () => {
  const inference = new MirrorAveragingInference(new FakeInference());
  for (const n of LADDER) {
    const out = await protocolMove({ gameState: replay(OPEN[0].moves), policy: { ...policy, nSims: n }, inference, seeds: OPEN[0].seeds });
    assert.equal(checkSearch(out, n, OPEN[0].ply).rounds, null);
  }
});

test('expectedHalvingVisits follows root_halving.js on a hand-worked case, and rejects malformed rounds', () => {
  const r0 = Array.from({ length: 16 }, (_, i) => `k${i}`);
  const rounds = [r0, r0.slice(0, 8), r0.slice(0, 4), r0.slice(0, 2)];
  // R = 4; each = floor(80 / (4 x 16)) = 1, floor(80 / (4 x 8)) = 2, floor(80 / (4 x 4)) = 5; used 16 + 16 + 20 = 52;
  // the last round splits the remaining 28 over 2: 14 each.
  const e = expectedHalvingVisits(80, rounds);
  assert.equal(e.get('k0'), 1 + 2 + 5 + 14);
  assert.equal(e.get('k2'), 1 + 2 + 5);
  assert.equal(e.get('k4'), 1 + 2);
  assert.equal(e.get('k15'), 1);
  assert.equal([...e.values()].reduce((a, b) => a + b, 0), 80);
  assert.throws(() => expectedHalvingVisits(80, [r0, r0.slice(0, 7)]), TimingVoid);
  assert.throws(() => expectedHalvingVisits(80, [r0, ['zz', ...r0.slice(1, 8)], r0.slice(0, 4), r0.slice(0, 2)]), TimingVoid);
});

test('checkSearch rejects a budget mismatch, a visit total that is not the budget, and visits off the halving schedule', async () => {
  const inference = new MirrorAveragingInference(new FakeInference());
  const b = HALV[0];
  const out = await protocolMove({ gameState: replay(b.moves), policy: { ...policy, nSims: 120 }, inference, seeds: b.seeds });
  assert.throws(() => checkSearch({ ...out, nSimulations: 200 }, 120, b.ply), (e) => e.step === 'budget');
  const moved = new Map(out.visitCounts);
  const [k1, k2] = out.rounds[out.rounds.length - 1];
  moved.set(k1, moved.get(k1) - 1);
  moved.set(k2, moved.get(k2) + 1);
  assert.throws(() => checkSearch({ ...out, visitCounts: moved }, 120, b.ply), (e) => e.step === 'visits');
  const short = new Map(out.visitCounts);
  short.set(k1, short.get(k1) - 1);
  assert.throws(() => checkSearch({ ...out, visitCounts: short }, 120, b.ply), (e) => e.step === 'visits');
  assert.throws(() => checkSearch({ ...out, rounds: [['x']] }, 120, 10), (e) => e.step === 'visits');
});

test('a full fake run COMPLETES: the frozen order, one seed pair per board for every graph and budget, checks on every search', async () => {
  const { boards, schedule } = small();
  const seen = [];
  const spy = async (args) => {
    seen.push({ ply: args.gameState.ply, seeds: args.seeds, n: args.policy.nSims });
    return protocolMove(args);
  };
  const { dir, out } = tmpOut();
  const rec = await run({ graphs: 'unused', out }, { gate: () => true, boards, schedule, graphs: {}, load: fakes(), protocolMove: spy });
  assert.equal(rec.status, 'COMPLETED');
  assert.equal(rec.parity.ok, true);
  assert.equal(rec.parity.max_logit, 0);
  const rows = readFileSync(join(out, 'rows.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
  const timed = rows.filter((r) => r.phase_of_run === 'timed');
  assert.deepEqual(timed.map((r) => [r.rep, r.board, r.kind, r.graph, r.budget]), schedule.timed.map((e) => [e.rep, e.board, e.kind, e.graph, e.budget]));
  assert.equal(rows.filter((r) => r.phase_of_run === 'warmup').length, 2 * schedule.warmup.length);
  for (const r of timed.filter((x) => x.kind === 'SEARCH')) assert.equal(r.total, r.budget);
  for (const r of timed.filter((x) => x.kind === 'LAT')) assert.equal(r.evaluations, schedule.latency_evals);
  const byPly = new Map(boards.boards.map((b) => [b.ply, b.seeds]));
  for (const s of seen) if (byPly.has(s.ply)) assert.deepEqual(s.seeds, byPly.get(s.ply));
  assert.equal(sha256(readFileSync(join(out, 'rows.jsonl'))), rec.rows_sha256);
  rmSync(dir, { recursive: true });
});

test('a G6 that differs from the deployed pair is VOID at parity, before any timing', async () => {
  const { boards, schedule } = small();
  const { dir, out } = tmpOut();
  await assert.rejects(run({ graphs: 'u', out }, { gate: () => true, boards, schedule, graphs: {}, load: fakes({ G6: new SaltedFake({ salt: 1 }) }) }),
    (e) => e instanceof TimingVoid && e.step === 'parity');
  assert.equal(existsSync(join(out, 'rows.jsonl')), false);
  rmSync(dir, { recursive: true });
});

test('a search that differs between repetitions is VOID (determinism)', async () => {
  const { boards, schedule } = small();
  const { dir, out } = tmpOut();
  await assert.rejects(run({ graphs: 'u', out }, { gate: () => true, boards, schedule, graphs: {}, load: fakes({ G9: new DriftFake({ salt: 3 }) }) }),
    (e) => e instanceof TimingVoid && e.step === 'determinism');
  rmSync(dir, { recursive: true });
});

test('a search that does not do its budget is VOID (tampered visits, and a wrong nSimulations)', async () => {
  const { boards, schedule } = small();
  for (const [tamper, step] of [
    [(o) => { const v = new Map(o.visitCounts); const k = [...v.keys()].find((x) => v.get(x) > 0); v.set(k, v.get(k) - 1); return { ...o, visitCounts: v }; }, 'visits'],
    [(o) => ({ ...o, nSimulations: 200 }), 'budget'],
  ]) {
    const { dir, out } = tmpOut();
    const spy = async (args) => { const o = await protocolMove(args); return args.policy.nSims === 120 ? tamper(o) : o; };
    await assert.rejects(run({ graphs: 'u', out }, { gate: () => true, boards, schedule, graphs: {}, load: fakes(), protocolMove: spy }),
      (e) => e instanceof TimingVoid && e.step === step);
    rmSync(dir, { recursive: true });
  }
});

test('the output directory is one-shot', async () => {
  const { boards, schedule } = small();
  const { dir } = tmpOut();
  await assert.rejects(run({ graphs: 'u', out: dir }, { gate: () => true, boards, schedule, graphs: {}, load: fakes() }), TimingRefusal);
  rmSync(dir, { recursive: true });
});

test('the committed schedule: every board, every cell, in both repetitions; warm-up first; G12id at 200 and 120 only', () => {
  const s = JSON.parse(readFileSync(join(REPO_ROOT, SCHEDULE_REL), 'utf8'));
  assert.equal(s.timed.length, 2 * 64 * 33);
  assert.deepEqual(s.ladder, LADDER);
  for (const rep of [0, 1]) {
    for (let b = 0; b < 64; b++) {
      const cells = s.timed.filter((e) => e.rep === rep && e.board === b);
      assert.equal(cells.length, 33);
      assert.deepEqual(cells.filter((e) => e.graph === 'G12id' && e.kind === 'SEARCH').map((e) => e.budget).sort(), [120, 200]);
      assert.deepEqual(cells.filter((e) => e.graph === 'G9' && e.kind === 'SEARCH').map((e) => e.budget).sort((a, c) => c - a), LADDER);
    }
  }
  assert.equal(s.warmup.length, 20);
});

test('on the opening path (plies < 20) a root-visit total that is not the budget is VOID', async () => {
  const inference = new MirrorAveragingInference(new FakeInference());
  const b = OPEN[0];
  const out = await protocolMove({ gameState: replay(b.moves), policy: { ...policy, nSims: 120 }, inference, seeds: b.seeds });
  for (const delta of [-1, 1]) {
    const v = new Map(out.visitCounts);
    const k = [...v.keys()].find((x) => v.get(x) > 0);
    v.set(k, v.get(k) + delta);
    assert.throws(() => checkSearch({ ...out, visitCounts: v }, 120, b.ply), (e) => e instanceof TimingVoid && e.step === 'visits');
  }
});

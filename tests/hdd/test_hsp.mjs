/**
 * Build tests for the same-position divergence study's Node side (card revision 2; ledger build clarifications
 * 2026-11-30; the revision-2 quota amendment, ledger entry 106). FAKE engines only: no model, no teacher, no gate opened. Run: node --test tests/hdd/test_hsp.mjs
 */
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { canonDigest } from '../htb_integration/teacher_bench.mjs';
import { SaltedFake } from './hdd_d2trace_fake.mjs';
import { finiteGuard } from './hdd_measure.mjs';
import {
  CARD_REL, CARD_SHA256, GATE_REL, HspRefusal, HspStop, NS, QUOTA, REPO_ROOT, SUBCELLS, gateOpen, hardColour, hardSeeds, initialFilled, key, loadSchedule,
  measureSeeds, nextSubcell, poolEntryProblems, positionKey, sha256, subcellName, targetPly,
} from './hsp_common.mjs';
import { generate, makeHard, playPrefix, preconditions } from './hsp_generate.mjs';
import { run as measureRun } from './hsp_measure.mjs';
import { checkMove } from './hsp_verify_move.mjs';

const PY = join(REPO_ROOT, '..', 'TwixT_Game', '.venv', 'bin', 'python');
const cmp = (a, b) => a[0] - b[0] || a[1] - b[1];

/** A deterministic fake teacher speaking the serve protocol on our rules: the lowest (row, col) legal move. */
function fakeTeacher({ badCanonAt = null } = {}) {
  let s = null;
  const log = [];
  return {
    log,
    async request(req) {
      log.push(req.cmd);
      if (req.cmd === 'start') {
        s = new TwixtState();
        for (const m of req.opening) s = s.applyMove(m);
      } else if (req.cmd === 'apply') {
        s = s.applyMove(req.move);
      } else if (req.cmd === 'move') {
        const m = s.legalMoves().map(([r, c]) => [r, c]).sort(cmp)[0];
        return { ok: true, move: m, prob: 0.5, value: 0.1 };
      }
      const canon = badCanonAt !== null && s.ply === badCanonAt ? 'x' : canonDigest(s);
      return { ok: true, ply: s.ply, canon };
    },
  };
}

/** A fake Hard: the highest (row, col) legal move. */
const fakeHard = () => {
  const calls = [];
  return { calls, async move(state, slot) { calls.push([slot, state.ply]); return state.legalMoves().map(([r, c]) => [r, c]).sort(cmp).at(-1); } };
};

test('gates: all four closed, and an open line must read exactly NAME = True', () => {
  const text = readFileSync(join(REPO_ROOT, GATE_REL), 'utf8');
  for (const g of ['HSP_SMOKE_AUTHORIZED', 'HSP_GENERATE_AUTHORIZED', 'HSP_MEASURE_AUTHORIZED', 'HSP_ADJUDICATE_AUTHORIZED']) {
    assert.ok(text.includes(`${g} = False`));
    assert.equal(gateOpen(g), false);
  }
});

test('cross-language: target plies, seeds, measurement seeds, position keys and the subcell rule equal Python', () => {
  const q = {
    target: [['study', 0, 0], ['study', 7, 5], ['smoke', 3, 11], ['study', 1234, 8]],
    seeds: [['study', 3, 'red', 20], ['smoke', 0, 'black', 7]],
    measure: [['study', 'pos 0001', 1], ['smoke', 'pos 0003', 2]],
    keys: [[[10, 10], [12, 11], [9, 14], [15, 8]], [[10, 10], [12, 11], [9, 14], [15, 8], [11, 12], [13, 9]]],
    next: [[-1, []], [3, [4, 5]], [11, [0]], [2, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]],
  };
  const py = JSON.parse(execFileSync(PY, ['-B', '-m', 'scripts.GPU.alphazero.hsp_schedule', 'probe', JSON.stringify(q)], { cwd: REPO_ROOT, env: { ...process.env, PYTHONPATH: '.' } }).toString());
  assert.deepEqual(q.target.map(([k, j, i]) => targetPly(NS[k], j, SUBCELLS[i])), py.target);
  assert.deepEqual(q.seeds.map(([k, j, c, p]) => hardSeeds(NS[k], j, c, p)), py.seeds);
  assert.deepEqual(q.measure.map(([k, id, s]) => measureSeeds(NS[k], id, s)), py.measure);
  assert.deepEqual(q.keys.map((m) => positionKey(m)), py.keys);
  assert.deepEqual(q.next.map(([prev, f]) => nextSubcell(prev, new Set(f))), py.next);
  assert.deepEqual({ study: [...initialFilled('study')], smoke: [...initialFilled('smoke')] }, py.initial);
});

test('subcells: 12 in the fixed order; Hard plays the side to move only in a hard subcell; target parity and band', () => {
  assert.equal(SUBCELLS.length, 12);
  assert.equal(subcellName(SUBCELLS[0]), 'opening/red/hard');
  assert.equal(subcellName(SUBCELLS[11]), 'late/black/teacher');
  for (const sc of SUBCELLS) {
    assert.equal(hardColour(sc), sc[2] === 'hard' ? sc[1] : (sc[1] === 'red' ? 'black' : 'red'));
    for (let j = 0; j < 40; j++) {
      const t = targetPly(NS.study, j, sc);
      const [lo, hi] = { opening: [6, 19], middle: [20, 39], late: [40, 59] }[sc[0]];
      assert.ok(t >= lo && t <= hi);
      assert.equal(t % 2, sc[1] === 'red' ? 0 : 1);
    }
  }
});

test('the committed schedule is pinned and its pool entries are the rule\'s openings, none excluded', () => {
  const { sched, excluded } = loadSchedule();
  assert.equal(sched.pools.study.length, 4000);
  assert.equal(sched.pools.smoke.length, 400);
  for (const kind of ['study', 'smoke']) {
    for (const e of sched.pools[kind].slice(0, 60)) assert.deepEqual(poolEntryProblems(kind, e, excluded), []);
  }
  const keys = new Set([...sched.pools.study, ...sched.pools.smoke].map((e) => e.key_sha256));
  assert.equal(keys.size, 4400);
  for (const k of keys) assert.ok(!excluded.has(k));
});

test('playPrefix stops at the target ply: no engine acts on the sampled position; moves and side to move are right', async () => {
  const { sched } = loadSchedule();
  const opening = sched.pools.smoke[0].moves;
  for (const [target, hardCol] of [[11, 'red'], [24, 'black'], [41, 'red']]) {
    const teacher = fakeTeacher();
    const hard = fakeHard();
    const res = await playPrefix({ opening, target, hardCol, slot: 3, hard, teacher });
    assert.equal(res.status, 'POSITION');
    assert.equal(res.moves.length, target);
    assert.deepEqual(res.moves.slice(0, 4), opening);
    assert.equal(res.state.ply, target);
    const moves = teacher.log.filter((c) => c === 'move').length + hard.calls.length;
    assert.equal(moves, target - 4, 'exactly the plies 4 .. t-1 were played');
    assert.ok(hard.calls.every(([, ply]) => (ply % 2 === 0 ? 'red' : 'black') === hardCol));
  }
});

test('playPrefix: a canonical mismatch from the teacher is a STOP', async () => {
  const { sched } = loadSchedule();
  await assert.rejects(playPrefix({ opening: sched.pools.smoke[0].moves, target: 12, hardCol: 'red', slot: 0, hard: fakeHard(), teacher: fakeTeacher({ badCanonAt: 7 }) }), HspStop);
});

test('generate: role-balanced quotas, the round-robin order, TERMINAL and DUPLICATE replaced, attempt cap and deadline', async () => {
  const { sched } = loadSchedule();
  const pool = sched.pools.smoke;
  // Scripted outcomes: every 3rd attempt in the late stage ends early; slot 5 repeats slot 1's position.
  const play = async ({ opening, target, slot }) => {
    if (target >= 40 && slot % 3 === 0) return { status: 'TERMINAL' };
    let s = new TwixtState();
    const moves = (slot === 5 ? pool[1].moves : opening).map((m) => [...m]);
    for (const m of moves) s = s.applyMove(m);
    while (s.ply < target) {
      const m = s.legalMoves().map(([r, c]) => [r, c]).sort(cmp)[slot % 7];
      moves.push(m);
      s = s.applyMove(m);
    }
    if (slot === 5) return { status: 'POSITION', moves, state: s };
    return { status: 'POSITION', moves, state: s };
  };
  const recs = [];
  let t = 0;
  const res = await generate({ kind: 'smoke', pool, hard: null, teacher: null, clock: () => t, softDeadlineS: 1e9, maxAttempts: 120, emit: (r) => { recs.push(r); t += 1; }, play });
  assert.equal(res.status, 'COMPLETED');
  for (const sc of SUBCELLS) {
    const b = res.by_subcell[subcellName(sc)];
    assert.equal(b.positions, QUOTA.smoke[sc[0]], subcellName(sc));
  }
  assert.equal(res.positions, 40);
  // round robin over the subcells not yet full
  let prev = -1;
  const filled = new Set();
  const counts = SUBCELLS.map(() => 0);
  for (const r of recs) {
    const idx = nextSubcell(prev, filled);
    assert.equal(r.subcell, subcellName(SUBCELLS[idx]));
    assert.equal(r.target_ply, targetPly(NS.smoke, r.slot, SUBCELLS[idx]));
    assert.equal(r.hard_colour, hardColour(SUBCELLS[idx]));
    if (r.status === 'POSITION') { counts[idx] += 1; if (counts[idx] >= QUOTA.smoke[SUBCELLS[idx][0]]) filled.add(idx); }
    else assert.equal(r.moves, undefined, 'no moves kept for a NO_POSITION slot');
    prev = idx;
  }
  assert.ok(recs.some((r) => r.status === 'TERMINAL'));
  // attempt cap and deadline
  const capped = await generate({ kind: 'smoke', pool, hard: null, teacher: null, clock: () => 0, softDeadlineS: 1e9, maxAttempts: 7, emit: () => {}, play });
  assert.equal(capped.status, 'STOP_ATTEMPTS');
  assert.equal(capped.slots, 7);
  let c = 0;
  const late = await generate({ kind: 'smoke', pool, hard: null, teacher: null, clock: () => c, softDeadlineS: 3, maxAttempts: 120, emit: () => { c += 1; }, play });
  assert.equal(late.status, 'STOP_CAP');
  assert.equal(late.slots, 3);
});

test('revision 2: the study fills 40 / 80 per subcell, never attempts plies 40-59, and pins the revision-2 card', async () => {
  assert.equal(sha256(readFileSync(join(REPO_ROOT, CARD_REL))), CARD_SHA256);
  assert.deepEqual(QUOTA.study, { opening: 40, middle: 80, late: 0 });
  assert.deepEqual(QUOTA.smoke, { opening: 2, middle: 4, late: 4 });
  assert.deepEqual([...initialFilled('study')], SUBCELLS.flatMap((sc, i) => (sc[0] === 'late' ? [i] : [])));
  assert.equal(initialFilled('smoke').size, 0);
  const { sched } = loadSchedule();
  assert.equal(sched.revision, 2);
  const pool = sched.pools.study;
  const play = async ({ opening, target, slot }) => {
    let s = new TwixtState();
    const moves = opening.map((m) => [...m]);
    for (const m of moves) s = s.applyMove(m);
    while (s.ply < target) {
      const legal = s.legalMoves().map(([r, c]) => [r, c]).sort(cmp);
      const m = legal[(slot * 13 + s.ply * 7) % legal.length];
      moves.push(m);
      s = s.applyMove(m);
    }
    if (s.isTerminal()) return { status: 'TERMINAL' };
    return { status: 'POSITION', moves, state: s };
  };
  const recs = [];
  const res = await generate({ kind: 'study', pool, hard: null, teacher: null, clock: () => 0, softDeadlineS: 1e9, emit: (r) => recs.push(r), play });
  assert.equal(res.status, 'COMPLETED');
  assert.equal(res.positions, 480);
  for (const sc of SUBCELLS) {
    const b = res.by_subcell[subcellName(sc)];
    assert.equal(b.quota, QUOTA.study[sc[0]]);
    assert.equal(b.positions, { opening: 40, middle: 80, late: 0 }[sc[0]], subcellName(sc));
    if (sc[0] === 'late') assert.equal(b.attempts, 0, 'a late subcell was attempted');
  }
  assert.ok(recs.every((r) => !r.subcell.startsWith('late/') && r.target_ply >= 6 && r.target_ply <= 39));
  assert.equal(recs.filter((r) => r.status === 'POSITION' && r.target_ply >= 20).length, 320);
});

test('generate: a repeated position is DUPLICATE and does not count', async () => {
  const { sched } = loadSchedule();
  const pool = sched.pools.smoke;
  let fixed = null;
  const play = async ({ target }) => {
    if (!fixed) {
      let s = new TwixtState();
      const moves = pool[0].moves.map((m) => [...m]);
      for (const m of moves) s = s.applyMove(m);
      fixed = { moves, s };
    }
    return { status: 'POSITION', moves: fixed.moves, state: fixed.s, target };
  };
  const recs = [];
  await generate({ kind: 'smoke', pool, hard: null, teacher: null, clock: () => 0, softDeadlineS: 1e9, maxAttempts: 4, emit: (r) => recs.push(r), play });
  assert.deepEqual(recs.map((r) => r.status), ['POSITION', 'DUPLICATE', 'DUPLICATE', 'DUPLICATE']);
});

test('the generator refuses while its gate is closed, before anything loads', () => {
  for (const kind of ['smoke', 'study']) {
    assert.throws(() => preconditions(kind, { out: '/nonexistent', 'teacher-python': 'x', 'clone-root': 'y', 'soft-deadline-s': '1' }), HspRefusal);
  }
});

test('makeHard plays protocolMove with the slot\'s seeds (fake session)', async () => {
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  const inference = finiteGuard(new MirrorAveragingInference(new SaltedFake({ salt: 3 })));
  const hard = makeHard(inference, policy, NS.smoke);
  const { sched } = loadSchedule();
  let s = new TwixtState();
  for (const m of sched.pools.smoke[2].moves) s = s.applyMove(m);
  const mv = await hard.move(s, 9);
  const direct = await protocolMove({ gameState: TwixtState.fromDict(s.toDict()), policy, inference, seeds: hardSeeds(NS.smoke, 9, s.toMove, s.ply) });
  assert.equal(key(mv), direct.moveKey);
});

async function positionsDoc(kind) {
  const { sched } = loadSchedule();
  const mk = (opening, target, alt) => {
    let s = new TwixtState();
    const moves = opening.map((m) => [...m]);
    for (const m of moves) s = s.applyMove(m);
    while (s.ply < target) {
      const legal = s.legalMoves().map(([r, c]) => [r, c]).sort(cmp);
      const m = legal[(s.ply * 7 + alt) % legal.length];
      moves.push(m);
      s = s.applyMove(m);
    }
    return moves;
  };
  const a = mk(sched.pools.smoke[0].moves, 12, 1);
  const b = mk(sched.pools.smoke[1].moves, 31, 2);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  const inference = finiteGuard(new MirrorAveragingInference(new SaltedFake({ salt: 5 })));
  const seeds = hardSeeds(NS[kind], 1, 'black', 25);
  let st = new TwixtState();
  for (const m of b.slice(0, 25)) st = st.applyMove(m);
  const rec = await protocolMove({ gameState: st, policy, inference, seeds });
  return {
    schema: 'hard-same-position-positions/1', kind,
    positions: [
      { id: 'pos 0000', slot: 0, ply: 12, moves: a, colour: 'red' },
      { id: 'pos 0001', slot: 1, ply: 31, moves: b, colour: 'black' },
    ],
    integrity: { i1: ['pos 0000', 'pos 0001'], i2: ['pos 0000'] },
    integrity_replay: [{ id: 'i3 slot 1 ply 25', mover: 'hard', slot: 1, ply: 25, moves_before: b.slice(0, 25), recorded: rec.moveKey.split(',').map(Number), seeds }],
  };
}

test('measurement (fake session): M1, the traced halving rows, the exact sampler probabilities, I1 and I3', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'hsp-measure-'));
  try {
    const doc = await positionsDoc('smoke');
    writeFileSync(join(dir, 'positions.json'), JSON.stringify(doc));
    const deps = { gate: () => true, load: async () => new SaltedFake({ salt: 5 }) };
    const rec = await measureRun('smoke', { positions: join(dir, 'positions.json'), out: join(dir, 'out') }, deps);
    assert.equal(rec.status, 'COMPLETED');
    const rows = readFileSync(join(dir, 'out', 'hard.jsonl'), 'utf8').trim().split('\n').map((l) => JSON.parse(l));
    const puct = rows.filter((r) => r.path === 'puct');
    const hal = rows.filter((r) => r.path === 'halving');
    assert.equal(puct.length, 2);
    assert.equal(hal.length, 2);
    const m1 = rows.find((r) => r.kind === 'M1' && r.id === 'pos 0000');
    for (const r of puct) {
      assert.equal(Object.keys(r.readout_p).length, m1.legal.length, 'a probability for every legal move');
      const sum = Object.values(r.readout_p).reduce((x, y) => x + y, 0);
      assert.ok(Math.abs(sum - 1) < 1e-9);
      const top = Object.entries(r.visits).sort((x, y) => y[1] - x[1])[0][0];
      assert.ok(r.readout_p[top] >= Math.max(...Object.values(r.readout_p)) - 1e-15, 'the most-visited move has the largest probability');
    }
    for (const r of hal) {
      assert.ok(r.rankings.length >= 2);
      assert.ok(r.rankings[0].survivors.every((e) => 'W' in e && 'q' in e && 'N' in e && 'prior' in e));
      const fin = r.rankings.at(-1);
      assert.equal(fin.final, true);
      assert.equal(fin.survivors.find((e) => e.rank === 1).move, key(r.choice), 'the choice is the final ranking\'s first');
      assert.equal(Object.values(r.visits).reduce((x, y) => x + y, 0), 200);
    }
    assert.ok(rec.i1.every((x) => x.same));
    assert.ok(rec.i3.every((x) => x.same));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('measurement: a wrong I3 recorded move is VOID; a closed gate refuses and writes nothing', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'hsp-measure-'));
  try {
    const doc = await positionsDoc('smoke');
    doc.integrity_replay[0].recorded = [0, 1];
    writeFileSync(join(dir, 'positions.json'), JSON.stringify(doc));
    await assert.rejects(measureRun('smoke', { positions: join(dir, 'positions.json'), out: join(dir, 'out') }, { gate: () => true, load: async () => new SaltedFake({ salt: 5 }) }), HspStop);
    await assert.rejects(measureRun('smoke', { positions: join(dir, 'positions.json'), out: join(dir, 'out2') }), HspRefusal);
    assert.equal(existsSync(join(dir, 'out2')), false);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('the JavaScript move check reproduces two committed L3 labels (A survives F12, L is refuted)', () => {
  const fx = JSON.parse(readFileSync(join(REPO_ROOT, 'docs/superpowers/evidence/hard-defence-diag-build/fixtures.json'), 'utf8'));
  const it = fx.items.find((x) => x.id === 'black/game 6/L3');
  assert.deepEqual(checkMove({ moves: it.moves, move: [9, 10], kind: 'refute' }).refuted, false);
  assert.deepEqual(checkMove({ moves: it.moves, move: [1, 0], kind: 'refute' }).refuted, true);
  assert.equal(it.A.some(([r, c]) => r === 9 && c === 10), true);
  assert.equal(it.L.some(([r, c]) => r === 1 && c === 0), true);
});

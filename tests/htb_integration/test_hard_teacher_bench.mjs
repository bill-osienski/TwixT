/**
 * Hard-vs-teacher benchmark: model-free tests (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md,
 * revision 3). No ONNX model, no TensorFlow, no teacher network, no gate opened. Python is our rules code and the
 * planning reference only (the main checkout's .venv, so the tests also run in a linked worktree).
 * Run: node --test tests/htb_integration/test_hard_teacher_bench.mjs
 */
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';

import { TwixtState } from '../../server/gameLogic.js';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { fakeInference } from '../fixtures/htb_integration/fake_evaluator.mjs';
import * as AN from './hard_teacher_bench_analyse.mjs';
import * as GATE from './hard_teacher_bench_authorization.mjs';
import * as D from './hard_teacher_bench.mjs';
import { BenchRefusal, BenchStop, canonDigest, finiteGuard } from './teacher_bench.mjs';

const MAIN = dirname(spawnSync('git', ['rev-parse', '--path-format=absolute', '--git-common-dir'], { cwd: D.REPO_ROOT, encoding: 'utf8' }).stdout.trim());
const PY = process.env.TWIXT_PYTHON ?? join(MAIN, '.venv/bin/python');
const POLICY = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
const PLAN = 'docs/superpowers/evidence/hard-teacher-bench-plan';

function py(args, input) {
  const r = spawnSync(PY, ['-B', ...args], { cwd: D.REPO_ROOT, encoding: 'utf8', input, env: { ...process.env, PYTHONPATH: '.' }, maxBuffer: 1 << 26 });
  assert.equal(r.status, 0, r.stderr);
  return r.stdout;
}

// ------------------------------------------------------------------------------------------------- gates and card

test('both gates are closed, and the card is the frozen revision 3', () => {
  assert.equal(GATE.HARD_BENCH_SMOKE_AUTHORIZED, false);
  assert.equal(GATE.HARD_BENCH_MATCH_AUTHORIZED, false);
  const src = readFileSync(join(D.REPO_ROOT, 'tests/htb_integration/hard_teacher_bench_authorization.mjs'), 'utf8');
  assert.equal(src.match(/^export const \w+ = (true|false);$/gm).length, 2);
  assert.equal(createHash('sha256').update(readFileSync(join(D.REPO_ROOT, D.CARD_REL))).digest('hex'), D.CARD_SHA256);
});

test('REFUSAL: a closed gate refuses before anything else (preconditions and the CLI, which writes nothing)', async () => {
  const opts = { 'teacher-python': PY, 'clone-root': '/nonexistent', 'kill-s': '3600' };
  await assert.rejects(D.preconditions('smoke', opts), (e) => e instanceof BenchRefusal && /HARD_BENCH_SMOKE_AUTHORIZED is closed/.test(e.message));
  await assert.rejects(D.preconditions('match', { ...opts, 'kill-s': '86400' }), (e) => e instanceof BenchRefusal && /HARD_BENCH_MATCH_AUTHORIZED is closed/.test(e.message));
  for (const stage of ['smoke', 'match']) {
    const r = spawnSync(process.execPath, ['tests/htb_integration/hard_teacher_bench.mjs', 'run', stage, '--teacher-python', PY, '--clone-root', '/x', '--kill-s', String(D.KILL_S[stage])], { cwd: D.REPO_ROOT, encoding: 'utf8' });
    assert.equal(r.status, 4, r.stderr);
    assert.match(r.stderr, /REFUSED: HARD_BENCH_\w+_AUTHORIZED is closed/);
    assert.equal(existsSync(join(D.REPO_ROOT, D.RUN_REL[stage])), false);
  }
});

test('REFUSAL with the gate open (a test double, nothing launched): a wrong ceiling, a missing option, and a match without committed smoke evidence', async () => {
  const open = { HARD_BENCH_SMOKE_AUTHORIZED: true, HARD_BENCH_MATCH_AUTHORIZED: true };
  const opts = { 'teacher-python': PY, 'clone-root': '/x', 'kill-s': '3600' };
  await assert.rejects(D.preconditions('smoke', { ...opts, 'kill-s': '1800' }, { gate: open }), /is not the card's 3600/);
  await assert.rejects(D.preconditions('smoke', { 'kill-s': '3600' }, { gate: open }), /missing --teacher-python/);
  await assert.rejects(D.preconditions('match', { ...opts, 'kill-s': '86400' }, { gate: open }), /smoke evidence/);
  // the accepting path of the model-free preconditions: everything before the teacher and the models passes
  const ok = await D.preconditions('smoke', opts, { gate: open });
  assert.match(ok.head, /^[0-9a-f]{40}$/);
  assert.equal(ok.sched.match.length, 300);
});

// --------------------------------------------------------------------------------------------- schedule and keys

test('ACCEPT: the committed schedule is pinned and re-derives (rule, keys, distinctness, exclusions, counts)', () => {
  const { schedText, keysText, sched } = D.loadSchedule();
  assert.deepEqual(D.scheduleProblems(schedText, keysText), []);
  assert.equal(sched.smoke.length, 1);
  assert.equal(sched.match.length, 300);
  assert.deepEqual(sched.exclusions.groups, { evaluation: { openings: 1317 }, 'evaluation-prefix': { openings: 324 }, training: { openings: 6546 } });
  assert.equal(keysText.trim().split('\n').length, sched.exclusions.distinct_positions);
  assert.equal(sched.seeds.reachable, 341936);
  assert.equal(sched.seeds.distinct_search, 341936);
});

test('REFUSAL: a tampered schedule is caught (another move, an excluded opening, a duplicate, a lost index, a lying skip)', () => {
  const { schedText, keysText } = D.loadSchedule();
  const s = JSON.parse(schedText);
  const variants = [];
  const v1 = structuredClone(s); v1.match[5].moves[3] = [4, 4]; variants.push([v1, /not the rule's opening/]);
  const v2 = structuredClone(s); v2.match[7].key_sha256 = keysText.split('\n')[0]; variants.push([v2, /key digest differs/]);
  const v3 = structuredClone(s); v3.match.splice(10, 1); variants.push([v3, /299 openings|neither scheduled nor skipped/]);
  const v4 = structuredClone(s); v4.skipped.push({ kind: 'opening', index: 300, reason: 'excluded', sources: ['x'] }); variants.push([v4, /skipped as excluded but is not/]);
  for (const [v, re] of variants) {
    const p = D.scheduleProblems(JSON.stringify(v), keysText, { pin: false });
    assert.ok(p.some((x) => re.test(x)), `${re}: ${p.join(' | ')}`);
  }
  // an opening that IS excluded: put the smoke opening's own key into the exclusion set
  const withSmoke = `${keysText}${s.smoke[0].key_sha256}\n`;
  assert.ok(D.scheduleProblems(schedText, withSmoke, { pin: false }).some((x) => /smoke 0: equivalent to an excluded opening/.test(x)));
  // and the pins themselves
  assert.ok(D.scheduleProblems(schedText.replace('"smoke"', '"smoke" '), keysText).some((x) => /schedule.json sha256/.test(x)));
});

test('positions are keyed up to the four goal-preserving symmetries and move order, and only those', () => {
  const m = [[9, 11], [6, 7], [6, 9], [9, 7]];
  const T = [(r, c) => [r, 23 - c], (r, c) => [23 - r, c], (r, c) => [23 - r, 23 - c]];
  for (const f of T) assert.equal(D.positionKey(m.map(([r, c]) => f(r, c))), D.positionKey(m));
  assert.equal(D.positionKey([m[2], m[1], m[0], m[3]]), D.positionKey(m)); // Red's two moves swapped
  assert.equal(D.positionKey([m[0], m[3], m[2], m[1]]), D.positionKey(m)); // Black's two moves swapped
  assert.notEqual(D.positionKey([m[1], m[0], m[2], m[3]]), D.positionKey(m)); // colours swapped: another position
  assert.notEqual(D.positionKey([[9, 11], [6, 7], [6, 9], [9, 8]]), D.positionKey(m)); // another peg
  // the transpose (r <-> c) swaps the players' goals and is NOT an equivalence
  assert.notEqual(D.positionKey(m.map(([r, c]) => [c, r])), D.positionKey(m));
});

test('Node position keys equal Python\'s, byte for byte (scheduled, excluded, non-central and bridged positions)', () => {
  const { sched } = D.loadSchedule();
  const lists = [sched.smoke[0].moves, ...sched.match.slice(0, 40).map((o) => o.moves),
    [[13, 4], [7, 10], [1, 18], [21, 17]], [[12, 12], [11, 10], [13, 13], [10, 11]], [[10, 10], [12, 11], [12, 12], [14, 11]]];
  const dir = mkdtempSync(join(tmpdir(), 'htbench-keys-'));
  writeFileSync(join(dir, 'm.json'), JSON.stringify(lists));
  const pyKeys = JSON.parse(py(['-m', 'scripts.GPU.alphazero.hard_bench_schedule', 'keys', join(dir, 'm.json')]));
  assert.deepEqual(lists.map((l) => D.positionKey(l)), pyKeys);
  rmSync(dir, { recursive: true });
});

// ------------------------------------------------------------------------------------------------------- seeds

test('seeds: the version is not an input (common random numbers), they follow the rule, and they are distinct', () => {
  assert.equal(D.hardSeeds.length, 4);
  const pyOut = JSON.parse(py(['-c', 'import json; from scripts.GPU.alphazero.hard_bench_schedule import seeds; print(json.dumps([seeds("match", 0, "red", 4), seeds("smoke", 0, "black", 571), seeds("match", 299, "black", 100)]))']));
  assert.deepEqual([D.hardSeeds('match', 0, 'red', 4), D.hardSeeds('smoke', 0, 'black', 571), D.hardSeeds('match', 299, 'black', 100)], pyOut);
  const seen = new Set();
  for (let slot = 0; slot < 300; slot += 37) for (const col of ['red', 'black']) for (let ply = 4; ply < 572; ply += 13) seen.add(D.hardSeeds('match', slot, col, ply).search);
  assert.equal(seen.size, 9 * 2 * 44);
});

test('both versions play through protocolMove exactly, with the SAME seeds at the same opening, colour and ply', async () => {
  const inf = new MirrorAveragingInference(fakeInference());
  const small = { ...POLICY, nSims: 32 };
  const hNew = D.makeHard('new', inf, small);
  const hPrev = D.makeHard('prev', inf, small);
  let s = new TwixtState();
  for (const mv of D.loadSchedule().sched.match[3].moves) s = s.applyMove(mv);
  for (let k = 0; k < 4; k++) {
    const a = await hNew.move(s, { stage: 'match', pair: 3 });
    const b = await hPrev.move(s, { stage: 'match', pair: 3 });
    const seeds = D.hardSeeds('match', 3, s.toMove, s.ply);
    const ref = await protocolMove({ gameState: TwixtState.fromDict(s.toDict()), policy: small, inference: finiteGuard(inf), seeds });
    assert.equal(a.moveKey, ref.moveKey);
    assert.equal(b.moveKey, ref.moveKey);
    assert.deepEqual(a.extra.seeds, seeds);
    assert.deepEqual(b.extra.seeds, seeds);
    assert.equal(a.extra.nSimulations, 32);
    assert.equal(a.extra.visits, 32);
    s = s.applyMove(a.moveKey.split(',').map(Number));
  }
});

test('REFUSAL: a non-finite Hard evaluation stops before any move is returned (entry 65 Repair 2, both versions)', async () => {
  const nanInf = { async evaluate(t, moves) { const priors = new Map(moves.map((m) => [`${m[0]},${m[1]}`, 1 / moves.length])); return { priors, value: NaN }; } };
  for (const v of ['new', 'prev']) {
    const h = D.makeHard(v, nanInf, { ...POLICY, nSims: 8 });
    let s = new TwixtState();
    for (const mv of D.loadSchedule().sched.smoke[0].moves) s = s.applyMove(mv);
    await assert.rejects(h.move(s, { stage: 'smoke', pair: 0 }), (e) => e instanceof BenchStop && e.step === 'student');
  }
});

// ------------------------------------------------------------------------------------------------- the decision

function vec(parts) {
  const out = [];
  for (const [n, d] of parts) for (let i = 0; i < n; i++) out.push(d);
  return out;
}

test('THE RULE: an early wealth crossing with a final mean of ZERO or BELOW is NOT SHOWN', () => {
  // 30 straight +1 openings cross 20 early; the rest bring the full-sample mean to exactly 0, then below 0
  const zero = vec([[30, 1], [120, -0.25], [150, 0]]);
  const neg = vec([[30, 1], [124, -0.25], [146, 0]]);
  for (const [ds, sign] of [[zero, 0], [neg, -1]]) {
    assert.equal(ds.length, 300);
    const r = AN.decide(ds);
    assert.equal(r.wealth_crossed, true, 'the wealth must cross early in this case');
    assert.ok(r.first_crossing_opening <= 30, `first crossing ${r.first_crossing_opening}`);
    assert.equal(Math.sign(r.mean_d), sign);
    assert.equal(r.mean_d_positive, false);
    assert.equal(r.verdict, 'NOT_SHOWN');
  }
  // control: the same early run with a positive final mean is CLOSER
  const pos = vec([[30, 1], [100, -0.25], [170, 0]]);
  const r = AN.decide(pos);
  assert.ok(r.mean_d > 0 && r.wealth_crossed);
  assert.equal(r.verdict, 'CLOSER');
});

test('THE RULE: a positive mean without a crossing is NOT SHOWN; the mirror crossing reports LOWER; n is fixed at 300', () => {
  const small = vec([[6, 0.25], [294, 0]]); // the user's sparse case shape: positive mean, wealth far below 20
  const r = AN.decide(small);
  assert.ok(r.mean_d > 0);
  assert.equal(r.wealth_crossed, false);
  assert.equal(r.verdict, 'NOT_SHOWN');
  const down = AN.decide(vec([[40, -1], [260, 0]]));
  assert.equal(down.verdict, 'NOT_SHOWN');
  assert.equal(down.lower, true);
  assert.throws(() => AN.decide(vec([[299, 0]])), /fixed at 300/);
  // wealth is exactly the product formula, step by step
  const ds = vec([[3, 0.5], [297, 0]]);
  const p = AN.bettingPath(ds.map((d) => (d + 1) / 2));
  const lam0 = Math.min(Math.sqrt((2 * Math.log(20)) / (300 * 0.25)), 1);
  assert.ok(Math.abs(p.log_wealth[0] - Math.log1p(lam0 * 0.25)) < 1e-15);
});

test('THE RULE equals the planning reference (power4.py plugV, plus the positive-mean condition) on 400 vectors', () => {
  const out = py(['-c', `
import json, sys, numpy as np
sys.path.insert(0, "${PLAN}")
import power4 as P
rng = np.random.default_rng(424242)
rows = []
for scen, rho in [("d5", 0.36), ("d3", 0.0), ("sym0", 0.6), ("asymB", 0.36), ("d5", 0.6)]:
    d = P.sim(80, 300, scen, rho, rng)
    v = P.betting(d, "plugV")
    for i in range(80):
        rows.append({"d": d[i].tolist(), "plugV": bool(v[i])})
print(json.dumps(rows))`]);
  const rows = JSON.parse(out);
  assert.equal(rows.length, 400);
  let crossed = 0;
  for (const row of rows) {
    const r = AN.decide(row.d);
    assert.equal(r.wealth_crossed, row.plugV);
    assert.equal(r.verdict === 'CLOSER', row.plugV && r.mean_d > 0);
    crossed += row.plugV;
  }
  assert.ok(crossed > 50 && crossed < 350, `the vectors exercise both outcomes (${crossed} crossings)`);
});

test('approximate evidence: the t statistic and the 95% t interval, reported only', () => {
  const ds = vec([[150, 0.25], [150, -0.25]]);
  const t = AN.tStats(ds);
  assert.equal(t.mean, 0);
  assert.equal(t.t, 0);
  assert.ok(Math.abs(t.interval_95[1] - 1.9679 * Math.sqrt((0.0625 * 300) / 299 / 300)) < 1e-12);
  assert.match(t.label, /approximate/);
});

// ------------------------------------------------------------------------------------------------------- timing

test('timing: LAUNCH_OK at the cap boundary, REVIEW just over it, and REVIEW when the versions differ by more than 10%', () => {
  const rec = { startup_seconds: 0 };
  const games = (msNew, msPrev) => [{ version: 'new', per_move: [{ mover: 'hard', ms: msNew }] }, { version: 'prev', per_move: [{ mover: 'hard', ms: msPrev }] }];
  // 1.5 x 1200 x (33.31 r + 1.32) = 86400  =>  r = (48 - 1.32) / 33.31
  const rMax = (48 - 1.32) / 33.31;
  const at = 1346 * rMax;
  assert.equal(AN.timingFrom(rec, games(at * (1 - 1e-9), at * (1 - 1e-9))).verdict, 'LAUNCH_OK');
  assert.equal(AN.timingFrom(rec, games(at * 1.001, at * 1.001)).verdict, 'REVIEW');
  assert.equal(AN.timingFrom(rec, games(1346, 1346)).verdict, 'LAUNCH_OK');
  const t = AN.timingFrom(rec, games(1346 * 1.11, 1346));
  assert.equal(t.verdict, 'REVIEW');
  assert.match(t.reasons.join(), /10%/);
  assert.equal(t.match_cap_s, 86400);
});

// ---------------------------------------------------------------------------------------------------- admission

/** A deterministic stand-in for the teacher: Node state, the shared canonical digest, the lowest legal move. */
function stubTeacher() {
  let s = null;
  const rep = () => ({ ok: true, ply: s.ply, canon: canonDigest(s), tb_draw_ply: null, tb_draw_ply_reflected: null });
  return {
    async request(req) {
      if (req.cmd === 'start') { s = new TwixtState(); for (const m of req.opening) s = s.applyMove(m); return rep(); }
      if (req.cmd === 'apply') { s = s.applyMove(req.move); return rep(); }
      if (req.cmd === 'move') { const m = s.legalMoves().map(([r, c]) => [r, c]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).pop(); return { ok: true, move: m, prob: 1, value: 0 }; }
      throw new Error(req.cmd);
    },
  };
}

/** A stand-in Hard: the lowest legal move, with the evidence fields protocolMove would give (seeds, 200, 200). */
function stubHard() {
  return {
    async move(state, { stage, pair }) {
      const m = state.legalMoves().map(([r, c]) => [r, c]).sort((a, b) => a[0] - b[0] || a[1] - b[1])[0];
      return { moveKey: `${m[0]},${m[1]}`, extra: { seeds: D.hardSeeds(stage, pair, state.toMove, state.ply), nSimulations: 200, visits: 200 } };
    },
  };
}

let FIXTURE = null;
async function smokeFixture() {
  if (FIXTURE) return FIXTURE;
  const root = mkdtempSync(join(tmpdir(), 'htbench-adm-'));
  for (const rel of [D.SCHEDULE_REL, D.KEYS_REL]) { mkdirSync(join(root, dirname(rel)), { recursive: true }); cpSync(join(D.REPO_ROOT, rel), join(root, rel)); }
  const run = join(root, D.RUN_REL.smoke);
  const outer = join(root, D.OUTER_REL.smoke);
  mkdirSync(join(run, 'games'), { recursive: true });
  mkdirSync(outer, { recursive: true });
  const tasks = D.schedule('smoke', D.loadSchedule().sched);
  for (const task of tasks) {
    const rec = await D.runGame({ task, hard: stubHard(), teacher: stubTeacher() });
    writeFileSync(join(run, 'games', D.gameFileName(task)), `${JSON.stringify(rec)}\n`);
  }
  const head = 'a'.repeat(40);
  const models = Object.fromEntries(Object.entries(D.VERSIONS).map(([k, v]) => [k, { model_id: v.model_id, manifest: v.manifest, onnx_sha256: v.onnx_sha256, data_sha256: v.data_sha256 }]));
  writeFileSync(join(run, 'record.json'), JSON.stringify({ schema: 'hard-teacher-bench-record/1', written_by: 'script', status: 'COMPLETED', stage: 'smoke', games: 4, startup_seconds: 2, kill_s: 3600, head, pid: 4242, hard: { models, policy: POLICY }, schedule_sha256: D.SCHEDULE_SHA256, card_sha256: D.CARD_SHA256, runtime: { onnxruntime_node: '1.23.2', teacher_env: { python: '3.13.15', tensorflow: '2.21.0', numpy: '2.5.2' } } }));
  writeFileSync(join(outer, 'outer.json'), JSON.stringify({ inner_exit: 0, outcome: 'COMPLETED', outer_exit: 0, gate_restored: true, survivors: '', record_by: 'script', term_s: 3590, grace_s: 10, head }));
  writeFileSync(join(outer, 'pgid.txt'), '4242\n');
  FIXTURE = root;
  return root;
}

function mutated(edit) {
  const root = mkdtempSync(join(tmpdir(), 'htbench-mut-'));
  cpSync(FIXTURE, root, { recursive: true });
  edit(root);
  return root;
}
const rj = (p) => JSON.parse(readFileSync(p, 'utf8'));
const wj = (p, o) => writeFileSync(p, JSON.stringify(o));

test('ACCEPT: a complete smoke stage admits, and its timing derives without reading any outcome field', async () => {
  const root = await smokeFixture();
  const { record, games } = AN.admit('smoke', root);
  assert.equal(games.length, 4);
  assert.deepEqual(games.map((g) => `${g.version}_${g.hard_colour}`), ['new_red', 'new_black', 'prev_red', 'prev_black']);
  const t = AN.timingFrom(record, games);
  assert.ok(['LAUNCH_OK', 'REVIEW'].includes(t.verdict));
  assert.equal(JSON.stringify(t).includes('hard_score'), false);
});

test('REFUSAL: every admission failure is caught against the clean smoke control', async () => {
  await smokeFixture();
  const R = (r) => join(r, D.RUN_REL.smoke);
  const O = (r) => join(r, D.OUTER_REL.smoke);
  const g0 = (r) => join(R(r), 'games', 'slot_0000_new_red.json');
  const cases = [
    ['inner exit 1', (r) => wj(join(O(r), 'outer.json'), { ...rj(join(O(r), 'outer.json')), inner_exit: 1 }), /not COMPLETED/],
    ['gate not restored', (r) => wj(join(O(r), 'outer.json'), { ...rj(join(O(r), 'outer.json')), gate_restored: false }), /not restored/],
    ['survivors', (r) => wj(join(O(r), 'outer.json'), { ...rj(join(O(r), 'outer.json')), survivors: '123 ' }), /survivors/],
    ['wrapper-written record', (r) => wj(join(O(r), 'outer.json'), { ...rj(join(O(r), 'outer.json')), record_by: 'wrapper' }), /written by wrapper/],
    ['another ceiling', (r) => wj(join(O(r), 'outer.json'), { ...rj(join(O(r), 'outer.json')), term_s: 1790 }), /ceiling/],
    ['another launch commit', (r) => wj(join(R(r), 'record.json'), { ...rj(join(R(r), 'record.json')), head: 'b'.repeat(40) }), /different launch commits/],
    ['pgid is not the driver', (r) => writeFileSync(join(O(r), 'pgid.txt'), '999\n'), /pgid/],
    ['ORT 1.24.4', (r) => { const x = rj(join(R(r), 'record.json')); x.runtime.onnxruntime_node = '1.24.4'; wj(join(R(r), 'record.json'), x); }, /onnxruntime-node 1.24.4/],
    ['teacher numpy', (r) => { const x = rj(join(R(r), 'record.json')); x.runtime.teacher_env.numpy = '2.4.0'; wj(join(R(r), 'record.json'), x); }, /teacher numpy/],
    ['another model', (r) => { const x = rj(join(R(r), 'record.json')); x.hard.models.prev.model_id = 'c34b7ff3297c785a'; wj(join(R(r), 'record.json'), x); }, /prev: model identity/],
    ['a 64-simulation policy', (r) => { const x = rj(join(R(r), 'record.json')); x.hard.policy.nSims = 64; wj(join(R(r), 'record.json'), x); }, /200 simulations/],
    ['another schedule', (r) => wj(join(R(r), 'record.json'), { ...rj(join(R(r), 'record.json')), schedule_sha256: 'f'.repeat(64) }), /another schedule/],
    ['a missing game', (r) => rmSync(g0(r)), /game files/],
    ['an extra game', (r) => cpSync(g0(r), join(R(r), 'games', 'slot_0001_new_red.json')), /game files/],
    ['a 64-simulation Hard move', (r) => { const x = rj(g0(r)); x.per_move.find((m) => m.mover === 'hard').nSimulations = 64; wj(g0(r), x); }, /budget 64/],
    ['fewer visits spent', (r) => { const x = rj(g0(r)); x.per_move.find((m) => m.mover === 'hard').visits = 199; wj(g0(r), x); }, /199 visits/],
    ['another seed', (r) => { const x = rj(g0(r)); x.per_move.find((m) => m.mover === 'hard').seeds.search += 1; wj(g0(r), x); }, /seeds are not the schedule's/],
    ['a teacher row with a budget', (r) => { const x = rj(g0(r)); x.per_move.find((m) => m.mover === 'teacher').nSimulations = 200; wj(g0(r), x); }, /teacher row/],
    ['a duplicated row', (r) => { const x = rj(g0(r)); x.per_move.splice(3, 0, x.per_move[2]); wj(g0(r), x); }, /per-move row/],
    ['a dropped row', (r) => { const x = rj(g0(r)); x.per_move.splice(3, 1); wj(g0(r), x); }, /per-move rows? /],
    ['a tampered result', (r) => { const x = rj(g0(r)); x.hard_score = x.hard_score === 1 ? 0 : 1; wj(g0(r), x); }, /result or score/],
    ['a truncated game', (r) => { const x = rj(g0(r)); x.moves.pop(); x.per_move.pop(); x.plies -= 1; wj(g0(r), x); }, /before the product's game end/],
    ['another opening', (r) => { const x = rj(g0(r)); x.opening_index = 5; wj(g0(r), x); }, /opening_index/],
    ['a game labelled with the other version', (r) => { const x = rj(g0(r)); x.version = 'prev'; wj(g0(r), x); }, /version prev/],
  ];
  for (const [name, edit, re] of cases) {
    const root = mutated(edit);
    assert.throws(() => AN.admit('smoke', root), (e) => e instanceof AN.Inadmissible && re.test(e.message), name);
    rmSync(root, { recursive: true });
  }
  // the clean control still admits after all of that
  assert.equal(AN.admit('smoke', FIXTURE).games.length, 4);
});

test('REFUSAL: the CLI computes no number for a stage that does not admit (exit 3)', () => {
  for (const args of [['admit', 'smoke'], ['admit', 'match'], ['timing'], ['analyse']]) {
    const r = spawnSync(process.execPath, ['tests/htb_integration/hard_teacher_bench_analyse.mjs', ...args], { cwd: D.REPO_ROOT, encoding: 'utf8' });
    assert.equal(r.status, 3, `${args}: ${r.stderr}`);
    assert.equal(r.stdout, '');
  }
});

// ------------------------------------------------------------------------------------------------------ analysis

test('analysis: paired differences per opening, the verdict, the approximate evidence and the context are all reported', () => {
  // synthetic admitted games: the new version wins every Red game at the first 60 openings, otherwise all losses
  const games = [];
  for (let slot = 0; slot < 300; slot++) {
    for (const [version, colour] of D.GAME_ORDER) {
      const win = version === 'new' && colour === 'red' && slot < 60;
      games.push({ slot, version, hard_colour: colour, hard_score: win ? 1 : 0, result: win ? colour : (colour === 'red' ? 'black' : 'red'), plies: 40, tb_draw_flag_ply: null });
    }
  }
  const a = AN.analysisFrom({}, games);
  assert.equal(a.openings, 300);
  assert.equal(a.paired_differences.length, 300);
  assert.ok(Math.abs(a.mean_paired_gain - 0.1) < 1e-12);
  assert.equal(a.decision.verdict, 'CLOSER');
  assert.equal(a.decision.wealth_crossed, true);
  assert.equal(a.versions.new.by_colour.red.W, 60);
  assert.equal(a.versions.prev.mean_score, 0);
  assert.ok(Math.abs(a.versions.new.half_width - Math.sqrt(Math.log(40) / 600)) < 1e-15);
  assert.equal(a.bound.percent, '5.02%');
  assert.match(a.bound.assumptions, /rejection sampling/);
  assert.equal(a.context_entry65_previous_hard.mean, 0.118);
  assert.match(a.approximate_evidence.label, /never deciding/);
});

test('the published bound is 5.02% with its assumptions, everywhere it is printed', () => {
  assert.equal(AN.BOUND.false_closer_at_most, 0.050172);
  assert.equal(AN.BOUND.percent, '5.02%');
  const card = readFileSync(join(D.REPO_ROOT, D.CARD_REL), 'utf8');
  assert.match(card, /0\.050172, that is 5\.02%/);
});

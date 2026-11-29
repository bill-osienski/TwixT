/**
 * Hard defence D2 trace, model-free build tests (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md,
 * revision 1, §8 stage 2). FAKE inference only (tests/hdd/hdd_d2trace_fake.mjs): no model session is created and no
 * weights are loaded. Outputs go to temporary directories, never to the evidence tree.
 *
 *   node --test tests/hdd/test_hdd_d2trace.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';

import * as D from './hdd_d2trace.mjs';
import * as T from './hdd_d2trace_tracer.mjs';
import { ConstFake, SaltedFake } from './hdd_d2trace_fake.mjs';
import { FAKE_MODEL } from './hdd_measure_fake.mjs';
import { finiteGuard, seedPair, sha256 } from './hdd_measure.mjs';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { replay } from './hdd_verify.mjs';

const ROOT = D.REPO_ROOT;
const rd = (rel) => readFileSync(join(ROOT, rel));
const SEL = JSON.parse(rd(D.PINS.selection[0]));
const FIX = JSON.parse(rd(D.PINS.fixtures[0]));
const CERTS = JSON.parse(gunzipSync(rd(D.PINS.certificates[0])));
const POS = D.positions(SEL, FIX, CERTS);
const OPEN = { HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED: true, HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED: true };
const tmp = () => mkdtempSync(join(tmpdir(), 'hdd-d2trace-'));
const inf = (base = new SaltedFake()) => finiteGuard(new MirrorAveragingInference(base));
const policyAt = (n) => ({ ...resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' }), nSims: n });
const SERVER = ['server/root_halving.js', 'server/protocol_mcts.js', 'server/mcts.js', 'server/protocol_move.js'];
const serverUnchanged = () => SERVER.every((f) => {
  const head = spawnSync('git', ['show', `HEAD:${f}`], { cwd: ROOT, encoding: 'buffer' }).stdout;
  return head.length > 0 && Buffer.compare(head, rd(f)) === 0;
});

async function plain(inference, gameState, n, searchSeed) {
  const mcts = T.dedicatedSearch(inference, n, searchSeed);
  const out = await mcts.search(gameState);
  return { out, rounds: mcts.lastRounds, fp: T.searchFingerprint(mcts) };
}

const trace = (inference, p, n, s, mutate) => T.tracedSearch({ inference, gameState: replay(p.rec.moves), nSims: n,
  searchSeed: seedPair(s).search, cert: p.cert, mutate });

// ---------------------------------------------------------------------------------------------- before anything

test('BEFORE: the four shipped search files are byte-equal to HEAD', () => {
  assert.ok(serverUnchanged());
});

// ------------------------------------------------------------------------------------------------------ the plan

test('the plan: 56 positions (44 ELIM then 12 controls), 448 searches per budget, 4 smoke ids, 4 determinism pairs', () => {
  const pl = D.plan(POS);
  assert.equal(pl.positions, 56);
  assert.equal(pl.searches_per_budget, 448);
  assert.deepEqual(POS.map((p) => p.role), [...Array(44).fill('elim'), ...Array(12).fill('control')]);
  assert.equal(new Set(pl.smoke_ids).size, 4);
  assert.equal(pl.determinism.length, 4);
  const ids = new Set(POS.map((p) => p.id));
  assert.ok(pl.smoke_ids.every((id) => ids.has(id)) && pl.determinism.every((d) => ids.has(d.id) && d.seed >= 0 && d.seed < 8));
  assert.deepEqual(pl.smoke_ids, D.pick(POS.map((p) => p.id), 'smoke', 4));
  const v = D.verifyInputs('run', { 'kill-s': '21600' }, { gate: OPEN, checkSmoke: false });
  assert.equal(v.committed.size, 448);
  assert.deepEqual(D.certificateProblems(v.positions, v.committed), []);
});

test('the shipped schedule: the card §2 table at 200 / 800 / 3,200 (remainder 0) and one extra visit at 201', () => {
  const perSurvivor = (n) => {
    let c = 0;
    return T.schedule(n, 16).map((r) => (c += r.each));
  };
  assert.deepEqual(perSurvivor(200), [3, 9, 21, 49]);
  assert.deepEqual(perSurvivor(800), [12, 37, 87, 191]);
  assert.deepEqual(perSurvivor(3200), [50, 150, 350, 750]);
  for (const n of [200, 800, 3200]) assert.equal(T.schedule(n, 16)[3].extra, 0);
  assert.deepEqual(T.schedule(201, 16).map((r) => [r.survivors, r.each, r.extra, r.boundary]), [[16, 3, 0, 48], [8, 6, 0, 96], [4, 12, 0, 144], [2, 28, 1, 201]]);
});

// ------------------------------------------------------------------------------------------------- preservation

test('PRESERVATION: the tracer leaves the search unchanged (tree and stream fingerprint) and equals protocolMove', async () => {
  const picks = [POS[0], POS[17], POS[43], POS[44], POS[50]];
  let n = 0;
  for (const salt of [0, 1, 2]) {
    const inference = inf(new SaltedFake({ salt }));
    for (const p of picks) {
      for (const s of [0, 5]) {
        for (const budget of [200, 201, 800]) {
          const tr = await trace(inference, p, budget, s);
          assert.ok(tr.selfcheck.ok, `${p.id} ${budget}: ${tr.selfcheck.failures.join('; ')}`);
          const ref = await plain(inference, replay(p.rec.moves), budget, seedPair(s).search);
          assert.equal(T.searchFingerprint(tr.mcts), ref.fp, `${p.id} ${budget} fingerprint`);
          const pm = await protocolMove({ gameState: replay(p.rec.moves), policy: policyAt(budget), inference, seeds: seedPair(s) });
          assert.equal(tr.choice, pm.moveKey);
          assert.deepEqual([...tr.visitCounts], [...pm.visitCounts]);
          assert.deepEqual(tr.rounds, pm.rounds);
          n += 1;
        }
      }
    }
  }
  assert.equal(n, 90);
});

test('PRESERVATION at 3,200 simulations', async () => {
  for (const [p, salt] of [[POS[3], 0], [POS[48], 1]]) {
    const inference = inf(new SaltedFake({ salt }));
    const tr = await trace(inference, p, 3200, 2);
    assert.ok(tr.selfcheck.ok, tr.selfcheck.failures.join('; '));
    const ref = await plain(inference, replay(p.rec.moves), 3200, seedPair(2).search);
    assert.equal(T.searchFingerprint(tr.mcts), ref.fp);
    const pm = await protocolMove({ gameState: replay(p.rec.moves), policy: policyAt(3200), inference, seeds: seedPair(2) });
    assert.equal(tr.choice, pm.moveKey);
    assert.deepEqual([...tr.visitCounts], [...pm.visitCounts]);
    assert.deepEqual(tr.rounds, pm.rounds);
    assert.deepEqual(tr.rankings.map((r) => [r.sims, r.maxN, r.weight]), [[800, 50, 100], [1600, 150, 200], [2400, 350, 400], [3200, 750, 800]]);
  }
});

test('exact ties (ConstFake): the unmutated tracer reproduces the shipped tie rule and protocolMove', async () => {
  const inference = inf(new ConstFake());
  for (const p of [POS[0], POS[44]]) {
    const tr = await trace(inference, p, 200, 1);
    assert.ok(tr.selfcheck.ok, tr.selfcheck.failures.join('; '));
    const pm = await protocolMove({ gameState: replay(p.rec.moves), policy: policyAt(200), inference, seeds: seedPair(1) });
    assert.equal(tr.choice, pm.moveKey);
    assert.deepEqual(tr.rounds, pm.rounds);
    const first = tr.rankings[0].survivors;
    assert.ok(first.every((e) => e.S === first[0].S && e.prior === first[0].prior), 'the scores tie exactly');
  }
});

test('ACTUAL VISITS at 201: the final-round extra visit goes to the first survivor in rank order and is recorded', async () => {
  const inference = inf();
  for (const p of [POS[0], POS[44]]) {
    const tr = await trace(inference, p, 201, 0);
    assert.ok(tr.selfcheck.ok, tr.selfcheck.failures.join('; '));
    const [a, b] = tr.rounds[3];
    assert.deepEqual(tr.allotments[3], [[a, 29], [b, 28]]);
    const fin = tr.rankings[3];
    assert.equal(fin.sims, 201);
    assert.equal(fin.maxN, 50);
    assert.equal(fin.weight, 100);
    assert.deepEqual(Object.fromEntries(fin.survivors.map((e) => [e.move, e.N])), { [a]: 50, [b]: 49 });
    assert.equal(tr.visitCounts.get(a), 50);
    assert.equal(tr.visitCounts.get(b), 49);
    assert.deepEqual(tr.rankings.map((r) => r.sims), [48, 96, 144, 201]);
  }
  const t200 = await trace(inference, POS[0], 200, 0);
  assert.deepEqual(t200.rankings[3].survivors.map((e) => e.N), [49, 49]);
});

// ---------------------------------------------------------------------------------------------- mutation controls

test('MUTATION: a tracer that consumes one draw of the search stream is caught by the fingerprint', async () => {
  const inference = inf();
  const tr = await trace(inference, POS[0], 200, 0, { consumeDraw: true });
  const ref = await plain(inference, replay(POS[0].rec.moves), 200, seedPair(0).search);
  assert.notEqual(T.searchFingerprint(tr.mcts), ref.fp);
});

test('MUTATION: a write to one child\'s valueSum is caught by the fingerprint', async () => {
  const inference = inf();
  const tr = await trace(inference, POS[0], 200, 0, { writeValueSum: true });
  const ref = await plain(inference, replay(POS[0].rec.moves), 200, seedPair(0).search);
  assert.notEqual(T.searchFingerprint(tr.mcts), ref.fp);
});

test('MUTATION: a snapshot one simulation late is caught by the count and allotment checks, even when the ranking is unchanged', async () => {
  const inference = inf();
  let unchangedRanking = 0;
  let caught = 0;
  let runs = 0;
  for (const p of POS.slice(0, 12)) {
    for (const budget of [200, 800]) {
      const tr = await trace(inference, p, budget, 0, { lateSnapshot: true });
      runs += 1;
      const f = tr.selfcheck.failures;
      const boundary = f.some((x) => /snapshot at simulation/.test(x)) && f.some((x) => /its allotment is/.test(x));
      if (!tr.selfcheck.ok && boundary) caught += 1;
      if (!f.some((x) => /not lastRounds|choice/.test(x))) unchangedRanking += 1;
    }
  }
  assert.equal(caught, runs, 'every late snapshot is caught');
  assert.ok(unchangedRanking > 0, 'some late snapshots leave the ranking unchanged, so a survivors-only check would pass');
});

test('MUTATION: a reversed tie rule is caught on exact ties (ConstFake)', async () => {
  const inference = inf(new ConstFake());
  for (const p of [POS[0], POS[44]]) {
    const tr = await trace(inference, p, 200, 1, { reverseTies: true });
    assert.equal(tr.selfcheck.ok, false);
    assert.ok(tr.selfcheck.failures.some((x) => /not lastRounds|choice/.test(x)), tr.selfcheck.failures.join('; '));
  }
});

// ----------------------------------------------------------------------------------------- certificate walker

const mk = (toMove, visits = 0) => ({ visitCount: visits, children: new Map(), state: { toMove } });
const add = (parent, k, node) => {
  parent.children.set(k, node);
  return node;
};

function cases() {
  const out = [];
  const term = new Map();
  const win = (parent, k, v) => {
    const n = add(parent, k, mk('black', v));
    term.set(n, 'red');
    return n;
  };
  // (1) a {win} root, visited: V 3, D 1, W
  {
    const x = mk('red', 5);
    win(x, '1,1', 3);
    out.push({ name: 'win root visited', x, nodes: [{ win: [1, 1] }], want: { V: 3, D: 1, cert_depth: 1, W: true, win_sims: 3, off_cert_win_sims: 0 } });
  }
  // (2) a {win} root, unvisited
  {
    const x = mk('red', 5);
    add(x, '9,9', mk('black', 5));
    out.push({ name: 'win root unvisited', x, nodes: [{ win: [1, 1] }], want: { V: 0, D: 0, cert_depth: 1, W: false, win_sims: 0, off_cert_win_sims: 0 } });
  }
  // (3) threat, listed reply, its sub-certificate win reached: D 2
  {
    const x = mk('red', 6);
    const a = add(x, '2,2', mk('black', 5));
    const r = add(a, '3,3', mk('red', 2));
    win(r, '4,4', 2);
    out.push({ name: 'listed reply to a win', x, nodes: [{ move: [2, 2], replies: [[[3, 3], 1]] }, { win: [4, 4] }], want: { V: 5, D: 2, cert_depth: 2, W: true, win_sims: 2, off_cert_win_sims: 0 } });
  }
  // (4) the first reply visited, no certified win: V 4, D 1, not W
  {
    const x = mk('red', 6);
    const a = add(x, '2,2', mk('black', 4));
    const r = add(a, '3,3', mk('red', 4));
    add(r, '5,5', mk('black', 4));
    out.push({ name: 'visited, no win', x, nodes: [{ move: [2, 2], replies: [[[3, 3], 1]] }, { win: [4, 4] }], want: { V: 4, D: 1, cert_depth: 2, W: false, win_sims: 0, off_cert_win_sims: 0 } });
  }
  // (5) an unlisted defender reply answered by an immediate attacker win: D 2, W
  {
    const x = mk('red', 4);
    const a = add(x, '2,2', mk('black', 3));
    const r = add(a, '6,6', mk('red', 3));
    win(r, '7,7', 3);
    out.push({ name: 'unlisted reply, immediate win', x, nodes: [{ move: [2, 2], replies: [] }], want: { V: 3, D: 2, cert_depth: 2, W: true, win_sims: 3, off_cert_win_sims: 0 } });
  }
  // (6) an off-certificate attacker win only
  {
    const x = mk('red', 4);
    win(x, '8,8', 2);
    out.push({ name: 'off-certificate win', x, nodes: [{ move: [2, 2], replies: [] }], want: { V: 0, D: 0, cert_depth: 2, W: false, win_sims: 0, off_cert_win_sims: 2 } });
  }
  // (7) three attacker moves: threat, listed reply, second threat, unlisted reply, win: D 3, depth 3
  {
    const x = mk('red', 9);
    const a = add(x, '2,2', mk('black', 8));
    const r = add(a, '3,3', mk('red', 7));
    const b = add(r, '4,4', mk('black', 6));
    const r2 = add(b, '5,5', mk('red', 5));
    win(r2, '6,6', 5);
    out.push({ name: 'three certified moves', x, nodes: [{ move: [2, 2], replies: [[[3, 3], 1]] }, { move: [4, 4], replies: [] }], want: { V: 8, D: 3, cert_depth: 3, W: true, win_sims: 5, off_cert_win_sims: 0 } });
  }
  return { out, term };
}

test('CERTIFICATE WALKER: V, D and W on hand-built trees, and an off-by-one depth mutant is caught', () => {
  const { out, term } = cases();
  for (const c of out) assert.deepEqual(T.certTrace(c.x, c.nodes, 0, 'red', term), c.want, c.name);
  let caught = 0;
  for (const c of out) {
    try {
      assert.deepEqual(T.certTrace(c.x, c.nodes, 0, 'red', term, { depthBias: 1 }), c.want);
    } catch {
      caught += 1;
    }
  }
  assert.equal(caught, out.length);
  assert.equal(T.attackerBest(out[2].x).move, '2,2');
});

test('CERTIFICATE WALKER on real searches: findings are consistent with the tree', async () => {
  const inference = inf();
  for (const p of POS.slice(0, 6)) {
    const tr = await trace(inference, p, 800, 3);
    for (const r of tr.rankings) {
      for (const e of r.survivors) {
        if (p.A.has(e.move)) assert.equal(e.cert, null);
        else {
          assert.ok(e.cert, `${p.id} ${e.move} has a certificate trace`);
          assert.ok(e.cert.V <= e.N && e.cert.D <= e.cert.cert_depth && e.cert.win_sims <= e.N);
          assert.ok(!e.cert.W || e.cert.D >= 1);
          assert.ok(e.cert.V > 0 || e.cert.D === 0);
        }
      }
    }
  }
});

// ------------------------------------------------------------------------------------------------- the driver

const fakeDeps = (extra = {}) => ({ gate: OPEN, verifyHardPin: async () => FAKE_MODEL, loadBase: async () => new SaltedFake(),
  outDir: join(tmp(), 'out'), checkSmoke: false, ...extra });
const readJsonl = (f) => readFileSync(f, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l));

async function fakeCommitted(positions, seeds) {
  const m = new Map();
  const inference = inf();
  for (const p of positions) {
    for (const s of seeds) {
      const pm = await protocolMove({ gameState: replay(p.rec.moves), policy: policyAt(200), inference, seeds: seedPair(s) });
      const visits = {};
      for (const [k, n] of pm.visitCounts) if (n > 0) visits[k] = n;
      m.set(`${p.id}/${s}`, { choice: pm.moveKey.split(',').map(Number), visits, rounds: pm.rounds.map((rd) => rd.map((k) => k.split(',').map(Number))) });
    }
  }
  return m;
}

test('REPRODUCTION GATE: on fake inference the real committed rows do not reproduce: VOID, and no higher budget runs', async () => {
  const deps = fakeDeps({ limit: 1, seedCount: 1 });
  await assert.rejects(D.run('run', { 'kill-s': '21600' }, deps), (e) => e instanceof D.MeasureVoid && e.step === 't200-reproduction');
  assert.deepEqual(readJsonl(join(deps.outDir, 'rows.jsonl')), []);
  assert.equal(existsSync(join(deps.outDir, 'determinism.json')), false);
});

test('the run on fake inference with matching committed rows: T200 reproduced, then 800 and 3,200, determinism PASS', async () => {
  const pos = POS.slice(0, 2);
  const committed = await fakeCommitted(pos, [0, 1]);
  const deps = fakeDeps({ limit: 2, seedCount: 2, committed, determinism: [{ id: pos[1].id, seed: 1 }] });
  const rec = await D.run('run', { 'kill-s': '21600' }, deps);
  assert.equal(rec.status, 'COMPLETED');
  assert.deepEqual(rec.rows, { 200: 4, 800: 4, 3200: 4 });
  assert.equal(rec.t200_reproduced, 4);
  const rows = readJsonl(join(deps.outDir, 'rows.jsonl'));
  assert.deepEqual(rows.map((r) => r.budget), [200, 200, 200, 200, 800, 800, 800, 800, 3200, 3200, 3200, 3200]);
  for (const r of rows) {
    assert.ok(r.selfcheck.ok && r.rankings.length === 4 && r.allotments.length === 4);
    assert.equal(r.reproduces, r.budget === 200 ? true : undefined);
    assert.equal(Object.values(r.visits).reduce((a, b) => a + b, 0), r.budget);
  }
  assert.equal(rec.rows_sha256, sha256(readFileSync(join(deps.outDir, 'rows.jsonl'))));
  const det = JSON.parse(readFileSync(join(deps.outDir, 'determinism.json')));
  assert.equal(det.status, 'PASS');
  assert.equal(det.rows_compared, 2);
  for (const l of readJsonl(join(deps.outDir, 'progress.jsonl'))) for (const k of Object.keys(l)) assert.ok(['t', 'done', 'of', 'seconds', 'determinism_rows'].includes(k), k);
});

test('a repeat that is not byte-equal makes the run VOID', async () => {
  const pos = POS.slice(0, 1);
  const committed = await fakeCommitted(pos, [0]);
  const deps = fakeDeps({ limit: 1, seedCount: 1, committed, determinism: [{ id: pos[0].id, seed: 0 }],
    loadBaseRepeat: async () => new SaltedFake({ salt: 7 }) });
  await assert.rejects(D.run('run', { 'kill-s': '21600' }, deps), (e) => e instanceof D.MeasureVoid && e.step === 'determinism');
  assert.equal(JSON.parse(readFileSync(join(deps.outDir, 'record.json'))).status, 'VOID');
});

const allKeys = (x, out = new Set()) => {
  if (Array.isArray(x)) x.forEach((y) => allKeys(y, out));
  else if (x && typeof x === 'object') for (const [k, v] of Object.entries(x)) { out.add(k); allKeys(v, out); }
  return out;
};

test('the smoke writes timing, booleans and memory only; a non-reproducing smoke prices as REVIEW', async () => {
  const deps = fakeDeps({ limit: 1 });
  const rec = await D.run('smoke', { 'kill-s': '3600' }, deps);
  assert.deepEqual(readdirSync(deps.outDir).sort(), ['progress.jsonl', 'record.json']);
  const text = readFileSync(join(deps.outDir, 'record.json'), 'utf8');
  for (const k of allKeys(JSON.parse(text))) assert.ok(D.SMOKE_KEYS.includes(k), k);
  for (const w of ['choice', 'rounds', 'visits', '"q"', 'prior', 'score', 'cert', 'rankings', 'allot']) assert.equal(text.includes(w), false, w);
  assert.deepEqual(Object.keys(rec.seconds), ['200', '800', '3200']);
  assert.ok(Object.values(rec.seconds).every((v) => v.length === 2));
  assert.deepEqual(rec.reproduces, [false, false]);           // fake inference cannot reproduce the real rows
  assert.ok(rec.selfcheck_ok.length === 6 && rec.selfcheck_ok.every((x) => x === true));
  assert.ok(rec.peak_rss_kb > 0);
  assert.deepEqual(rec.ids, POS.filter((p) => D.plan(POS).smoke_ids.includes(p.id)).slice(0, 1).map((p) => p.id));
});

const smokeRecord = (t, extra = {}) => ({ status: 'COMPLETED', stage: 'smoke', startup_seconds: t.startup, load_seconds: t.load,
  seconds: { 200: Array(8).fill(t[200]), 800: Array(8).fill(t[800]), 3200: Array(8).fill(t[3200]) },
  reproduces: Array(8).fill(true), selfcheck_ok: Array(24).fill(true), peak_rss_kb: 1, ...extra });

test('pricing: P = startup + 2 load + 448 (t200 + t800 + t3200) + 4 (t800 + t3200); LAUNCH_OK iff 1.5 P <= 21,600 s', () => {
  const pl = D.plan(POS);
  const t = D.timingFrom(smokeRecord({ startup: 1, load: 0.5, 200: 1.2, 800: 4.8, 3200: 19.2 }), pl);
  assert.ok(Math.abs(t.projection_s - (1 + 1 + 448 * 25.2 + 4 * 24)) < 1e-9);
  assert.equal(t.verdict, 'LAUNCH_OK');
  assert.equal(D.timingFrom(smokeRecord({ startup: 1, load: 0.5, 200: 1.2, 800: 4.8, 3200: 30 }), pl).verdict, 'REVIEW');
  const nr = D.timingFrom(smokeRecord({ startup: 1, load: 0.5, 200: 1.2, 800: 4.8, 3200: 19.2 }, { reproduces: [...Array(7).fill(true), false] }), pl);
  assert.equal(nr.verdict, 'REVIEW');
  assert.match(nr.reasons.join(), /did not reproduce/);
});

test('refusals before any load: closed gate, wrong ceiling', () => {
  assert.throws(() => D.verifyInputs('smoke', { 'kill-s': '3600' }, { gate: { HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED: false } }), /is closed/);
  assert.throws(() => D.verifyInputs('run', { 'kill-s': '14400' }, { gate: OPEN, checkSmoke: false }), /not the card's 21600/);
  assert.throws(() => D.verifyInputs('run', { 'kill-s': '21600' }, { gate: OPEN }), /smoke evidence/);
});

test('the CLI passes no test seams and no mutation, and with the committed closed gate it refuses before anything', () => {
  const src = readFileSync(join(ROOT, 'tests/hdd/hdd_d2trace.mjs'), 'utf8');
  assert.equal((src.match(/await run\(/g) ?? []).length, 1);
  assert.ok(src.includes('await run(a.stage, a.opts);'));
  assert.equal(/mutate/.test(src), false);
  const r = spawnSync(process.execPath, ['tests/hdd/hdd_d2trace.mjs', 'run', 'smoke', '--kill-s', '3600'], { cwd: ROOT, encoding: 'utf8' });
  assert.equal(r.status, 4);
  assert.match(r.stderr, /REFUSED: HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED is closed/);
  assert.equal(existsSync(join(ROOT, D.RUN_REL.smoke)), false);
  const u = spawnSync(process.execPath, ['tests/hdd/hdd_d2trace.mjs', 'run', 'match'], { cwd: ROOT, encoding: 'utf8' });
  assert.equal(u.status, 2);
  const gate = readFileSync(join(ROOT, D.GATE_REL), 'utf8');
  assert.ok(gate.includes('export const HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED = false;') && gate.includes('export const HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED = false;'));
});

// ------------------------------------------------------------------------------------------------------- after

test('AFTER: the four shipped search files are still byte-equal to HEAD', () => {
  assert.ok(serverUnchanged());
});

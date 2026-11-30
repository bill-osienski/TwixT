/**
 * Hard context-sensitivity probe: model-free JS tests (card 2026-11-30 probe, revision 1). Fake ONNX sessions only.
 *   node --test tests/hdd/test_hcs.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { mirrorBoardHWC, mirrorMoves } from '../../server/mirror_inference.js';
import { replay } from './hdd_verify.mjs';
import { checkItem } from './hcs_check.mjs';
import { scoreUnits, recordingSession, main, gateOpen, Refused } from './hcs_hard_score.mjs';
import { fakeInference, fakePins, localLogit, makeFakeSession } from './hcs_fake.mjs';

const f32 = Math.fround;
const meanF32 = (a, b) => f32(f32(f32(a) + f32(b)) / 2);

// The hand-built fixtures (also used by tests/test_hcs_probe.py): red (O) to move in P0, black (D) chooses A or B.
const P0a = [[18, 10], [5, 10], [2, 2], [6, 14]];
const RED = [[9, 12], [11, 13], [13, 12], [15, 13], [17, 12], [19, 13], [21, 12]];
const BLK = [[5, 3], [7, 3], [9, 3], [11, 3], [13, 3], [15, 3], [17, 3]];
const P0b = RED.flatMap((m, i) => [m, BLK[i]]);
const item = (id, stream, P0, A, B, x1, x2) => ({ id, stream, colour: 'black', P0, A, B, x1, x2,
  P1: [...P0, x1], P2: [...P0, x2] });
const OK = item('distant/ok', 'distant', P0a, [5, 12], [4, 14], [21, 20], [20, 4]);
const LINK = item('distant/link', 'distant', P0a, [5, 12], [4, 14], [20, 11], [20, 4]);
const CONN = item('distant/conn', 'distant', P0b, [3, 12], [2, 9], [23, 13], [23, 2]);
const SAME = item('same/0', 'same', P0a, [5, 12], [4, 14], [21, 20], [21, 20]);
const LOCAL = item('local/0', 'local', P0a, [5, 12], [4, 14], [6, 11], [3, 13]);
const ITEMS = [OK, SAME, LOCAL];

test('the product check accepts the clean pair and the controls, and rejects in-window link and connectivity changes', () => {
  for (const it of ITEMS) assert.equal(checkItem(it).ok, true, it.id);
  const l = checkItem(LINK), c = checkItem(CONN);
  assert.equal(l.legal && l.distance, true);
  assert.equal(l.window_identity, false);
  assert.equal(c.legal && c.distance, true);
  assert.equal(c.window_identity, false);
  assert.equal(c.ok, false);
});

test('the product check rejects wrong shapes: a distant pair within 14, a same control with x1 != x2, the wrong side', () => {
  assert.equal(checkItem({ ...OK, x2: [9, 4], P2: [...P0a, [9, 4]] }).ok, false);
  assert.equal(checkItem({ ...SAME, x2: [20, 4], P2: [...P0a, [20, 4]] }).ok, false);
  assert.equal(checkItem({ ...OK, colour: 'red' }).ok, false);
  assert.equal(checkItem({ ...LOCAL, x1: [20, 4], P1: [...P0a, [20, 4]] }).ok, false);
});

const getHWC = (h) => (ch, r, c) => h[r][c][ch];

test('scoreUnits: two runs per position; raw at A/B from the identity run, mirrored cells from the mirror run, product priors', async () => {
  const inf = fakeInference();
  const order = ITEMS.flatMap((it) => [[it.id, 'P1'], [it.id, 'P2']]);
  const { units, runs } = await scoreUnits(ITEMS, new Set(ITEMS.map((i) => i.id)), order, inf);
  assert.equal(runs, 2 * order.length);
  for (const u of units) {
    const it = ITEMS.find((i) => i.id === u.id);
    const s = replay(it[u.pos]);
    const h = s.toTensorHWC(), m = mirrorBoardHWC(h);
    const legal = s.legalMoves(), ml = mirrorMoves(legal);
    const id = legal.map(([r, c]) => f32(localLogit(getHWC(h), r, c)));
    const mi = ml.map(([r, c]) => f32(localLogit(getHWC(m), r, c)));
    const ja = legal.findIndex(([r, c]) => r === it.A[0] && c === it.A[1]);
    const jb = legal.findIndex(([r, c]) => r === it.B[0] && c === it.B[1]);
    assert.equal(u.rawA, id[ja]);
    assert.equal(u.rawB, id[jb]);
    assert.equal(u.refA, f32(localLogit(getHWC(m), it.A[0], 23 - it.A[1])));
    assert.equal(u.refB, mi[jb]);
    const sm = (z) => { const mx = Math.max(...z); const e = z.map((x) => Math.exp(x - mx)); const t = e.reduce((a, b) => a + b, 0); return e.map((x) => x / t); };
    const p = sm(id), q = sm(mi);
    assert.ok(Math.abs(u.pmA - meanF32(p[ja], q[ja])) < 1e-7);
    assert.ok(Math.abs(u.pmB - meanF32(p[jb], q[jb])) < 1e-7);
  }
  const g = (id, pos) => { const u = units.find((x) => x.id === id && x.pos === pos); return u.rawA - u.rawB; };
  assert.equal(g(OK.id, 'P2') - g(OK.id, 'P1'), 0);       // a window-identical distant pair: exactly fixed
  assert.equal(g(SAME.id, 'P2') - g(SAME.id, 'P1'), 0);
  assert.ok(Math.abs(g(LOCAL.id, 'P2') - g(LOCAL.id, 'P1')) > 1e-3);  // a local change moves the gap
});

test('a fake that uses distant information moves the distant gap (the premise check would fire)', async () => {
  const inf = fakeInference({ leak: 1 });
  const { units } = await scoreUnits([OK], new Set([OK.id]), [[OK.id, 'P1'], [OK.id, 'P2']], inf);
  const [u1, u2] = units;
  assert.ok(Math.abs((u2.rawA - u2.rawB) - (u1.rawA - u1.rawB)) > 1e-3);
});

test('recordingSession passes results through unchanged and records each run', async () => {
  const sink = [];
  const s = recordingSession(makeFakeSession(), sink);
  const board = { data: new Float32Array(30 * 576) };
  const rows = new BigInt64Array(576), cols = new BigInt64Array(576), mask = new Float32Array(576);
  rows[0] = 5n; cols[0] = 7n; mask[0] = 1;
  const r = await s.run({ board, move_rows: { data: rows }, move_cols: { data: cols }, move_mask: { data: mask } });
  assert.equal(sink.length, 1);
  assert.equal(sink[0][0], r.policy_logits.data[0]);
  assert.equal(r.value.data[0], Math.fround(0.123));
});

test('scoreUnits skips items that were not admitted and refuses an inadmissible A', async () => {
  const { units } = await scoreUnits(ITEMS, new Set([OK.id]), ITEMS.map((i) => [i.id, 'P1']), fakeInference());
  assert.deepEqual(units.map((u) => u.id), [OK.id]);
  const bad = { ...OK, id: 'bad', A: [18, 10] };          // occupied
  await assert.rejects(scoreUnits([bad], new Set(['bad']), [['bad', 'P1']], fakeInference()), /not a legal move/);
});

function tmpRoot(open) {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'hcs-root-'));
  fs.mkdirSync(path.join(d, 'scripts/GPU/alphazero'), { recursive: true });
  fs.writeFileSync(path.join(d, 'scripts/GPU/alphazero/hcs_authorization.py'),
    `HCS_FEASIBILITY_AUTHORIZED = False\nHCS_CONSTRUCT_AUTHORIZED = False\nHCS_SCORE_AUTHORIZED = ${open ? 'True' : 'False'}\n`);
  return d;
}

test('the committed gate is closed, and main refuses while it is', async () => {
  assert.equal(gateOpen(), false);
  const d = tmpRoot(false);
  await assert.rejects(main(['--items', 'x', '--admitted', 'x', '--order', 'x', '--model-dir', 'x', '--out', path.join(d, 'o.json')],
    { root: d, load: async () => fakeInference(), pins: fakePins }), Refused);
});

test('main with the gate open (temporary root) writes one record, create-only, and refuses a VOID admission', async () => {
  const d = tmpRoot(true);
  const w = (n, o) => { const f = path.join(d, n); fs.writeFileSync(f, JSON.stringify(o)); return f; };
  const items = w('items.json', { items: ITEMS });
  const adm = w('adm.json', { admitted: ITEMS.map((i) => i.id), void: [] });
  const order = w('order.json', { order: ITEMS.flatMap((it) => [[it.id, 'P1'], [it.id, 'P2']]) });
  const out = path.join(d, 'hard.json');
  const args = ['--items', items, '--admitted', adm, '--order', order, '--model-dir', d, '--out', out];
  const rec = await main(args, { root: d, load: async () => fakeInference(), pins: fakePins });
  assert.equal(rec.units.length, 6);
  assert.equal(JSON.parse(fs.readFileSync(out, 'utf8')).runs, 12);
  await assert.rejects(main(args, { root: d, load: async () => fakeInference(), pins: fakePins }), /exists/);
  const vadm = w('vadm.json', { admitted: [], void: ['x'] });
  await assert.rejects(main(['--items', items, '--admitted', vadm, '--order', order, '--model-dir', d, '--out', path.join(d, 'h2.json')],
    { root: d, load: async () => fakeInference(), pins: fakePins }), /VOID/);
});

/**
 * Hard one-move-loss check, §5 firing counter: tests on SYNTHETIC records only (built from the frozen build positions,
 * with decoy outcome fields). No benchmark game is read here; no model is loaded.
 *
 *   node --test tests/hdd/test_hdd_oneloss_count.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import * as C from './hdd_oneloss_count.mjs';
import { exhaustiveWins, keyOf, losesInOne } from './hdd_oneloss.mjs';
import { BUILD_REL, REPO_ROOT, committedInputs } from './hdd_oneloss_verify.mjs';
import { replay } from './hdd_verify.mjs';

const rd = (rel) => JSON.parse(readFileSync(join(REPO_ROOT, rel), 'utf8'));
const CONTROLS = rd(`${BUILD_REL}/controls.json`).items;
const TESTCASES = rd(`${BUILD_REL}/testcases.json`).items;
const FIX = new Map(committedInputs().items.map((it) => [it.id, it]));
const DECOY = 'DECOY_OUTCOME_SENTINEL';

/** A synthetic new-Hard record: the position's moves, then Hard's move m; every outcome field a decoy. */
function record(moves, m, overrides = {}) {
  const all = [...moves, m.split(',').map(Number)];
  const hard = replay(moves).toMove;
  const perMove = [];
  let s = replay(all.slice(0, 4));
  for (let p = 4; p < all.length; p++) {
    perMove.push({ ply: p, mover: s.toMove === hard ? 'hard' : 'teacher', move: all[p], value: DECOY, prob: DECOY, ms: DECOY });
    s = s.applyMove(all[p]);
  }
  return { schema: DECOY, stage: DECOY, slot: 0, version: 'new', model_id: C.NEW_HARD, hard_colour: hard, opening_index: 0,
    opening: all.slice(0, 4), moves: all, plies: all.length, result: DECOY, hard_score: 777777, termination: DECOY,
    tb_draw_flag_ply: DECOY, tb_draw_flag_ply_reflected: DECOY, wall_ms: 777777, per_move: perMove, ...overrides };
}

const ctl = (cls, i = 0) => CONTROLS.filter((c) => c.class === cls)[i];
const losingMove = (moves, avoid = new Set()) => {
  const s = replay(moves);
  return s.legalMoves().map(keyOf).find((k) => !avoid.has(k) && losesInOne(s, k));
};

/** The six synthetic games and the class of their final Hard move. */
function synthetic() {
  const reg = FIX.get('red/game 123/L1');
  const T = ctl('T');
  const U = ctl('U');
  const W = ctl('W');
  const Q = ctl('Q');
  const M = TESTCASES[0];
  return [
    ['regression c', record(reg.moves, '14,22'), 'replaceable'],
    ['T losing', record(T.moves, losingMove(T.moves, new Set(T.saving.map(keyOf)))), 'replaceable'],
    ['U any', record(U.moves, keyOf(replay(U.moves).legalMoves()[0])), 'UNDEFENDABLE'],
    ['W win', record(W.moves, keyOf(W.wins_hard[0])), 'kept'],
    ['Q any', record(Q.moves, keyOf(replay(Q.moves).legalMoves()[3])), 'kept'],
    ['mutual losing', record(M.moves, losingMove(M.moves, new Set(M.wins_hard.map(keyOf)))), 'replaceable'],
  ];
}

function writeAll(dir, recs) {
  mkdirSync(dir, { recursive: true });
  return recs.map((r, i) => {
    const p = join(dir, `slot_${String(i).padStart(4, '0')}_new_${r.hard_colour}.json`);
    writeFileSync(p, JSON.stringify(r));
    return p;
  });
}

test('project keeps only the approved fields; no decoy survives', () => {
  const [, r] = synthetic()[0];
  const p = C.project(r);
  assert.deepEqual(Object.keys(p).sort(), [...C.APPROVED].sort());
  assert.ok(p.per_move.every((m) => Object.keys(m).sort().join() === 'mover,ply'));
  assert.equal(JSON.stringify(p).includes(DECOY), false);
  assert.equal(JSON.stringify(p).includes('777777'), false);
});

test('classifyMove on known positions, the fast scan agreeing with the exhaustive scan', () => {
  const reg = FIX.get('red/game 123/L1');
  const T = ctl('T', 1);
  const cases = [
    [reg.moves, '14,22', 'replaceable'], [reg.moves, '14,21', 'kept'],
    [T.moves, keyOf(T.saving[0]), 'kept'],
    [T.moves, losingMove(T.moves, new Set(T.saving.map(keyOf))), 'replaceable'],
    [ctl('U', 1).moves, keyOf(replay(ctl('U', 1).moves).legalMoves()[5]), 'UNDEFENDABLE'],
    [ctl('W', 1).moves, keyOf(ctl('W', 1).wins_hard[0]), 'kept'],
    [ctl('Q', 1).moves, keyOf(replay(ctl('Q', 1).moves).legalMoves()[0]), 'kept'],
  ];
  for (const [moves, m, want] of cases) {
    const s = replay(moves);
    assert.equal(C.classifyMove(s, m), want, m);
    assert.equal(C.classifyMove(s, m, exhaustiveWins, C.exhaustiveFirstWin), want, m);
  }
});

test('synthetic records: the final move\'s class, every eligible move = the exhaustive classification, and the tally', () => {
  const syn = synthetic();
  const dir = mkdtempSync(join(tmpdir(), 'oneloss-count-'));
  const paths = writeAll(dir, syn.map((x) => x[1]));
  let expect = { eligible: 0, kept: 0, replaceable: 0, UNDEFENDABLE: 0, games_with_change: 0, games_with_undefendable: 0 };
  syn.forEach(([name, rec, last], i) => {
    const fast = C.classifyRecord(C.loadRecord(paths[i]));
    const ex = C.classifyRecord(C.loadRecord(paths[i]), exhaustiveWins);
    assert.equal(fast.at(-1).cls, last, name);
    assert.equal(fast.at(-1).ply, rec.moves.length - 1, name);
    assert.deepEqual(fast.map((x) => x.cls), ex.map((x) => x.cls), name);
    assert.ok(fast.every((x) => x.ply >= C.FROM_PLY), name);
    expect.eligible += fast.length;
    for (const x of fast) expect[x.cls] += 1;
    if (fast.some((x) => x.cls === 'replaceable')) expect.games_with_change += 1;
    if (fast.some((x) => x.cls === 'UNDEFENDABLE')) expect.games_with_undefendable += 1;
  });
  const out = C.countFiles(paths, 3);
  for (const [k, v] of Object.entries(expect)) assert.equal(out.total[k], v, k);
  assert.equal(out.total.games, 6);
  assert.equal(out.exhaustive_recheck.disagreements, 0);
  assert.equal(out.exhaustive_recheck.not_kept + out.exhaustive_recheck.kept, 6);
  const text = JSON.stringify(out);
  assert.equal(text.includes(DECOY), false);
  assert.equal(text.includes('777777'), false);
  assert.deepEqual(Object.keys(out).sort(), ['by_hard_colour', 'exhaustive_recheck', 'games_by_number_of_changes', 'total']);
  assert.deepEqual(Object.keys(out.total).sort(), ['UNDEFENDABLE', 'eligible', 'games', 'games_with_change', 'games_with_undefendable', 'kept', 'replaceable']);
});

test('refusals: a prev or foreign record, a wrong opening, a mover that is not the side to move, an illegal move', () => {
  const [, r] = synthetic()[0];
  const bad = [
    { ...r, version: 'prev' },
    { ...r, model_id: '78c16a31c3dba37f' },
    { ...r, opening: [[0, 1], ...r.opening.slice(1)] },
    { ...r, per_move: r.per_move.map((m, i) => (i === 30 ? { ...m, mover: m.mover === 'hard' ? 'teacher' : 'hard' } : m)) },
    { ...r, per_move: r.per_move.slice(1) },
  ];
  for (const b of bad) assert.throws(() => C.classifyRecord(C.project(b)), C.CountRefusal);
  const dup = { ...r, moves: [...r.moves.slice(0, -1), r.moves[10]] };
  assert.throws(() => C.classifyRecord(C.project(dup)), /illegal move|not the side to move/);
});

test('the archive must hold exactly 600 new-Hard files (a 599-file tree is refused; names only)', () => {
  const root = mkdtempSync(join(tmpdir(), 'oneloss-arch-'));
  const dir = join(root, C.GAMES_REL);
  mkdirSync(dir, { recursive: true });
  for (let i = 0; i < 599; i++) writeFileSync(join(dir, `slot_${String(i).padStart(4, '0')}_new_red.json`), '{}');
  writeFileSync(join(dir, 'slot_0000_prev_red.json'), '{}');
  assert.throws(() => C.archivePaths(root), /599 new-Hard files/);
  writeFileSync(join(dir, 'slot_0599_new_black.json'), '{}');
  assert.equal(C.archivePaths(root).length, 600);
});

/**
 * Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §2, §7
 * stage 2): the MODEL-FREE verification. No network, no Hard, no benchmark game.
 *
 *   node tests/hdd/hdd_oneloss_verify.mjs committed
 *       The rule on the committed measurement outputs (hard-defence-diag-measure/rows.jsonl: every shipped row's
 *       choice and rounds, and each position's shipped root priors from its M1 row), for all 192 fixtures x 8 seeds.
 *       Writes, create-only, hard-oneloss-build/regression.json (the 11 L1 misses and the rule's move at each) and
 *       hard-oneloss-build/committed.json (every (fixture, seed): recorded move, rule's move, step).
 *   node tests/hdd/hdd_oneloss_verify.mjs exhaustive <shard> <nshards> <out.jsonl>
 *       For its share of the 192 fixtures, 160 controls and 6 test cases, against the EXHAUSTIVE scan (every cell of
 *       the board placed and tested with the product's win check):
 *         - both colours' immediate-win sets at the root, fast scan = exhaustive;
 *         - Hard's safe set (every legal move, one-move-loss verdict), fast scan = exhaustive;
 *           and = A at L1 fixtures, = the exact saving set at T controls, = {} at U controls, = every legal move
 *           when the opponent has no immediate win (Q controls, L2 and L3 fixtures);
 *         - monotonicity: after every legal Hard move, the opponent's winning placements are a subset of those before;
 *         - at each fixture, for every seed's committed choice, the rule's decision with the exhaustive scan equals
 *           the decision with the fast scan.
 *   node tests/hdd/hdd_oneloss_verify.mjs merge <out.json> <shard.jsonl>...
 *       Merges the shards into one summary; exit 1 if any check failed or any position is missing.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { replay } from './hdd_verify.mjs';
import { OTHER, exhaustiveWins, fastWins, keyOf, oneMoveLossCheck, safeSet } from './hdd_oneloss.mjs';

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const EV = 'docs/superpowers/evidence';
export const BUILD_REL = `${EV}/hard-oneloss-build`;
export const FIXTURES_REL = `${EV}/hard-defence-diag-build/fixtures.json`;
export const ROWS_REL = `${EV}/hard-defence-diag-measure/rows.jsonl`;
export const SEEDS = 8;

const J = (v) => (typeof v === 'string' ? JSON.parse(v) : v);
const rd = (rel) => readFileSync(join(REPO_ROOT, rel), 'utf8');
const sortKeys = (ks) => ks.slice().sort((a, b) => {
  const [ra, ca] = a.split(',').map(Number);
  const [rb, cb] = b.split(',').map(Number);
  return ra - rb || ca - cb;
});
const same = (a, b) => JSON.stringify(sortKeys(a)) === JSON.stringify(sortKeys(b));

/** The committed inputs: fixtures by id, shipped rows by `${id}/${seed}`, M1 (root priors) rows by id. */
export function committedInputs() {
  const fixtures = JSON.parse(rd(FIXTURES_REL));
  const rows = rd(ROWS_REL).split('\n').filter(Boolean).map(JSON.parse);
  const shipped = new Map();
  const m1 = new Map();
  for (const r of rows) {
    if (r.kind === 'SEARCH' && r.arm === 'shipped') shipped.set(`${r.id}/${r.seed}`, r);
    if (r.kind === 'M1') m1.set(r.id, r);
  }
  return { items: fixtures.items, shipped, m1 };
}

/** The shipped root priors of a fixture, from its committed M1 row (`shipped`, over `legal`). */
export function committedPriors(m1row) {
  const legal = J(m1row.legal);
  const p = J(m1row.shipped);
  return new Map(legal.map((m, i) => [keyOf(m), p[i]]));
}

/** The rule on every committed (fixture, seed). */
export function committedDecisions({ items, shipped, m1 }) {
  const out = [];
  for (const it of items) {
    const state = replay(it.moves);
    const priors = committedPriors(m1.get(it.id));
    for (let s = 0; s < SEEDS; s++) {
      const r = shipped.get(`${it.id}/${s}`);
      if (!r) throw new Error(`${it.id} seed ${s}: no committed shipped row`);
      const d = oneMoveLossCheck({ state, choice: r.choice, rounds: J(r.rounds), priors });
      out.push({ id: it.id, class: it.class, seed: s, recorded: keyOf(r.choice), move: d.move, step: d.step, fired: d.fired,
        scanned: d.scanned, in_A: it.A.some((a) => keyOf(a) === d.move) });
    }
  }
  return out;
}

function writeOnce(rel, obj) {
  writeFileSync(join(REPO_ROOT, rel), `${JSON.stringify(obj, null, 1)}\n`, { flag: 'wx' });
}

function cmdCommitted() {
  const inp = committedInputs();
  const dec = committedDecisions(inp);
  const fired = dec.filter((d) => d.fired);
  const ids = [...new Set(fired.map((d) => d.id))];
  const regression = ids.map((id) => {
    const ds = dec.filter((d) => d.id === id);
    const it = inp.items.find((x) => x.id === id);
    const d0 = ds[0];
    const seedInvariant = ds.every((d) => d.recorded === d0.recorded && d.move === d0.move && d.step === d0.step);
    return { id, ply: it.ply, colour: it.colour, A: it.A.map(keyOf), c: d0.recorded, move: d0.move, step: d0.step,
      scanned: d0.scanned, in_A: d0.in_A, seed_invariant: seedInvariant, fired_seeds: ds.filter((d) => d.fired).length };
  });
  writeOnce(`${BUILD_REL}/regression.json`, { schema: 'hard-oneloss-regression/1',
    source: { fixtures: FIXTURES_REL, rows: ROWS_REL, priors: 'each fixture\'s committed M1 row (shipped)' },
    note: 'the rule on the committed outputs; the live run re-derives each from a byte-reproducing search with the root priors it captures',
    items: regression });
  const steps = {};
  for (const d of dec) steps[d.step] = (steps[d.step] ?? 0) + 1;
  const kept = dec.filter((d) => !d.fired);
  writeOnce(`${BUILD_REL}/committed.json`, { schema: 'hard-oneloss-committed/1', fixtures: inp.items.length, seeds: SEEDS,
    decisions: dec.length, steps, fired_positions: ids.length, fired_decisions: fired.length,
    kept_recorded_move: kept.filter((d) => d.move === d.recorded).length, kept_total: kept.length, rows: dec });
  console.log(JSON.stringify({ decisions: dec.length, steps, fired_positions: ids.length }, null, 1));
  return 0;
}

// ------------------------------------------------------------------------------------------------- exhaustive

/** Every position the build verifies: fixtures, controls and the REPLACED_WIN test cases. */
export function allPositions() {
  const { items, shipped, m1 } = committedInputs();
  const controls = JSON.parse(rd(`${BUILD_REL}/controls.json`)).items;
  const tcs = JSON.parse(rd(`${BUILD_REL}/testcases.json`)).items;
  return [
    ...items.map((it) => ({ set: 'fixture', id: it.id, class: it.class, moves: it.moves, A: it.A.map(keyOf),
      choices: Array.from({ length: SEEDS }, (_, s) => shipped.get(`${it.id}/${s}`)), priors: m1.get(it.id) })),
    ...controls.map((c) => ({ set: 'control', id: c.id, class: c.class, moves: c.moves, saving: (c.saving ?? []).map(keyOf),
      wins_hard: c.wins_hard.map(keyOf), wins_opp: c.wins_opp.map(keyOf) })),
    ...tcs.map((c) => ({ set: 'testcase', id: c.id, class: 'MUTUAL', moves: c.moves, wins_hard: c.wins_hard.map(keyOf),
      wins_opp: c.wins_opp.map(keyOf) })),
  ];
}

export function verifyPosition(p) {
  const t0 = performance.now();
  const s = replay(p.moves);
  const hard = s.toMove;
  const opp = OTHER[hard];
  const fails = [];
  const wh = { fast: fastWins(s, hard), ex: exhaustiveWins(s, hard) };
  const wo = { fast: fastWins(s, opp), ex: exhaustiveWins(s, opp) };
  if (!same(wh.fast, wh.ex)) fails.push('Hard immediate wins: fast != exhaustive');
  if (!same(wo.fast, wo.ex)) fails.push('opponent immediate wins: fast != exhaustive');
  if (p.wins_hard && !same(p.wins_hard, wh.ex)) fails.push('Hard immediate wins != the Python label');
  if (p.wins_opp && !same(p.wins_opp, wo.ex)) fails.push('opponent immediate wins != the Python label');
  const safeFast = safeSet(s, fastWins);
  const safeEx = safeSet(s, exhaustiveWins);
  if (!same(safeFast, safeEx)) fails.push('safe set: fast != exhaustive');
  const legal = s.legalMoves().map(keyOf);
  if (p.set === 'fixture' && p.class === 'L1' && !same(safeEx, p.A)) fails.push('L1: safe set != A');
  if (p.set === 'control' && p.class === 'T' && !same(safeEx, p.saving)) fails.push('T: safe set != the saving set');
  if (p.set === 'control' && p.class === 'U' && safeEx.length !== 0) fails.push('U: a safe move exists');
  if (wo.ex.length === 0 && !same(safeEx, legal)) fails.push('no opponent threat, yet some move loses at once');
  // monotonicity: a Hard placement never adds an opponent winning placement
  const before = new Set(wo.fast);
  let monoChecked = 0;
  for (const m of s.legalMoves()) {
    const a = s.applyMove(m);
    if (a.isTerminal()) continue;
    monoChecked += 1;
    for (const k of fastWins(a, opp)) if (!before.has(k)) fails.push(`monotonicity: ${keyOf(m)} adds opponent win ${k}`);
  }
  // the rule's decision, fast scan = exhaustive scan, on every committed seed's choice
  const decisions = [];
  if (p.set === 'fixture') {
    const priors = committedPriors(p.priors);
    for (const r of p.choices) {
      const f = oneMoveLossCheck({ state: s, choice: r.choice, rounds: J(r.rounds), priors, scan: fastWins });
      const e = oneMoveLossCheck({ state: s, choice: r.choice, rounds: J(r.rounds), priors, scan: exhaustiveWins });
      if (JSON.stringify(f) !== JSON.stringify(e)) fails.push(`seed ${r.seed}: rule decision fast != exhaustive`);
      decisions.push({ seed: r.seed, step: e.step, move: e.move });
    }
  }
  return { set: p.set, id: p.id, class: p.class, legal: legal.length, wins_hard: wh.ex.length, wins_opp: wo.ex.length,
    safe: safeEx.length, mono_moves: monoChecked, decisions, ok: fails.length === 0, failures: fails.slice(0, 5),
    seconds: Math.round((performance.now() - t0) / 100) / 10 };
}

function cmdExhaustive(shard, nshards, out) {
  const pos = allPositions().filter((_, i) => i % nshards === shard);
  const lines = [];
  for (const p of pos) lines.push(JSON.stringify(verifyPosition(p)));
  writeFileSync(out, `${lines.join('\n')}\n`, { flag: 'wx' });
  return 0;
}

function cmdMerge(out, files) {
  const rows = files.flatMap((f) => readFileSync(f, 'utf8').split('\n').filter(Boolean).map(JSON.parse));
  const want = allPositions().map((p) => p.id);
  const have = new Set(rows.map((r) => r.id));
  const missing = want.filter((id) => !have.has(id));
  const bad = rows.filter((r) => !r.ok);
  const by = {};
  for (const r of rows) {
    const k = `${r.set}/${r.class}`;
    by[k] ??= { positions: 0, legal_moves_checked: 0, monotonic_moves: 0, rule_decisions: 0, failures: 0 };
    by[k].positions += 1;
    by[k].legal_moves_checked += r.legal;
    by[k].monotonic_moves += r.mono_moves;
    by[k].rule_decisions += r.decisions.length;
    by[k].failures += r.ok ? 0 : 1;
  }
  const summary = { schema: 'hard-oneloss-exhaustive/1', positions: rows.length, expected: want.length, missing,
    failures: bad.map((r) => ({ id: r.id, failures: r.failures })), by_set_class: by,
    status: missing.length === 0 && bad.length === 0 && rows.length === want.length ? 'PASS' : 'FAIL', rows };
  writeFileSync(out, `${JSON.stringify(summary, null, 1)}\n`, { flag: 'wx' });
  console.log(JSON.stringify({ status: summary.status, positions: rows.length, missing: missing.length, failures: bad.length, by_set_class: by }, null, 1));
  return summary.status === 'PASS' ? 0 : 1;
}

function main() {
  const [cmd, ...a] = process.argv.slice(2);
  if (cmd === 'committed' && a.length === 0) return cmdCommitted();
  if (cmd === 'exhaustive' && a.length === 3) return cmdExhaustive(Number(a[0]), Number(a[1]), a[2]);
  if (cmd === 'merge' && a.length >= 2) return cmdMerge(a[0], a.slice(1));
  console.error('usage: hdd_oneloss_verify.mjs committed | exhaustive <shard> <nshards> <out.jsonl> | merge <out.json> <shard.jsonl>...');
  return 2;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) process.exitCode = main();

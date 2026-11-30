/**
 * Hard one-move-loss check, LIVE-RUN DRIVER (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md,
 * revision 0, §2-§4, §7 stage 3). BUILT ONLY: it runs only through its wrapper, behind its gate
 * (tests/hdd/hard_oneloss_authorization.mjs, CLOSED), after the user's approval of the live run.
 *
 * Before any weights load, it verifies (and refuses, exit 4, on any miss):
 *   - the gate is open and --kill-s is the card's 1,800 s;
 *   - the card (revision 0) and the analyser by sha256;
 *   - the fixtures, the committed measurement rows and the frozen build evidence (controls, regression, committed
 *     decisions, exhaustive verification) by sha256, each committed and unchanged at HEAD;
 *   - the regression is the 11 committed L1 misses and the controls are 160 (Q 48, T 64, W 24, U 24), each replaying;
 *   - the deployed Hard pin and onnxruntime-node 1.23.2 (the measurement driver's verifyHardPin).
 * Then it loads the model as the product does (AlphaZeroInference + assertSessionContract, in MirrorAveragingInference)
 * and, at seed pair 0, for the 11 regressions then the 160 controls:
 *   - runs the shipped 200-simulation search on a dedicated RootSequentialHalvingMCTS and the test-only check on its
 *     result, with the ROOT PRIORS CAPTURED FROM THE SEARCH'S OWN ROOT (tests/hdd/hdd_oneloss.mjs searchWithCheck);
 *     VOID if the check changes the search fingerprint or the evaluation count;
 *   - for a regression, VOID unless the search reproduces its committed row (choice, root visit map, round
 *     survivors) byte for byte;
 *   - times the check alone CHECK_REPEATS more times on the same inputs (each repeat must give the same result).
 * Determinism: 8 positions (by sha256) re-run on a freshly loaded session, byte-equal apart from timings, or VOID.
 * No game is played; no benchmark game is read.
 *
 *   node tests/hdd/hdd_oneloss_driver.mjs run --kill-s 1800
 *   node tests/hdd/hdd_oneloss_driver.mjs plan          the model-free plan (stdout)
 * Exit (process.exitCode; never process.exit): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED, 1 crash.
 */
import { spawnSync } from 'node:child_process';
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { replay } from './hdd_verify.mjs';
import { HARD, MeasureRefusal, MeasureVoid, PINS as DIAG_PINS, finiteGuard, loadBase, seedPair, sha256,
  verifyHardPin } from './hdd_measure.mjs';
import { reproKey } from './hdd_d2trace.mjs';
import { keyOf, oneMoveLossCheck, searchWithCheck, unkey } from './hdd_oneloss.mjs';

export { MeasureRefusal, MeasureVoid };

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const CARD_REL = 'docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md';
export const CARD_SHA256 = '99c32f0d45d6c2465f8944f0cea82ac1d81d97542904bb4164cb888f4e96020c';
export const ANALYSER_REL = 'scripts/GPU/alphazero/hdd_oneloss_analyse.py';
export const ANALYSER_SHA256 = '8ab518f6e4f49551e12e4180a44a03fc945d693b48853dfd8619eef4e2888fbb';
export const GATE_REL = 'tests/hdd/hard_oneloss_authorization.mjs';
export const GATE = 'HARD_ONELOSS_RUN_AUTHORIZED';

const B = 'docs/superpowers/evidence/hard-oneloss-build';
/** Every frozen input, by sha256. */
export const PINS = Object.freeze({
  fixtures: DIAG_PINS.fixtures,
  measure_rows: ['docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl', '8ea97b8096bfb6d3da765d45d991401f521a99a377bf939c28c20435751b225f'],
  controls: [`${B}/controls.json`, '114dadb16b7c7c82cd0d6ce43789d6707a20baf15ac29e54339f82390f2226b5'],
  regression: [`${B}/regression.json`, '86b0f03a5107707e37c0b7ee65d6dc5d43e8956e2393ca62695cb721ae104880'],
  committed: [`${B}/committed.json`, '0a246cd49b47381a9d87f2e0423236a461acd38bac3c51f2b350a4cf9fbe1def'],
  exhaustive: [`${B}/checks/exhaustive.json`, 'b7bee6067c5adf35f8f185681edae5e598fc16425923a8fac6bc134cac842ad8'],
});

export const NS = 'hard-one-move-loss/20261130';
export const SEED = 0;
export const N_SIMS = 200;
export const N_REGRESSION = 11;
export const CONTROL_COUNTS = Object.freeze({ Q: 48, T: 64, W: 24, U: 24 });
export const N_DET = 8;
export const CHECK_REPEATS = 20;
export const KILL_S = 1800;
export const RUN_REL = 'docs/superpowers/evidence/hard-oneloss';
export const OUTER_REL = `${RUN_REL}-run`;

const git = (root, ...args) => spawnSync('git', args, { cwd: root, encoding: 'utf8' });

// -------------------------------------------------------------------------------------------- the plan (model-free)

/** The first n items by sha256(`${NS}/<tag>/<name>`): a fixed draw that reads no result. */
export function pick(names, tag, n) {
  return names.map((x) => [sha256(`${NS}/${tag}/${x}`), x]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).slice(0, n).map((x) => x[1]);
}

/** The 171 positions: the 11 regressions (fixture order of regression.json), then the 160 controls. */
export function positions(regression, fixtures, controls) {
  const recs = new Map(fixtures.items.map((it) => [it.id, it]));
  const reg = regression.items.map((x) => {
    const rec = recs.get(x.id);
    if (!rec) throw new MeasureRefusal(`${x.id} is not a fixture`);
    return { set: 'regression', id: x.id, class: rec.class, colour: rec.colour, ply: rec.ply, moves: rec.moves,
      expected: { c: x.c, move: x.move, step: x.step }, A: rec.A.map(keyOf) };
  });
  const ctl = controls.items.map((c) => ({ set: 'control', id: c.id, class: c.class, colour: c.colour, ply: c.ply, moves: c.moves }));
  return [...reg, ...ctl];
}

export function plan(pos) {
  return { positions: pos.length, regression: pos.filter((p) => p.set === 'regression').length,
    controls: pos.filter((p) => p.set === 'control').length, seed: SEED, seeds: seedPair(SEED), n_sims: N_SIMS,
    check_repeats: CHECK_REPEATS, determinism: pick(pos.map((p) => p.id), 'determinism', N_DET) };
}

// ------------------------------------------------------------------------------------------ verification (no model)

const readPinned = (root, rel, want) => {
  if (git(root, 'ls-files', '--error-unmatch', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} is not committed`);
  if (git(root, 'diff', '--quiet', 'HEAD', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} differs from HEAD`);
  const b = readFileSync(join(root, rel));
  if (sha256(b) !== want) throw new MeasureRefusal(`${rel} sha256 ${sha256(b)}, pinned ${want}`);
  return b;
};

/** The committed measurement's shipped seed-0 row of each regression position. */
export function committedRows(rowsText, ids) {
  const want = new Set(ids);
  const out = new Map();
  for (const line of rowsText.split('\n')) {
    if (!line.trim()) continue;
    const r = JSON.parse(line);
    if (r.kind === 'SEARCH' && r.arm === 'shipped' && r.seed === SEED && want.has(r.id)) out.set(r.id, r);
  }
  return out;
}

export function verifyInputs(opts, { gate, root = REPO_ROOT } = {}) {
  if (!gate || gate[GATE] !== true) throw new MeasureRefusal(`${GATE} is closed`);
  if (Number(opts['kill-s']) !== KILL_S) throw new MeasureRefusal(`--kill-s ${opts['kill-s']} is not the card's ${KILL_S}`);
  if (sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new MeasureRefusal(`${CARD_REL} is not revision 0 (sha256 ${CARD_SHA256})`);
  if (sha256(readFileSync(join(root, ANALYSER_REL))) !== ANALYSER_SHA256) throw new MeasureRefusal(`${ANALYSER_REL} is not the built analyser`);
  const b = {};
  for (const [name, [rel, want]] of Object.entries(PINS)) b[name] = readPinned(root, rel, want);
  const regression = JSON.parse(b.regression.toString('utf8'));
  const controls = JSON.parse(b.controls.toString('utf8'));
  const exhaustive = JSON.parse(b.exhaustive.toString('utf8'));
  if (exhaustive.status !== 'PASS') throw new MeasureRefusal('the exhaustive verification did not pass');
  if (regression.items?.length !== N_REGRESSION) throw new MeasureRefusal(`the regression is not ${N_REGRESSION} positions`);
  for (const [cls, n] of Object.entries(CONTROL_COUNTS)) {
    if (controls.items.filter((c) => c.class === cls).length !== n) throw new MeasureRefusal(`the controls do not hold ${n} ${cls}`);
  }
  const pos = positions(regression, JSON.parse(b.fixtures.toString('utf8')), controls);
  if (new Set(pos.map((p) => p.id)).size !== pos.length) throw new MeasureRefusal('a position repeats');
  for (const p of pos) {
    let s;
    try {
      s = replay(p.moves);
    } catch (e) {
      throw new MeasureRefusal(`${p.id}: ${e.message}`);
    }
    if (s.ply !== p.ply || s.toMove !== p.colour) throw new MeasureRefusal(`${p.id} does not replay to its ply and side`);
  }
  const committed = committedRows(b.measure_rows.toString('utf8'), pos.filter((p) => p.set === 'regression').map((p) => p.id));
  if (committed.size !== N_REGRESSION) throw new MeasureRefusal('a regression has no committed seed-0 row');
  const head = git(root, 'rev-parse', 'HEAD').stdout.trim();
  if (!/^[0-9a-f]{40}$/.test(head)) throw new MeasureRefusal('no HEAD');
  return { positions: pos, plan: plan(pos), committed, head };
}

// ---------------------------------------------------------------------------------------------------- the rows

/** The measurement's row format for the reproduction comparison. */
export function searchFields(r) {
  const visits = {};
  let total = 0;
  for (const [k, n] of r.visitCounts) {
    total += n;
    if (n > 0) visits[k] = n;
  }
  return { choice: unkey(r.choice), visits, rounds: r.rounds.map((rd) => rd.map(unkey)), total };
}

/** One position: the search, the check on its result, the check's timing repeats. */
export async function oneRow(inference, p) {
  const seeds = seedPair(SEED);
  const state = replay(p.moves);
  const r = await searchWithCheck({ inference, gameState: state, nSims: N_SIMS, searchSeed: seeds.search });
  if (!r.selfcheck.ok) throw new MeasureVoid('selfcheck', `${p.id}: ${r.selfcheck.failures.join('; ')}`);
  const f = searchFields(r);
  if (f.total !== N_SIMS) throw new MeasureVoid('search', `${p.id}: ${f.total} root visits`);
  const repeats = [];
  const want = JSON.stringify(r.check);
  for (let i = 0; i < CHECK_REPEATS; i++) {
    const t = performance.now();
    const again = oneMoveLossCheck({ state, choice: r.choice, rounds: r.rounds, priors: r.priors });
    repeats.push((performance.now() - t) / 1000);
    if (JSON.stringify(again) !== want) throw new MeasureVoid('check', `${p.id}: a timing repeat gave a different result`);
  }
  const priors = r.check.fired || r.check.step === 'UNDEFENDABLE'
    ? Object.fromEntries([...r.priors].sort((a, b) => (a[0] < b[0] ? -1 : 1))) : undefined;
  return {
    kind: 'ONELOSS', set: p.set, id: p.id, class: p.class, colour: p.colour, ply: p.ply, seed: SEED, seeds,
    choice: f.choice, visits: f.visits, rounds: f.rounds, evaluations: r.evaluations,
    check: r.check, ...(priors ? { priors } : {}),
    search_seconds: r.searchSeconds, check_seconds: [r.checkSeconds, ...repeats],
  };
}

const stable = (row) => JSON.stringify({ ...row, search_seconds: undefined, check_seconds: undefined });

async function context(model, loader) {
  const base = await loader(model);
  const mirror = new MirrorAveragingInference(base);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== N_SIMS || policy.search !== 'protocol') throw new MeasureRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  return { inference: finiteGuard(mirror), policy };
}

const peakRssKb = () => process.resourceUsage().maxRSS;

/**
 * The live run. `deps` exists for the build tests only (gate, fake loader, output directory, a subset, injected
 * committed rows); main() never passes it.
 */
export async function run(opts, deps = {}) {
  const t0 = performance.now();
  const gate = deps.gate ?? (await import('./hard_oneloss_authorization.mjs'));
  const v = deps.verified ?? verifyInputs(opts, { gate });
  const committed = deps.committed ?? v.committed;
  const model = await (deps.verifyHardPin ?? verifyHardPin)();
  const loader = deps.loadBase ?? loadBase;
  const out = deps.outDir ?? join(REPO_ROOT, RUN_REL);
  if (existsSync(out)) throw new MeasureRefusal(`${out} exists (one-shot)`);
  const pos = deps.limit ? v.positions.slice(0, deps.limit) : v.positions;
  const det = (deps.determinism ?? v.plan.determinism).filter((id) => pos.some((p) => p.id === id));

  const tl = performance.now();
  const ctx = await context(model, loader);
  const loadSeconds = (performance.now() - tl) / 1000;
  const startupSeconds = (performance.now() - t0) / 1000;
  mkdirSync(out, { recursive: false });
  const started = new Date().toISOString();
  const progress = openSync(join(out, 'progress.jsonl'), 'wx');
  const tick = (o) => writeSync(progress, `${JSON.stringify({ t: new Date().toISOString(), ...o })}\n`);
  const base = { schema: 'hard-oneloss-run/1', written_by: 'script', stage: 'run', started, card_sha256: CARD_SHA256,
    kill_s: KILL_S, head: v.head, pid: process.pid, runtime: { node: process.version, onnxruntime_node: model.ort } };

  const rowsFd = openSync(join(out, 'rows.jsonl'), 'wx');
  const kept = new Map();
  let reproduced = 0;
  let n = 0;
  try {
    for (const p of pos) {
      const row = await oneRow(ctx.inference, p);
      if (p.set === 'regression') {
        const c = committed.get(p.id);
        if (c === undefined || reproKey(c) !== reproKey(row)) throw new MeasureVoid('regression-reproduction', `${p.id} does not reproduce its committed row`);
        row.reproduces = true;
        row.expected = p.expected;
        reproduced += 1;
      }
      writeSync(rowsFd, `${JSON.stringify(row)}\n`);
      if (det.includes(p.id)) kept.set(p.id, stable(row));
      n += 1;
      tick({ done: n, of: pos.length, seconds: row.search_seconds });
    }
  } finally {
    fsyncSync(rowsFd);
    closeSync(rowsFd);
  }

  // Determinism: a freshly loaded session, the same positions, byte-equal apart from timings.
  const td = performance.now();
  const ctx2 = await context(model, deps.loadBaseRepeat ?? loader);
  const mismatches = [];
  for (const id of det) {
    const p = pos.find((x) => x.id === id);
    const row = await oneRow(ctx2.inference, p);
    if (p.set === 'regression') {
      row.reproduces = true;
      row.expected = p.expected;
    }
    if (kept.get(id) !== stable(row)) mismatches.push(id);
  }
  const determinism = { schema: 'hard-oneloss-determinism/1', positions: det, rows_compared: det.length, mismatches,
    status: mismatches.length === 0 && det.length > 0 ? 'PASS' : 'FAIL', seconds: (performance.now() - td) / 1000 };
  writeFileSync(join(out, 'determinism.json'), `${JSON.stringify(determinism, null, 1)}\n`, { flag: 'wx' });
  tick({ determinism_rows: det.length });
  closeSync(progress);
  const pass = determinism.status === 'PASS';
  const record = { ...base, status: pass ? 'COMPLETED' : 'VOID', ended: new Date().toISOString(),
    ...(pass ? {} : { void: { step: 'determinism', detail: `${mismatches.length} of ${det.length} repeated rows differ` } }),
    positions: pos.length, rows: n, rows_sha256: sha256(readFileSync(join(out, 'rows.jsonl'))), regression_reproduced: reproduced,
    determinism_positions: det, peak_rss_kb: peakRssKb(), startup_seconds: startupSeconds, load_seconds: loadSeconds,
    total_seconds: (performance.now() - t0) / 1000,
    hard: { model_id: model.manifest.model_id, manifest: HARD.manifest, onnx_sha256: HARD.onnx_sha256, data_sha256: HARD.data_sha256,
      inference: 'MirrorAveragingInference(AlphaZeroInference)', search: 'dedicated RootSequentialHalvingMCTS (cPuct 1.5, 200), then the test-only check' },
    seed: SEED, seeds: seedPair(SEED), seed_namespace: 'hard-defence-diag/measure/20261127', namespace: NS };
  writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
  if (!pass) throw new MeasureVoid('determinism', record.void.detail);
  return record;
}

// ------------------------------------------------------------------------------------------------------------- CLI

function modelFreePositions() {
  const rd = (rel) => JSON.parse(readFileSync(join(REPO_ROOT, rel), 'utf8'));
  return positions(rd(PINS.regression[0]), rd(PINS.fixtures[0]), rd(PINS.controls[0]));
}

async function main() {
  const argv = process.argv.slice(2);
  if (argv[0] === 'plan' && argv.length === 1) {
    console.log(JSON.stringify(plan(modelFreePositions()), null, 1));
    return 0;
  }
  if (argv.length !== 3 || argv[0] !== 'run' || argv[1] !== '--kill-s') {
    console.error('usage: node tests/hdd/hdd_oneloss_driver.mjs run --kill-s 1800 | plan');
    return 2;
  }
  try {
    await run({ 'kill-s': argv[2] });
    return 0;
  } catch (err) {
    if (err instanceof MeasureRefusal) {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const out = join(REPO_ROOT, RUN_REL);
    const step = err instanceof MeasureVoid ? err.step : 'crashed';
    console.error(err instanceof MeasureVoid ? `VOID at ${err.step}: ${err.message}` : (err?.stack ?? String(err)));
    if (existsSync(out) && !existsSync(join(out, 'record.json'))) {
      writeFileSync(join(out, 'record.json'), `${JSON.stringify({ schema: 'hard-oneloss-run/1', written_by: 'script', status: 'VOID', stage: 'run', void: { step, detail: err?.message ?? String(err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return err instanceof MeasureVoid ? 3 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => {
    process.exitCode = code;
  });
}

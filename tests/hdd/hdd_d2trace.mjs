/**
 * Hard defence D2 trace, DRIVER (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1, §3-§4,
 * §7-§8). BUILT ONLY: each stage runs only through its wrapper, behind its gate
 * (tests/hdd/hard_defence_d2trace_authorization.mjs, both CLOSED), after the user's approval.
 *
 * Before any weights load, it verifies (and refuses, exit 4, on any miss):
 *   - the stage's gate is open and --kill-s is the card's;
 *   - the card (revision 1) and the §5 analyser by sha256;
 *   - the fixtures, certificates, the frozen selection (select.py, selection.json) and the committed measurement rows
 *     by sha256, each committed and unchanged at HEAD; the selection's recorded source hashes are those files';
 *   - the selection is 44 ELIM positions and 12 controls, each a fixture, each replaying to its stored position;
 *   - every position has its 8 committed shipped rows, and every non-acceptable round-1 candidate in them carries a
 *     certificate (card §3);
 *   - the deployed Hard pin and onnxruntime-node 1.23.2 (the measurement driver's verifyHardPin);
 *   - for the run: the smoke evidence is committed and unchanged, and its timing re-derives as LAUNCH_OK.
 * Only then does it load the model as the product does (AlphaZeroInference + assertSessionContract, wrapped in
 * MirrorAveragingInference) and trace (tests/hdd/hdd_d2trace_tracer.mjs: a dedicated RootSequentialHalvingMCTS):
 *   - T200: 56 positions x 8 seed pairs. Every search's self-checks must pass and its choice, root visit map and round
 *     survivors must equal the committed row byte for byte; the FIRST failure is VOID and nothing more runs;
 *   - then T800 and T3200 on the same positions and seeds;
 *   - determinism: 4 (position, seed) pairs re-run at 800 and 3,200 on a freshly loaded session, byte-equal
 *     (seconds excluded) or VOID.
 * The smoke traces 4 positions x seeds 0-1 x three budgets and writes TIMING ONLY plus reproduction and self-check
 * booleans and peak RSS: no move, visit count, q, prior, score or certificate finding leaves the process.
 *
 *   node tests/hdd/hdd_d2trace.mjs run <smoke|run> --kill-s <s>
 *   node tests/hdd/hdd_d2trace.mjs timing        the smoke's timing verdict, from its committed record (stdout)
 *   node tests/hdd/hdd_d2trace.mjs plan          the model-free plan (stdout)
 * Exit (process.exitCode; never process.exit): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED, 1 crash.
 */
import { spawnSync } from 'node:child_process';
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';

import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { replay } from './hdd_verify.mjs';
import { HARD, MeasureRefusal, MeasureVoid, PINS as DIAG_PINS, finiteGuard, loadBase, replayProblems, seedPair, sha256,
  verifyHardPin } from './hdd_measure.mjs';
import { key, tracedSearch } from './hdd_d2trace_tracer.mjs';

export { MeasureRefusal, MeasureVoid };

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const CARD_REL = 'docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md';
export const CARD_SHA256 = '52583dc00b132c84ab000b399e37fe6a297e03b3b011b661126b18379d574e12';
export const ANALYSER_REL = 'scripts/GPU/alphazero/hdd_d2trace_analyse.py';
export const ANALYSER_SHA256 = 'b143412c36b076d65760e058e3ebdbacdff5dc5c3099c465d356c0cd8cdbe458';
export const GATE_REL = 'tests/hdd/hard_defence_d2trace_authorization.mjs';
export const GATES = Object.freeze({ smoke: 'HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED', run: 'HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED' });

const SEL = 'docs/superpowers/evidence/hard-defence-d2trace-build';
/** Every frozen input, by sha256. */
export const PINS = Object.freeze({
  fixtures: DIAG_PINS.fixtures,
  certificates: DIAG_PINS.certificates,
  selection: [`${SEL}/selection.json`, '85710b4e5eed7f2a5e21ff10c9aad468eb2f106204544a302a5dbec2971b682a'],
  select_py: [`${SEL}/select.py`, 'b37d121ab3353cbe87b2f9a711730beff5085c50166f150942749161bcd1f75c'],
  measure_rows: ['docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl', '8ea97b8096bfb6d3da765d45d991401f521a99a377bf939c28c20435751b225f'],
});

export const NS = 'hard-defence-d2trace/20261129';
export const BUDGETS = Object.freeze([200, 800, 3200]);
export const SEEDS = 8;
export const N_ELIM = 44;
export const N_CONTROLS = 12;
export const N_SMOKE = 4;
export const SMOKE_SEEDS = Object.freeze([0, 1]);
export const N_DET = 4;
export const DET_BUDGETS = Object.freeze([800, 3200]);
export const LAUNCH_FACTOR = 1.5;
export const KILL_S = Object.freeze({ smoke: 3600, run: 21600 });
export const RUN_REL = Object.freeze({
  smoke: 'docs/superpowers/evidence/hard-defence-d2trace-smoke',
  run: 'docs/superpowers/evidence/hard-defence-d2trace',
});
export const OUTER_REL = Object.freeze({ smoke: `${RUN_REL.smoke}-run`, run: `${RUN_REL.run}-run` });
export const TIMING_REL = `${RUN_REL.smoke}/timing.json`;
/** Keys a smoke record may hold anywhere (timing, booleans and memory only). */
export const SMOKE_KEYS = Object.freeze(['schema', 'written_by', 'status', 'stage', 'started', 'ended', 'positions', 'ids',
  'seeds_used', 'budgets', 'startup_seconds', 'load_seconds', 'seconds', '200', '800', '3200', 'reproduces', 'selfcheck_ok',
  'peak_rss_kb', 'total_seconds', 'card_sha256', 'kill_s', 'head', 'pid', 'runtime', 'node', 'onnxruntime_node', 'model_id',
  'void', 'step', 'detail']);

const unkey = (k) => k.split(',').map(Number);
const git = (root, ...args) => spawnSync('git', args, { cwd: root, encoding: 'utf8' });
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

// -------------------------------------------------------------------------------------------- the plan (model-free)

/** The first n items by sha256(`${NS}/<tag>/<name>`): a fixed draw that reads no outcome. */
export function pick(names, tag, n) {
  return names.map((x) => [sha256(`${NS}/${tag}/${x}`), x]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).slice(0, n).map((x) => x[1]);
}

/** The 56 positions in selection order (ELIM, then controls), each with its fixture, A and certificate. */
export function positions(selection, fixtures, certificates) {
  const recs = new Map(fixtures.items.map((it) => [it.id, it]));
  const mk = (x, role) => {
    const rec = recs.get(x.id);
    if (!rec) throw new MeasureRefusal(`${x.id} is not a fixture`);
    const c = certificates[x.id];
    if (!c) throw new MeasureRefusal(`${x.id} has no certificates`);
    const A = new Set(rec.A.map(key));
    return { id: x.id, role, rec, A, cert: { roots: c.cert_roots, nodes: c.cert_nodes, A } };
  };
  return [...selection.elim.map((x) => mk(x, 'elim')), ...selection.controls.map((x) => mk(x, 'control'))];
}

export function plan(pos) {
  const ids = pos.map((p) => p.id);
  const pairs = ids.flatMap((id) => Array.from({ length: SEEDS }, (_, s) => `${id}/${s}`));
  const det = pick(pairs, 'determinism', N_DET).map((x) => {
    const i = x.lastIndexOf('/');
    return { id: x.slice(0, i), seed: Number(x.slice(i + 1)) };
  });
  return {
    positions: ids.length,
    searches_per_budget: ids.length * SEEDS,
    budgets: BUDGETS,
    determinism: det,
    determinism_budgets: DET_BUDGETS,
    smoke_ids: pick(ids, 'smoke', N_SMOKE),
    smoke_seeds: SMOKE_SEEDS,
  };
}

/** Card §7: P = startup + 2 load + 448 (t200 + t800 + t3200) + 4 (t800 + t3200); LAUNCH_OK iff 1.5 P <= 21,600 s. */
export function timingFrom(record, pl) {
  if (record?.status !== 'COMPLETED' || record.stage !== 'smoke') throw new Error('the smoke record is not COMPLETED');
  const want = N_SMOKE * SMOKE_SEEDS.length;
  for (const b of BUDGETS) if (record.seconds?.[String(b)]?.length !== want) throw new Error(`the smoke record has no ${want} searches at ${b}`);
  const t = Object.fromEntries(BUDGETS.map((b) => [String(b), mean(record.seconds[String(b)])]));
  const n = pl.searches_per_budget;
  const projection = record.startup_seconds + 2 * record.load_seconds + n * (t['200'] + t['800'] + t['3200'])
    + pl.determinism.length * (t['800'] + t['3200']);
  const reasons = [];
  if (!(LAUNCH_FACTOR * projection <= KILL_S.run)) reasons.push('1.5 x projection exceeds the cap');
  if (!(record.reproduces.length === want && record.reproduces.every((x) => x === true))) reasons.push('a smoke T200 search did not reproduce its committed row');
  if (!(record.selfcheck_ok.length === want * BUDGETS.length && record.selfcheck_ok.every((x) => x === true))) reasons.push('a smoke tracer self-check failed');
  return {
    schema: 'hard-defence-d2trace-timing/1',
    rule: 'P = startup + 2 x load + 448 x (t200 + t800 + t3200) + 4 x (t800 + t3200), t the smoke means; LAUNCH_OK iff 1.5 P <= 21600 s and every smoke reproduction and self-check holds',
    startup_seconds: record.startup_seconds,
    load_seconds: record.load_seconds,
    mean_seconds: t,
    searches_per_budget: n,
    determinism_searches_per_budget: pl.determinism.length,
    projection_s: projection,
    launch_estimate_s: LAUNCH_FACTOR * projection,
    run_cap_s: KILL_S.run,
    peak_rss_kb: record.peak_rss_kb,
    verdict: reasons.length === 0 ? 'LAUNCH_OK' : 'REVIEW',
    reasons,
  };
}

// ------------------------------------------------------------------------------------------ verification (no model)

const readPinned = (root, rel, want) => {
  if (git(root, 'ls-files', '--error-unmatch', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} is not committed`);
  if (git(root, 'diff', '--quiet', 'HEAD', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} differs from HEAD`);
  const b = readFileSync(join(root, rel));
  if (sha256(b) !== want) throw new MeasureRefusal(`${rel} sha256 ${sha256(b)}, pinned ${want}`);
  return b;
};

/** The committed measurement's shipped rows, by `${id}/${seed}`, restricted to `ids`. */
export function committedRows(rowsText, ids) {
  const want = new Set(ids);
  const out = new Map();
  for (const line of rowsText.split('\n')) {
    if (!line.trim()) continue;
    const r = JSON.parse(line);
    if (r.kind === 'SEARCH' && r.arm === 'shipped' && want.has(r.id)) out.set(`${r.id}/${r.seed}`, r);
  }
  return out;
}

/** The fields the reproduction gate compares, in the measurement's own format. */
export const reproKey = (r) => JSON.stringify({ choice: r.choice, visits: r.visits, rounds: r.rounds });

/** Card §3: every non-acceptable round-1 candidate (from the committed rows) carries a certificate. */
export function certificateProblems(pos, committed) {
  const p = [];
  for (const x of pos) {
    for (let s = 0; s < SEEDS; s++) {
      const r = committed.get(`${x.id}/${s}`);
      if (!r) {
        p.push(`${x.id} seed ${s} has no committed shipped row`);
        continue;
      }
      for (const m of r.rounds[0].map(key)) if (!x.A.has(m) && x.cert.roots[m] === undefined) p.push(`${x.id}: ${m} has no certificate`);
    }
  }
  return p;
}

export function verifyInputs(stage, opts, { gate, root = REPO_ROOT, checkSmoke = true } = {}) {
  if (!gate || gate[GATES[stage]] !== true) throw new MeasureRefusal(`${GATES[stage]} is closed`);
  if (Number(opts['kill-s']) !== KILL_S[stage]) throw new MeasureRefusal(`--kill-s ${opts['kill-s']} is not the card's ${KILL_S[stage]}`);
  if (sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new MeasureRefusal(`${CARD_REL} is not revision 1 (sha256 ${CARD_SHA256})`);
  if (sha256(readFileSync(join(root, ANALYSER_REL))) !== ANALYSER_SHA256) throw new MeasureRefusal(`${ANALYSER_REL} is not the built analyser`);
  const b = {};
  for (const [name, [rel, want]] of Object.entries(PINS)) b[name] = readPinned(root, rel, want);
  const selection = JSON.parse(b.selection.toString('utf8'));
  if (selection.source?.fixtures !== PINS.fixtures[1] || selection.source?.rows !== PINS.measure_rows[1]) {
    throw new MeasureRefusal('the selection was not made from the pinned fixtures and measurement rows');
  }
  if (selection.elim?.length !== N_ELIM || selection.controls?.length !== N_CONTROLS) throw new MeasureRefusal('the selection is not 44 + 12');
  const fixtures = JSON.parse(b.fixtures.toString('utf8'));
  const certificates = JSON.parse(gunzipSync(b.certificates).toString('utf8'));
  const pos = positions(selection, fixtures, certificates);
  if (new Set(pos.map((x) => x.id)).size !== N_ELIM + N_CONTROLS) throw new MeasureRefusal('the selection repeats a position');
  for (const x of pos) {
    const rp = replayProblems(x.rec);
    if (rp.length) throw new MeasureRefusal(rp[0]);
  }
  const committed = committedRows(b.measure_rows.toString('utf8'), pos.map((x) => x.id));
  const cp = certificateProblems(pos, committed);
  if (cp.length) throw new MeasureRefusal(`certificates: ${cp.slice(0, 3).join('; ')}`);
  if (stage === 'run' && checkSmoke) {
    const sp = smokeEvidenceProblems(root);
    if (sp.length) throw new MeasureRefusal(`smoke evidence: ${sp.join('; ')}`);
    const t = JSON.parse(readFileSync(join(root, TIMING_REL), 'utf8'));
    const re = timingFrom(JSON.parse(readFileSync(join(root, RUN_REL.smoke, 'record.json'), 'utf8')), plan(pos));
    if (JSON.stringify(t) !== JSON.stringify(re)) throw new MeasureRefusal(`${TIMING_REL} does not re-derive from the smoke record`);
    if (t.verdict !== 'LAUNCH_OK' || t.run_cap_s !== KILL_S.run) throw new MeasureRefusal(`${TIMING_REL} is not LAUNCH_OK at the ${KILL_S.run} s cap`);
  }
  const head = git(root, 'rev-parse', 'HEAD').stdout.trim();
  if (!/^[0-9a-f]{40}$/.test(head)) throw new MeasureRefusal('no HEAD');
  return { positions: pos, plan: plan(pos), committed, head };
}

/** Run admission: the smoke's evidence is committed and unchanged at HEAD, with nothing untracked. */
export function smokeEvidenceProblems(root = REPO_ROOT) {
  const p = [];
  const required = ['record.json', 'timing.json', 'progress.jsonl'].map((f) => `${RUN_REL.smoke}/${f}`)
    .concat(['outer.json', 'pgid.txt', 'idle_check.txt', 'bg_check.txt'].map((f) => `${OUTER_REL.smoke}/${f}`));
  for (const f of required) if (git(root, 'ls-files', '--error-unmatch', '--', f).status !== 0) p.push(`${f} is not committed`);
  if (git(root, 'diff', '--quiet', 'HEAD', '--', RUN_REL.smoke, OUTER_REL.smoke).status !== 0) p.push('smoke evidence differs from HEAD');
  const others = git(root, 'ls-files', '--others', '--exclude-standard', '--', RUN_REL.smoke, OUTER_REL.smoke).stdout.trim();
  if (others) p.push(`untracked smoke evidence: ${others.split('\n').slice(0, 3).join(', ')}`);
  return p;
}

// ---------------------------------------------------------------------------------------------------- the traces

/** One traced search as a row. VOID if a tracer self-check fails or the root visits do not sum to the budget. */
export async function traceRow(inference, pos, budget, seed) {
  const seeds = seedPair(seed);
  const t = performance.now();
  const tr = await tracedSearch({ inference, gameState: replay(pos.rec.moves), nSims: budget, searchSeed: seeds.search, cert: pos.cert });
  const seconds = (performance.now() - t) / 1000;
  if (!tr.selfcheck.ok) throw new MeasureVoid('selfcheck', `${pos.id} seed ${seed} at ${budget}: ${tr.selfcheck.failures.slice(0, 3).join('; ')}`);
  const visits = {};
  let total = 0;
  for (const [k, n] of tr.visitCounts) {
    total += n;
    if (n > 0) visits[k] = n;
  }
  if (total !== budget) throw new MeasureVoid('search', `${pos.id} seed ${seed} at ${budget}: ${total} root visits`);
  return {
    kind: 'TRACE', role: pos.role, id: pos.id, budget, seed, seeds,
    choice: unkey(tr.choice), visits, rounds: tr.rounds.map((rd) => rd.map(unkey)),
    rankings: tr.rankings, allotments: tr.allotments, leaves: tr.leaves,
    selfcheck: tr.selfcheck, seconds,
  };
}

const stable = (row) => JSON.stringify({ ...row, seconds: undefined });

async function context(model, loader) {
  const base = await loader(model);
  const mirror = new MirrorAveragingInference(base);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== 200 || policy.search !== 'protocol') throw new MeasureRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  return { inference: finiteGuard(mirror), policy };
}

const peakRssKb = () => process.resourceUsage().maxRSS;

/**
 * One stage. `deps` exists for the build tests only (fake inference, a temporary output directory, a subset of
 * positions or seeds, injected committed rows); main() never passes it.
 */
export async function run(stage, opts, deps = {}) {
  const t0 = performance.now();
  const gate = deps.gate ?? (await import('./hard_defence_d2trace_authorization.mjs'));
  const v = verifyInputs(stage, opts, { gate, checkSmoke: deps.checkSmoke ?? true });
  const committed = deps.committed ?? v.committed;
  const model = await (deps.verifyHardPin ?? verifyHardPin)();
  const loader = deps.loadBase ?? loadBase;
  const out = deps.outDir ?? join(REPO_ROOT, RUN_REL[stage]);
  if (existsSync(out)) throw new MeasureRefusal(`${out} exists (one-shot)`);
  let pos = stage === 'smoke' ? v.positions.filter((p) => v.plan.smoke_ids.includes(p.id)) : v.positions;
  if (deps.limit) pos = pos.slice(0, deps.limit);
  const seeds = stage === 'smoke' ? SMOKE_SEEDS : Array.from({ length: deps.seedCount ?? SEEDS }, (_, s) => s);
  const det = deps.determinism ?? v.plan.determinism;

  const tl = performance.now();
  const ctx = await context(model, loader);
  const loadSeconds = (performance.now() - tl) / 1000;
  const startupSeconds = (performance.now() - t0) / 1000;
  mkdirSync(out, { recursive: false });
  const started = new Date().toISOString();
  const progress = openSync(join(out, 'progress.jsonl'), 'wx');
  const tick = (o) => writeSync(progress, `${JSON.stringify({ t: new Date().toISOString(), ...o })}\n`);
  const base = { schema: `hard-defence-d2trace-${stage}/1`, written_by: 'script', stage, started, card_sha256: CARD_SHA256,
    kill_s: KILL_S[stage], head: v.head, pid: process.pid, runtime: { node: process.version, onnxruntime_node: model.ort } };

  if (stage === 'smoke') {
    // TIMING, BOOLEANS AND MEMORY ONLY: each row is timed, checked and dropped.
    const T = Object.fromEntries(BUDGETS.map((b) => [String(b), []]));
    const reproduces = [];
    const selfcheckOk = [];
    let n = 0;
    for (const b of BUDGETS) {
      for (const p of pos) {
        for (const s of seeds) {
          let row;
          try {
            row = await traceRow(ctx.inference, p, b, s);
          } catch (e) {
            if (e instanceof MeasureVoid && e.step === 'selfcheck') throw new MeasureVoid('selfcheck', 'a smoke tracer self-check failed');
            throw e;
          }
          T[String(b)].push(row.seconds);
          selfcheckOk.push(row.selfcheck.ok);
          if (b === 200) {
            const c = committed.get(`${p.id}/${s}`);
            reproduces.push(c !== undefined && reproKey(c) === reproKey(row));
          }
          n += 1;
          tick({ done: n, of: BUDGETS.length * pos.length * seeds.length, seconds: row.seconds });
        }
      }
    }
    closeSync(progress);
    const record = { ...base, status: 'COMPLETED', ended: new Date().toISOString(), positions: pos.length, ids: pos.map((p) => p.id),
      seeds_used: seeds, budgets: BUDGETS, startup_seconds: startupSeconds, load_seconds: loadSeconds, seconds: T,
      reproduces, selfcheck_ok: selfcheckOk, peak_rss_kb: peakRssKb(), total_seconds: (performance.now() - t0) / 1000,
      model_id: model.manifest.model_id };
    writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
    return record;
  }

  const rowsFd = openSync(join(out, 'rows.jsonl'), 'wx');
  const kept = new Map();
  const detKeys = new Set(det.map((d) => `${d.id}/${d.seed}`));
  const counts = {};
  const secs = {};
  let reproduced = 0;
  const all = BUDGETS.length * pos.length * seeds.length;
  let n = 0;
  try {
    for (const b of BUDGETS) {
      counts[b] = 0;
      secs[b] = 0;
      for (const p of pos) {
        for (const s of seeds) {
          const row = await traceRow(ctx.inference, p, b, s);
          if (b === 200) {
            // THE REPRODUCTION GATE (card §4.4): the first mismatch is VOID; T800 and T3200 never start.
            const c = committed.get(`${p.id}/${s}`);
            if (c === undefined || reproKey(c) !== reproKey(row)) throw new MeasureVoid('t200-reproduction', `${p.id} seed ${s} does not reproduce its committed row`);
            row.reproduces = true;
            reproduced += 1;
          }
          writeSync(rowsFd, `${JSON.stringify(row)}\n`);
          counts[b] += 1;
          secs[b] += row.seconds;
          if (DET_BUDGETS.includes(b) && detKeys.has(`${p.id}/${s}`)) kept.set(`${p.id}/${s}/${b}`, stable(row));
          n += 1;
          tick({ done: n, of: all, seconds: row.seconds });
        }
      }
    }
  } finally {
    fsyncSync(rowsFd);
    closeSync(rowsFd);
  }

  // Determinism (card §4.4): a fresh session, the same pairs at 800 and 3,200, byte-equal or VOID.
  const td = performance.now();
  const ctx2 = await context(model, deps.loadBaseRepeat ?? loader);
  const mismatches = [];
  let compared = 0;
  for (const b of DET_BUDGETS) {
    for (const d of det) {
      const p = pos.find((x) => x.id === d.id);
      if (!p || !seeds.includes(d.seed)) continue;
      const row = await traceRow(ctx2.inference, p, b, d.seed);
      compared += 1;
      if (kept.get(`${d.id}/${d.seed}/${b}`) !== stable(row)) mismatches.push(`${d.id}/${d.seed}/${b}`);
    }
  }
  const determinism = { schema: 'hard-defence-d2trace-determinism/1', pairs: det, budgets: DET_BUDGETS, rows_compared: compared,
    mismatches, status: mismatches.length === 0 && compared > 0 ? 'PASS' : 'FAIL', seconds: (performance.now() - td) / 1000 };
  writeFileSync(join(out, 'determinism.json'), `${JSON.stringify(determinism, null, 1)}\n`, { flag: 'wx' });
  tick({ determinism_rows: compared });
  closeSync(progress);
  const rowsSha = sha256(readFileSync(join(out, 'rows.jsonl')));
  const pass = determinism.status === 'PASS';
  const record = { ...base, status: pass ? 'COMPLETED' : 'VOID', ended: new Date().toISOString(),
    ...(pass ? {} : { void: { step: 'determinism', detail: `${mismatches.length} of ${compared} repeated rows differ` } }),
    positions: pos.length, seeds_used: seeds, rows: counts, rows_sha256: rowsSha, t200_reproduced: reproduced,
    seconds_by_budget: secs, determinism_pairs: det, peak_rss_kb: peakRssKb(),
    startup_seconds: startupSeconds, load_seconds: loadSeconds, total_seconds: (performance.now() - t0) / 1000,
    hard: { model_id: model.manifest.model_id, manifest: HARD.manifest, onnx_sha256: HARD.onnx_sha256, data_sha256: HARD.data_sha256,
      inference: 'MirrorAveragingInference(AlphaZeroInference)', search: 'dedicated RootSequentialHalvingMCTS (cPuct 1.5), traced' },
    seeds: seeds.map((s) => seedPair(s)), seed_namespace: 'hard-defence-diag/measure/20261127', namespace: NS };
  writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
  if (!pass) throw new MeasureVoid('determinism', record.void.detail);
  return record;
}

// ------------------------------------------------------------------------------------------------------------- CLI

function parseArgs(argv) {
  const [cmd, stage, ...rest] = argv;
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i]?.startsWith('--') || rest[i + 1] === undefined) return null;
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  return { cmd, stage, opts };
}

function modelFreePositions() {
  const rd = (rel) => readFileSync(join(REPO_ROOT, rel));
  return positions(JSON.parse(rd(PINS.selection[0])), JSON.parse(rd(PINS.fixtures[0])), JSON.parse(gunzipSync(rd(PINS.certificates[0]))));
}

async function main() {
  const argv = process.argv.slice(2);
  if (argv[0] === 'timing' && argv.length === 1) {
    const rec = JSON.parse(readFileSync(join(REPO_ROOT, RUN_REL.smoke, 'record.json'), 'utf8'));
    console.log(JSON.stringify(timingFrom(rec, plan(modelFreePositions())), null, 1));
    return 0;
  }
  if (argv[0] === 'plan' && argv.length === 1) {
    console.log(JSON.stringify(plan(modelFreePositions()), null, 1));
    return 0;
  }
  const a = parseArgs(argv);
  if (!a || a.cmd !== 'run' || !['smoke', 'run'].includes(a.stage)) {
    console.error('usage: node tests/hdd/hdd_d2trace.mjs run <smoke|run> --kill-s <s> | timing | plan');
    return 2;
  }
  try {
    await run(a.stage, a.opts);
    return 0;
  } catch (err) {
    if (err instanceof MeasureRefusal) {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const out = join(REPO_ROOT, RUN_REL[a.stage]);
    const step = err instanceof MeasureVoid ? err.step : 'crashed';
    console.error(err instanceof MeasureVoid ? `VOID at ${err.step}: ${err.message}` : (err?.stack ?? String(err)));
    if (existsSync(out) && !existsSync(join(out, 'record.json'))) {
      writeFileSync(join(out, 'record.json'), `${JSON.stringify({ schema: `hard-defence-d2trace-${a.stage}/1`, written_by: 'script', status: 'VOID', stage: a.stage, void: { step, detail: err?.message ?? String(err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return err instanceof MeasureVoid ? 3 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => {
    process.exitCode = code;
  });
}

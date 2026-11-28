/**
 * Hard defence diagnostic, MEASUREMENT driver (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md,
 * revision 4, items 15-24; §5, §7). Built from f070417b; BUILT ONLY: each stage runs only through its wrapper, behind
 * its gate (tests/hdd/hard_defence_diag_authorization.mjs, both CLOSED), after the user's approval.
 *
 * Before any weights load, it verifies (and refuses, exit 4, on any miss):
 *   - the stage's gate is open and --kill-s is the card's;
 *   - the card (revision 4) and the frozen analyser by sha256;
 *   - the fixtures, certificates, the three C2-JS run records and the combined final coverage record by sha256, each
 *     committed and unchanged at HEAD; coverage RECOMPUTED from the three run records: every one of the 194 record
 *     ids verified exactly once (replay, partition, certificates), and the set equal to the fixtures' 194 ids;
 *   - every position replays from the empty board to its stored pegs, links, side to move and ply;
 *   - the deployed Hard pin: HARD_MODEL_ID is 627c8d774df838a8, the product resolver validates its manifest and both
 *     artifact files, and the manifest and both files hash to the values pinned here;
 *   - for the run: the smoke evidence is committed and unchanged, and its timing re-derives as LAUNCH_OK.
 * Only then does it load the model, as the product does (AlphaZeroInference + assertSessionContract, wrapped in
 * MirrorAveragingInference), and measure, per position:
 *   - M1: raw logits and softmax in both orientations (base inference; the mirror's mapped back by index) and the
 *     shipped prior, checked to be the float32 mean of the two softmaxes (a failed check is VOID);
 *   - the shipped arm: protocolMove at the product's hard policy, 8 seed pairs (halving from ply 20);
 *   - M4 (COUNTERFACTUAL, the 192 stratum fixtures only): protocolMove's plies-0-19 branch at the same position
 *     (ProtocolMCTS, 200 simulations, then sampleByTemperature at T 1.0), with q the exact readout probability of A;
 *   - determinism: 10 positions re-run on a freshly loaded session, every row byte-equal (seconds excluded) or VOID.
 * The smoke measures 10 positions the same way and writes TIMING ONLY: no move, round, visit count, logit, prior, q
 * or choice leaves the process. Nothing here prints or summarises an outcome; the analysis is stage 4.
 *
 *   node tests/hdd/hdd_measure.mjs run <smoke|run> --kill-s <s>
 *   node tests/hdd/hdd_measure.mjs timing        the smoke's timing verdict, from its committed record (stdout)
 *   node tests/hdd/hdd_measure.mjs plan          the model-free plan and the pre-smoke estimate (stdout)
 * Exit (process.exitCode; never process.exit, ledger entry 64): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED, 1 crash.
 */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, writeFileSync, writeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove } from '../../server/protocol_move.js';
import { ProtocolMCTS, sampleByTemperature, pySum } from '../../server/protocol_mcts.js';
import { PyRandom } from '../../server/py_random.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { MirrorAveragingInference, mirrorBoardHWC, mirrorMoves } from '../../server/mirror_inference.js';
import { replay } from './hdd_verify.mjs';

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const CARD_REL = 'docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md';
export const CARD_SHA256 = '28a5c48f06b27e44db02ada71880ff7f79af094f4868d85519c206e3ea9c2d4a';
export const ANALYSER_REL = 'scripts/GPU/alphazero/hdd_analyse.py';
export const ANALYSER_SHA256 = '21cf14bd72dd72ef850cc2f88cda5f3639af13076e5f300e5fef9b6206db1f50';
export const GATE_REL = 'tests/hdd/hard_defence_diag_authorization.mjs';
export const GATES = Object.freeze({ smoke: 'HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED', run: 'HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED' });

const BUILD = 'docs/superpowers/evidence/hard-defence-diag-build';
/** The frozen build (entries 86-88), by sha256. */
export const PINS = Object.freeze({
  fixtures: [`${BUILD}/fixtures.json`, 'c54ace24d63acb562f696c1cbd0033c1ff0968ee4e76caf93ba336dce544fb29'],
  certificates: [`${BUILD}/certificates.json.gz`, 'd761c08b534d6a03eec10babc763e205077b9e69dd40f1f15b9750b8377bd1ef'],
  c2js_first: [`${BUILD}/checks/c2js.json`, '7d83644b82e5531a8463a518deb697563fc507d360f8e505bd1732542018a00d'],
  c2js_continuation: [`${BUILD}/checks/c2js_continuation.json`, '2143f677d1438e20970008a37b49e5ecadfb19f2241a8852f001bf019eee1380'],
  c2js_final: [`${BUILD}/checks/c2js_final.json`, '6e341402bbdbe377ea576d79522242db9e855312d14d2a0e698db01a2e3b11cb'],
  c2js_combined_final: [`${BUILD}/checks/c2js_combined_final.json`, '2f15b80e6a1273011df3638fa1861df6cc268e7617026c787eca6ca61f9cb162'],
});
/** The deployed Hard (card §5), as pinned by server/model_manifest.js HARD_MODEL_ID and recorded in entry 84. */
export const HARD = Object.freeze({
  model_id: '627c8d774df838a8',
  manifest: 'models/627c8d774df838a8/manifest.json',
  manifest_sha256: 'abf3931d920f788de146cf8dafbd213581f682a754b65df1520d42eae954071d',
  onnx_sha256: '3beaeed15a97f28c69e639b6c5ab2466f961a1aa75f232755e581d592fcb55af',
  data_sha256: 'cf78b17f7e9368e5be850ded8b41d3c13921f32bf54c3fab0273cfcb8489822f',
});
export const ORT_VERSION = '1.23.2';

export const NS = 'hard-defence-diag/measure/20261127';
export const SEEDS = 8;
export const N_SMOKE = 10;
export const N_DET = 10;
export const N_RECORDS = 194;
export const LAUNCH_FACTOR = 1.5;
export const KILL_S = Object.freeze({ smoke: 3600, run: 14400 });
export const RUN_REL = Object.freeze({
  smoke: 'docs/superpowers/evidence/hard-defence-diag-measure-smoke',
  run: 'docs/superpowers/evidence/hard-defence-diag-measure',
});
export const OUTER_REL = Object.freeze({ smoke: `${RUN_REL.smoke}-run`, run: `${RUN_REL.run}-run` });
export const TIMING_REL = `${RUN_REL.smoke}/timing.json`;
/** Keys a smoke record may hold anywhere (it is timing only). */
export const SMOKE_KEYS = Object.freeze(['schema', 'written_by', 'status', 'stage', 'started', 'ended', 'positions',
  'ids', 'startup_seconds', 'load_seconds', 'm1_seconds', 'shipped_seconds', 'm4_seconds', 'total_seconds',
  'card_sha256', 'kill_s', 'head', 'pid', 'runtime', 'node', 'onnxruntime_node', 'model_id', 'void', 'step', 'detail']);

export class MeasureRefusal extends Error {}
export class MeasureVoid extends Error {
  constructor(step, message) {
    super(message);
    this.step = step;
  }
}

export const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const key = (m) => `${m[0]},${m[1]}`;
const unkey = (k) => k.split(',').map(Number);
const git = (root, ...args) => spawnSync('git', args, { cwd: root, encoding: 'utf8' });
const f32 = Math.fround;
const meanF32 = (a, b) => f32(f32(f32(a) + f32(b)) / 2);
const mean = (xs) => (xs.length ? pySum(xs) / xs.length : null);

// -------------------------------------------------------------------------------------------- the plan (model-free)

/** Seed pair s (card revision 4 item 17): the same eight pairs at every position and in both arms. */
export function seedPair(s) {
  if (!Number.isInteger(s) || s < 0 || s >= SEEDS) throw new Error(`seed index ${s}`);
  const h = sha256(`${NS}/seed ${s}`);
  return { search: parseInt(h.slice(0, 12), 16), readout: parseInt(h.slice(12, 24), 16) };
}

/** The 194 positions in fixture order: the 192 stratum fixtures (M4 too), then both members of each pair. */
export function positions(fixtures) {
  const out = fixtures.items.map((it) => ({ id: it.id, rec: it, m4: true }));
  for (const pr of fixtures.pairs) {
    out.push({ id: pr.P.id, rec: pr.P, m4: false });
    out.push({ id: pr.P2.id, rec: pr.P2, m4: false });
  }
  return out;
}

/** The first n ids by sha256(`${NS}/<tag>/<id>`): a fixed draw that reads no label. */
export function pick(ids, tag, n) {
  return ids.map((id) => [sha256(`${NS}/${tag}/${id}`), id]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).slice(0, n).map((x) => x[1]);
}

export function plan(fixtures) {
  const pos = positions(fixtures);
  const strata = pos.filter((p) => p.m4).map((p) => p.id);
  const det = pick(strata, 'determinism', N_DET);
  return {
    positions: pos.length,
    m1: pos.length,
    shipped_searches: pos.length * SEEDS,
    m4_positions: strata.length,
    m4_searches: strata.length * SEEDS,
    determinism_ids: det,
    determinism_m1: det.length,
    determinism_shipped_searches: det.length * SEEDS,
    determinism_m4_searches: det.length * SEEDS,
    smoke_ids: pick(strata, 'smoke', N_SMOKE),
  };
}

/** The run's projection from the smoke's timing (card revision 4 item 22). */
export function timingFrom(record, pl) {
  if (record?.status !== 'COMPLETED' || record.stage !== 'smoke') throw new Error('the smoke record is not COMPLETED');
  const t = { m1: mean(record.m1_seconds), shipped: mean(record.shipped_seconds), m4: mean(record.m4_seconds) };
  if (record.m1_seconds.length !== N_SMOKE || record.shipped_seconds.length !== N_SMOKE * SEEDS
      || record.m4_seconds.length !== N_SMOKE * SEEDS) throw new Error('the smoke record is not 10 positions x 8 seeds');
  const n = {
    m1: pl.m1 + pl.determinism_m1,
    shipped: pl.shipped_searches + pl.determinism_shipped_searches,
    m4: pl.m4_searches + pl.determinism_m4_searches,
  };
  const projection = record.startup_seconds + record.load_seconds + n.m1 * t.m1 + n.shipped * t.shipped + n.m4 * t.m4;
  const fits = LAUNCH_FACTOR * projection <= KILL_S.run;
  return {
    schema: 'hard-defence-diag-measure-timing/1',
    rule: 'P = startup + load + (194 + 10) x t_M1 + (1552 + 80) x t_shipped + (1536 + 80) x t_M4, t the smoke means; LAUNCH_OK iff 1.5 P <= 14400 s',
    startup_seconds: record.startup_seconds,
    load_seconds: record.load_seconds,
    mean_seconds: t,
    counts: n,
    projection_s: projection,
    launch_estimate_s: LAUNCH_FACTOR * projection,
    run_cap_s: KILL_S.run,
    verdict: fits ? 'LAUNCH_OK' : 'REVIEW',
    reasons: fits ? [] : ['1.5 x projection exceeds the cap'],
  };
}

/** Before the smoke: the same rule at entry 84's 1.29 s per Hard search, M1 and startup ignored. */
export function preSmokeEstimate(pl, perSearch = 1.29) {
  const searches = pl.shipped_searches + pl.m4_searches + pl.determinism_shipped_searches + pl.determinism_m4_searches;
  return { per_search_s: perSearch, searches, projection_s: searches * perSearch, launch_estimate_s: LAUNCH_FACTOR * searches * perSearch, run_cap_s: KILL_S.run };
}

// ------------------------------------------------------------------------------------------ verification (no model)

export function loadFixtures(root = REPO_ROOT) {
  return JSON.parse(readFileSync(join(root, PINS.fixtures[0]), 'utf8'));
}

const recOk = (x) => x.replay_ok === true && x.partition_equal === true && x.certs_ok === true;

/** Coverage re-derived from the three committed C2-JS run records (not from the combined record's own counts). */
export function coverageProblems(runs, combined, fixtureIds) {
  const p = [];
  const seen = new Map();
  for (const [name, r] of Object.entries(runs)) {
    for (const x of r.results ?? []) {
      if (seen.has(x.id)) p.push(`${x.id} verified in ${seen.get(x.id)} and ${name}`);
      seen.set(x.id, name);
      if (!recOk(x)) p.push(`${x.id} (${name}) is not a verified record`);
    }
  }
  const want = new Set(fixtureIds);
  if (want.size !== N_RECORDS || fixtureIds.length !== N_RECORDS) p.push(`the fixtures hold ${fixtureIds.length} records, not ${N_RECORDS}`);
  for (const id of want) if (!seen.has(id)) p.push(`${id} is not verified`);
  for (const id of seen.keys()) if (!want.has(id)) p.push(`${id} is not a fixture record`);
  if (runs.final?.status !== 'PASS') p.push('the final C2-JS run is not PASS');
  const c = combined ?? {};
  if (c.status !== 'PASS' || c.n !== N_RECORDS || c.first_run + c.continuation + c.final !== N_RECORDS) p.push('the combined final record is not PASS over 194');
  for (const k of ['unverified', 'verified_more_than_once', 'unknown_ids', 'failures']) {
    if (!Array.isArray(c[k]) || c[k].length) p.push(`the combined final record's ${k} is not empty`);
  }
  if (c.first_run !== (runs.first?.results ?? []).length || c.continuation !== (runs.continuation?.results ?? []).length
      || c.final !== (runs.final?.results ?? []).length) p.push('the combined final record does not count the three runs');
  return p;
}

/** The replay check of verifyItem (C1 JS), for one position. */
export function replayProblems(rec) {
  let s;
  try {
    s = replay(rec.moves);
  } catch (e) {
    return [`${rec.id}: ${e.message}`];
  }
  const pegs = [...s.pegs.entries()].map(([k, c]) => `${k},${c}`).sort();
  const want = rec.pegs.map(([r, c, col]) => `${r},${c},${col}`).sort();
  const links = [...s.bridges].sort();
  const wantLinks = rec.links.map(([a, b, c, d]) => `${a},${b}-${c},${d}`).sort();
  const ok = JSON.stringify(pegs) === JSON.stringify(want) && JSON.stringify(links) === JSON.stringify(wantLinks)
    && s.toMove === rec.to_move && s.ply === rec.ply;
  const p = ok ? [] : [`${rec.id}: the replay does not give the stored position`];
  if (!Array.isArray(rec.A) || rec.A.length < 1) p.push(`${rec.id}: empty A`);
  return p;
}

/** Every model-free check, in order. Returns { fixtures, plan, head }; throws MeasureRefusal. */
export function verifyInputs(stage, opts, { gate, root = REPO_ROOT, checkSmoke = true } = {}) {
  if (!gate || gate[GATES[stage]] !== true) throw new MeasureRefusal(`${GATES[stage]} is closed`);
  if (Number(opts['kill-s']) !== KILL_S[stage]) throw new MeasureRefusal(`--kill-s ${opts['kill-s']} is not the card's ${KILL_S[stage]}`);
  if (sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new MeasureRefusal(`${CARD_REL} is not revision 4 (sha256 ${CARD_SHA256})`);
  if (sha256(readFileSync(join(root, ANALYSER_REL))) !== ANALYSER_SHA256) throw new MeasureRefusal(`${ANALYSER_REL} is not the frozen analyser`);
  const bytes = {};
  for (const [name, [rel, want]] of Object.entries(PINS)) {
    if (git(root, 'ls-files', '--error-unmatch', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} is not committed`);
    if (git(root, 'diff', '--quiet', 'HEAD', '--', rel).status !== 0) throw new MeasureRefusal(`${rel} differs from HEAD`);
    bytes[name] = readFileSync(join(root, rel));
    if (sha256(bytes[name]) !== want) throw new MeasureRefusal(`${rel} sha256 ${sha256(bytes[name])}, pinned ${want}`);
  }
  const fixtures = JSON.parse(bytes.fixtures.toString('utf8'));
  const pos = positions(fixtures);
  const runs = { first: JSON.parse(bytes.c2js_first), continuation: JSON.parse(bytes.c2js_continuation), final: JSON.parse(bytes.c2js_final) };
  const cp = coverageProblems(runs, JSON.parse(bytes.c2js_combined_final), pos.map((x) => x.id));
  if (cp.length) throw new MeasureRefusal(`coverage: ${cp.slice(0, 3).join('; ')}`);
  for (const x of pos) {
    const rp = replayProblems(x.rec);
    if (rp.length) throw new MeasureRefusal(rp[0]);
  }
  if (stage === 'run' && checkSmoke) {
    const sp = smokeEvidenceProblems(root);
    if (sp.length) throw new MeasureRefusal(`smoke evidence: ${sp.join('; ')}`);
    const t = JSON.parse(readFileSync(join(root, TIMING_REL), 'utf8'));
    const re = timingFrom(JSON.parse(readFileSync(join(root, RUN_REL.smoke, 'record.json'), 'utf8')), plan(fixtures));
    if (JSON.stringify(t) !== JSON.stringify(re)) throw new MeasureRefusal(`${TIMING_REL} does not re-derive from the smoke record`);
    if (t.verdict !== 'LAUNCH_OK' || t.run_cap_s !== KILL_S.run) throw new MeasureRefusal(`${TIMING_REL} is not LAUNCH_OK at the ${KILL_S.run} s cap`);
  }
  const head = git(root, 'rev-parse', 'HEAD').stdout.trim();
  if (!/^[0-9a-f]{40}$/.test(head)) throw new MeasureRefusal('no HEAD');
  return { fixtures, plan: plan(fixtures), positions: pos, head };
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

/** The deployed Hard pin, verified before any weights load. Returns the validated artifact paths. */
export async function verifyHardPin(root = REPO_ROOT, manifestModule = null) {
  const mm = manifestModule ?? (await import('../../server/model_manifest.js'));    // injected by the build tests only
  if (mm.HARD_MODEL_ID !== HARD.model_id) throw new MeasureRefusal(`HARD_MODEL_ID is ${mm.HARD_MODEL_ID}, the card's subject is ${HARD.model_id}`);
  let m;
  try {
    m = await mm.resolveHardModel({}, root);     // no override: the pinned path, with the product's full validation
  } catch (e) {
    throw new MeasureRefusal(`the product resolver refuses the Hard artifact: ${e.code ?? ''} ${e.message}`);
  }
  if (m.manifest.model_id !== HARD.model_id) throw new MeasureRefusal(`the manifest names ${m.manifest.model_id}`);
  if (mm.computeModelId(m.manifest.graph.sha256, m.manifest.external_data.sha256) !== HARD.model_id) throw new MeasureRefusal('the model id does not follow from the artifact hashes');
  if (sha256(readFileSync(m.manifestPath)) !== HARD.manifest_sha256) throw new MeasureRefusal('the Hard manifest is not the pinned one');
  if (sha256(readFileSync(m.graphPath)) !== HARD.onnx_sha256 || sha256(readFileSync(m.dataPath)) !== HARD.data_sha256) {
    throw new MeasureRefusal('the Hard artifact hashes are not the pinned ones');
  }
  const ort = createRequire(join(root, 'server', 'inference.js'))('onnxruntime-node/package.json').version;
  if (ort !== ORT_VERSION) throw new MeasureRefusal(`onnxruntime-node ${ort}, the card pins ${ORT_VERSION}`);
  return { ...m, ort, assertSessionContract: mm.assertSessionContract };
}

/** The product's load (server/index.js): one AlphaZeroInference session, its contract asserted. */
export async function loadBase(model) {
  const { AlphaZeroInference } = await import('../../server/inference.js');
  const base = new AlphaZeroInference(model.graphPath);
  await base.load();
  model.assertSessionContract(model.manifest, base.session, base.maxMoves);
  return base;
}

// ----------------------------------------------------------------------------------------------- the measurements

/** Every evaluation checked for non-finite output before it reaches the search (entry 65's Repair 2). */
export function finiteGuard(inference) {
  return {
    async evaluate(hwc, moves) {
      const out = await inference.evaluate(hwc, moves);
      if (!Number.isFinite(out?.value)) throw new MeasureVoid('inference', `non-finite value ${out?.value}`);
      for (const m of moves) {
        const p = out.priors?.get(key(m));
        if (!Number.isFinite(p)) throw new MeasureVoid('inference', `non-finite or missing prior ${p} for ${key(m)}`);
      }
      return out;
    },
  };
}

/**
 * The exact probability of each move under sampleByTemperature (server/protocol_mcts.js): the same logs, exps,
 * total (pySum) and running cumsum in doubles; move i takes r in (c_{i-1}, c_i], the last move also every r above
 * the final cumsum; r uniform on [0, 1).
 */
export function readoutProbabilities(counts, temp) {
  const moves = [...counts.keys()];
  const logCounts = moves.map((m) => Math.log(counts.get(m) + 1e-8) / temp);
  let maxLog = logCounts[0];
  for (const lc of logCounts) if (lc > maxLog) maxLog = lc;
  const exps = logCounts.map((lc) => Math.exp(lc - maxLog));
  const total = pySum(exps);
  const probs = new Map();
  let cumsum = 0.0;
  let prev = 0.0;
  for (let i = 0; i < moves.length; i++) {
    cumsum += exps[i] / total;
    const hi = i === moves.length - 1 ? 1.0 : Math.min(cumsum, 1.0);
    probs.set(moves[i], Math.max(0, hi - prev));
    prev = Math.max(prev, hi);
  }
  return probs;
}

export function exactQ(counts, temp, A) {
  let q = 0;
  for (const [m, p] of readoutProbabilities(counts, temp)) if (A.has(m)) q += p;
  return q;
}

const nonzero = (counts) => {
  const v = {};
  let total = 0;
  for (const [k, n] of counts) {
    total += n;
    if (n > 0) v[k] = n;
  }
  return { v, total };
};

export async function measureM1(base, mirror, pos) {
  const s = replay(pos.rec.moves);
  const legal = s.legalMoves().map(([r, c]) => [r, c]);
  const hwc = s.toTensorHWC();
  const mm = mirrorMoves(legal);
  const mhwc = mirrorBoardHWC(hwc);
  const ro = await base.evaluateRaw(hwc, legal);
  const rm = await base.evaluateRaw(mhwc, mm);
  const po = await base.evaluate(hwc, legal);
  const pm = await base.evaluate(mhwc, mm);
  const sh = await mirror.evaluate(hwc, legal);
  const so = legal.map((m) => po.priors.get(key(m)));
  const sm = mm.map((m) => pm.priors.get(key(m)));
  const shipped = legal.map((m) => sh.priors.get(key(m)));
  const all = [...ro.logits, ...rm.logits, ...so, ...sm, ...shipped, po.value, pm.value, sh.value];
  if (ro.logits.length !== legal.length || rm.logits.length !== legal.length || !all.every(Number.isFinite)) {
    throw new MeasureVoid('M1', `${pos.id}: missing or non-finite M1 output`);
  }
  const check = shipped.every((p, j) => p === meanF32(so[j], sm[j])) && sh.value === meanF32(po.value, pm.value);
  if (!check) throw new MeasureVoid('M1', `${pos.id}: the shipped prior is not the float32 mean of the two softmaxes`);
  return {
    kind: 'M1', id: pos.id, legal,
    raw: { original: ro.logits, mirror: rm.logits },
    softmax: { original: so, mirror: sm },
    shipped, shipped_check: check,
    value: { original: po.value, mirror: pm.value, shipped: sh.value },
  };
}

export async function measureShipped(inference, policy, pos, seed, A) {
  const gameState = replay(pos.rec.moves);
  const seeds = seedPair(seed);
  const out = await protocolMove({ gameState, policy, inference, seeds });
  const { v, total } = nonzero(out.visitCounts);
  if (total !== policy.nSims) throw new MeasureVoid('search', `${pos.id} seed ${seed}: ${total} root visits`);
  const row = { kind: 'SEARCH', arm: 'shipped', id: pos.id, seed, seeds, choice: unkey(out.moveKey), visits: v };
  if (out.rounds) {
    row.path = 'halving';
    row.rounds = out.rounds.map((rd) => rd.map(unkey));
  } else {
    row.path = 'puct';
    row.q = exactQ(out.visitCounts, policy.moveTemp, A);
  }
  return row;
}

/** M4 (COUNTERFACTUAL): protocolMove's plies-0-19 branch at this position, whatever its ply. */
export async function measureM4(inference, policy, pos, seed, A) {
  const gameState = replay(pos.rec.moves);
  const seeds = seedPair(seed);
  const mcts = new ProtocolMCTS(inference, { nSimulations: policy.nSims, cPuct: 1.5, rng: new PyRandom(seeds.search) });
  const out = await mcts.search(gameState);
  const moveKey = sampleByTemperature(out.visitCounts, policy.moveTemp, new PyRandom(seeds.readout));
  const { v, total } = nonzero(out.visitCounts);
  if (total !== policy.nSims) throw new MeasureVoid('search', `${pos.id} M4 seed ${seed}: ${total} root visits`);
  return { kind: 'SEARCH', arm: 'M4', counterfactual: true, id: pos.id, seed, seeds, path: 'puct', choice: unkey(moveKey),
    visits: v, q: exactQ(out.visitCounts, policy.moveTemp, A) };
}

const stable = (row) => JSON.stringify({ ...row, seconds: undefined });
const timed = async (f) => {
  const t = performance.now();
  const row = await f();
  return [row, (performance.now() - t) / 1000];
};

/** One position, every measurement in a fixed order: M1, shipped seeds 0-7, then (stratum fixtures) M4 seeds 0-7. */
export async function measurePosition(ctx, pos, emit) {
  const A = new Set(pos.rec.A.map(key));
  const [m1, m1s] = await timed(() => measureM1(ctx.base, ctx.mirror, pos));
  emit({ ...m1, seconds: m1s });
  for (let s = 0; s < SEEDS; s++) {
    const [row, secs] = await timed(() => measureShipped(ctx.inference, ctx.policy, pos, s, A));
    emit({ ...row, seconds: secs });
  }
  if (pos.m4) {
    for (let s = 0; s < SEEDS; s++) {
      const [row, secs] = await timed(() => measureM4(ctx.inference, ctx.policy, pos, s, A));
      emit({ ...row, seconds: secs });
    }
  }
}

async function context(model, loader) {
  const base = await loader(model);
  const mirror = new MirrorAveragingInference(base);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== 200 || policy.moveTemp !== 1.0 || policy.search !== 'protocol') throw new MeasureRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  return { base, mirror, inference: finiteGuard(mirror), policy };
}

// ------------------------------------------------------------------------------------------------------ the stages

/**
 * One stage. `deps` exists for the build tests only (fake inference, a temporary output directory, a subset of
 * positions); main() never passes it, so the CLI always verifies, loads and measures the real thing.
 */
export async function run(stage, opts, deps = {}) {
  const t0 = performance.now();
  const gate = deps.gate ?? (await import('./hard_defence_diag_authorization.mjs'));
  const v = verifyInputs(stage, opts, { gate, checkSmoke: deps.checkSmoke ?? true });
  const model = await (deps.verifyHardPin ?? verifyHardPin)();
  const loader = deps.loadBase ?? loadBase;
  const out = deps.outDir ?? join(REPO_ROOT, RUN_REL[stage]);
  if (existsSync(out)) throw new MeasureRefusal(`${out} exists (one-shot)`);
  let pos = stage === 'smoke' ? v.positions.filter((p) => v.plan.smoke_ids.includes(p.id)) : v.positions;
  if (deps.limit) pos = pos.slice(0, deps.limit);
  const detIds = deps.determinismIds ?? v.plan.determinism_ids;

  const tl = performance.now();
  const ctx = await context(model, loader);
  const loadSeconds = (performance.now() - tl) / 1000;
  const startupSeconds = (performance.now() - t0) / 1000;
  mkdirSync(out, { recursive: false });
  const started = new Date().toISOString();
  const progress = openSync(join(out, 'progress.jsonl'), 'wx');
  const base = { schema: `hard-defence-diag-measure-${stage}/1`, written_by: 'script', stage, started,
    card_sha256: CARD_SHA256, kill_s: KILL_S[stage], head: v.head, pid: process.pid,
    runtime: { node: process.version, onnxruntime_node: model.ort } };

  if (stage === 'smoke') {
    // TIMING ONLY: each row is timed and dropped; nothing it holds is kept or written.
    const T = { m1: [], shipped: [], m4: [] };
    let n = 0;
    for (const p of pos) {
      const tp = performance.now();
      await measurePosition(ctx, p, (row) => {
        T[row.kind === 'M1' ? 'm1' : row.arm === 'M4' ? 'm4' : 'shipped'].push(row.seconds);
      });
      n += 1;
      writeSync(progress, `${JSON.stringify({ t: new Date().toISOString(), done: n, of: pos.length, seconds: (performance.now() - tp) / 1000 })}\n`);
    }
    closeSync(progress);
    const record = { ...base, status: 'COMPLETED', ended: new Date().toISOString(), positions: n, ids: pos.map((p) => p.id),
      startup_seconds: startupSeconds, load_seconds: loadSeconds, m1_seconds: T.m1, shipped_seconds: T.shipped, m4_seconds: T.m4,
      total_seconds: (performance.now() - t0) / 1000, model_id: model.manifest.model_id };
    writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
    return record;
  }

  const rowsFd = openSync(join(out, 'rows.jsonl'), 'wx');
  const kept = new Map();
  const det = new Set(detIds);
  const counts = { M1: 0, shipped: 0, M4: 0 };
  const T = { m1: 0, shipped: 0, m4: 0 };
  let n = 0;
  for (const p of pos) {
    const tp = performance.now();
    await measurePosition(ctx, p, (row) => {
      writeSync(rowsFd, `${JSON.stringify(row)}\n`);
      const k = row.kind === 'M1' ? 'M1' : row.arm;
      counts[k] += 1;
      T[k === 'M1' ? 'm1' : k === 'M4' ? 'm4' : 'shipped'] += row.seconds;
      if (det.has(row.id)) kept.set(`${row.kind}|${row.arm ?? ''}|${row.id}|${row.seed ?? ''}`, stable(row));
    });
    n += 1;
    writeSync(progress, `${JSON.stringify({ t: new Date().toISOString(), done: n, of: pos.length, seconds: (performance.now() - tp) / 1000 })}\n`);
  }
  fsyncSync(rowsFd);
  closeSync(rowsFd);

  // Determinism (card §5; revision 4 item 20): a fresh session, the same seeds, every row byte-equal.
  const td = performance.now();
  const ctx2 = await context(model, deps.loadBaseRepeat ?? loader);
  const mismatches = [];
  let compared = 0;
  for (const p of pos.filter((x) => det.has(x.id))) {
    await measurePosition(ctx2, p, (row) => {
      compared += 1;
      const k = `${row.kind}|${row.arm ?? ''}|${row.id}|${row.seed ?? ''}`;
      if (kept.get(k) !== stable(row)) mismatches.push(k.replace(/\|$/, ''));
    });
  }
  const determinism = { schema: 'hard-defence-diag-measure-determinism/1', ids: detIds, rows_compared: compared,
    mismatches, status: mismatches.length === 0 && compared > 0 ? 'PASS' : 'FAIL', seconds: (performance.now() - td) / 1000 };
  writeFileSync(join(out, 'determinism.json'), `${JSON.stringify(determinism, null, 1)}\n`, { flag: 'wx' });
  writeSync(progress, `${JSON.stringify({ t: new Date().toISOString(), determinism_rows: compared })}\n`);
  closeSync(progress);
  const rowsSha = sha256(readFileSync(join(out, 'rows.jsonl')));
  const record = { ...base, status: determinism.status === 'PASS' ? 'COMPLETED' : 'VOID', ended: new Date().toISOString(),
    ...(determinism.status === 'PASS' ? {} : { void: { step: 'determinism', detail: `${mismatches.length} of ${compared} repeated rows differ` } }),
    positions: n, rows: counts, rows_sha256: rowsSha, seconds_by_kind: T, determinism_ids: detIds,
    startup_seconds: startupSeconds, load_seconds: loadSeconds, total_seconds: (performance.now() - t0) / 1000,
    hard: { model_id: model.manifest.model_id, manifest: HARD.manifest, onnx_sha256: HARD.onnx_sha256, data_sha256: HARD.data_sha256,
      inference: 'MirrorAveragingInference(AlphaZeroInference)', policy: ctx.policy },
    seeds: Array.from({ length: SEEDS }, (_, s) => seedPair(s)), namespace: NS,
    m4: 'COUNTERFACTUAL: protocolMove plies-0-19 branch (ProtocolMCTS 200 simulations, T 1.0 readout) at ply >= 20 positions' };
  writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
  if (record.status === 'VOID') throw new MeasureVoid('determinism', record.void.detail);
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

async function main() {
  const argv = process.argv.slice(2);
  if (argv[0] === 'timing' && argv.length === 1) {
    const rec = JSON.parse(readFileSync(join(REPO_ROOT, RUN_REL.smoke, 'record.json'), 'utf8'));
    console.log(JSON.stringify(timingFrom(rec, plan(loadFixtures())), null, 1));
    return 0;
  }
  if (argv[0] === 'plan' && argv.length === 1) {
    const pl = plan(loadFixtures());
    console.log(JSON.stringify({ ...pl, pre_smoke_estimate: preSmokeEstimate(pl) }, null, 1));
    return 0;
  }
  const a = parseArgs(argv);
  if (!a || a.cmd !== 'run' || !['smoke', 'run'].includes(a.stage)) {
    console.error('usage: node tests/hdd/hdd_measure.mjs run <smoke|run> --kill-s <s> | timing | plan');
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
      writeFileSync(join(out, 'record.json'), `${JSON.stringify({ schema: `hard-defence-diag-measure-${a.stage}/1`, written_by: 'script', status: 'VOID', stage: a.stage, void: { step, detail: err?.message ?? String(err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return err instanceof MeasureVoid ? 3 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => {
    process.exitCode = code;
  });
}

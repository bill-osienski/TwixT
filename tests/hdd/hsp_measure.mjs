/**
 * Hard-teacher same-position divergence study: Hard's MEASUREMENT (card revision 1, §4; ledger build clarification 1).
 *
 * On every frozen position, in file order:
 *   - M1: raw logits and softmax in both orientations and the shipped prior, checked to be the float32 mean of the two
 *     softmaxes (tests/hdd/hdd_measure.mjs measureM1, unchanged);
 *   - seed pairs 1 and 2 (hsp_common.measureSeeds):
 *       ply >= 20: the shipped halving search on a DEDICATED RootSequentialHalvingMCTS built as protocolMove builds
 *         it, traced read-only (tests/hdd/hdd_d2trace_tracer.mjs tracedSearch; every self-check must hold): the choice,
 *         the root visits, the rounds and every ranking's candidates with prior, visits, q, L, W, S;
 *       ply < 20: protocolMove itself (ProtocolMCTS, 200 simulations); the root visit counts and, for EVERY legal
 *         move, its exact probability under the shipped sampler's weights at T 1.0 (hdd_measure readoutProbabilities:
 *         sampleByTemperature's own logs, exps, pySum and cumulative sums). No sample is used.
 * Integrity (card §4.3): I1, ten positions (listed at the freeze) re-measured with seed pair 1 in a FRESH session,
 * byte-equal (seconds excluded); I3, ten Hard prefix plies (listed at the freeze) re-searched with their generation
 * seeds by protocolMove, which must return the recorded move. Any failure is VOID.
 *
 *   node tests/hdd/hsp_measure.mjs run <smoke|study> --positions <positions.json> --out <dir>
 * Exit (process.exitCode): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED, 1 crash.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync, appendFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { tracedSearch } from './hdd_d2trace_tracer.mjs';
import { MeasureVoid, finiteGuard, loadBase, measureM1, readoutProbabilities } from './hdd_measure.mjs';
import {
  CARD_REL, CARD_REVISION, CARD_SHA256, HspRefusal, HspStop, NS, REPO_ROOT, gateOpen, key, measureSeeds, replay, sha256, unkey,
  verifyHardPin,
} from './hsp_common.mjs';

export const GATES = Object.freeze({ smoke: 'HSP_SMOKE_AUTHORIZED', study: 'HSP_MEASURE_AUTHORIZED' });
export const SEED_PAIRS = Object.freeze([1, 2]);
export const N_SIMS = 200;

const visitsOf = (counts) => {
  const v = {};
  let total = 0;
  for (const [k, n] of counts) {
    total += n;
    if (n > 0) v[k] = n;
  }
  return { v, total };
};

export async function searchRow(ctx, pos, s) {
  const seeds = measureSeeds(NS[ctx.kind], pos.id, s);
  if (pos.ply >= 20) {
    const tr = await tracedSearch({ inference: ctx.inference, gameState: replay(pos.moves), nSims: N_SIMS, searchSeed: seeds.search });
    if (!tr.selfcheck.ok) throw new HspStop('selfcheck', `${pos.id} seed ${s}: ${tr.selfcheck.failures.slice(0, 3).join('; ')}`);
    const { v, total } = visitsOf(tr.visitCounts);
    if (total !== N_SIMS) throw new HspStop('search', `${pos.id} seed ${s}: ${total} root visits`);
    const rankings = tr.rankings.map((r) => ({
      index: r.index, sims: r.sims, maxN: r.maxN, weight: r.weight, final: r.final,
      survivors: r.survivors.map((e) => ({ move: e.move, prior: e.prior, N: e.N, q: e.q, L: e.L, W: e.W, S: e.S, rank: e.rank, kept: e.kept })),
    }));
    return { kind: 'SEARCH', path: 'halving', id: pos.id, seed: s, seeds, choice: unkey(tr.choice), visits: v, rounds: tr.rounds.map((rd) => rd.map(unkey)), rankings };
  }
  const out = await protocolMove({ gameState: replay(pos.moves), policy: ctx.policy, inference: ctx.inference, seeds });
  if (out.rounds) throw new HspStop('search', `${pos.id}: halving below ply 20`);
  const { v, total } = visitsOf(out.visitCounts);
  if (total !== N_SIMS) throw new HspStop('search', `${pos.id} seed ${s}: ${total} root visits`);
  const probs = readoutProbabilities(out.visitCounts, ctx.policy.moveTemp);
  const p = {};
  let sum = 0;
  for (const [k, x] of probs) { p[k] = x; sum += x; }
  if (!(Math.abs(sum - 1) < 1e-9) || !(p[out.moveKey] > 0)) throw new HspStop('readout', `${pos.id} seed ${s}: readout probabilities inconsistent (sum ${sum})`);
  return { kind: 'SEARCH', path: 'puct', id: pos.id, seed: s, seeds, visits: v, readout_p: p };
}

export async function measurePosition(ctx, pos, seeds = SEED_PAIRS) {
  const rows = [];
  const t = performance.now();
  rows.push(await measureM1(ctx.base, ctx.mirror, { id: pos.id, rec: { moves: pos.moves } }));
  for (const s of seeds) rows.push(await searchRow(ctx, pos, s));
  return { rows, seconds: (performance.now() - t) / 1000 };
}

const stable = (rows) => JSON.stringify(rows);

export async function contextFrom(base, kind) {
  const { MirrorAveragingInference } = await import('../../server/mirror_inference.js');
  const mirror = new MirrorAveragingInference(base);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== N_SIMS || policy.moveTemp !== 1.0 || policy.search !== 'protocol') throw new HspRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  return { kind, base, mirror, inference: finiteGuard(mirror), policy };
}

/** Run the measurement. `deps` exists for the build tests only (fake sessions, a gate stub); main() never passes it. */
export async function run(kind, opts, deps = {}) {
  const root = deps.root ?? REPO_ROOT;
  const gate = deps.gate ?? gateOpen;
  if (!gate(GATES[kind], root)) throw new HspRefusal(`${GATES[kind]} is closed`);
  for (const k of ['positions', 'out']) if (!opts[k]) throw new HspRefusal(`missing --${k}`);
  if (!deps.load && sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new HspRefusal(`${CARD_REL} is not revision ${CARD_REVISION}`);
  if (existsSync(opts.out)) throw new HspRefusal(`${opts.out} exists (one-shot)`);
  const doc = JSON.parse(readFileSync(opts.positions, 'utf8'));
  if (doc.kind !== kind) throw new HspRefusal(`positions are for ${doc.kind}, not ${kind}`);
  const load = deps.load ?? (async () => loadBase(await verifyHardPin()));
  const t0 = performance.now();
  const ctx = await contextFrom(await load(), kind);
  mkdirSync(opts.out, { recursive: true });
  const rowsPath = join(opts.out, 'hard.jsonl');
  const byId = new Map();
  const perPosition = [];
  for (const pos of doc.positions) {
    const { rows, seconds } = await measurePosition(ctx, pos);
    byId.set(pos.id, rows);
    perPosition.push({ id: pos.id, ply: pos.ply, seconds });
    for (const r of rows) appendFileSync(rowsPath, `${JSON.stringify(r)}\n`);
  }
  // I1: a fresh session, seed pair 1, byte-equal.
  const fresh = await contextFrom(await load(), kind);
  const i1 = [];
  for (const id of doc.integrity.i1) {
    const pos = doc.positions.find((p) => p.id === id);
    const { rows } = await measurePosition(fresh, pos, [1]);
    const same = stable(rows) === stable(byId.get(id).slice(0, 2));
    i1.push({ id, same });
    if (!same) throw new HspStop('I1', `${id}: the fresh session differs`);
  }
  // I3: Hard prefix plies re-searched with their generation seeds.
  const i3 = [];
  for (const r of doc.integrity_replay.filter((x) => x.mover === 'hard')) {
    const out = await protocolMove({ gameState: replay(r.moves_before), policy: ctx.policy, inference: ctx.inference, seeds: r.seeds });
    const same = out.moveKey === key(r.recorded);
    i3.push({ id: r.id, same });
    if (!same) throw new HspStop('I3', `${r.id}: protocolMove returned ${out.moveKey}, recorded ${key(r.recorded)}`);
  }
  const record = {
    schema: 'hard-same-position-hard/1', written_by: 'script', status: 'COMPLETED', kind, positions: doc.positions.length,
    positions_sha256: sha256(readFileSync(opts.positions)), per_position: perPosition, i1, i3,
    rows_sha256: sha256(readFileSync(rowsPath)), total_seconds: (performance.now() - t0) / 1000,
    node: process.version, pid: process.pid,
  };
  writeFileSync(join(opts.out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
  return record;
}

function parseArgs(argv) {
  const [cmd, kind, ...rest] = argv;
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i]?.startsWith('--') || rest[i + 1] === undefined) return null;
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  return { cmd, kind, opts };
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  if (!a || a.cmd !== 'run' || !GATES[a.kind]) {
    console.error('usage: node tests/hdd/hsp_measure.mjs run <smoke|study> --positions <f> --out <dir>');
    return 2;
  }
  try {
    await run(a.kind, a.opts);
    return 0;
  } catch (err) {
    if (err instanceof HspRefusal || err?.constructor?.name === 'MeasureRefusal') {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const step = err instanceof HspStop || err instanceof MeasureVoid ? err.step : 'crashed';
    console.error(`VOID at ${step}: ${err?.stack ?? err}`);
    if (a.opts.out && existsSync(a.opts.out) && !existsSync(join(a.opts.out, 'record.json'))) {
      writeFileSync(join(a.opts.out, 'record.json'), `${JSON.stringify({ schema: 'hard-same-position-hard/1', written_by: 'script', status: 'VOID', void: { step, detail: String(err?.message ?? err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return step === 'crashed' ? 1 : 3;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => { process.exitCode = code; });
}

export { TwixtState };

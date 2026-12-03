/**
 * Hard deeper-network card, revision 1 (docs/superpowers/2026-12-02-hard-deeper-network-card.md), Stage T (§6): the
 * Node timing driver. Run only by scripts/GPU/alphazero/hdn_timing.py `run`, behind HDN_TIMING_AUTHORIZED.
 *
 *   node tests/hdd/hdn_timing.mjs run --graphs <graphs.json> --out <dir>
 *
 * In one process, every graph through the product's own objects: AlphaZeroInference (one ONNX Runtime session with
 * default options, as server/inference.js opens it), MirrorAveragingInference, and the shipped `protocolMove`.
 *   H      the deployed pair 627c8d774df838a8, pinned and validated by the product resolver (verifyHardPin);
 *   G6     the deployed MLX state re-exported by the same exporter as the timing graphs;
 *   G9/G12 the deeper timing graphs with nonzero added blocks;   G12id  the identity start (descriptive only).
 * Order of work:
 *   1. bindings: the gate (read as text), the card, the committed boards and schedule (pinned), each graph's files;
 *   2. G6 parity against H on all 64 boards, both orientations, raw logits and value (compare.mjs's S2 tolerances);
 *   3. the frozen warm-up, then the frozen timed schedule, cell by cell. Every cell on board i uses board i's seed pair
 *      whatever the graph, budget or repetition. A SEARCH cell times protocolMove only; a LAT cell times 50 shipped
 *      (mirror-averaged) evaluations of the board's legal moves.
 *   4. checks on every search (VOID on any failure): the returned nSimulations is the budget; the root visits sum to the
 *      budget; at plies >= 20 the root visits equal, move by move, the allotments root halving's own schedule gives for
 *      the returned rounds (so the search did exactly that work); at plies < 20 no rounds are returned. Afterwards,
 *      each search cell's root visits must be identical in both repetitions (determinism).
 * Exit (process.exitCode): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED, 1 crash. Times only: no game is played.
 */
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove as shippedProtocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { MirrorAveragingInference, mirrorBoardHWC, mirrorMoves } from '../../server/mirror_inference.js';
import { REPO_ROOT } from './hsp_common.mjs';

export const CARD_REL = 'docs/superpowers/2026-12-02-hard-deeper-network-card.md';
export const CARD_SHA256 = '8add16d701fe0b05c69d6657a9c945ad5b972366841310affae97f211d4a431a';
export const GATE_REL = 'scripts/GPU/alphazero/hdn_timing_authorization.py';
export const GATE = 'HDN_TIMING_AUTHORIZED';
export const BUILD_REL = 'docs/superpowers/evidence/hard-deeper-timing-build';
export const BOARDS_REL = `${BUILD_REL}/boards.json`;
export const SCHEDULE_REL = `${BUILD_REL}/schedule.json`;
export const PINS_REL = `${BUILD_REL}/pins.json`;
export const GRAPHS = Object.freeze(['H', 'G6', 'G9', 'G12', 'G12id']);
export const LADDER = Object.freeze([200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80]);
/** compare.mjs S2 (MLX vs ONNX across runtimes); here two ONNX graphs in one runtime. */
export const PARITY_TOL = Object.freeze({ maxLogit: 1e-4, meanLogit: 1e-5, maxValue: 1e-4 });

export class TimingRefusal extends Error {}
export class TimingVoid extends Error {
  constructor(step, message) {
    super(message);
    this.step = step;
  }
}

export const sha256 = (b) => createHash('sha256').update(b).digest('hex');
const key = (m) => `${m[0]},${m[1]}`;

export function gateOpen(root = REPO_ROOT) {
  return new RegExp(`^${GATE} = True$`, 'm').test(readFileSync(join(root, GATE_REL), 'utf8'));
}

export function replay(moves) {
  let s = new TwixtState();
  for (const m of moves) {
    if (!s.legalMoves().some((x) => x[0] === m[0] && x[1] === m[1])) throw new TimingVoid('board', `${key(m)} illegal at ply ${s.ply}`);
    s = s.applyMove([m[0], m[1]]);
  }
  return s;
}

const bitLength = (x) => (x <= 0 ? 0 : 32 - Math.clz32(x));

/**
 * The root visits root halving's own schedule gives (server/root_halving.js), from the rounds it returned: rounds
 * before the last, floor(n / (R x survivors)) each, R = bitLength(first round size - 1); the last round, the remainder
 * split evenly with the extra visits to its first entries. Also checks the rounds' shape.
 */
export function expectedHalvingVisits(n, rounds) {
  if (!Array.isArray(rounds) || rounds.length === 0) throw new TimingVoid('visits', 'no halving rounds returned');
  const R = bitLength(rounds[0].length - 1);
  if (rounds.length !== Math.max(R, 1)) throw new TimingVoid('visits', `${rounds.length} rounds for ${rounds[0].length} candidates`);
  for (let i = 1; i < rounds.length; i++) {
    const prev = new Set(rounds[i - 1]);
    if (rounds[i].length !== Math.ceil(rounds[i - 1].length / 2) || !rounds[i].every((k) => prev.has(k))) {
      throw new TimingVoid('visits', `round ${i} is not the top half of round ${i - 1}`);
    }
  }
  const exp = new Map();
  let used = 0;
  for (let i = 0; i < rounds.length - 1; i++) {
    const each = Math.floor(n / (R * rounds[i].length));
    for (const k of rounds[i]) exp.set(k, (exp.get(k) ?? 0) + each);
    used += each * rounds[i].length;
  }
  const last = rounds[rounds.length - 1];
  const rem = n - used;
  const each = Math.floor(rem / last.length);
  const extra = rem % last.length;
  last.forEach((k, i) => exp.set(k, (exp.get(k) ?? 0) + each + (i < extra ? 1 : 0)));
  return exp;
}

/** Card §6.2 / the build approval: the search did exactly the requested work, read from the returned root visits. */
export function checkSearch(out, budget, ply) {
  if (out.nSimulations !== budget) throw new TimingVoid('budget', `nSimulations ${out.nSimulations}, budget ${budget}`);
  let total = 0;
  for (const [, v] of out.visitCounts) total += v;
  if (total !== budget) throw new TimingVoid('visits', `root visits ${total}, budget ${budget}`);
  if (ply >= 20) {
    const exp = expectedHalvingVisits(budget, out.rounds);
    for (const [k, v] of out.visitCounts) {
      if (v !== (exp.get(k) ?? 0)) throw new TimingVoid('visits', `${k}: ${v} root visits, halving's schedule gives ${exp.get(k) ?? 0}`);
    }
    for (const k of exp.keys()) if (!out.visitCounts.has(k)) throw new TimingVoid('visits', `${k} scheduled but not a root move`);
  } else if (out.rounds != null) {
    throw new TimingVoid('visits', 'halving rounds below ply 20');
  }
  const pairs = [...out.visitCounts].filter(([, v]) => v > 0).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return { total, visits_sha256: sha256(JSON.stringify(pairs)), rounds: out.rounds ? out.rounds.map((r) => r.length) : null };
}

function finiteGuard(inference) {
  return {
    async evaluate(hwc, moves) {
      const out = await inference.evaluate(hwc, moves);
      if (!Number.isFinite(out?.value)) throw new TimingVoid('inference', `non-finite value ${out?.value}`);
      for (const m of moves) if (!Number.isFinite(out.priors?.get(key(m)))) throw new TimingVoid('inference', `non-finite prior for ${key(m)}`);
      return out;
    },
  };
}

/** Counts shipped (mirror-averaged) evaluations; each is two ONNX runs. */
function counting(inner) {
  const c = { n: 0 };
  return { c, inference: { async evaluate(h, m) { c.n += 1; return inner.evaluate(h, m); } } };
}

/** The real loads: H through the product resolver; each timing graph from its pinned files. Never called by the tests. */
async function loadReal(root, graphsDoc) {
  const { verifyHardPin, loadBase } = await import('./hdd_measure.mjs');
  const { AlphaZeroInference } = await import('../../server/inference.js');
  const model = await verifyHardPin(root);
  const bases = { H: await loadBase(model) };
  for (const g of GRAPHS.slice(1)) {
    const info = graphsDoc[g];
    const graph = join(info.dir, 'model.onnx');
    if (sha256(readFileSync(graph)) !== info.graph_sha256 || sha256(readFileSync(join(info.dir, 'model.onnx.data'))) !== info.data_sha256) {
      throw new TimingRefusal(`${g}: the ONNX files are not the ones the build recorded`);
    }
    const b = new AlphaZeroInference(graph);
    await b.load();
    if (JSON.stringify(b.session.inputNames) !== JSON.stringify(bases.H.session.inputNames)
      || JSON.stringify(b.session.outputNames) !== JSON.stringify(bases.H.session.outputNames) || b.maxMoves !== bases.H.maxMoves) {
      throw new TimingVoid('contract', `${g}: inputs, outputs or maxMoves differ from the deployed session's`);
    }
    bases[g] = b;
  }
  const ort = createRequire(join(root, 'server', 'inference.js'))('onnxruntime-node/package.json').version;
  return { bases, ort };
}

export async function parity(baseH, baseG6, boards) {
  let maxLogit = 0;
  let sumLogit = 0;
  let nLogit = 0;
  let maxValue = 0;
  for (const b of boards) {
    const s = replay(b.moves);
    const legal = s.legalMoves().map(([r, c]) => [r, c]);
    const hwc = s.toTensorHWC();
    for (const [h, mv] of [[hwc, legal], [mirrorBoardHWC(hwc), mirrorMoves(legal)]]) {
      const a = await baseH.evaluateRaw(h, mv);
      const g = await baseG6.evaluateRaw(h, mv);
      if (a.logits.length !== mv.length || g.logits.length !== mv.length) throw new TimingVoid('parity', `board ${b.index}: missing logits`);
      for (let i = 0; i < mv.length; i++) {
        const d = Math.abs(a.logits[i] - g.logits[i]);
        if (!Number.isFinite(d)) throw new TimingVoid('parity', `board ${b.index}: non-finite logit`);
        maxLogit = Math.max(maxLogit, d);
        sumLogit += d;
        nLogit += 1;
      }
      maxValue = Math.max(maxValue, Math.abs(a.value - g.value));
    }
  }
  const out = { boards: boards.length, max_logit: maxLogit, mean_logit: sumLogit / nLogit, max_value: maxValue, tolerances: PARITY_TOL };
  out.ok = maxLogit <= PARITY_TOL.maxLogit && out.mean_logit <= PARITY_TOL.meanLogit && maxValue <= PARITY_TOL.maxValue;
  if (!out.ok) throw new TimingVoid('parity', `G6 differs from the deployed pair: ${JSON.stringify(out)}`);
  return out;
}

async function timeLatency(inference, board, n) {
  const s = replay(board.moves);
  const legal = s.legalMoves().map(([r, c]) => [r, c]);
  const hwc = s.toTensorHWC();
  const t = performance.now();
  for (let i = 0; i < n; i++) await inference.evaluate(hwc, legal);
  return (performance.now() - t) / 1000;
}

/**
 * Run Stage T's timing. `deps` exists for the build tests only (fake inference, small boards and schedules, a gate
 * stub, a protocolMove spy); main() never passes it.
 */
export async function run(opts, deps = {}) {
  const root = deps.root ?? REPO_ROOT;
  if (!(deps.gate ?? gateOpen)(root)) throw new TimingRefusal(`${GATE} is closed`);
  for (const k of ['graphs', 'out']) if (!opts[k]) throw new TimingRefusal(`missing --${k}`);
  if (existsSync(opts.out)) throw new TimingRefusal(`${opts.out} exists (one-shot)`);
  let boardsDoc;
  let sched;
  if (deps.boards) {
    boardsDoc = deps.boards;
    sched = deps.schedule;
  } else {
    if (sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new TimingRefusal(`${CARD_REL} is not revision 1`);
    const pins = JSON.parse(readFileSync(join(root, PINS_REL), 'utf8'));
    for (const rel of [BOARDS_REL, SCHEDULE_REL]) {
      if (sha256(readFileSync(join(root, rel))) !== pins[rel]) throw new TimingRefusal(`${rel} is not the pinned build file`);
    }
    boardsDoc = JSON.parse(readFileSync(join(root, BOARDS_REL), 'utf8'));
    sched = JSON.parse(readFileSync(join(root, SCHEDULE_REL), 'utf8'));
  }
  const graphsDoc = deps.graphs ?? JSON.parse(readFileSync(opts.graphs, 'utf8'));
  const pm = deps.protocolMove ?? shippedProtocolMove;
  const t0 = performance.now();
  const { bases, ort } = deps.load ? await deps.load() : await loadReal(root, graphsDoc);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== sched.base_sims || policy.moveTemp !== 1.0 || policy.search !== 'protocol') throw new TimingRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  const inf = {};
  for (const g of GRAPHS) inf[g] = counting(finiteGuard(new MirrorAveragingInference(bases[g])));

  mkdirSync(opts.out, { recursive: true });
  const rowsPath = join(opts.out, 'rows.jsonl');
  const par = await parity(bases.H, bases.G6, boardsDoc.boards);

  const cell = async (phaseOfRun, rep, board, kind, g, budget, nLat) => {
    const { c, inference } = inf[g];
    const before = c.n;
    const row = { phase_of_run: phaseOfRun, rep, board: board.index, ply: board.ply, phase: board.phase, kind, graph: g, budget };
    if (kind === 'LAT') {
      row.seconds = await timeLatency(inference, board, nLat);
      row.evaluations = c.n - before;
      if (row.evaluations !== nLat) throw new TimingVoid('latency', `${row.evaluations} evaluations, expected ${nLat}`);
    } else {
      const gameState = replay(board.moves);
      const t = performance.now();
      const out = await pm({ gameState, policy: { ...policy, nSims: budget }, inference, seeds: board.seeds });
      row.seconds = (performance.now() - t) / 1000;
      row.evaluations = c.n - before;
      Object.assign(row, checkSearch(out, budget, board.ply));
    }
    appendFileSync(rowsPath, `${JSON.stringify(row)}\n`);
    return row;
  };

  const tw = performance.now();
  for (const w of sched.warmup) {
    const board = boardsDoc.warmup[w.board];
    await cell('warmup', null, board, 'SEARCH', w.graph, sched.base_sims);
    await cell('warmup', null, board, 'LAT', w.graph, null, sched.warmup_evals);
  }
  const warmupSeconds = (performance.now() - tw) / 1000;
  const byIndex = new Map(boardsDoc.boards.map((b) => [b.index, b]));
  const timed = [];
  for (const e of sched.timed) timed.push(await cell('timed', e.rep, byIndex.get(e.board), e.kind, e.graph, e.budget, sched.latency_evals));
  // Determinism: each search cell's root visits identical in every repetition.
  const seen = new Map();
  for (const r of timed.filter((x) => x.kind === 'SEARCH')) {
    const k = `${r.graph}/${r.budget}/${r.board}`;
    if (!seen.has(k)) seen.set(k, r.visits_sha256);
    else if (seen.get(k) !== r.visits_sha256) throw new TimingVoid('determinism', `${k}: root visits differ between repetitions`);
  }
  const record = {
    schema: 'hard-deeper-timing-node/1', written_by: 'script', status: 'COMPLETED', card_sha256: CARD_SHA256,
    parity: par, warmup_seconds: warmupSeconds, total_seconds: (performance.now() - t0) / 1000,
    rows: timed.length, rows_sha256: sha256(readFileSync(rowsPath)), node: process.version, onnxruntime_node: ort, pid: process.pid,
  };
  writeFileSync(join(opts.out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
  return record;
}

function parseArgs(argv) {
  const [cmd, ...rest] = argv;
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i]?.startsWith('--') || rest[i + 1] === undefined) return null;
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  return cmd === 'run' ? opts : null;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!opts) {
    console.error('usage: node tests/hdd/hdn_timing.mjs run --graphs <graphs.json> --out <dir>');
    return 2;
  }
  try {
    await run(opts);
    return 0;
  } catch (err) {
    if (err instanceof TimingRefusal || err?.constructor?.name === 'MeasureRefusal') {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const step = err instanceof TimingVoid ? err.step : 'crashed';
    console.error(`VOID at ${step}: ${err?.stack ?? err}`);
    if (opts.out && existsSync(opts.out) && !existsSync(join(opts.out, 'record.json'))) {
      writeFileSync(join(opts.out, 'record.json'), `${JSON.stringify({ schema: 'hard-deeper-timing-node/1', written_by: 'script', status: 'VOID', void: { step, detail: String(err?.message ?? err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return step === 'crashed' ? 1 : 3;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => { process.exitCode = code; });
}

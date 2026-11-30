/**
 * Hard context-sensitivity probe (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1,
 * §1, §7 step 5): Hard's raw and mirror-averaged readouts on the frozen items, in a SEPARATE Node process. The deployed
 * server is not touched. Gated by HCS_SCORE_AUTHORIZED (scripts/GPU/alphazero/hcs_authorization.py); run only by
 * hcs_probe.run_score, after every lockstep check has finished and the items are admitted.
 *
 *   node tests/hdd/hcs_hard_score.mjs --items <items.json> --admitted <admission.json> --order <order.json> \
 *        --model-dir <models/627c8d774df838a8> --out <hard_scores.json>
 *
 * Each position is evaluated ONCE through the product's own MirrorAveragingInference over the product's own
 * AlphaZeroInference (unchanged): exactly two ONNX runs, the position and its left-right mirror. A recording wrapper
 * around the ONNX session keeps each run's raw `policy_logits`: the first run's logits at A and B are the
 * single-orientation readout; the second run's at the mirrored cells are reported; the mirror-averaged priors come
 * from the product's own averaging. Hard's value output is not read.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { MirrorAveragingInference } from '../../server/mirror_inference.js';
import { replay } from './hdd_verify.mjs';

export const HARD_MODEL_ID = '627c8d774df838a8';
export const ORT_VERSION = '1.23.2';
const GATE_REL = 'scripts/GPU/alphazero/hcs_authorization.py';
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../..');

export class Refused extends Error {}

export function gateOpen(root = ROOT) {
  return /^HCS_SCORE_AUTHORIZED = True$/m.test(fs.readFileSync(path.join(root, GATE_REL), 'utf8'));
}

/** Wraps an ONNX session: every run's policy_logits copied into `sink`, the result returned unchanged. */
export function recordingSession(session, sink) {
  return {
    inputNames: session.inputNames,
    outputNames: session.outputNames,
    async run(feeds) {
      const r = await session.run(feeds);
      sink.push(Float32Array.from(r.policy_logits.data));
      return r;
    },
  };
}

const key = ([r, c]) => `${r},${c}`;

/** Score every admitted unit in `order` (an array of [id, "P1"|"P2"]); `inference` is a loaded AlphaZeroInference. */
export async function scoreUnits(items, admitted, order, inference) {
  const sink = [];
  inference.session = recordingSession(inference.session, sink);
  const mirror = new MirrorAveragingInference(inference);
  const byId = new Map(items.map((it) => [it.id, it]));
  const units = [];
  let runs = 0;
  for (const [id, pos] of order) {
    if (!admitted.has(id)) continue;
    const it = byId.get(id);
    if (!it) throw new Error(`unknown item ${id}`);
    const s = replay(it[pos]);
    if (s.toMove !== it.colour) throw new Error(`${id} ${pos}: ${s.toMove} to move, expected ${it.colour}`);
    const legal = s.legalMoves();
    const ia = legal.findIndex((m) => m[0] === it.A[0] && m[1] === it.A[1]);
    const ib = legal.findIndex((m) => m[0] === it.B[0] && m[1] === it.B[1]);
    if (ia < 0 || ib < 0) throw new Error(`${id} ${pos}: A or B is not a legal move`);
    sink.length = 0;
    const res = await mirror.evaluate(s.toTensorHWC(), legal);
    if (sink.length !== 2) throw new Error(`${id} ${pos}: ${sink.length} ONNX runs, expected 2`);
    runs += 2;
    const [ident, mirr] = sink;           // mirrorMoves keeps the index: mirr[j] is the logit of mirror(legal[j])
    let top = 0;
    for (let j = 1; j < legal.length; j++) if (ident[j] > ident[top]) top = j;
    const u = {
      id, pos, colour: s.toMove,
      rawA: ident[ia], rawB: ident[ib], refA: mirr[ia], refB: mirr[ib],
      pmA: res.priors.get(key(it.A)), pmB: res.priors.get(key(it.B)), top1: legal[top],
    };
    for (const k of ['rawA', 'rawB', 'refA', 'refB', 'pmA', 'pmB']) {
      if (!Number.isFinite(u[k])) throw new Error(`${id} ${pos}: non-finite ${k}`);
    }
    units.push(u);
  }
  return { units, runs };
}

const sha256 = (file) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

/** Runtime and model pins (card §1): onnxruntime-node 1.23.2; the manifest's model id and both file digests. */
export function checkPins(modelDir, root = ROOT) {
  const ort = JSON.parse(fs.readFileSync(path.join(root, 'node_modules/onnxruntime-node/package.json'), 'utf8')).version;
  if (ort !== ORT_VERSION) throw new Refused(`onnxruntime-node ${ort}, card ${ORT_VERSION}`);
  const man = JSON.parse(fs.readFileSync(path.join(modelDir, 'manifest.json'), 'utf8'));
  if (man.model_id !== HARD_MODEL_ID) throw new Refused(`model id ${man.model_id}, card ${HARD_MODEL_ID}`);
  const g = sha256(path.join(modelDir, man.graph.filename));
  const d = sha256(path.join(modelDir, man.external_data.filename));
  if (g !== man.graph.sha256 || d !== man.external_data.sha256) throw new Refused('model files differ from the manifest');
  return { onnxruntime_node: ort, model_id: man.model_id, graph_sha256: g, data_sha256: d };
}

async function loadReal(modelDir) {
  const { AlphaZeroInference } = await import('../../server/inference.js');
  const inf = new AlphaZeroInference(path.join(modelDir, 'model.onnx'));
  await inf.load();
  return inf;
}

export async function main(argv, { root = ROOT, load = loadReal, pins = checkPins } = {}) {
  const opts = {};
  for (let i = 0; i < argv.length; i += 2) opts[argv[i].replace(/^--/, '')] = argv[i + 1];
  for (const k of ['items', 'admitted', 'order', 'model-dir', 'out']) if (!opts[k]) throw new Refused(`missing --${k}`);
  if (!gateOpen(root)) throw new Refused('HCS_SCORE_AUTHORIZED is closed');
  if (fs.existsSync(opts.out)) throw new Refused(`${opts.out} exists (one-shot)`);
  const runtime = pins(opts['model-dir'], root);
  const { items } = JSON.parse(fs.readFileSync(opts.items, 'utf8'));
  const adm = JSON.parse(fs.readFileSync(opts.admitted, 'utf8'));
  if (adm.void && adm.void.length) throw new Refused('the admission is VOID');
  const { order } = JSON.parse(fs.readFileSync(opts.order, 'utf8'));
  const t0 = Date.now();
  const inference = await load(opts['model-dir']);
  const { units, runs } = await scoreUnits(items, new Set(adm.admitted), order, inference);
  const rec = { schema: 'hard-context-sensitivity-hard/1', runtime, units, runs, seconds: (Date.now() - t0) / 1000 };
  fs.writeFileSync(opts.out, JSON.stringify(rec) + '\n', { flag: 'wx' });
  return rec;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main(process.argv.slice(2)).then(
    (r) => { console.log(`hard units ${r.units.length}, runs ${r.runs}`); },
    (e) => { console.error(`${e instanceof Refused ? 'REFUSED' : 'ERROR'}: ${e.message}`); process.exit(e instanceof Refused ? 4 : 3); },
  );
}

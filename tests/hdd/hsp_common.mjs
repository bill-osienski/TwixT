/**
 * Hard-teacher same-position divergence study: the Node side of the schedule (scripts/GPU/alphazero/hsp_schedule.py),
 * value for value (cross-checked by tests/hdd/test_hsp.mjs), the gates, and the shared pins. Model-free.
 */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { canonical } from '../htb_integration/teacher_bench.mjs';

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const CARD_REL = 'docs/superpowers/2026-11-30-hard-teacher-same-position-divergence-card.md';
/** Card revision 2 (the user's quota amendment 2026-12-01, ledger Post-closure entry 106); revision 1 was 4143d1dd. */
export const CARD_REVISION = 2;
export const CARD_SHA256 = '883da3ce3029a8875b0f34cb75719440632adbaee14e05e5af77db241a93c5fc';
export const GATE_REL = 'scripts/GPU/alphazero/hsp_authorization.py';
/** schedule_r2.json: the revision-2 quotas; its pools are byte-identical to schedule.json's (revision 1, 9d2e4e8a, the smoke's). */
export const SCHEDULE_REL = 'docs/superpowers/evidence/hard-same-position-schedule/schedule_r2.json';
export const SCHEDULE_SHA256 = '268e5a473f17313dafa0d8f4fde143242eee8645ea3d3dba9607c79f58ed4538';
export const KEYS_REL = 'docs/superpowers/evidence/hard-same-position-schedule/exclusion_keys.txt';
export const KEYS_SHA256 = 'd3107dcc5e9645aebe2fb991324b2a090e025a9a961789262755b5a2bd1e5bc5';
export const NS = Object.freeze({ study: 'hard-same-position/20261130', smoke: 'hard-same-position/20261130/smoke' });
export const STAGES = Object.freeze({ opening: [6, 19], middle: [20, 39], late: [40, 59] });
export const COLOURS = Object.freeze(['red', 'black']);
export const ROLES = Object.freeze(['hard', 'teacher']);
export const SUBCELLS = Object.freeze(Object.keys(STAGES).flatMap((st) => COLOURS.flatMap((co) => ROLES.map((ro) => Object.freeze([st, co, ro])))));
/** Revision 2: the study drops plies 40-59 (late quota 0) and takes 80 per subcell at plies 20-39; the smoke is unchanged. */
export const QUOTA = Object.freeze({ study: { opening: 40, middle: 80, late: 0 }, smoke: { opening: 2, middle: 4, late: 4 } });
export const SMOKE_MAX_ATTEMPTS = 120;
export const ORT_VERSION = '1.23.2';
/** The deployed Hard pin and its verifier are the defence measurement's (tests/hdd/hdd_measure.mjs), unchanged. */
export { HARD, verifyHardPin } from './hdd_measure.mjs';
const LAST = 23;

export const sha256 = (b) => createHash('sha256').update(b).digest('hex');
export const key = (m) => `${m[0]},${m[1]}`;
export const unkey = (k) => k.split(',').map(Number);
export const cmpRC = (a, b) => a[0] - b[0] || a[1] - b[1];
export const subcellName = (sc) => `${sc[0]}/${sc[1]}/${sc[2]}`;
export const other = (c) => (c === 'red' ? 'black' : 'red');
export const hardColour = (sc) => (sc[2] === 'hard' ? sc[1] : other(sc[1]));
export const quota = (kind, sc) => QUOTA[kind][sc[0]];
/** Quota-0 subcells are full before the first slot, so the round-robin never visits them (hsp_schedule.initial_filled). */
export const initialFilled = (kind) => new Set(SUBCELLS.flatMap((sc, i) => (quota(kind, sc) === 0 ? [i] : [])));

export class HspRefusal extends Error {}
export class HspStop extends Error {
  constructor(step, message) {
    super(message);
    this.step = step;
  }
}

/** A gate is open only if its line reads exactly `NAME = True` (the Python gate file, read as text). */
export function gateOpen(name, root = REPO_ROOT) {
  const text = readFileSync(join(root, GATE_REL), 'utf8');
  return new RegExp(`^${name} = True$`, 'm').test(text);
}

export function targetPly(ns, slot, sc) {
  const [lo, hi] = STAGES[sc[0]];
  const parity = sc[1] === 'red' ? 0 : 1;
  const plies = [];
  for (let p = lo; p <= hi; p++) if (p % 2 === parity) plies.push(p);
  const h = sha256(`${ns}/target/slot ${slot}`);
  return plies[Number(BigInt(`0x${h.slice(0, 12)}`) % BigInt(plies.length))];
}

export function hardSeeds(ns, slot, colour, ply) {
  if (!COLOURS.includes(colour)) throw new Error(`colour ${colour}`);
  const h = sha256(`${ns}/generate/slot ${slot}/hard ${colour}/ply ${ply}`);
  return { search: parseInt(h.slice(0, 12), 16), readout: parseInt(h.slice(12, 24), 16) };
}

export function measureSeeds(ns, posId, s) {
  const h = sha256(`${ns}/measure/${posId}/seed ${s}`);
  return { search: parseInt(h.slice(0, 12), 16), readout: parseInt(h.slice(12, 24), 16) };
}

/** The next subcell index after `prev` (cyclic; -1 before the first slot) that is not full; null when all are. */
export function nextSubcell(prev, filled) {
  const n = SUBCELLS.length;
  for (let k = 1; k <= n; k++) {
    const i = (prev + k) % n;
    if (!filled.has(i)) return i;
  }
  return null;
}

export function replay(moves) {
  let s = new TwixtState();
  for (const m of moves) {
    if (!s.legalMoves().some((x) => x[0] === m[0] && x[1] === m[1])) throw new HspStop('illegal', `${key(m)} illegal at ply ${s.ply}`);
    s = s.applyMove([m[0], m[1]]);
  }
  return s;
}

const TRANSFORMS = [(r, c) => [r, c], (r, c) => [r, LAST - c], (r, c) => [LAST - r, c], (r, c) => [LAST - r, LAST - c]];

/** hsp_schedule.position_key, byte for byte: any ply, minimised over the four goal-preserving symmetries. */
export function positionKeyOfState(s) {
  const cs = canonical(s);
  const keys = TRANSFORMS.map((f) => {
    const pegs = {};
    const br = {};
    for (const col of COLOURS) {
      pegs[col] = cs.pegs[col].map(([r, c]) => f(r, c)).sort(cmpRC);
      br[col] = cs.bridges[col].map(([a, b]) => [f(...a), f(...b)].sort(cmpRC)).sort((x, y) => cmpRC(x[0], y[0]) || cmpRC(x[1], y[1]));
    }
    return JSON.stringify([cs.to_move, pegs.red, pegs.black, br.red, br.black]);
  });
  return keys.reduce((a, b) => (b < a ? b : a));
}
export const positionKey = (moves) => positionKeyOfState(replay(moves));

/** The committed schedule, pinned; its pools are re-checked against the opening rule and the exclusion keys. */
export function loadSchedule(root = REPO_ROOT, { pin = true } = {}) {
  const text = readFileSync(join(root, SCHEDULE_REL));
  const keys = readFileSync(join(root, KEYS_REL));
  if (pin && sha256(text) !== SCHEDULE_SHA256) throw new HspRefusal(`schedule.json sha256 ${sha256(text)}, pinned ${SCHEDULE_SHA256}`);
  if (pin && sha256(keys) !== KEYS_SHA256) throw new HspRefusal(`exclusion_keys.txt sha256 ${sha256(keys)}, pinned ${KEYS_SHA256}`);
  return { sched: JSON.parse(text), excluded: new Set(keys.toString().split('\n').filter(Boolean)) };
}

/** openingAt in the given namespace (teacher_bench.mjs's rule). */
export function openingAt(ns, kind, index) {
  let s = new TwixtState();
  const moves = [];
  for (let k = 0; k < 4; k++) {
    const cands = s.legalMoves().filter(([r, c]) => r >= 4 && r <= 19 && c >= 4 && c <= 19).map(([r, c]) => [r, c]).sort(cmpRC);
    const h = sha256(`${ns}/${kind} ${index}/ply ${k}`);
    const mv = cands[parseInt(h.slice(0, 12), 16) % cands.length];
    moves.push(mv);
    s = s.applyMove(mv);
  }
  return moves;
}

/** A pool entry is the rule's opening at its index and is not an excluded position. */
export function poolEntryProblems(kind, entry, excluded) {
  const p = [];
  const moves = openingAt(NS[kind], `${kind} opening`, entry.index);
  if (JSON.stringify(moves) !== JSON.stringify(entry.moves)) p.push(`${kind} ${entry.index}: not the rule's opening`);
  const d = sha256(positionKey(entry.moves));
  if (d !== entry.key_sha256) p.push(`${kind} ${entry.index}: key digest differs from Node's`);
  if (excluded.has(d)) p.push(`${kind} ${entry.index}: excluded position`);
  return p;
}

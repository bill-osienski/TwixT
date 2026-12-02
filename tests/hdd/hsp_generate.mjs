/**
 * Hard-teacher same-position divergence study: the GENERATOR (card revision 2, §3.2-§3.3; ledger build clarification 3:
 * accepted positions are balanced by the engine due to move, one quota per colour x stage x role subcell).
 *
 * Per slot, in schedule order: the next subcell that is not full (cyclic), its target ply, the slot's pool opening.
 * Plies 4 .. t-1 are played: Hard EXACTLY AS SHIPPED (MirrorAveragingInference(AlphaZeroInference), protocolMove at the
 * product's hard policy, seeded per slot, colour and ply) on its colour, entry 65's teacher (hsp_teacher serve: the
 * benchmark teacher's serve loop, lockstep on every ply) on the other. THE GAME STOPS WHEN THE POSITION WITH t MOVES
 * MADE IS REACHED: no engine acts on it. A position terminal at or before t is TERMINAL, a repeat (four symmetries) is
 * DUPLICATE; for those only the reason and the wall time are kept. The winner is never computed. The teacher's value
 * and probability are dropped on receipt.
 *
 *   node tests/hdd/hsp_generate.mjs run <smoke|study> --out <dir> --teacher-python <py> --clone-root <dir> --soft-deadline-s <s>
 *
 * Writes <out>/slots.jsonl and <out>/record.json (create-only). Exit (process.exitCode): 0 COMPLETED or STOP_CAP /
 * STOP_ATTEMPTS / STOP_POOL (record.status), 2 USAGE, 3 VOID, 4 REFUSED, 1 crash.
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import { TeacherClient, canonDigest, teacherEnvProblems } from '../htb_integration/teacher_bench.mjs';
import { finiteGuard, loadBase } from './hdd_measure.mjs';
import {
  CARD_REL, CARD_REVISION, CARD_SHA256, HspRefusal, HspStop, NS, REPO_ROOT, SMOKE_MAX_ATTEMPTS, SUBCELLS, gateOpen, hardColour,
  hardSeeds, initialFilled, key, loadSchedule, nextSubcell, poolEntryProblems, positionKeyOfState, quota, sha256, subcellName,
  targetPly, verifyHardPin,
} from './hsp_common.mjs';

export const GATES = Object.freeze({ smoke: 'HSP_SMOKE_AUTHORIZED', study: 'HSP_GENERATE_AUTHORIZED' });

function checkReply(rep, state, what) {
  if (!rep || rep.ok !== true) throw new HspStop(rep?.stop ?? 'teacher', `${what}: ${rep?.detail ?? 'no reply'}`);
  if (rep.ply !== state.ply) throw new HspStop('canonical', `${what}: teacher at ply ${rep.ply}, driver at ${state.ply}`);
  if (rep.canon !== canonDigest(state)) throw new HspStop('canonical', `${what}: canonical state differs at ply ${state.ply}`);
}

function applyLegal(state, mv, who) {
  if (!Array.isArray(mv) || !state.legalMoves().some((m) => m[0] === mv[0] && m[1] === mv[1])) {
    throw new HspStop('illegal', `${who} chose ${mv}, illegal at ply ${state.ply}`);
  }
  return state.applyMove([mv[0], mv[1]]);
}

/** Hard as shipped, seeded by (namespace, slot, colour, ply). */
export function makeHard(inference, policy, ns) {
  return {
    async move(state, slot) {
      const seeds = hardSeeds(ns, slot, state.toMove, state.ply);
      const out = await protocolMove({ gameState: TwixtState.fromDict(state.toDict()), policy, inference, seeds });
      return out.moveKey.split(',').map(Number);
    },
  };
}

/** One prefix: from the opening to ply t, or TERMINAL earlier. The sampled position is never acted on. */
export async function playPrefix({ opening, target, hardCol, slot, hard, teacher }) {
  let state = new TwixtState();
  for (const mv of opening) state = applyLegal(state, mv, 'opening');
  checkReply(await teacher.request({ cmd: 'start', opening }), state, 'start');
  const moves = opening.map((m) => [m[0], m[1]]);
  while (state.ply < target) {
    if (state.isTerminal()) return { status: 'TERMINAL' };
    const ply = state.ply;
    let mv;
    if (state.toMove === hardCol) {
      mv = await hard.move(state, slot);
    } else {
      const rep = await teacher.request({ cmd: 'move' });
      if (!rep?.ok) throw new HspStop(rep?.stop ?? 'teacher', `move at ply ${ply}: ${rep?.detail ?? 'no reply'}`);
      mv = rep.move;                // rep.value and rep.prob are not kept
    }
    state = applyLegal(state, mv, state.toMove === hardCol ? 'hard' : 'teacher');
    checkReply(await teacher.request({ cmd: 'apply', move: mv }), state, `apply at ply ${ply}`);
    moves.push([mv[0], mv[1]]);
  }
  if (state.isTerminal()) return { status: 'TERMINAL' };
  return { status: 'POSITION', moves, state };
}

/**
 * The generation loop. `clock()` returns seconds since start; no slot starts at or after `softDeadlineS`. `emit` gets
 * each slot's record. Returns the stop status and the counts. `play` is injected by the build tests only.
 */
export async function generate({ kind, pool, hard, teacher, clock, softDeadlineS, maxAttempts = null, emit, play = playPrefix }) {
  const ns = NS[kind];
  const filled = initialFilled(kind);          // revision 2: quota-0 (late) subcells are never attempted
  const counts = SUBCELLS.map(() => 0);
  const attempts = SUBCELLS.map(() => 0);
  const reasons = SUBCELLS.map(() => ({ TERMINAL: 0, DUPLICATE: 0 }));
  const seen = new Set();
  let prev = -1;
  let slot = 0;
  let status = null;
  for (;;) {
    const idx = nextSubcell(prev, filled);
    if (idx === null) { status = 'COMPLETED'; break; }
    if (maxAttempts !== null && slot >= maxAttempts) { status = 'STOP_ATTEMPTS'; break; }
    if (slot >= pool.length) { status = 'STOP_POOL'; break; }
    if (clock() >= softDeadlineS) { status = 'STOP_CAP'; break; }
    const sc = SUBCELLS[idx];
    const target = targetPly(ns, slot, sc);
    const hardCol = hardColour(sc);
    const t0 = clock();
    const res = await play({ opening: pool[slot].moves, target, hardCol, slot, hard, teacher });
    const rec = { slot, subcell: subcellName(sc), opening_index: pool[slot].index, hard_colour: hardCol, target_ply: target };
    attempts[idx] += 1;
    if (res.status === 'POSITION') {
      const k = sha256(positionKeyOfState(res.state));
      if (seen.has(k)) {
        rec.status = 'DUPLICATE';
        reasons[idx].DUPLICATE += 1;
      } else {
        seen.add(k);
        rec.status = 'POSITION';
        rec.key_sha256 = k;
        rec.moves = res.moves;
        counts[idx] += 1;
        if (counts[idx] >= quota(kind, sc)) filled.add(idx);
      }
    } else {
      rec.status = 'TERMINAL';
      reasons[idx].TERMINAL += 1;
    }
    rec.seconds = clock() - t0;
    emit(rec);
    prev = idx;
    slot += 1;
  }
  const by = {};
  SUBCELLS.forEach((sc, i) => { by[subcellName(sc)] = { quota: quota(kind, sc), positions: counts[i], attempts: attempts[i], ...reasons[i] }; });
  return { status, slots: slot, positions: counts.reduce((a, b) => a + b, 0), by_subcell: by };
}

// ------------------------------------------------------------------------------------------------------------ CLI

function parseArgs(argv) {
  const [cmd, kind, ...rest] = argv;
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i]?.startsWith('--') || rest[i + 1] === undefined) return null;
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  return { cmd, kind, opts };
}

/** Every precondition that needs no model and no teacher. Throws HspRefusal. */
export function preconditions(kind, opts, { root = REPO_ROOT, gate = gateOpen } = {}) {
  if (!gate(GATES[kind], root)) throw new HspRefusal(`${GATES[kind]} is closed`);
  for (const k of ['out', 'teacher-python', 'clone-root', 'soft-deadline-s']) if (!opts[k]) throw new HspRefusal(`missing --${k}`);
  if (sha256(readFileSync(join(root, CARD_REL))) !== CARD_SHA256) throw new HspRefusal(`${CARD_REL} is not revision ${CARD_REVISION}`);
  const { sched, excluded } = loadSchedule(root);
  const pool = sched.pools[kind];
  const problems = pool.flatMap((e) => poolEntryProblems(kind, e, excluded));
  if (problems.length) throw new HspRefusal(`schedule pool: ${problems.slice(0, 3).join('; ')}`);
  if (existsSync(opts.out)) throw new HspRefusal(`${opts.out} exists (one-shot)`);
  return { pool };
}

let activeTeacher = null;

async function run(kind, opts) {
  const { pool } = preconditions(kind, opts);
  const model = await verifyHardPin();                 // before any weights load; also checks onnxruntime-node
  const t0 = performance.now();
  const clock = () => (performance.now() - t0) / 1000;
  const stage = kind === 'smoke' ? 'smoke' : 'generate';
  const teacher = TeacherClient.spawn(opts['teacher-python'], ['-B', '-m', 'scripts.GPU.alphazero.hsp_teacher', 'serve', '--stage', stage, '--clone-root', opts['clone-root']], {
    cwd: REPO_ROOT, env: { ...process.env, PYTHONPATH: '.' },
  });
  activeTeacher = teacher;
  const ready = await teacher.next().catch(() => null);
  if (ready?.refused === 'runtime') throw new HspRefusal(`teacher runtime: ${JSON.stringify(ready.detail)}`);
  if (!ready?.ok || !ready.ready) throw new HspStop('teacher', `teacher did not start: ${JSON.stringify(ready).slice(0, 300)}`);
  const envProblems = teacherEnvProblems(ready.env);
  if (envProblems.length) throw new HspRefusal(`teacher runtime: ${envProblems.join('; ')}`);
  const { MirrorAveragingInference } = await import('../../server/mirror_inference.js');
  const base = await loadBase(model);
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== 200 || policy.moveTemp !== 1.0 || policy.search !== 'protocol') throw new HspRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  const hard = makeHard(finiteGuard(new MirrorAveragingInference(base)), policy, NS[kind]);
  mkdirSync(opts.out, { recursive: true });
  const startup = clock();
  const slotsPath = join(opts.out, 'slots.jsonl');
  const result = await generate({
    kind, pool, hard, teacher, clock, softDeadlineS: Number(opts['soft-deadline-s']),
    maxAttempts: kind === 'smoke' ? SMOKE_MAX_ATTEMPTS : null,
    emit: (rec) => appendFileSync(slotsPath, `${JSON.stringify(rec)}\n`),
  });
  await teacher.close();
  activeTeacher = null;
  const record = {
    schema: 'hard-same-position-generate/1', written_by: 'script', kind, namespace: NS[kind], ...result,
    startup_seconds: startup, total_seconds: clock(), soft_deadline_s: Number(opts['soft-deadline-s']),
    hard: { model_id: model.manifest.model_id, onnxruntime_node: model.ort, policy },
    teacher: { identity: ready.identity, pins: ready.teacher, env: ready.env, load_seconds: ready.load_seconds },
    node: process.version, pid: process.pid,
  };
  writeFileSync(join(opts.out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  if (!a || a.cmd !== 'run' || !GATES[a.kind]) {
    console.error('usage: node tests/hdd/hsp_generate.mjs run <smoke|study> --out <dir> --teacher-python <py> --clone-root <dir> --soft-deadline-s <s>');
    return 2;
  }
  try {
    await run(a.kind, a.opts);
    return 0;
  } catch (err) {
    if (activeTeacher && !activeTeacher.exited) activeTeacher.child.stdin.end();
    if (err instanceof HspRefusal || err?.constructor?.name === 'MeasureRefusal') {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const step = err instanceof HspStop ? err.step : (err?.step ?? 'crashed');
    console.error(`VOID at ${step}: ${err?.stack ?? err}`);
    if (a.opts.out && existsSync(a.opts.out) && !existsSync(join(a.opts.out, 'record.json'))) {
      writeFileSync(join(a.opts.out, 'record.json'), `${JSON.stringify({ schema: 'hard-same-position-generate/1', written_by: 'script', status: 'VOID', void: { step, detail: String(err?.message ?? err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return err instanceof HspStop || err?.constructor?.name === 'MeasureVoid' ? 3 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => { process.exitCode = code; });
}

export { key };

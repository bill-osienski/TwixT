/**
 * Hard-vs-teacher benchmark driver. Card: docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3
 * (frozen, sha256 2c809eb4…).
 *
 * The new Hard (627c8d774df838a8) and the previous Hard (78c16a31c3dba37f), each EXACTLY AS SHIPPED (product code:
 * resolveHardModel with its explicit manifest, MirrorAveragingInference(AlphaZeroInference), protocolMove at 200
 * simulations with the T 1.0 readout through ply 19 and root halving from ply 20), against entry 65's unchanged teacher
 * (scripts/GPU/alphazero/hard_bench_teacher.py: htb_bench_teacher's serve loop behind this card's gates), under our
 * rules and the product's game-end rule.
 *
 * The schedule is the committed, pinned docs/superpowers/evidence/hard-teacher-bench-schedule/schedule.json (300 match
 * openings, 1 smoke opening), re-verified here before anything loads. Per opening slot, four games in a fixed order:
 * new as Red, new as Black, previous as Red, previous as Black. The Hard side's seeds depend on stage, slot, colour and
 * ply only (common random numbers, card §5), never on the version.
 *
 * The game loop, the teacher client, the canonical-state cross-check and the non-finite guard are entry 65's
 * (teacher_bench.mjs, imported unchanged).
 *
 * Usage: node tests/htb_integration/hard_teacher_bench.mjs run <smoke|match> --teacher-python <py> --clone-root <dir> --kill-s <s>
 * Exit (process.exitCode; never process.exit, ledger entry 64): 0 COMPLETED, 2 USAGE, 3 VOID, 4 REFUSED.
 */
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { protocolMove } from '../../server/protocol_move.js';
import { resolvePolicy } from '../../server/readout_policy.js';
import {
  BenchRefusal, BenchStop, ORT_VERSION, TeacherClient, canonical, finiteGuard, ortVersion, playGame, teacherEnvProblems,
} from './teacher_bench.mjs';

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const NS = 'hard-teacher-bench/20261124';
export const CARD_REL = 'docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md';
export const CARD_SHA256 = '2c809eb4cf6ae375a1f0626cf77f8ce0188aff434bb62e71d5669eb98df777f6';
export const SCHEDULE_REL = 'docs/superpowers/evidence/hard-teacher-bench-schedule/schedule.json';
export const SCHEDULE_SHA256 = '81d0e1ac3678839712b253b1c72b64524d83631346910c0ec2b848c00b5c5c01';
export const KEYS_REL = 'docs/superpowers/evidence/hard-teacher-bench-schedule/exclusion_keys.txt';
export const KEYS_SHA256 = '8812f5a996384af40a94342bd5a979509b7354dfe4e1b3981ba40b2a9d7dbc35';
export const CENTRAL_MIN = 4;
export const CENTRAL_MAX = 19;
export const OPENING_PLIES = 4;
export const LAST = 23;
export const N_OPENINGS = { smoke: 1, match: 300 };
export const KILL_S = { smoke: 3600, match: 86400 };
export const RUN_REL = {
  smoke: 'docs/superpowers/evidence/hard-teacher-bench-smoke',
  match: 'docs/superpowers/evidence/hard-teacher-bench-match',
};
export const OUTER_REL = {
  smoke: 'docs/superpowers/evidence/hard-teacher-bench-smoke-run',
  match: 'docs/superpowers/evidence/hard-teacher-bench-match-run',
};
export const TIMING_REL = `${RUN_REL.smoke}/timing.json`;
/** The two subjects (card §4), each as shipped. Both artifact files are also verified by the product resolver. */
export const VERSIONS = Object.freeze({
  new: Object.freeze({
    model_id: '627c8d774df838a8',
    manifest: 'models/627c8d774df838a8/manifest.json',
    onnx_sha256: '3beaeed15a97f28c69e639b6c5ab2466f961a1aa75f232755e581d592fcb55af',
    data_sha256: 'cf78b17f7e9368e5be850ded8b41d3c13921f32bf54c3fab0273cfcb8489822f',
  }),
  prev: Object.freeze({
    model_id: '78c16a31c3dba37f',
    manifest: 'models/78c16a31c3dba37f/manifest.json',
    onnx_sha256: 'bc68a2742803a8466856fa353958b168becff1044dd387da001ddcaeb7e54f24',
    data_sha256: '317d7a7c0f704c5ab5527ff82599031911558dd04b522165b4bc4260b29f7f48',
  }),
});
export const GAME_ORDER = Object.freeze([['new', 'red'], ['new', 'black'], ['prev', 'red'], ['prev', 'black']]);

const sha256 = (s) => createHash('sha256').update(s).digest('hex');
const cmpRC = (a, b) => a[0] - b[0] || a[1] - b[1];
const git = (...args) => spawnSync('git', args, { cwd: REPO_ROOT, encoding: 'utf8' });

// ------------------------------------------------------------------------------------------- openings and keys

/** Opening `index` of `kind` in this card's namespace: entry 65's rule (central 16x16, sorted legal moves). */
export function openingAt(kind, index) {
  let s = new TwixtState();
  const moves = [];
  for (let k = 0; k < OPENING_PLIES; k++) {
    const cands = s.legalMoves()
      .filter(([r, c]) => r >= CENTRAL_MIN && r <= CENTRAL_MAX && c >= CENTRAL_MIN && c <= CENTRAL_MAX)
      .map(([r, c]) => [r, c])
      .sort(cmpRC);
    const h = sha256(`${NS}/${kind} ${index}/ply ${k}`);
    const mv = cands[parseInt(h.slice(0, 12), 16) % cands.length];
    moves.push(mv);
    s = s.applyMove(mv);
  }
  return moves;
}

const TRANSFORMS = [
  (r, c) => [r, c],
  (r, c) => [r, LAST - c],
  (r, c) => [LAST - r, c],
  (r, c) => [LAST - r, LAST - c],
];

/** hard_bench_schedule.position_key, in Node, byte for byte: the position after 4 plies, minimised over the four
 *  goal-preserving symmetries. */
export function positionKey(moves) {
  if (moves.length !== OPENING_PLIES) throw new Error(`a key is defined for ${OPENING_PLIES}-ply positions`);
  let s = new TwixtState();
  for (const m of moves) {
    if (!s.legalMoves().some((x) => x[0] === m[0] && x[1] === m[1])) throw new Error(`illegal ${m} at ply ${s.ply}`);
    s = s.applyMove([m[0], m[1]]);
  }
  const cs = canonical(s);
  const keys = TRANSFORMS.map((f) => {
    const pegs = {};
    const br = {};
    for (const col of ['red', 'black']) {
      pegs[col] = cs.pegs[col].map(([r, c]) => f(r, c)).sort(cmpRC);
      br[col] = cs.bridges[col].map(([a, b]) => [f(...a), f(...b)].sort(cmpRC)).sort((x, y) => cmpRC(x[0], y[0]) || cmpRC(x[1], y[1]));
    }
    return JSON.stringify([cs.to_move, pegs.red, pegs.black, br.red, br.black]);
  });
  return keys.reduce((a, b) => (b < a ? b : a));
}

export const keyDigest = (moves) => sha256(positionKey(moves));

/**
 * Every check of the committed schedule (card §5, §5.1), re-derived. Returns a list of problems ([] = pinned and
 * consistent): the file and key-set hashes; every opening is the rule's at its index; its key digest is Node's; no
 * two scheduled openings are equivalent; none is in the exclusion key set; every skipped index is justified; the
 * indices of each kind run contiguously from 0; the counts are the card's.
 */
export function scheduleProblems(schedText, keysText, { pin = true } = {}) {
  const p = [];
  if (pin && sha256(schedText) !== SCHEDULE_SHA256) p.push(`schedule.json sha256 ${sha256(schedText)}, pinned ${SCHEDULE_SHA256}`);
  if (pin && sha256(keysText) !== KEYS_SHA256) p.push(`exclusion_keys.txt sha256 ${sha256(keysText)}, pinned ${KEYS_SHA256}`);
  let sched;
  try {
    sched = JSON.parse(schedText);
  } catch {
    return [...p, 'schedule.json is not JSON'];
  }
  const excluded = new Set(keysText.split('\n').filter(Boolean));
  if (sched.namespace !== NS) p.push(`namespace ${sched.namespace}`);
  if (sched.card_sha256 !== CARD_SHA256) p.push('the schedule names another card');
  if (sched.exclusions?.keys_sha256 !== sha256(keysText)) p.push('the schedule names another exclusion key set');
  const accepted = new Map();
  const kinds = { smoke: 'smoke opening', match: 'opening' };
  for (const stage of ['smoke', 'match']) {
    const list = sched[stage] ?? [];
    if (list.length !== N_OPENINGS[stage]) p.push(`${stage}: ${list.length} openings, the card fixes ${N_OPENINGS[stage]}`);
    const skips = (sched.skipped ?? []).filter((s) => s.kind === kinds[stage]);
    const used = new Set([...list.map((o) => o.index), ...skips.map((s) => s.index)]);
    const top = Math.max(-1, ...used);
    for (let i = 0; i <= top; i++) if (!used.has(i)) p.push(`${stage}: index ${i} is neither scheduled nor skipped`);
    // walk in index order so "equivalent to an earlier accepted opening" is checked against the right set
    const events = [...list.map((o) => ({ ...o, accepted: true })), ...skips.map((s) => ({ ...s, accepted: false }))].sort((a, b) => a.index - b.index);
    let slot = 0;
    for (const e of events) {
      const moves = openingAt(kinds[stage], e.index);
      const d = keyDigest(moves);
      if (e.accepted) {
        if (JSON.stringify(e.moves) !== JSON.stringify(moves)) p.push(`${stage} ${e.slot}: not the rule's opening at index ${e.index}`);
        if (e.slot !== slot) p.push(`${stage}: slot ${e.slot} out of order`);
        if (e.key_sha256 !== d) p.push(`${stage} ${e.slot}: key digest differs from Node's`);
        if (excluded.has(d)) p.push(`${stage} ${e.slot}: equivalent to an excluded opening`);
        if (accepted.has(d)) p.push(`${stage} ${e.slot}: equivalent to ${accepted.get(d)}`);
        accepted.set(d, `${stage} ${slot}`);
        slot += 1;
      } else if (e.reason === 'excluded') {
        if (!excluded.has(d)) p.push(`${stage}: index ${e.index} skipped as excluded but is not`);
      } else if (e.reason === 'equivalent') {
        if (!accepted.has(d)) p.push(`${stage}: index ${e.index} skipped as equivalent to nothing earlier`);
      } else {
        p.push(`${stage}: index ${e.index} skipped for an unknown reason`);
      }
    }
  }
  return p;
}

export function loadSchedule(root = REPO_ROOT) {
  const schedText = readFileSync(join(root, SCHEDULE_REL), 'utf8');
  const keysText = readFileSync(join(root, KEYS_REL), 'utf8');
  return { schedText, keysText, sched: JSON.parse(schedText) };
}

// ------------------------------------------------------------------------------------------------- seeds and tasks

/** The Hard side's seeds for one move (card §5): stage, slot, colour and ply; the version is not an input. */
export function hardSeeds(stage, slot, colour, ply) {
  if (colour !== 'red' && colour !== 'black') throw new Error(`colour ${colour}`);
  const h = sha256(`${NS}/${stage}/opening ${slot}/hard ${colour}/ply ${ply}`);
  return { search: parseInt(h.slice(0, 12), 16), readout: parseInt(h.slice(12, 24), 16) };
}

/** Every game of a stage, in play order: slot by slot, GAME_ORDER within a slot. */
export function schedule(stage, sched) {
  const out = [];
  for (const o of sched[stage]) {
    for (const [version, colour] of GAME_ORDER) {
      out.push({ stage, slot: o.slot, version, colour, openingIndex: o.index, opening: o.moves });
    }
  }
  return out;
}

export const gameFileName = (t) => `slot_${String(t.slot).padStart(4, '0')}_${t.version}_${t.colour}.json`;

// ------------------------------------------------------------------------------------------------------ the players

/** One Hard version as shipped: protocolMove at the product's hard policy, seeded per move, every evaluation checked
 *  for non-finite output before it reaches the search (entry 65's Repair 2). */
export function makeHard(version, rawInference, policy) {
  const inference = finiteGuard(rawInference);
  return {
    version,
    async move(state, { stage, pair: slot }) {
      const seeds = hardSeeds(stage, slot, state.toMove, state.ply);
      const gameState = TwixtState.fromDict(state.toDict());
      const out = await protocolMove({ gameState, policy, inference, seeds });
      let visits = 0;
      for (const v of out.visitCounts.values()) visits += v;
      return { moveKey: out.moveKey, extra: { seeds, nSimulations: out.nSimulations, visits } };
    },
  };
}

/** One game: entry 65's playGame (lockstep, canonical cross-check, product end rule), its record re-labelled. */
export async function runGame({ task, hard, teacher }) {
  const rec = await playGame({
    stage: task.stage,
    task: { arm: task.version, pair: task.slot, game: task.colour === 'red' ? 0 : 1, studentColour: task.colour, openingIndex: task.openingIndex, opening: task.opening },
    student: hard,
    teacher,
  });
  return {
    schema: 'hard-teacher-bench-game/1',
    stage: task.stage,
    slot: task.slot,
    version: task.version,
    model_id: VERSIONS[task.version].model_id,
    hard_colour: task.colour,
    opening_index: task.openingIndex,
    opening: rec.opening,
    moves: rec.moves,
    plies: rec.plies,
    result: rec.result,
    hard_score: rec.student_score,
    termination: rec.termination,
    tb_draw_flag_ply: rec.tb_draw_flag_ply,
    tb_draw_flag_ply_reflected: rec.tb_draw_flag_ply_reflected,
    wall_ms: rec.wall_ms,
    per_move: rec.per_move.map((m) => ({ ...m, mover: m.mover === 'student' ? 'hard' : 'teacher' })),
  };
}

// ---------------------------------------------------------------------------------------------------------- the run

/** Match admission (card §9): the smoke's evidence is committed and unchanged at HEAD, with nothing untracked. */
export function smokeEvidenceProblems(g = git) {
  const p = [];
  const required = ['record.json', 'timing.json', 'progress.jsonl'].map((f) => `${RUN_REL.smoke}/${f}`)
    .concat(['outer.json', 'pgid.txt', 'idle_check.txt', 'bg_check.txt'].map((f) => `${OUTER_REL.smoke}/${f}`));
  for (const f of required) if (g('ls-files', '--error-unmatch', '--', f).status !== 0) p.push(`${f} is not committed`);
  const games = g('ls-files', '--', `${RUN_REL.smoke}/games`).stdout.trim().split('\n').filter(Boolean);
  if (games.length !== 4) p.push(`${games.length} committed smoke games, expected 4`);
  if (g('diff', '--quiet', 'HEAD', '--', RUN_REL.smoke, OUTER_REL.smoke).status !== 0) p.push('smoke evidence differs from HEAD');
  const others = g('ls-files', '--others', '--exclude-standard', '--', RUN_REL.smoke, OUTER_REL.smoke).stdout.trim();
  if (others) p.push(`untracked smoke evidence: ${others.split('\n').slice(0, 3).join(', ')}`);
  return p;
}

function parseArgs(argv) {
  const [cmd, stage, ...rest] = argv;
  const opts = {};
  for (let i = 0; i < rest.length; i += 2) {
    if (!rest[i]?.startsWith('--') || rest[i + 1] === undefined) return null;
    opts[rest[i].slice(2)] = rest[i + 1];
  }
  return { cmd, stage, opts };
}

let activeTeacher = null;

/** Every precondition that needs no model and no teacher, in order. Throws BenchRefusal. */
export async function preconditions(stage, opts, { gate } = {}) {
  const GATE = gate ?? (await import('./hard_teacher_bench_authorization.mjs'));
  const gateName = stage === 'smoke' ? 'HARD_BENCH_SMOKE_AUTHORIZED' : 'HARD_BENCH_MATCH_AUTHORIZED';
  if (GATE[gateName] !== true) throw new BenchRefusal(`${gateName} is closed`);
  for (const k of ['teacher-python', 'clone-root', 'kill-s']) if (!opts[k]) throw new BenchRefusal(`missing --${k}`);
  if (Number(opts['kill-s']) !== KILL_S[stage]) throw new BenchRefusal(`--kill-s ${opts['kill-s']} is not the card's ${KILL_S[stage]}`);
  if (sha256(readFileSync(join(REPO_ROOT, CARD_REL))) !== CARD_SHA256) throw new BenchRefusal(`${CARD_REL} is not the frozen revision 3`);
  const { schedText, keysText, sched } = loadSchedule();
  const sp = scheduleProblems(schedText, keysText);
  if (sp.length) throw new BenchRefusal(`schedule: ${sp.slice(0, 3).join('; ')}`);
  if (stage === 'match') {
    const ep = smokeEvidenceProblems();
    if (ep.length) throw new BenchRefusal(`smoke evidence: ${ep.join('; ')}`);
    const t = JSON.parse(readFileSync(join(REPO_ROOT, TIMING_REL), 'utf8'));
    if (t?.verdict !== 'LAUNCH_OK' || t.match_cap_s !== KILL_S.match) throw new BenchRefusal(`${TIMING_REL} is not LAUNCH_OK at the ${KILL_S.match} s cap`);
  }
  if (existsSync(join(REPO_ROOT, RUN_REL[stage]))) throw new BenchRefusal(`${RUN_REL[stage]} exists (one-shot)`);
  const ort = ortVersion();
  if (ort !== ORT_VERSION) throw new BenchRefusal(`onnxruntime-node ${ort}, the card pins ${ORT_VERSION}`);
  const head = git('rev-parse', 'HEAD').stdout.trim();
  if (!/^[0-9a-f]{40}$/.test(head)) throw new BenchRefusal('no HEAD');
  return { sched, head, ort };
}

async function run(stage, opts) {
  const { sched, head, ort } = await preconditions(stage, opts);
  const tasks = schedule(stage, sched);

  // The teacher first: it checks its runtime before its model loads; the Hard models load only after that.
  const tStart = performance.now();
  const teacher = TeacherClient.spawn(opts['teacher-python'], ['-B', '-m', 'scripts.GPU.alphazero.hard_bench_teacher', 'serve', '--stage', stage, '--clone-root', opts['clone-root']], {
    cwd: REPO_ROOT,
    env: { ...process.env, PYTHONPATH: '.' },
  });
  activeTeacher = teacher;
  const ready = await teacher.next().catch(() => null);
  if (ready?.refused === 'runtime') throw new BenchRefusal(`teacher runtime: ${JSON.stringify(ready.detail)}`);
  if (!ready?.ok || !ready.ready) throw new BenchStop('teacher', `teacher did not start: ${JSON.stringify(ready).slice(0, 300)}`);
  const envProblems = teacherEnvProblems(ready.env);
  if (envProblems.length) throw new BenchRefusal(`teacher runtime: ${envProblems.join('; ')}`);

  const { resolveHardModel } = await import('../../server/model_manifest.js');
  const { AlphaZeroInference } = await import('../../server/inference.js');
  const { MirrorAveragingInference } = await import('../../server/mirror_inference.js');
  const policy = resolvePolicy({ difficulty: 'hard', hardMode: 'protocol' });
  if (policy.nSims !== 200 || policy.moveTemp !== 1.0 || policy.search !== 'protocol') throw new BenchRefusal(`unexpected policy ${JSON.stringify(policy)}`);
  const hards = {};
  const models = {};
  for (const [version, v] of Object.entries(VERSIONS)) {
    const m = await resolveHardModel({ HARD_MODEL_MANIFEST: v.manifest }, REPO_ROOT);
    const id = m.manifest.model_id;
    if (id !== v.model_id) throw new BenchRefusal(`${version}: ${v.manifest} names ${id}, expected ${v.model_id}`);
    const onnx = sha256(readFileSync(m.graphPath));
    const data = m.dataPath ? sha256(readFileSync(m.dataPath)) : null;
    if (onnx !== v.onnx_sha256 || data !== v.data_sha256) throw new BenchRefusal(`${version}: artifact hashes are not the card's`);
    const base = new AlphaZeroInference(m.graphPath);
    await base.load();
    hards[version] = makeHard(version, new MirrorAveragingInference(base), policy);
    models[version] = { model_id: id, manifest: v.manifest, onnx_sha256: onnx, data_sha256: data };
  }
  const out = join(REPO_ROOT, RUN_REL[stage]);
  const started = new Date().toISOString();
  mkdirSync(join(out, 'games'), { recursive: true });
  const startupSeconds = (performance.now() - tStart) / 1000;

  const hardMs = { new: { sum: 0, moves: 0 }, prev: { sum: 0, moves: 0 } };
  const progress = join(out, 'progress.jsonl');
  let n = 0;
  for (const task of tasks) {
    const rec = await runGame({ task, hard: hards[task.version], teacher });
    writeFileSync(join(out, 'games', gameFileName(task)), `${JSON.stringify(rec)}\n`, { flag: 'wx' });
    for (const m of rec.per_move) if (m.mover === 'hard') { hardMs[task.version].sum += m.ms; hardMs[task.version].moves += 1; }
    n += 1;
    // Progress carries no outcome: games done and plies only.
    appendFileSync(progress, `${JSON.stringify({ t: new Date().toISOString(), slot: task.slot, version: task.version, colour: task.colour, plies: rec.plies, done: n, of: tasks.length })}\n`);
  }
  await teacher.close();
  activeTeacher = null;
  const record = {
    schema: 'hard-teacher-bench-record/1',
    written_by: 'script',
    status: 'COMPLETED',
    stage,
    started,
    ended: new Date().toISOString(),
    games: n,
    openings: N_OPENINGS[stage],
    startup_seconds: startupSeconds,
    hard_move_ms: hardMs,
    total_seconds: (performance.now() - tStart) / 1000,
    hard: { models, inference: 'MirrorAveragingInference(AlphaZeroInference)', policy },
    teacher: { identity: ready.identity, pins: ready.teacher, load_seconds: ready.load_seconds },
    schedule_sha256: SCHEDULE_SHA256,
    card_sha256: CARD_SHA256,
    kill_s: KILL_S[stage],
    head,
    pid: process.pid,
    runtime: { node: process.version, onnxruntime_node: ort, teacher_env: ready.env },
  };
  writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
}

async function main() {
  const a = parseArgs(process.argv.slice(2));
  if (!a || a.cmd !== 'run' || !['smoke', 'match'].includes(a.stage)) {
    console.error('usage: node tests/htb_integration/hard_teacher_bench.mjs run <smoke|match> --teacher-python <py> --clone-root <dir> --kill-s <s>');
    return 2;
  }
  try {
    await run(a.stage, a.opts);
    return 0;
  } catch (err) {
    if (activeTeacher && !activeTeacher.exited) activeTeacher.child.stdin.end();
    if (err instanceof BenchRefusal) {
      console.error(`REFUSED: ${err.message}`);
      return 4;
    }
    const out = join(REPO_ROOT, RUN_REL[a.stage]);
    const step = err instanceof BenchStop ? err.step : 'crashed';
    console.error(err instanceof BenchStop ? `STOP at ${err.step}: ${err.message}` : (err?.stack ?? String(err)));
    if (existsSync(out) && !existsSync(join(out, 'record.json'))) {
      writeFileSync(join(out, 'record.json'), `${JSON.stringify({ schema: 'hard-teacher-bench-record/1', written_by: 'script', status: 'VOID', stage: a.stage, void: { step, detail: err?.message ?? String(err) } }, null, 1)}\n`, { flag: 'wx' });
    }
    return err instanceof BenchStop ? 3 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  main().then((code) => {
    process.exitCode = code;
  });
}

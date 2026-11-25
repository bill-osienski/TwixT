/**
 * Hard-vs-teacher benchmark: the FROZEN analyser. Card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md,
 * revision 3 (frozen, sha256 2c809eb4…), §6, §8, §9.
 *
 *   node tests/htb_integration/hard_teacher_bench_analyse.mjs admit <smoke|match>   -> admission summary (no outcome)
 *   node tests/htb_integration/hard_teacher_bench_analyse.mjs timing                -> the smoke's timing verdict
 *   node tests/htb_integration/hard_teacher_bench_analyse.mjs analyse               -> the match's result
 *
 * Exit: 0 written to stdout; 2 usage; 3 not admitted (no number is computed).
 *
 * THE RULE (card §6.2, revision 3): X(o) = (D(o) + 1) / 2 in schedule order, o = 0 … 299. Predictable plug-in bets
 * lam_i = min(sqrt(2 ln 20 / (300 s2_{i-1})), 1), with the running mean and variance shrunk toward 1/2 and 1/4 (prior
 * weight 1). Wealth W_i = prod (1 + lam_j (X_j - 1/2)). CLOSER iff W_i >= 20 for some i AND mean D over all 300
 * openings > 0. LOWER (descriptive) iff the mirror test on 1 - X reaches 20. The t statistic, the 95% t interval and
 * the mean gain are reported as approximate evidence and never decide. False-CLOSER bound: 5.02% (0.050172) under the
 * card's stated sampling assumptions.
 */
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import {
  CARD_SHA256, GAME_ORDER, KILL_S, N_OPENINGS, OUTER_REL, REPO_ROOT, RUN_REL, SCHEDULE_SHA256, VERSIONS, gameFileName,
  hardSeeds, loadSchedule, schedule, scheduleProblems,
} from './hard_teacher_bench.mjs';

export const ALPHA = 0.05;
export const THRESHOLD = 1 / ALPHA; // 20
export const N_MATCH = 300;
export const T_95_ONE_SIDED_299 = 1.6499;
export const T_975_299 = 1.9679;
export const BOUND = Object.freeze({ false_closer_at_most: 0.050172, percent: '5.02%', collision_bound: 1.72e-4 });
export const ORT_PIN = '1.23.2';
export const TEACHER_PIN = Object.freeze({ python: '3.13.15', tensorflow: '2.21.0', numpy: '2.5.2' });
/** Card §8: entry 65 arm P's measured cost per game and per Hard move, and the launch rule. */
export const TIMING = Object.freeze({
  hard_move_ms_ref: 1346, hard_s_per_game: 33.31, other_s_per_game: 1.32, games: 1200, factor: 1.5,
  match_cap_s: 86400, max_version_ratio: 1.10,
});
export const ENTRY65_PREV_HARD = Object.freeze({ mean: 0.118, pairs: 110, interval: [-0.011, 0.248], note: 'context only; never pooled or tested' });

export class Inadmissible extends Error {}

const readJson = (p) => JSON.parse(readFileSync(p, 'utf8'));

// --------------------------------------------------------------------------------------------------- the decision

/**
 * The betting test on X in [0, 1], H0: E[X] <= 1/2. Returns the log-wealth after every opening, the first opening
 * (1-based) at which the wealth reached THRESHOLD, and the maximum. `n` is the card's fixed 300 in the bet size.
 */
export function bettingPath(xs, n = N_MATCH) {
  let mu = 0.5;
  let s2 = 0.25;
  let smu = 0.5;
  let ssq = 0.25;
  let logW = 0;
  let max = 0;
  let first = null;
  const logTarget = Math.log(THRESHOLD);
  const path = [];
  xs.forEach((x, i) => {
    if (!(x >= 0 && x <= 1)) throw new Error(`X out of [0, 1]: ${x}`);
    const lam = Math.min(Math.sqrt((2 * Math.log(THRESHOLD)) / (n * s2)), 1);
    logW += Math.log1p(lam * (x - 0.5));
    path.push(logW);
    if (logW > max) max = logW;
    if (first === null && logW >= logTarget) first = i + 1;
    ssq += (x - mu) ** 2;
    smu += x;
    mu = smu / (i + 2);
    s2 = ssq / (i + 2);
  });
  return { log_wealth: path, first_crossing: first, max_log_wealth: max, final_log_wealth: logW, log_threshold: logTarget };
}

/** Card §6.2 (revision 3): CLOSER iff the wealth crosses 20 AND the full-sample mean D is > 0. */
export function decide(ds) {
  if (ds.length !== N_MATCH) throw new Error(`the rule is fixed at ${N_MATCH} openings, got ${ds.length}`);
  const xs = ds.map((d) => (d + 1) / 2);
  const up = bettingPath(xs);
  const down = bettingPath(xs.map((x) => 1 - x));
  const meanD = ds.reduce((a, b) => a + b, 0) / ds.length;
  const crossed = up.first_crossing !== null;
  const closer = crossed && meanD > 0;
  return {
    verdict: closer ? 'CLOSER' : 'NOT_SHOWN',
    wealth_crossed: crossed,
    mean_d_positive: meanD > 0,
    first_crossing_opening: up.first_crossing,
    max_wealth: Math.exp(up.max_log_wealth),
    final_wealth: Math.exp(up.final_log_wealth),
    lower: down.first_crossing !== null,
    lower_first_crossing_opening: down.first_crossing,
    mean_d: meanD,
    log_wealth_path: up.log_wealth,
  };
}

/** Approximate evidence only: the one-sided t statistic and the two-sided 95% t interval for the mean of D. */
export function tStats(ds) {
  const n = ds.length;
  const m = ds.reduce((a, b) => a + b, 0) / n;
  const v = ds.reduce((a, b) => a + (b - m) ** 2, 0) / (n - 1);
  const se = Math.sqrt(v / n);
  return {
    mean: m,
    sd: Math.sqrt(v),
    t: se > 0 ? m / se : null,
    t_crit_one_sided_95: T_95_ONE_SIDED_299,
    interval_95: [m - T_975_299 * se, m + T_975_299 * se],
    label: 'approximate (CLT); reported, never deciding',
  };
}

const hoeffding = (n) => Math.sqrt(Math.log(40) / (2 * n));

// ---------------------------------------------------------------------------------------------------- admission

function legalHas(state, mv) {
  return state.legalMoves().some((m) => m[0] === mv[0] && m[1] === mv[1]);
}

/** One game file against the schedule and the rules. Returns problems (strings). Reads the outcome only to check it
 *  equals the replay's. */
export function gameProblems(rec, task) {
  const p = [];
  const where = gameFileName(task);
  if (rec.schema !== 'hard-teacher-bench-game/1') p.push(`${where}: schema`);
  for (const [k, v] of [['stage', task.stage], ['slot', task.slot], ['version', task.version], ['hard_colour', task.colour],
    ['opening_index', task.openingIndex], ['model_id', VERSIONS[task.version].model_id]]) {
    if (rec[k] !== v) p.push(`${where}: ${k} ${rec[k]} (schedule: ${v})`);
  }
  if (JSON.stringify(rec.opening) !== JSON.stringify(task.opening)) p.push(`${where}: opening differs from the schedule`);
  if (!Array.isArray(rec.moves) || JSON.stringify(rec.moves.slice(0, 4)) !== JSON.stringify(task.opening)) p.push(`${where}: moves do not start with the opening`);
  if (p.length) return p;
  let s = new TwixtState();
  for (const mv of task.opening) {
    if (!legalHas(s, mv)) return [`${where}: illegal opening move`];
    s = s.applyMove(mv);
  }
  const rows = rec.per_move ?? [];
  if (rows.length !== rec.moves.length - 4) p.push(`${where}: ${rows.length} per-move rows for ${rec.moves.length - 4} played plies`);
  for (let i = 4; i < rec.moves.length; i++) {
    if (s.isTerminal()) return [...p, `${where}: moves continue after the product's game end at ply ${s.ply}`];
    const mv = rec.moves[i];
    const row = rows[i - 4];
    const mover = s.toMove === task.colour ? 'hard' : 'teacher';
    if (!row || row.ply !== s.ply || row.mover !== mover || JSON.stringify(row.move) !== JSON.stringify(mv)) {
      p.push(`${where}: per-move row ${i - 4} is not ply ${s.ply} by ${mover}`);
      return p;
    }
    if (mover === 'hard') {
      const want = hardSeeds(task.stage, task.slot, task.colour, s.ply);
      if (row.seeds?.search !== want.search || row.seeds?.readout !== want.readout) p.push(`${where}: ply ${s.ply} seeds are not the schedule's`);
      if (row.nSimulations !== 200) p.push(`${where}: ply ${s.ply} budget ${row.nSimulations}, not 200`);
      if (row.visits !== 200) p.push(`${where}: ply ${s.ply} spent ${row.visits} visits, not 200`);
    } else if ('seeds' in row || 'nSimulations' in row || 'visits' in row) {
      p.push(`${where}: teacher row at ply ${s.ply} carries a seed or a budget`);
    }
    if (!legalHas(s, mv)) return [...p, `${where}: illegal move at ply ${s.ply}`];
    s = s.applyMove(mv);
  }
  if (!s.isTerminal()) p.push(`${where}: the game ends before the product's game end`);
  const winner = s.winner();
  const result = winner ?? 'draw';
  const score = winner === null ? 0.5 : winner === task.colour ? 1 : 0;
  if (rec.result !== result || rec.hard_score !== score || rec.plies !== rec.moves.length) p.push(`${where}: result or score is not the replay's`);
  if (rec.termination !== (winner === null ? 'no_legal_moves' : 'connection')) p.push(`${where}: termination`);
  return p;
}

/**
 * Card §9 admission for a stage. Throws Inadmissible with every problem found; returns { record, games } where games
 * are in schedule order. `root` lets the model-free tests point it at a fixture tree.
 */
export function admit(stage, root = REPO_ROOT) {
  const p = [];
  const runDir = join(root, RUN_REL[stage]);
  const outerDir = join(root, OUTER_REL[stage]);
  const need = [join(outerDir, 'outer.json'), join(outerDir, 'pgid.txt'), join(runDir, 'record.json')];
  for (const f of need) if (!existsSync(f)) p.push(`${f.slice(root.length + 1)} is missing`);
  if (p.length) throw new Inadmissible(p.join('; '));
  const outer = readJson(join(outerDir, 'outer.json'));
  const record = readJson(join(runDir, 'record.json'));
  const pgid = readFileSync(join(outerDir, 'pgid.txt'), 'utf8').trim();
  const kill = KILL_S[stage];
  if (!(outer.inner_exit === 0 && outer.outcome === 'COMPLETED' && outer.outer_exit === 0)) p.push('outer.json is not COMPLETED with inner and outer exit 0');
  if (outer.gate_restored !== true) p.push('the gate was not restored');
  if (outer.survivors !== '') p.push(`survivors: ${outer.survivors}`);
  if (outer.record_by !== 'script') p.push(`record written by ${outer.record_by}`);
  if (outer.term_s !== kill - 10 || outer.grace_s !== 10) p.push(`outer ceiling ${outer.term_s}+${outer.grace_s}, the card's ${kill - 10}+10`);
  if (record.schema !== 'hard-teacher-bench-record/1' || record.written_by !== 'script' || record.status !== 'COMPLETED') p.push('record.json is not a COMPLETED script record');
  if (record.stage !== stage || record.kill_s !== kill) p.push(`record stage ${record.stage} / kill_s ${record.kill_s}`);
  if (record.head !== outer.head) p.push('record.json and outer.json name different launch commits');
  if (String(record.pid) !== pgid) p.push(`pgid.txt ${pgid} is not the driver's pid ${record.pid}`);
  if (record.runtime?.onnxruntime_node !== ORT_PIN) p.push(`onnxruntime-node ${record.runtime?.onnxruntime_node}`);
  for (const [k, v] of Object.entries(TEACHER_PIN)) if (record.runtime?.teacher_env?.[k] !== v) p.push(`teacher ${k} ${record.runtime?.teacher_env?.[k]}`);
  for (const [version, v] of Object.entries(VERSIONS)) {
    const m = record.hard?.models?.[version];
    if (m?.model_id !== v.model_id || m?.onnx_sha256 !== v.onnx_sha256 || m?.data_sha256 !== v.data_sha256) p.push(`${version}: model identity is not the card's`);
  }
  const pol = record.hard?.policy;
  if (pol?.nSims !== 200 || pol?.moveTemp !== 1 || pol?.search !== 'protocol') p.push('the Hard policy is not 200 simulations, T 1.0, protocol');
  if (record.schedule_sha256 !== SCHEDULE_SHA256 || record.card_sha256 !== CARD_SHA256) p.push('record names another schedule or card');
  const { schedText, keysText, sched } = loadSchedule(root);
  const sp = scheduleProblems(schedText, keysText);
  if (sp.length) p.push(`schedule: ${sp.slice(0, 3).join('; ')}`);
  if (p.length) throw new Inadmissible(p.join('; '));
  const tasks = schedule(stage, sched);
  const files = readdirSync(join(runDir, 'games')).sort();
  const want = tasks.map(gameFileName).sort();
  if (JSON.stringify(files) !== JSON.stringify(want)) p.push(`game files: ${files.length}, the schedule has ${want.length} (or the names differ)`);
  if (record.games !== tasks.length) p.push(`record.games ${record.games}, the schedule has ${tasks.length}`);
  if (p.length) throw new Inadmissible(p.join('; '));
  const games = [];
  for (const task of tasks) {
    const rec = readJson(join(runDir, 'games', gameFileName(task)));
    p.push(...gameProblems(rec, task));
    games.push(rec);
  }
  if (p.length) throw new Inadmissible(p.slice(0, 10).join('; '));
  return { record, games };
}

// ------------------------------------------------------------------------------------------------------- timing

/** Card §8: the launch estimate from the admitted smoke. Reads wall times and per-move milliseconds only. */
export function timingFrom(record, games) {
  const ms = { new: [], prev: [] };
  for (const g of games) for (const m of g.per_move) if (m.mover === 'hard') ms[g.version].push(m.ms);
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  if (!ms.new.length || !ms.prev.length) throw new Inadmissible('the smoke has no Hard moves for a version');
  const pooled = mean([...ms.new, ...ms.prev]);
  const r = pooled / TIMING.hard_move_ms_ref;
  const projection = record.startup_seconds + TIMING.games * (TIMING.hard_s_per_game * r + TIMING.other_s_per_game);
  const ratio = Math.max(mean(ms.new), mean(ms.prev)) / Math.min(mean(ms.new), mean(ms.prev));
  const fits = TIMING.factor * projection <= TIMING.match_cap_s;
  const matched = ratio - 1 <= TIMING.max_version_ratio - 1 + 1e-12;
  return {
    schema: 'hard-teacher-bench-timing/1',
    rule: 'P = startup + 1200 x (33.31 s x r + 1.32 s), r = smoke mean Hard-move ms / 1346; LAUNCH_OK iff 1.5 P <= 86400 s and the two versions\' mean Hard-move times are within 10% of each other',
    startup_seconds: record.startup_seconds,
    hard_move_ms: { new: mean(ms.new), prev: mean(ms.prev), pooled, moves: { new: ms.new.length, prev: ms.prev.length } },
    r,
    projection_s: projection,
    launch_estimate_s: TIMING.factor * projection,
    version_ratio: ratio,
    match_cap_s: TIMING.match_cap_s,
    verdict: fits && matched ? 'LAUNCH_OK' : 'REVIEW',
    reasons: [...(fits ? [] : ['1.5 x projection exceeds the cap']), ...(matched ? [] : ['the versions\' move times differ by more than 10%'])],
  };
}

// ------------------------------------------------------------------------------------------------------ analysis

export function analysisFrom(record, games) {
  const bySlot = new Map();
  for (const g of games) {
    if (!bySlot.has(g.slot)) bySlot.set(g.slot, {});
    bySlot.get(g.slot)[`${g.version}_${g.hard_colour}`] = g;
  }
  const slots = [...bySlot.keys()].sort((a, b) => a - b);
  const S = { new: [], prev: [] };
  const ds = [];
  for (const o of slots) {
    const s = bySlot.get(o);
    for (const v of ['new', 'prev']) S[v].push((s[`${v}_red`].hard_score + s[`${v}_black`].hard_score) / 2);
    ds.push(S.new[S.new.length - 1] - S.prev[S.prev.length - 1]);
  }
  const dec = decide(ds);
  const h = hoeffding(slots.length);
  const versions = {};
  for (const v of ['new', 'prev']) {
    const mean = S[v].reduce((a, b) => a + b, 0) / S[v].length;
    const colour = {};
    for (const c of ['red', 'black']) {
      const gs = games.filter((g) => g.version === v && g.hard_colour === c);
      colour[c] = { W: gs.filter((g) => g.hard_score === 1).length, D: gs.filter((g) => g.hard_score === 0.5).length, L: gs.filter((g) => g.hard_score === 0).length, score: gs.reduce((a, g) => a + g.hard_score, 0) / gs.length };
    }
    const gs = games.filter((g) => g.version === v);
    const pl = gs.map((g) => g.plies).sort((a, b) => a - b);
    versions[v] = {
      model_id: VERSIONS[v].model_id,
      mean_score: mean,
      hoeffding_95: [mean - h, mean + h],
      half_width: h,
      by_colour: colour,
      draws: gs.filter((g) => g.result === 'draw').length,
      plies: { mean: pl.reduce((a, b) => a + b, 0) / pl.length, median: pl[Math.floor(pl.length / 2)], min: pl[0], max: pl[pl.length - 1] },
      tb_draw_flag_games: gs.filter((g) => g.tb_draw_flag_ply != null).length,
    };
  }
  return {
    schema: 'hard-teacher-bench-analysis/1',
    card_sha256: CARD_SHA256,
    rule: 'CLOSER iff the plug-in betting wealth on X = (D + 1)/2, in schedule order, reaches 20 at some opening AND the full-sample mean D > 0 (card §6.2, revision 3)',
    bound: { ...BOUND, assumptions: 'hash draws as independent uniform draws; exclusions as rejection sampling fixed before the draws; independence in play (per-opening seeds, deterministic teacher, fixed models); fixed schedule, n = 300, no outcome-dependent stopping' },
    openings: slots.length,
    games: games.length,
    decision: { verdict: dec.verdict, wealth_crossed: dec.wealth_crossed, mean_d_positive: dec.mean_d_positive, first_crossing_opening: dec.first_crossing_opening, max_wealth: dec.max_wealth, final_wealth: dec.final_wealth, lower: dec.lower, lower_first_crossing_opening: dec.lower_first_crossing_opening },
    mean_paired_gain: dec.mean_d,
    approximate_evidence: tStats(ds),
    versions,
    context_entry65_previous_hard: ENTRY65_PREV_HARD,
    log_wealth_path: dec.log_wealth_path,
    paired_differences: ds,
  };
}

// ------------------------------------------------------------------------------------------------------------ CLI

function main(argv) {
  const [cmd, stage] = argv;
  try {
    if (cmd === 'admit' && (stage === 'smoke' || stage === 'match')) {
      const { record, games } = admit(stage);
      console.log(JSON.stringify({ stage, admitted: true, games: games.length, head: record.head }, null, 1));
      return 0;
    }
    if (cmd === 'timing' && stage === undefined) {
      const { record, games } = admit('smoke');
      console.log(JSON.stringify(timingFrom(record, games), null, 1));
      return 0;
    }
    if (cmd === 'analyse' && stage === undefined) {
      const { record, games } = admit('match');
      console.log(JSON.stringify(analysisFrom(record, games), null, 1));
      return 0;
    }
  } catch (err) {
    if (err instanceof Inadmissible) {
      console.error(`NOT ADMITTED: ${err.message}`);
      return 3;
    }
    throw err;
  }
  console.error('usage: hard_teacher_bench_analyse.mjs admit <smoke|match> | timing | analyse');
  return 2;
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  process.exitCode = main(process.argv.slice(2));
}

export { GAME_ORDER, N_OPENINGS };

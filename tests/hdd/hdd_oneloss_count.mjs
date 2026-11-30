/**
 * Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §5): the
 * MODEL-FREE FIRING COUNT on the spent Hard-vs-teacher match's 600 games of the new Hard, under the narrow #232 read
 * the user approved (ledger #253). No network, no Hard, no game played.
 *
 * FIELDS. Each record is parsed and immediately PROJECTED onto the approved fields only -- hard_colour, model_id,
 * version, opening, moves, and per_move[].ply / per_move[].mover -- and nothing else is accessed, stored or written.
 * Outcome fields (result, hard_score, termination, tb_draw_flag_ply*, wall_ms, per-move value / prob / ms) are never
 * read. The readout reports no per-game row, no winner and no split of the kept moves (a kept move can be a game's
 * winning move), so no outcome can be recovered from it.
 *
 * CLASSIFICATION of each ELIGIBLE move (a move of the new Hard at ply >= 20, replayed with the product's rules from
 * the record's own move list), with the verified fast scan (tests/hdd/hdd_oneloss.mjs, exhaustive check entry 96):
 *   kept          the recorded move wins at once, or is safe (the opponent has no winning placement after it);
 *   replaceable   it loses at once, and Hard has an immediate win or some legal move is safe: the §1 rule would
 *                 change the move (which move needs the search's rounds and priors, which the games do not record);
 *   UNDEFENDABLE  it loses at once and no legal move is safe (and Hard has no win): the rule keeps it.
 * The fast scan was verified against the exhaustive full-board scan on 144,283 moves (entry 96). Here a fixed sample
 * is re-classified with the EXHAUSTIVE scan as well: up to 100 non-kept and 100 kept moves, each drawn by
 * sha256("<NS>/<file>/<ply>"); any disagreement fails the count.
 *
 *   node tests/hdd/hdd_oneloss_count.mjs count
 * writes, create-only, docs/superpowers/evidence/hard-oneloss-count/count.json and record.json.
 * The result is a frequency on these recorded games only: not a strength result, not pooled, not a re-analysis of #232.
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import { TwixtState } from '../../server/gameLogic.js';
import { exhaustiveWins, fastWins, keyOf, losesInOne } from './hdd_oneloss.mjs';
import { replay } from './hdd_verify.mjs';

export const REPO_ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
export const GAMES_REL = 'docs/superpowers/evidence/hard-teacher-bench-match/games';
export const OUT_REL = 'docs/superpowers/evidence/hard-oneloss-count';
export const NEW_HARD = '627c8d774df838a8';
export const N_GAMES = 600;
export const FROM_PLY = 20;
export const OPENING_PLIES = 4;
export const N_RECHECK = 100;
export const NS = 'hard-one-move-loss/20261130/count';
export const APPROVED = Object.freeze(['hard_colour', 'model_id', 'version', 'opening', 'moves', 'per_move']);
export const CLASSES = Object.freeze(['kept', 'replaceable', 'UNDEFENDABLE']);

const sha256 = (b) => createHash('sha256').update(b).digest('hex');

export class CountRefusal extends Error {}

/** The approved fields only; the raw record is not kept. */
export function project(raw) {
  if (!Array.isArray(raw.per_move)) throw new CountRefusal('per_move is not a list');
  return {
    hard_colour: raw.hard_colour,
    model_id: raw.model_id,
    version: raw.version,
    opening: raw.opening,
    moves: raw.moves,
    per_move: raw.per_move.map((m) => ({ ply: m.ply, mover: m.mover })),
  };
}

export function loadRecord(path) {
  return project(JSON.parse(readFileSync(path, 'utf8')));
}

/** The exhaustive scan stopping at the first winning placement (enough to decide a loss in one). */
export function exhaustiveFirstWin(state, colour) {
  const t = state.copy();
  t.toMove = colour;
  for (let r = 0; r < 24; r++) {
    for (let c = 0; c < 24; c++) {
      if (t.isValidPlacement(r, c) && t.applyMove([r, c])._checkWin(colour)) return [`${r},${c}`];
    }
  }
  return [];
}

/**
 * Kept, replaceable or UNDEFENDABLE, for Hard (to move in `state`) playing m. `scan` finds Hard's own immediate wins;
 * `loseScan` decides each loss in one (default: the same scan).
 */
export function classifyMove(state, m, scan = fastWins, loseScan = scan) {
  const k = keyOf(m);
  const own = new Set(scan(state, state.toMove));
  if (own.has(k)) return 'kept';
  if (!losesInOne(state, k, loseScan)) return 'kept';
  if (own.size > 0) return 'replaceable';
  for (const x of state.legalMoves()) {
    if (!losesInOne(state, keyOf(x), loseScan)) return 'replaceable';
  }
  return 'UNDEFENDABLE';
}

/**
 * Replays one projected record and classifies each eligible move. Refuses a record that is not the new Hard's, whose
 * opening is not its first four moves, whose per_move does not cover plies 4.. in order, whose movers do not match the
 * side to move, or whose moves are illegal under the product's rules.
 */
export function classifyRecord(rec, scan = fastWins) {
  if (rec.version !== 'new' || rec.model_id !== NEW_HARD) throw new CountRefusal(`not a new-Hard record (${rec.version}, ${rec.model_id})`);
  if (!['red', 'black'].includes(rec.hard_colour)) throw new CountRefusal(`hard_colour ${rec.hard_colour}`);
  if (JSON.stringify(rec.moves.slice(0, OPENING_PLIES)) !== JSON.stringify(rec.opening)) throw new CountRefusal('the opening is not the first four moves');
  if (rec.per_move.length !== rec.moves.length - OPENING_PLIES || rec.per_move.some((m, i) => m.ply !== i + OPENING_PLIES)) {
    throw new CountRefusal('per_move does not cover plies 4.. in order');
  }
  let s = new TwixtState({});
  const out = [];
  for (let p = 0; p < rec.moves.length; p++) {
    const m = rec.moves[p];
    if (p >= OPENING_PLIES) {
      const hardToMove = s.toMove === rec.hard_colour;
      if ((rec.per_move[p - OPENING_PLIES].mover === 'hard') !== hardToMove) throw new CountRefusal(`ply ${p}: the mover is not the side to move`);
      if (hardToMove && p >= FROM_PLY) out.push({ ply: p, move: keyOf(m), cls: classifyMove(s, m, scan) });
    }
    if (!s.isValidPlacement(m[0], m[1])) throw new CountRefusal(`ply ${p}: illegal move ${m}`);
    s = s.applyMove(m);
  }
  return out;
}

/** The aggregate readout: no per-game row, no winner, no split of kept moves. */
export function tally(perGame) {
  const z = () => ({ games: 0, eligible: 0, kept: 0, replaceable: 0, UNDEFENDABLE: 0, games_with_change: 0, games_with_undefendable: 0 });
  const total = z();
  const byColour = { red: z(), black: z() };
  const changesPerGame = {};
  for (const g of perGame) {
    for (const t of [total, byColour[g.colour]]) {
      t.games += 1;
      t.eligible += g.classes.length;
      for (const c of g.classes) t[c] += 1;
      if (g.classes.includes('replaceable')) t.games_with_change += 1;
      if (g.classes.includes('UNDEFENDABLE')) t.games_with_undefendable += 1;
    }
    const n = g.classes.filter((c) => c === 'replaceable').length;
    changesPerGame[n] = (changesPerGame[n] ?? 0) + 1;
  }
  return { total, by_hard_colour: byColour, games_by_number_of_changes: changesPerGame };
}

const drawn = (xs, n) => xs.map((x) => [sha256(`${NS}/${x.tag}`), x]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).slice(0, n).map((x) => x[1]);

/** Counts a list of record files; re-classifies a fixed sample with the exhaustive scan. */
export function countFiles(paths, nRecheck = N_RECHECK) {
  const perGame = [];
  const all = [];
  for (const p of paths) {
    const rec = loadRecord(p);
    const moves = classifyRecord(rec);
    perGame.push({ colour: rec.hard_colour, classes: moves.map((x) => x.cls) });
    for (const x of moves) all.push({ tag: `${p.split('/').pop()}/${x.ply}`, path: p, ply: x.ply, move: x.move, cls: x.cls });
  }
  const sample = [...drawn(all.filter((x) => x.cls !== 'kept'), nRecheck), ...drawn(all.filter((x) => x.cls === 'kept'), nRecheck)];
  const disagreements = [];
  for (const x of sample) {
    const state = replay(loadRecord(x.path).moves.slice(0, x.ply));
    if (classifyMove(state, x.move, exhaustiveWins, exhaustiveFirstWin) !== x.cls) disagreements.push(x.tag);
  }
  return { ...tally(perGame), exhaustive_recheck: { not_kept: sample.filter((x) => x.cls !== 'kept').length,
    kept: sample.filter((x) => x.cls === 'kept').length, disagreements: disagreements.length } };
}

/** The archive: exactly the 600 new-Hard files, sorted. */
export function archivePaths(root = REPO_ROOT) {
  const dir = join(root, GAMES_REL);
  const files = readdirSync(dir).filter((f) => /^slot_\d{4}_new_(red|black)\.json$/.test(f)).sort();
  if (files.length !== N_GAMES) throw new CountRefusal(`${files.length} new-Hard files, not ${N_GAMES}`);
  return files.map((f) => join(dir, f));
}

function main() {
  const argv = process.argv.slice(2);
  if (argv.length !== 1 || argv[0] !== 'count') {
    console.error('usage: node tests/hdd/hdd_oneloss_count.mjs count');
    return 2;
  }
  const t0 = performance.now();
  try {
    const paths = archivePaths();
    const result = countFiles(paths);
    if (result.exhaustive_recheck.disagreements !== 0) throw new CountRefusal(`${result.exhaustive_recheck.disagreements} fast/exhaustive disagreements`);
    const out = join(REPO_ROOT, OUT_REL);
    mkdirSync(out, { recursive: false });
    const count = { schema: 'hard-oneloss-count/1', card: 'docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md (revision 0, §5)',
      reading: 'frequency on the 600 recorded new-Hard benchmark games only; not a strength result; not pooled; not a re-analysis of #232',
      eligible: `moves of ${NEW_HARD} at ply >= ${FROM_PLY}`, fields_read: APPROVED, ...result };
    const body = `${JSON.stringify(count, null, 1)}\n`;
    writeFileSync(join(out, 'count.json'), body, { flag: 'wx' });
    const code = Object.fromEntries(['tests/hdd/hdd_oneloss_count.mjs', 'tests/hdd/hdd_oneloss.mjs', 'tests/hdd/hdd_verify.mjs', 'server/gameLogic.js']
      .map((rel) => [rel, sha256(readFileSync(join(REPO_ROOT, rel)))]));
    const files = sha256(paths.map((p) => `${p.split('/').pop()} ${sha256(readFileSync(p))}`).join('\n'));
    const record = { schema: 'hard-oneloss-count-record/1', status: 'COMPLETED', count_sha256: sha256(body), files: paths.length,
      files_list_sha256: files, code_sha256: code, head: spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).stdout.trim(),
      seconds: (performance.now() - t0) / 1000, node: process.version };
    writeFileSync(join(out, 'record.json'), `${JSON.stringify(record, null, 1)}\n`, { flag: 'wx' });
    console.log(JSON.stringify({ total: result.total, games_by_number_of_changes: result.games_by_number_of_changes,
      exhaustive_recheck: result.exhaustive_recheck }, null, 1));
    return 0;
  } catch (e) {
    console.error(e instanceof CountRefusal ? `REFUSED: ${e.message}` : (e?.stack ?? String(e)));
    return e instanceof CountRefusal ? 4 : 1;
  }
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) process.exitCode = main();

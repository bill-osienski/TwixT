/**
 * Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §1;
 * approved 2026-11-30 with the narrow #62 exception, ledger #253): the TEST-ONLY, POST-SEARCH rule.
 *
 * It runs after the shipped 200-simulation RootSequentialHalvingMCTS has returned, on its result only. It never
 * calls the network, never draws from the search stream and never writes to the tree. Everything is exact, on the
 * product's own rules (server/gameLogic.js TwixtState: applyMove, _checkWin, isTerminal with MAX_PLIES 600).
 *
 * With c the search's choice and Hard to move (ply >= 20, the halving path):
 *   1. c wins at once                         -> c          WIN_KEPT
 *   2. c is safe (no opponent win next move)  -> c          SAFE
 *   3. c loses at once -> the first that qualifies:
 *      a. an immediate Hard win, first in P then in R    REPLACED_WIN
 *      b. the first safe move in P (c skipped)           REPLACED_P
 *      c. if every move in P loses at once, the first safe move in R   REPLACED_R
 *      d. none safe -> c                                  UNDEFENDABLE
 * P is the RECORDED ROUND-ENTRY ORDER: `lastRounds` read from the last round back to the first, each round in the
 * order its survivors entered it, each move once (the user's specification, ledger #253). R is every other legal
 * move in the root's shipped prior order (descending prior, ties by (row, col)), using the ACTUAL root priors the
 * search's own root expansion computed: no extra evaluation.
 *
 * `scan(state, colour)` returns `colour`'s immediate winning placements. The rule uses `fastWins` (the diagnostic's
 * reach-set scan, tests/hdd/hdd_verify.mjs); `exhaustiveWins` tries every placement on the board and is the
 * reference the build verifies the rule against. `mutate` exists for the build tests' mutation controls only.
 */
import { performance } from 'node:perf_hooks';

import { MAX_PLIES } from '../../server/gameLogic.js';
import { immediateWins } from './hdd_verify.mjs';
import { dedicatedSearch, searchFingerprint } from './hdd_d2trace_tracer.mjs';

export const FROM_PLY = 20;
export const N = 24;
export const OTHER = Object.freeze({ red: 'black', black: 'red' });
export const STEPS = Object.freeze(['NOT_HALVING', 'WIN_KEPT', 'SAFE', 'REPLACED_WIN', 'REPLACED_P', 'REPLACED_R', 'UNDEFENDABLE']);

export const keyOf = (m) => (typeof m === 'string' ? m : `${m[0]},${m[1]}`);
export const unkey = (k) => k.split(',').map(Number);
const byRowCol = (a, b) => {
  const [ra, ca] = unkey(a);
  const [rb, cb] = unkey(b);
  return ra - rb || ca - cb;
};

/** The diagnostic's exact reach-set scan: `colour`'s immediate winning placements, as keys. */
export function fastWins(state, colour) {
  return immediateWins(state, colour).map(keyOf);
}

/** The exhaustive reference: every cell of the board, placed for `colour` and tested with the product's win check. */
export function exhaustiveWins(state, colour) {
  const t = state.copy();
  t.toMove = colour;
  const out = [];
  for (let r = 0; r < N; r++) {
    for (let c = 0; c < N; c++) {
      if (t.isValidPlacement(r, c) && t.applyMove([r, c])._checkWin(colour)) out.push(`${r},${c}`);
    }
  }
  return out;
}

/**
 * After Hard (to move in `state`) plays m: is the position non-terminal (no Hard win, no draw at ply 600, a legal
 * move left) with an opponent winning placement?
 */
export function losesInOne(state, m, scan = fastWins, mutate = {}) {
  const a = state.applyMove(unkey(keyOf(m)));
  if (mutate.replaceWin) {
    // mutant: Hard's own win is not treated as ending the game (only the draw rules are)
    if (a.ply >= MAX_PLIES || a.legalMoves().length === 0) return false;
  } else if (mutate.ignoreDraw ? a.winner() !== null : a.isTerminal()) {
    return false;
  }
  return scan(a, OTHER[state.toMove]).length > 0;
}

/** P: the recorded round-entry order, last round first, each move once. Rounds hold keys or [r, c] pairs. */
export function preferenceOrder(rounds) {
  const out = [];
  const seen = new Set();
  for (let i = rounds.length - 1; i >= 0; i--) {
    for (const m of rounds[i]) {
      const k = keyOf(m);
      if (!seen.has(k)) {
        seen.add(k);
        out.push(k);
      }
    }
  }
  return out;
}

/** Keys in the shipped prior order: descending prior, ties by (row, col). */
export function priorOrder(keys, priors) {
  for (const k of keys) {
    if (typeof priors.get(k) !== 'number') throw new Error(`no root prior for legal move ${k}`);
  }
  return keys.slice().sort((a, b) => {
    const pa = priors.get(a);
    const pb = priors.get(b);
    if (pa !== pb) return pa > pb ? -1 : 1;
    return byRowCol(a, b);
  });
}

/**
 * The rule. `state`: the searched position (Hard to move). `choice`: the search's choice (key, [r, c] or null).
 * `rounds`: the search's `lastRounds`. `priors`: Map key -> the search's own root prior.
 * Returns { move, original, fired, step, scanned, examined: [{ move, in, loses | wins }] }.
 */
export function oneMoveLossCheck({ state, choice, rounds, priors, scan = fastWins, mutate = {} }) {
  const base = (step, move, examined = []) => ({ move, original: choice === null || choice === undefined ? null : keyOf(choice),
    fired: move !== null && choice !== null && choice !== undefined && move !== keyOf(choice), step, scanned: examined.length, examined });
  if (choice === null || choice === undefined || state.ply < FROM_PLY) return base('NOT_HALVING', choice == null ? null : keyOf(choice));
  const c = keyOf(choice);
  const hard = state.toMove;
  const ownWins = new Set(scan(state, hard));
  if (ownWins.has(c) && !mutate.replaceWin) return base('WIN_KEPT', c, [{ move: c, in: 'c', wins: true }]);
  const examined = [];
  const cLoses = losesInOne(state, c, scan, mutate);
  examined.push({ move: c, in: 'c', loses: cLoses });
  if (!cLoses) return base('SAFE', c, examined);

  const pAll = preferenceOrder(rounds);
  const pSet = new Set(pAll);
  const legal = state.legalMoves().map(keyOf);
  let P = pAll.filter((k) => k !== c);
  if (mutate.pByPrior) P = priorOrder(P, priors);
  const R = priorOrder(legal.filter((k) => !pSet.has(k)), priors);

  for (const [k, where] of [...P.map((k) => [k, 'P']), ...R.map((k) => [k, 'R'])]) {
    if (ownWins.has(k)) {
      examined.push({ move: k, in: where, wins: true });
      return base('REPLACED_WIN', k, examined);
    }
  }
  for (const k of P) {
    const l = losesInOne(state, k, scan, mutate);
    examined.push({ move: k, in: 'P', loses: l });
    if (!l) return base('REPLACED_P', k, examined);
  }
  if (!mutate.stopAt16) {
    for (const k of R) {
      const l = losesInOne(state, k, scan, mutate);
      examined.push({ move: k, in: 'R', loses: l });
      if (!l) return base('REPLACED_R', k, examined);
    }
  }
  return base('UNDEFENDABLE', c, examined);
}

/** Every legal Hard move's one-move-loss verdict (the safe set), with the given scan. */
export function safeSet(state, scan = fastWins) {
  const out = [];
  for (const m of state.legalMoves()) {
    if (!losesInOne(state, m, scan)) out.push(keyOf(m));
  }
  return out.sort(byRowCol);
}

/** Counts `evaluate` calls through a transparent proxy; nothing else is touched. */
export function countingInference(inference) {
  const counter = { calls: 0 };
  const proxy = new Proxy(inference, {
    get(target, prop, receiver) {
      if (prop === 'evaluate') {
        return async (...args) => {
          counter.calls += 1;
          return target.evaluate(...args);
        };
      }
      const v = Reflect.get(target, prop, receiver);
      return typeof v === 'function' ? v.bind(target) : v;
    },
  });
  return { inference: proxy, counter };
}

/**
 * The shipped search on a dedicated instance (built as server/protocol_move.js builds it), then the check on its
 * result, with the ROOT PRIORS CAPTURED FROM THE SEARCH'S OWN ROOT (read after it returns, no extra evaluation).
 * Self-checks: the search fingerprint and the evaluation count are the same after the check as before it.
 */
export async function searchWithCheck({ inference, gameState, nSims = 200, searchSeed, mutate = {} }) {
  const { inference: counted, counter } = countingInference(inference);
  const mcts = dedicatedSearch(counted, nSims, searchSeed);
  const t0 = performance.now();
  const out = await mcts.search(gameState);
  const searchSeconds = (performance.now() - t0) / 1000;
  if (out.aborted) throw new Error('the search was aborted');
  const priors = mcts.lastRoot.priors;
  const fpBefore = searchFingerprint(mcts);
  const evBefore = counter.calls;
  if (mutate.consumeDraw) mcts.rng.random();
  if (mutate.extraEval) await counted.evaluate(gameState.toTensorHWC(), gameState.legalMoves());
  const t1 = performance.now();
  const check = oneMoveLossCheck({ state: gameState, choice: out.choice, rounds: mcts.lastRounds, priors, mutate });
  const checkSeconds = (performance.now() - t1) / 1000;
  const fpAfter = searchFingerprint(mcts);
  const failures = [];
  if (fpAfter !== fpBefore) failures.push('the search fingerprint changed across the check');
  if (counter.calls !== evBefore) failures.push(`the evaluation count changed across the check (${evBefore} -> ${counter.calls})`);
  return {
    choice: out.choice,
    visitCounts: out.visitCounts,
    rounds: mcts.lastRounds,
    priors,
    check,
    fingerprint: fpAfter,
    evaluations: counter.calls,
    searchSeconds,
    checkSeconds,
    selfcheck: { ok: failures.length === 0, failures },
    mcts,
  };
}

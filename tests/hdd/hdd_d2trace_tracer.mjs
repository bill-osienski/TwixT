/**
 * Hard defence D2 trace (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1, §4.1-§4.3): the
 * TEST-ONLY TRACER. It runs a DEDICATED instance of the shipped class RootSequentialHalvingMCTS, built exactly as
 * server/protocol_move.js builds it, and observes it through two instance-level wrappers that call the shipped methods
 * unchanged and only read:
 *
 *   - `_simulate(root, key)`: after the shipped method returns, a SIMULATION BOUNDARY. Exactly one root child (`key`)
 *     must have gained exactly one visit, and the root's count must equal the simulation count. The key is appended to
 *     the current round's observed sequence.
 *   - `_backup(path, value)`: before the shipped method runs, the leaf is recorded (a leaf the search did not expand
 *     is terminal; its winner is read once), with the path length, into per-round, per-child aggregates.
 *
 * RANKING BOUNDARIES. `rank()` is a closure inside the shipped `search`, so it cannot be called. The tracer knows a
 * boundary from the shipped schedule (`schedule`): the simulation count at which a round's allotment is complete.
 * Between that simulation and `rank()` the shipped code only counts and calls `progress()`, so the tree is static and
 * the snapshot sees what `rank()` sees. The snapshot records every survivor's prior, ACTUAL visits, q (root side), the
 * log-prior term L, the weighted value term W, the score S (the exported `score()`), the rank, and the certificate
 * trace (§4.3).
 *
 * SELF-CHECKS (any failure makes the search VOID in the driver):
 *   - every simulation boundary held (one child, one visit; root count = simulation count);
 *   - at each ranking boundary: the simulation count is the schedule's cumulative count, and EVERY root child's visit
 *     count equals its cumulative allotment computed from the product's own `lastRounds` (rank order) and the shipped
 *     formula, including the final round's extra visits. A late snapshot can leave the ranking unchanged; this check
 *     does not depend on the ranking;
 *   - each round's observed simulation sequence is the shipped round-robin over that round's survivors in rank order;
 *   - the tracer's rankings reproduce `lastRounds` (order included) and the product's choice;
 *   - the total is N and the reported visit counts equal the tree's.
 *
 * `mutate` exists for the build tests' mutation controls only; the driver never passes it.
 */
import { createHash } from 'node:crypto';

import { RootSequentialHalvingMCTS, HALVING, score } from '../../server/root_halving.js';
import { PyRandom } from '../../server/py_random.js';

export const C_PUCT = 1.5;

export const key = (m) => `${m[0]},${m[1]}`;
const decode = (k) => k.split(',').map(Number);
export const byRowCol = (a, b) => {
  const [ra, ca] = decode(a);
  const [rb, cb] = decode(b);
  return ra - rb || ca - cb;
};

function bitLength(n) {
  let k = 0;
  for (let v = n; v > 0; v = Math.floor(v / 2)) k += 1;
  return k;
}

/**
 * The shipped visit schedule for N simulations over m candidates (server/root_halving.js): per visiting round, the
 * number of survivors, the base visits each, the remainder (final round only: one extra each to the first survivors
 * in rank order), and the cumulative simulation count at the end of the round (the ranking boundary).
 */
export function schedule(n, m) {
  const R = bitLength(m - 1);
  const out = [];
  let s = m;
  let used = 0;
  for (let i = 0; i < R - 1; i++) {
    const each = Math.floor(n / (R * s));
    used += each * s;
    out.push({ survivors: s, each, extra: 0, boundary: used });
    s = Math.ceil(s / 2);
  }
  const remaining = n - used;
  out.push({ survivors: s, each: Math.floor(remaining / s), extra: remaining % s, boundary: n });
  return out;
}

/** The allotment of one visiting round: [key, visits] in rank order, the extra visits to the first survivors. */
export function allotment(survivorsInRankOrder, sched, isFinal) {
  return survivorsInRankOrder.map((k, i) => [k, sched.each + (isFinal && i < sched.extra ? 1 : 0)]);
}

/** The shipped round-robin order of one round's simulations. */
export function roundRobin(allot) {
  const seq = [];
  let most = 0;
  for (const [, k] of allot) if (k > most) most = k;
  for (let t = 0; t < most; t++) for (const [kk, k] of allot) if (t < k) seq.push(kk);
  return seq;
}

/** The shipped rank order: score desc, then higher prior, then (row, col). */
export function rankOrder(entries, reverseTies = false) {
  return entries.slice().sort((a, b) => {
    if (a.S !== b.S) return a.S > b.S ? -1 : 1;
    const t = a.prior !== b.prior ? (a.prior > b.prior ? -1 : 1) : byRowCol(a.move, b.move);
    return reverseTies ? -t : t;
  });
}

/** The dedicated instance, built as server/protocol_move.js builds it (nSimulations, cPuct 1.5, the search stream). */
export function dedicatedSearch(inference, nSims, searchSeed) {
  return new RootSequentialHalvingMCTS(inference, { nSimulations: nSims, cPuct: C_PUCT, rng: new PyRandom(searchSeed) });
}

// ------------------------------------------------------------------------------------------- certificate trace (§4.3)

/** The certificate's own depth in attacker moves: an unlisted defender reply is answered by one immediate win. */
export function certDepth(nodes, idx) {
  const n = nodes[idx];
  if ('win' in n) return 1;
  let d = 1;
  for (const [, j] of n.replies) d = Math.max(d, certDepth(nodes, j));
  return 1 + d;
}

/** Simulations that ended at a terminal node won by `attacker`, anywhere in `node`'s visited subtree. */
export function attackerWinSims(node, attacker, term) {
  let s = 0;
  const stack = [node];
  while (stack.length) {
    const x = stack.pop();
    if (term.get(x) === attacker) s += x.visitCount;
    for (const c of x.children.values()) if (c.visitCount > 0) stack.push(c);
  }
  return s;
}

/**
 * The three findings for survivor node `x` (attacker to move) under its certificate `idx`:
 *   V  the visits of the certificate's first attacker move under x;
 *   D  the most certified attacker moves on any visited path that follows the certificate (attacker moves as given;
 *      any visited defender reply; a listed reply follows its sub-certificate; an unlisted one is followed by any
 *      immediate attacker win);
 *   W  whether such a path ends at a terminal attacker win, with the simulations that ended there.
 * `term` maps terminal nodes to their winner (recorded at backup). `depthBias` is a mutation control only.
 */
export function certTrace(x, nodes, idx, attacker, term, { depthBias = 0 } = {}) {
  const n0 = nodes[idx];
  const first = x.children.get(key('win' in n0 ? n0.win : n0.move));
  let D = 0;
  let winSims = 0;
  const walk = (node, j, depth) => {
    const n = nodes[j];
    if ('win' in n) {
      const c = node.children.get(key(n.win));
      if (c && c.visitCount > 0) {
        D = Math.max(D, depth + 1);
        if (term.get(c) === attacker) winSims += c.visitCount;
      }
      return;
    }
    const c = node.children.get(key(n.move));
    if (!(c && c.visitCount > 0)) return;
    D = Math.max(D, depth + 1);
    const branches = new Map(n.replies.map(([m, jj]) => [key(m), jj]));
    for (const [rk, r] of c.children) {
      if (r.visitCount === 0) continue;
      const jj = branches.get(rk);
      if (jj !== undefined) {
        walk(r, jj, depth + 1);
      } else {
        for (const w of r.children.values()) {
          if (w.visitCount > 0 && term.get(w) === attacker) {
            D = Math.max(D, depth + 2);
            winSims += w.visitCount;
          }
        }
      }
    }
  };
  walk(x, idx, 0);
  const all = attackerWinSims(x, attacker, term);
  return {
    V: first ? first.visitCount : 0,
    D: D + depthBias,
    cert_depth: certDepth(nodes, idx),
    W: winSims > 0,
    win_sims: winSims,
    off_cert_win_sims: all - winSims,
  };
}

/** The attacker's most-visited reply under x (ties by (row, col)), or null. */
export function attackerBest(x) {
  let best = null;
  for (const [k, c] of x.children) {
    if (c.visitCount === 0) continue;
    if (best === null || c.visitCount > best.N || (c.visitCount === best.N && byRowCol(k, best.move) < 0)) best = { move: k, N: c.visitCount };
  }
  return best;
}

// ------------------------------------------------------------------------------------------------------ the tracer

const childVisits = (root) => new Map([...root.children].map(([k, c]) => [k, c.visitCount]));

/**
 * One traced search. `cert` is { roots: {key: idx}, nodes } for the position (the committed certificates) or null.
 * Returns { choice, visitCounts, rounds, rankings, allotments, leaves, selfcheck, mcts }; `mcts` is for the build
 * tests' fingerprints only and is never written.
 */
export async function tracedSearch({ inference, gameState, nSims, searchSeed, cert = null, mutate = {} }) {
  const mcts = dedicatedSearch(inference, nSims, searchSeed);
  const shippedSimulate = mcts._simulate;
  const shippedBackup = mcts._backup;
  const failures = [];
  const fail = (s) => {
    if (failures.length < 20) failures.push(s);
  };
  const term = new Map();
  let root = null;
  let sched = null;
  let k = 0;
  let round = 0;
  let survivors = null;
  const seqs = [];
  const leaves = [];
  const rankings = [];
  const entered = [];
  let rootPlayer = null;

  const snapshot = () => {
    let maxN = 0;
    for (const c of root.children.values()) if (c.visitCount > maxN) maxN = c.visitCount;
    const entries = survivors.map((m) => {
      const child = root.children.get(m);
      const prior = root.priors.get(m);
      const N = child ? child.visitCount : 0;
      const q = child ? -child.qValue : 0;
      const L = Math.log(Math.max(prior, HALVING.PRIOR_FLOOR));
      const W = ((HALVING.C_VISIT + maxN) * HALVING.C_SCALE * (q + 1.0)) / 2.0;
      const S = score(prior, q, maxN);
      if (S !== L + W) fail(`ranking ${round}: S !== L + W for ${m}`);
      return { move: m, prior, N, q, L, W, S };
    });
    const ordered = rankOrder(entries, mutate.reverseTies === true);
    const isFinal = round === sched.length - 1;
    const keep = isFinal ? 1 : Math.ceil(ordered.length / 2);
    const attacker = root.state.toMove === 'red' ? 'black' : 'red';
    const out = ordered.map((e, i) => {
      const child = root.children.get(e.move);
      const idx = cert?.roots?.[e.move];
      const traced = child && idx !== undefined
        ? certTrace(child, cert.nodes, idx, attacker, term, { depthBias: mutate.certDepthBias ?? 0 })
        : null;
      return { ...e, rank: i + 1, kept: i < keep, cert: traced,
        attacker_best: child ? attackerBest(child) : null,
        attacker_win_sims: child ? attackerWinSims(child, attacker, term) : 0 };
    });
    const visits = Object.fromEntries([...root.children].filter(([, c]) => c.visitCount > 0).map(([m, c]) => [m, c.visitCount]));
    rankings.push({ index: round, sims: k, maxN, weight: HALVING.C_VISIT + maxN, final: isFinal, survivors: out, visits });
    survivors = ordered.slice(0, keep).map((e) => e.move);
  };

  mcts._simulate = async function tracedSimulate(r, overrideKey) {
    if (root === null) {
      root = r;
      rootPlayer = root.state.toMove;
      const keys = root.moves.map(key);
      survivors = keys.slice().sort((a, b) => {
        const pa = root.priors.get(a);
        const pb = root.priors.get(b);
        if (pa !== pb) return pa > pb ? -1 : 1;
        return byRowCol(a, b);
      }).slice(0, HALVING.CANDIDATES);
      sched = schedule(nSims, survivors.length);
      if (cert) {
        // §3: every non-acceptable candidate must carry a certificate (checked again by the analyser against A)
        for (const m of survivors) if (cert.roots[m] === undefined && !cert.A.has(m)) fail(`candidate ${m} has no certificate`);
      }
    }
    if (seqs[round] === undefined) {
      seqs[round] = [];
      leaves[round] = {};
      entered[round] = survivors.slice();
    }
    const before = childVisits(root);
    await shippedSimulate.call(this, r, overrideKey);
    k += 1;
    const after = childVisits(root);
    for (const [m, v] of after) {
      const want = (before.get(m) ?? 0) + (m === overrideKey ? 1 : 0);
      if (v !== want) fail(`simulation ${k}: child ${m} has ${v} visits, expected ${want}`);
    }
    if (!after.has(overrideKey)) fail(`simulation ${k}: ${overrideKey} not materialized`);
    if (root.visitCount !== k) fail(`simulation ${k}: root has ${root.visitCount} visits`);
    seqs[round].push(overrideKey);
    if (mutate.consumeDraw && k === 1) this.rng.random();
    if (mutate.writeValueSum && k === sched[0].boundary) root.children.get(overrideKey).valueSum += 1e-9;
    const late = mutate.lateSnapshot && round < sched.length - 1 ? 1 : 0;
    if (k === sched[round].boundary + late) {
      snapshot();
      round += 1;
    }
  };

  mcts._backup = function tracedBackup(path, value) {
    const leaf = path[path.length - 1];
    if (leaf.priors === null) {
      if (!leaf.state.isTerminal()) fail(`an unexpanded leaf is not terminal at simulation ${k + 1}`);
      if (!term.has(leaf)) term.set(leaf, leaf.state.winner());
    }
    if (path.length >= 2) {
      const m = key(path[1].move);
      const agg = leaves[round][m] ?? (leaves[round][m] = { sims: 0, terminal_attacker_win: 0, terminal_root_win: 0, max_depth: 0 });
      agg.sims += 1;
      if (leaf.priors === null) {
        const w = term.get(leaf);
        if (w !== null && w === rootPlayer) agg.terminal_root_win += 1;
        else if (w !== null) agg.terminal_attacker_win += 1;
      }
      agg.max_depth = Math.max(agg.max_depth, path.length - 1);
    }
    return shippedBackup.call(this, path, value);
  };

  const out = await mcts.search(gameState);
  if (out.aborted) fail('aborted');
  const lastRounds = mcts.lastRounds;

  // ---- self-checks against the product's own record of the search
  if (k !== nSims) fail(`${k} simulations, expected ${nSims}`);
  if (rankings.length !== (sched?.length ?? -1)) fail(`${rankings.length} rankings, expected ${sched?.length}`);
  if (JSON.stringify(entered) !== JSON.stringify(lastRounds)) fail('the tracer\'s round survivors are not lastRounds');
  const finalRank = rankings[rankings.length - 1];
  const tracerChoice = finalRank?.survivors.find((e) => e.kept)?.move ?? null;
  if (tracerChoice !== out.choice) fail(`the tracer's choice ${tracerChoice} is not the product's ${out.choice}`);
  const cum = new Map();
  const allotments = [];
  for (let i = 0; i < (sched?.length ?? 0); i++) {
    const rd = lastRounds?.[i] ?? [];
    const isFinal = i === sched.length - 1;
    const allot = allotment(rd, sched[i], isFinal);
    allotments.push(allot);
    for (const [m, v] of allot) cum.set(m, (cum.get(m) ?? 0) + v);
    const r = rankings[i];
    if (!r) continue;
    if (r.sims !== sched[i].boundary) fail(`ranking ${i} snapshot at simulation ${r.sims}, the boundary is ${sched[i].boundary}`);
    const want = Object.fromEntries([...cum].filter(([, v]) => v > 0));
    const got = r.visits;
    const ks = new Set([...Object.keys(want), ...Object.keys(got)]);
    for (const m of ks) if ((want[m] ?? 0) !== (got[m] ?? 0)) fail(`ranking ${i}: ${m} has ${got[m] ?? 0} visits, its allotment is ${want[m] ?? 0}`);
    if (JSON.stringify(seqs[i]) !== JSON.stringify(roundRobin(allot))) fail(`round ${i}: the observed simulation order is not the shipped round-robin`);
  }
  let total = 0;
  for (const [m, v] of out.visitCounts) {
    total += v;
    if ((cum.get(m) ?? 0) !== v) fail(`final: ${m} has ${v} visits, its allotment is ${cum.get(m) ?? 0}`);
    if ((root.children.get(m)?.visitCount ?? 0) !== v) fail(`final: ${m} reported ${v}, the tree has ${root.children.get(m)?.visitCount ?? 0}`);
  }
  if (total !== nSims) fail(`the reported visits sum to ${total}`);

  return {
    choice: out.choice,
    visitCounts: out.visitCounts,
    rounds: lastRounds,
    rankings,
    allotments,
    leaves,
    selfcheck: { ok: failures.length === 0, failures },
    mcts,
  };
}

/** A fingerprint of a finished search: every visited node's key, visits, valueSum and order, plus the stream state. */
export function searchFingerprint(mcts) {
  const h = createHash('sha256');
  const stack = [['root', mcts.lastRoot]];
  while (stack.length) {
    const [k, n] = stack.pop();
    h.update(`${k}|${n.visitCount}|${n.valueSum}|${(n.order ?? []).map(key).join(';')}\n`);
    const kids = [...n.children].filter(([, c]) => c.visitCount > 0).sort((a, b) => byRowCol(a[0], b[0]));
    for (let i = kids.length - 1; i >= 0; i--) stack.push(kids[i]);
  }
  h.update(Buffer.from(mcts.rng.mt.buffer));
  h.update(`|${mcts.rng.mti}`);
  return h.digest('hex');
}

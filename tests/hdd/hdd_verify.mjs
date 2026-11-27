/**
 * Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): the
 * INDEPENDENT JavaScript verification (C1 JS replay, C2 partition re-derivation and certificate replay).
 *
 * Written separately from the Python labeller and on the product's own rules (server/gameLogic.js TwixtState):
 * no code is shared. Differences from the Python search, on purpose:
 *   - immediate wins: every legal move that could reach both goals (on a goal line or knight-adjacent to a
 *     component touching it, computed here from the bridge keys) is applied and tested with the product's win
 *     check (no "through" reduction); `immediateWinsNaive` keeps the plain scan for the self-test;
 *   - saving sets: EVERY legal defender move is tested (no Chebyshev-4 reduction); only the attacker's current
 *     threats T are re-tested after it (H5's exact reduction);
 *   - Lemma 1's set is computed here from its definition.
 * Order at every attacker node (card revision 2): terminal, immediate attacker win, horizon, then Lemma 1.
 *
 *   node tests/hdd/hdd_verify.mjs <items.json> <shard> <nshards> <out.jsonl>
 *
 * Model-free.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { TwixtState, MAX_PLIES } from '../../server/gameLogic.js';

const N = 24;
const KN = [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]];
const HORIZON = { L1: 0, L2: 1, L3: 12 };
const OTHER = { red: 'black', black: 'red' };

const key = (r, c) => `${r},${c}`;
const parse = (k) => k.split(',').map(Number);

export function replay(moves) {
  let s = new TwixtState({});
  for (const [r, c] of moves) {
    if (!s.isValidPlacement(r, c)) throw new Error(`illegal move ${r},${c} at ply ${s.ply}`);
    s = s.applyMove([r, c]);
  }
  return s;
}

function asColour(s, colour) {
  const t = s.copy();
  t.toMove = colour;
  return t;
}

/**
 * Cells that could give a newly placed `colour` peg contact with goal 1 and with goal 2: the goal line itself, or a
 * knight neighbour of a peg whose bridge component touches that goal. A winning move's component is the move plus
 * the components it links to, so every winning move lies in both sets (a necessary condition; each candidate is
 * then tested exactly with the product's applyMove and _checkWin). Components are computed here from the bridge
 * keys, independently of the Python labeller.
 */
function reachSets(t, colour) {
  const adj = new Map();
  for (const b of t.bridges) {
    const [p, q] = b.split('-');
    if (t.pegs.get(p) !== colour) continue;
    if (!adj.has(p)) adj.set(p, []);
    if (!adj.has(q)) adj.set(q, []);
    adj.get(p).push(q);
    adj.get(q).push(p);
  }
  const axis = colour === 'red' ? 0 : 1;
  const seen = new Map();
  const r1 = new Set(), r2 = new Set();
  for (let i = 0; i < N; i++) {
    r1.add(axis === 0 ? key(0, i) : key(i, 0));
    r2.add(axis === 0 ? key(N - 1, i) : key(i, N - 1));
  }
  for (const [k, p] of t.pegs) {
    if (p !== colour || seen.has(k)) continue;
    const comp = [k];
    seen.set(k, true);
    let f = 0;
    for (let i = 0; i < comp.length; i++) {
      const v = parse(comp[i])[axis];
      if (v === 0) f |= 1;
      if (v === N - 1) f |= 2;
      for (const n of adj.get(comp[i]) ?? []) if (!seen.has(n)) { seen.set(n, true); comp.push(n); }
    }
    if (!f) continue;
    for (const ck of comp) {
      const [r, c] = parse(ck);
      for (const [dr, dc] of KN) {
        const kk = key(r + dr, c + dc);
        if (f & 1) r1.add(kk);
        if (f & 2) r2.add(kk);
      }
    }
  }
  return [r1, r2];
}

/** `colour`'s immediate winning moves, sorted [r, c]. */
export function immediateWins(s, colour) {
  const t = s.toMove === colour ? s : asColour(s, colour);
  const [r1, r2] = reachSets(t, colour);
  const out = [];
  for (const k of r1) {
    if (!r2.has(k)) continue;
    const m = parse(k);
    if (m[0] < 0 || m[0] >= N || m[1] < 0 || m[1] >= N || !t.isValidPlacement(m[0], m[1])) continue;
    if (t.applyMove(m)._checkWin(colour)) out.push(m);
  }
  return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

/** The naive scan (every legal move knight-adjacent to an own peg), kept for the self-test. */
export function immediateWinsNaive(s, colour) {
  const t = s.toMove === colour ? s : asColour(s, colour);
  const cand = new Set();
  for (const [k, p] of t.pegs) {
    if (p !== colour) continue;
    const [r, c] = parse(k);
    for (const [dr, dc] of KN) {
      const rr = r + dr, cc = c + dc;
      if (t.isValidPlacement(rr, cc)) cand.add(key(rr, cc));
    }
  }
  const out = [];
  for (const k of cand) {
    const m = parse(k);
    if (t.applyMove(m)._checkWin(colour)) out.push(m);
  }
  return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

/** Does `colour` have an immediate win? Exact: `hints` (cells) are tried first, then the full scan. */
export function hasImmediateWin(s, colour, hints = []) {
  const t = s.toMove === colour ? s : asColour(s, colour);
  for (const [r, c] of hints) {
    if (t.isValidPlacement(r, c) && t.applyMove([r, c])._checkWin(colour)) return true;
  }
  return immediateWins(t, colour).length > 0;
}

/** Lemma 1's set for `colour`, from its definition: N(P) plus goal cells knight-adjacent to N(P). */
export function lemmaSet(s, colour) {
  const t = s.toMove === colour ? s : asColour(s, colour);
  const n1 = new Set();
  for (const [k, p] of t.pegs) {
    if (p !== colour) continue;
    const [r, c] = parse(k);
    for (const [dr, dc] of KN) {
      const rr = r + dr, cc = c + dc;
      if (rr >= 0 && rr < N && cc >= 0 && cc < N) n1.add(key(rr, cc));
    }
  }
  const out = new Set();
  for (const k of n1) {
    const [r, c] = parse(k);
    if (t.isValidPlacement(r, c)) out.add(k);
  }
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const goal = colour === 'red' ? (i === 0 || i === N - 1) : (j === 0 || j === N - 1);
      if (!goal || out.has(key(i, j)) || !t.isValidPlacement(i, j)) continue;
      if (KN.some(([dr, dc]) => n1.has(key(i + dr, j + dc)))) out.add(key(i, j));
    }
  }
  return [...out].map(parse).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

/** Every legal move of the side to move in s after which `att` has no immediate win, given att's threats T. */
function savingSet(s, att, T) {
  const out = [];
  for (const m of s.legalMoves()) {
    const s2 = s.applyMove(m);
    let saved = true;
    for (const [r, c] of T) {
      const t = asColour(s2, att);
      if (t.isValidPlacement(r, c) && t.applyMove([r, c])._checkWin(att)) { saved = false; break; }
    }
    if (saved) out.push(m);
  }
  return out;
}

function posKey(s) {
  return [...s.pegs.entries()].map(([k, p]) => `${k}${p[0]}`).sort().join(';') + '|' + [...s.bridges].sort().join(';');
}

class Search {
  constructor(att) {
    this.att = att;
    this.def = OTHER[att];
    this.ttTrue = new Map();
    this.ttFalse = new Map();
    this.nodes = 0;
    this.killers = [];
  }

  killer(a) {
    const k = key(a[0], a[1]);
    this.killers = [k, ...this.killers.filter((x) => x !== k)].slice(0, 32);
  }

  /** X (att) to move in s. */
  win(s, k) {
    this.nodes++;
    // 1. terminal
    if (s.winner() !== null || s.ply >= MAX_PLIES || s.legalMoves().length === 0) return false;
    // 2. immediate attacker win
    if (hasImmediateWin(s, this.att, this.killers.map(parse))) return true;
    // 3. horizon
    if (k === 0) return false;
    const pk = posKey(s);
    const t = this.ttTrue.get(pk);
    if (t !== undefined && t <= k) return true;
    if ((this.ttFalse.get(pk) ?? -1) >= k) return false;
    // 4. Lemma 1
    const lem = lemmaSet(s, this.att);
    const inLem = new Set(lem.map(([r, c]) => key(r, c)));
    const first = this.killers.filter((k) => inLem.has(k));
    const firstSet = new Set(first);
    const order = [...first.map(parse), ...lem.filter(([r, c]) => !firstSet.has(key(r, c)))];
    for (const a of order) {
      const s2 = s.applyMove(a);
      const T = immediateWins(s2, this.att);
      if (!T.length) continue;
      if (hasImmediateWin(s2, this.def)) continue;                 // OWN_WIN
      const D = savingSet(s2, this.att, T);
      if (!D.length) { this.ttTrue.set(pk, k); this.killer(a); return true; }   // UNDEFENDABLE
      if (k === 1) continue;
      if (D.every((r) => this.win(s2.applyMove(r), k - 1))) { this.ttTrue.set(pk, k); this.killer(a); return true; }
    }
    this.ttFalse.set(pk, Math.max(k, this.ttFalse.get(pk) ?? -1));
    return false;
  }
}

/** The full partition of a root (defender to move) at the class horizon. */
export function partition(root, cls) {
  const def = root.toMove;
  const S = new Search(OTHER[def]);
  const L = [], A = [];
  for (const r of root.legalMoves()) {
    const s = root.applyMove(r);
    const lost = s.winner() === def ? false : S.win(s, HORIZON[cls]);
    (lost ? L : A).push(r);
  }
  return { L, A, nodes: S.nodes };
}

/** Class of a root by card revision 2 §3.2 (flip = same pegs, attacker to move). */
export function rootClass(root) {
  const def = root.toMove, att = OTHER[def];
  if (immediateWins(root, def).length) return 'OWN_WIN';
  if (immediateWins(root, att).length) return 'L1';
  const flip = asColour(root, att);
  const S = new Search(att);
  if (S.win(flip, 1)) return 'L2';
  if (S.win(flip, 12)) return 'L3';
  return 'QUIET';
}

/** Replay one certificate node (attacker to move in s). Every defender reply is a branch or loses at once. */
function certOk(s, nodes, idx, att) {
  const n = nodes[idx];
  if ('win' in n) {
    const [r, c] = n.win;
    return s.toMove === att && s.isValidPlacement(r, c) && s.applyMove([r, c])._checkWin(att);
  }
  const [r, c] = n.move;
  if (s.toMove !== att || !s.isValidPlacement(r, c)) return false;
  const s2 = s.applyMove([r, c]);
  if (s2.winner() !== null) return false;
  const branches = new Map(n.replies.map(([m, j]) => [key(m[0], m[1]), j]));
  const T = immediateWins(s2, att);
  for (const m of s2.legalMoves()) {
    const s3 = s2.applyMove(m);
    if (s3.winner() !== null) return false;                          // the defender won: not a proof
    const j = branches.get(key(m[0], m[1]));
    if (j !== undefined) {
      if (!certOk(s3, nodes, j, att)) return false;
    } else if (!hasImmediateWin(s3, att, T)) {
      return false;
    }
  }
  return true;
}

const sortKeys = (xs) => xs.map(([r, c]) => key(r, c)).sort();

export function verifyItem(it) {
  const t0 = Date.now();
  const out = { id: it.id };
  // C1: replay and stored pegs/links
  const root = replay(it.moves);
  const pegs = [...root.pegs.entries()].map(([k, p]) => `${k},${p}`).sort();
  const want = it.pegs.map(([r, c, p]) => `${r},${c},${p}`).sort();
  const links = [...root.bridges].sort();
  const wantLinks = it.links.map(([a, b, c, d]) => `${a},${b}-${c},${d}`).sort();
  out.replay_ok = JSON.stringify(pegs) === JSON.stringify(want) && JSON.stringify(links) === JSON.stringify(wantLinks)
    && root.toMove === it.to_move && root.ply === it.ply;
  // C2: class and partition re-derived
  out.class_js = rootClass(root);
  const p = partition(root, it.class);
  out.A_js = sortKeys(p.A);
  out.partition_equal = out.class_js === it.class
    && JSON.stringify(out.A_js) === JSON.stringify(sortKeys(it.A))
    && JSON.stringify(sortKeys(p.L)) === JSON.stringify(sortKeys(it.L));
  // C2: every certificate replayed
  const att = OTHER[root.toMove];
  let bad = 0;
  for (const [r, c] of it.L) {
    const idx = it.cert_roots[key(r, c)];
    if (idx === undefined || !certOk(root.applyMove([r, c]), it.cert_nodes, idx, att)) bad++;
  }
  out.certs_bad = bad;
  out.certs_ok = bad === 0 && Object.keys(it.cert_roots).length === it.L.length;
  out.nodes_js = p.nodes;
  out.seconds = (Date.now() - t0) / 1000;
  return out;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , file, shard, nshards, outFile] = process.argv;
  const items = JSON.parse(fs.readFileSync(file, 'utf8')).items;
  const fd = fs.openSync(outFile, 'a');
  for (let i = Number(shard); i < items.length; i += Number(nshards)) {
    const res = verifyItem(items[i]);
    fs.writeSync(fd, JSON.stringify(res) + '\n');
  }
  fs.closeSync(fd);
}

// C2-JS completion (card revision 3): exported for the checkpointing driver hdd_verify_resume.mjs; no logic changed.
export { Search, certOk, HORIZON, OTHER };

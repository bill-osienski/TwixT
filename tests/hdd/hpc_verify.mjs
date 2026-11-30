/**
 * Hard policy whole-board context (card docs/superpowers/2026-11-30-hard-policy-context-card.md, revision 2, §3.1):
 * the INDEPENDENT JavaScript verifier for one flip pair, on the product's own rules (server/gameLogic.js) and the
 * product's own encoder (TwixtState.toTensorHWC, server/mirror_inference.js mirrorBoardHWC). It reuses the
 * diagnostic's independent JS search and certificate replay (tests/hdd/hdd_verify.mjs, unchanged); no code is shared
 * with the Python constructor.
 *
 *   node tests/hdd/hpc_verify.mjs core <pair.json>     -> {replay_ok, windows_ok, distance_ok, own_win_free, certs_ok, ...}
 *   node tests/hdd/hpc_verify.mjs acheck <one.json>    -> {verdict: "A" | "L"}  (the JS search at the class horizon)
 *
 * Model-free.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { mirrorBoardHWC } from '../../server/mirror_inference.js';
import { replay, certOk, immediateWins, Search, HORIZON, OTHER } from './hdd_verify.mjs';

const N = 24;
const FAR = 14;
const WINDOW = 13;

const cheb = ([r1, c1], [r2, c2]) => Math.max(Math.abs(r1 - r2), Math.abs(c1 - c2));
const mirrorCell = ([r, c]) => [r, N - 1 - c];

/** Every cell value within +/-WINDOW of each centre equal, all 30 channels (HWC tensors). */
export function windowsEqual(h1, h2, centres) {
  for (const [r0, c0] of centres) {
    for (let r = Math.max(0, r0 - WINDOW); r <= Math.min(N - 1, r0 + WINDOW); r++) {
      for (let c = Math.max(0, c0 - WINDOW); c <= Math.min(N - 1, c0 + WINDOW); c++) {
        const u = h1[r][c], v = h2[r][c];
        for (let ch = 0; ch < u.length; ch++) if (!Object.is(u[ch], v[ch])) return false;
      }
    }
  }
  return true;
}

/** The cells where two records differ (index by index); the pair definition allows exactly one index. */
function differingIndices(m1, m2) {
  if (m1.length !== m2.length) return null;
  const out = [];
  for (let i = 0; i < m1.length; i++) if (m1[i][0] !== m2[i][0] || m1[i][1] !== m2[i][1]) out.push(i);
  return out;
}

export function core(pair) {
  const out = {};
  let s1, s2;
  try {
    s1 = replay(pair.P1);
    s2 = replay(pair.P2);
  } catch (e) {
    return { ...out, replay_ok: false, error: String(e.message) };
  }
  const diff = differingIndices(pair.P1, pair.P2);
  const def = s1.toMove;
  const defIndex = def === 'red' ? 0 : 1;
  out.replay_ok = diff !== null && diff.length === 1 && diff[0] % 2 === defIndex && s1.ply === s2.ply
    && s1.toMove === s2.toMove && !s1.pegs.has(`${pair.a[0]},${pair.a[1]}`) && !s1.pegs.has(`${pair.b[0]},${pair.b[1]}`)
    && s1.isValidPlacement(...pair.a) && s1.isValidPlacement(...pair.b)
    && s2.isValidPlacement(...pair.a) && s2.isValidPlacement(...pair.b);
  if (!out.replay_ok) return out;
  const x1 = pair.P1[diff[0]], x2 = pair.P2[diff[0]];
  out.edit = { index: diff[0], x1, x2 };
  out.distance_ok = [x1, x2].every((x) => cheb(x, pair.a) >= FAR && cheb(x, pair.b) >= FAR);
  const h1 = s1.toTensorHWC(), h2 = s2.toTensorHWC();
  out.window_identity = windowsEqual(h1, h2, [pair.a, pair.b]);
  out.window_mirror = windowsEqual(mirrorBoardHWC(h1), mirrorBoardHWC(h2), [mirrorCell(pair.a), mirrorCell(pair.b)]);
  out.windows_ok = out.window_identity && out.window_mirror;
  out.own_win_free = immediateWins(s1, def).length === 0 && immediateWins(s2, def).length === 0
    && s1.winner() === null && s2.winner() === null;
  const att = OTHER[def];
  const certAfter = (s, reply, t) => {
    const s3 = s.applyMove(reply);
    return s3.winner() === null && certOk(s3, t.nodes, t.root, att);
  };
  out.cert_b_P1 = certAfter(s1, pair.b, pair.cert_b_P1);
  out.cert_a_P2 = certAfter(s2, pair.a, pair.cert_a_P2);
  out.certs_ok = out.cert_b_P1 && out.cert_a_P2;
  return out;
}

/** Is `reply` refuted within the class horizon (JS search)? "L" if so, else "A". */
export function acheck(one) {
  const s = replay(one.moves);
  const def = s.toMove;
  const s2 = s.applyMove(one.reply);
  if (s2.winner() === def) return { verdict: 'A' };
  const S = new Search(OTHER[def]);
  return { verdict: S.win(s2, HORIZON[one.class]) ? 'L' : 'A', nodes: S.nodes };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , mode, file] = process.argv;
  const input = JSON.parse(fs.readFileSync(file, 'utf8'));
  const t0 = Date.now();
  let res;
  if (mode === 'core') res = core(input);
  else if (mode === 'acheck') res = acheck(input);
  else { console.error(`usage: hpc_verify.mjs core|acheck <file>`); process.exit(2); }
  res.seconds = (Date.now() - t0) / 1000;
  process.stdout.write(JSON.stringify(res) + '\n');
}

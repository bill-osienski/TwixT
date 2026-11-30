/**
 * Hard context-sensitivity probe (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1,
 * §2.3): the product-side check of every item before it is frozen, on the product's own rules (server/gameLogic.js) and
 * encoder (TwixtState.toTensorHWC, server/mirror_inference.js mirrorBoardHWC). No code is shared with the Python
 * constructor except the window comparison, reused from tests/hdd/hpc_verify.mjs.
 *
 *   node tests/hdd/hcs_check.mjs <items.json>   ->  {"results": [{id, ok, ...}, ...]}   (input order kept)
 *
 * Model-free.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { mirrorBoardHWC } from '../../server/mirror_inference.js';
import { replay } from './hdd_verify.mjs';
import { windowsEqual } from './hpc_verify.mjs';

const N = 24;
const FAR = 14;
const NEAR = 3;
const cheb = ([r1, c1], [r2, c2]) => Math.max(Math.abs(r1 - r2), Math.abs(c1 - c2));
const mirrorCell = ([r, c]) => [r, N - 1 - c];
const same = (a, b) => a[0] === b[0] && a[1] === b[1];
const prefixOk = (P, P0, x) => P.length === P0.length + 1 && P0.every((m, i) => same(m, P[i])) && same(P[P.length - 1], x);

export function checkItem(it) {
  const out = { id: it.id, stream: it.stream };
  let s1, s2;
  try {
    s1 = replay(it.P1);
    s2 = replay(it.P2);
  } catch (e) {
    return { ...out, ok: false, legal: false, error: String(e.message) };
  }
  const D = it.colour;
  out.legal = prefixOk(it.P1, it.P0, it.x1) && prefixOk(it.P2, it.P0, it.x2) && s1.ply === s2.ply
    && s1.ply === it.P0.length + 1 && s1.toMove === D && s2.toMove === D
    && s1.winner() === null && s2.winner() === null && s1.legalMoves().length > 0 && s2.legalMoves().length > 0
    && [s1, s2].every((s) => s.isValidPlacement(...it.A) && s.isValidPlacement(...it.B)) && !same(it.A, it.B);
  if (it.stream === 'same') out.shape = same(it.x1, it.x2);
  else if (it.stream === 'distant') out.shape = !same(it.x1, it.x2);
  else out.shape = !same(it.x1, it.x2) && [it.x1, it.x2].every((x) => cheb(x, it.A) <= NEAR && !same(x, it.A) && !same(x, it.B));
  if (it.stream === 'local') {
    out.ok = out.legal && out.shape;
    return out;
  }
  out.distance = [it.x1, it.x2].every((x) => cheb(x, it.A) >= FAR && cheb(x, it.B) >= FAR);
  const h1 = s1.toTensorHWC(), h2 = s2.toTensorHWC();
  out.window_identity = windowsEqual(h1, h2, [it.A, it.B]);
  out.window_mirror = windowsEqual(mirrorBoardHWC(h1), mirrorBoardHWC(h2), [mirrorCell(it.A), mirrorCell(it.B)]);
  out.ok = out.legal && out.shape && out.distance && out.window_identity && out.window_mirror;
  return out;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , file] = process.argv;
  if (!file) { console.error('usage: hcs_check.mjs <items.json>'); process.exit(2); }
  const { items } = JSON.parse(fs.readFileSync(file, 'utf8'));
  process.stdout.write(JSON.stringify({ results: items.map(checkItem) }) + '\n');
}

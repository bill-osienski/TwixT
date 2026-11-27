/**
 * Hard defence diagnostic, C2-JS completion (card revision 3): the UNCHANGED independent verifier
 * (tests/hdd/hdd_verify.mjs, whose only change since 3e7d4fcb is one appended export line) run with resumable
 * checkpoints at completed root replies.
 *
 * verifyItem(it) = replay + rootClass + partition (one Search over every legal root reply, in legalMoves() order)
 * + certificate replay for every reply in it.L. Here the same pieces run as separate checkpointed units:
 *
 *   meta   replay_ok and class_js (verifyItem's own code: replay, rootClass)             -> one checkpoint line
 *   work   claims the next unclaimed legal root reply (legalMoves() order; an exclusive claim file per reply, so
 *          several workers of one record share its replies as a queue) and decides it exactly as partition() does
 *          (lost = winner is the defender ? false : S.win(s, HORIZON[cls])), and, for a reply in it.L, replays its
 *          certificate as verifyItem does                                                 -> one line per reply
 *   finish assembles verifyItem's result fields from the checkpoints; refuses unless every legal root reply has
 *          exactly one line (or agreeing duplicates) and the meta line exists.
 *
 * Search is exact: its transposition tables and killer moves change only the order and the node count, never a
 * reply's verdict, so a resumed worker (a fresh Search) gives the same verdicts. Only nodes_js and seconds can
 * differ from an uninterrupted single-worker run (nodes are summed over the completed replies; work lost at an interruption is
 * not counted). --reset-heap-mb drops the Search between replies when the heap passes that size (also exact).
 *
 *   node tests/hdd/hdd_verify_resume.mjs meta   <item.json> <ckpt_dir>
 *   node tests/hdd/hdd_verify_resume.mjs work   <item.json> <ckpt_dir> <worker> [--stop-after N] [--reset-heap-mb M]
 *   node tests/hdd/hdd_verify_resume.mjs release <item.json> <ckpt_dir>     (no worker running: drop claims of
 *                                                                           replies with no checkpoint line)
 *   node tests/hdd/hdd_verify_resume.mjs finish <item.json> <ckpt_dir> <out.jsonl>
 *
 * Checkpoint files (one writer each): <ckpt_dir>/meta.jsonl, <ckpt_dir>/replies.<worker>.jsonl; every line is
 * fsynced; a torn last line (no newline) is cut before the writer appends. Model-free.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { replay, rootClass, Search, certOk, HORIZON, OTHER } from './hdd_verify.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const sha = (f) => crypto.createHash('sha256').update(fs.readFileSync(f)).digest('hex');
export const VERIFIER_SHA = sha(path.join(HERE, 'hdd_verify.mjs'));
export const DRIVER_SHA = sha(fileURLToPath(import.meta.url));
const key = (r, c) => `${r},${c}`;
const sortKeys = (xs) => xs.map(([r, c]) => key(r, c)).sort();

/** Complete lines of a checkpoint file; a torn last line (no trailing newline) is ignored, any other bad line throws. */
export function readLines(f) {
  if (!fs.existsSync(f)) return [];
  const text = fs.readFileSync(f, 'utf8');
  const parts = text.split('\n');
  parts.pop();                                       // '' after the last newline, or a torn line
  return parts.map((l, n) => {
    try { return JSON.parse(l); } catch (e) { throw new Error(`${f}: bad checkpoint line ${n + 1}`); }
  });
}

function openForAppend(f) {
  if (fs.existsSync(f)) {
    const text = fs.readFileSync(f, 'utf8');
    const cut = text.lastIndexOf('\n') + 1;
    if (cut !== text.length) fs.truncateSync(f, Buffer.byteLength(text.slice(0, cut)));
  }
  return fs.openSync(f, 'a');
}

function writeLine(fd, obj) {
  fs.writeSync(fd, JSON.stringify(obj) + '\n');
  fs.fsyncSync(fd);
}

function readItem(f) {
  const items = JSON.parse(fs.readFileSync(f, 'utf8')).items;
  if (items.length !== 1) throw new Error('one item per file');
  return items[0];
}

function stamp(it, x) {
  return { id: it.id, verifier_sha: VERIFIER_SHA, ...x };
}

function checkStamp(it, x, f) {
  if (x.id !== it.id || x.verifier_sha !== VERIFIER_SHA) throw new Error(`${f}: line for ${x.id} / ${x.verifier_sha}`);
}

/** Every completed reply line of the record, keyed by root-reply index. */
export function doneReplies(it, dir) {
  const done = new Map();
  for (const f of fs.readdirSync(dir).filter((n) => /^replies\.\d+\.jsonl$/.test(n)).sort()) {
    for (const x of readLines(path.join(dir, f))) {
      checkStamp(it, x, f);
      if (done.has(x.i)) {
        const y = done.get(x.i);
        if (y.lost !== x.lost || y.cert !== x.cert || key(...y.move) !== key(...x.move)) {
          throw new Error(`reply ${x.i} has disagreeing checkpoint lines`);
        }
      } else {
        done.set(x.i, x);
      }
    }
  }
  return done;
}

export function runMeta(it, dir) {
  const f = path.join(dir, 'meta.jsonl');
  const have = readLines(f);
  if (have.length) return;
  const t0 = Date.now();
  // as verifyItem: C1 replay and stored pegs/links, then the class
  const root = replay(it.moves);
  const pegs = [...root.pegs.entries()].map(([k, p]) => `${k},${p}`).sort();
  const want = it.pegs.map(([r, c, p]) => `${r},${c},${p}`).sort();
  const links = [...root.bridges].sort();
  const wantLinks = it.links.map(([a, b, c, d]) => `${a},${b}-${c},${d}`).sort();
  const replay_ok = JSON.stringify(pegs) === JSON.stringify(want)
    && JSON.stringify(links) === JSON.stringify(wantLinks) && root.toMove === it.to_move && root.ply === it.ply;
  const class_js = rootClass(root);
  const fd = openForAppend(f);
  writeLine(fd, stamp(it, { kind: 'meta', replay_ok, class_js, seconds: (Date.now() - t0) / 1000 }));
  fs.closeSync(fd);
}

function claimDir(dir) {
  const d = path.join(dir, 'claims');
  fs.mkdirSync(d, { recursive: true });
  return d;
}

/** Drop the claims of replies that have no checkpoint line (call only while no worker of the record runs). */
export function releaseClaims(it, dir) {
  const done = doneReplies(it, dir);
  const d = claimDir(dir);
  let n = 0;
  for (const f of fs.readdirSync(d)) {
    if (!done.has(Number(f))) { fs.unlinkSync(path.join(d, f)); n++; }
  }
  return n;
}

function claim(d, i) {
  try {
    fs.closeSync(fs.openSync(path.join(d, String(i)), 'wx'));
    return true;
  } catch (e) {
    if (e.code === 'EEXIST') return false;
    throw e;
  }
}

export function runWork(it, dir, worker, { stopAfter = Infinity, resetHeapMb = Infinity } = {}) {
  const root = replay(it.moves);
  const def = root.toMove, att = OTHER[def];
  const inL = new Set(sortKeys(it.L));
  const done = doneReplies(it, dir);
  const cd = claimDir(dir);
  const fd = openForAppend(path.join(dir, `replies.${worker}.jsonl`));
  let S = new Search(att);
  let wrote = 0;
  const moves = root.legalMoves();
  for (let i = 0; i < moves.length && wrote < stopAfter; i++) {
    if (done.has(i) || !claim(cd, i)) continue;
    if (process.memoryUsage().heapUsed > resetHeapMb * 2 ** 20) S = new Search(att);
    const r = moves[i];
    const t0 = Date.now();
    const n0 = S.nodes;
    // exactly partition()'s step for this reply
    const s = root.applyMove(r);
    const lost = s.winner() === def ? false : S.win(s, HORIZON[it.class]);
    // exactly verifyItem's certificate step for this reply, when it is in the stored L
    let cert = null;
    if (inL.has(key(r[0], r[1]))) {
      const idx = it.cert_roots[key(r[0], r[1])];
      cert = idx !== undefined && certOk(root.applyMove([r[0], r[1]]), it.cert_nodes, idx, att);
    }
    writeLine(fd, stamp(it, { kind: 'reply', i, move: r, lost, cert, nodes: S.nodes - n0,
      seconds: (Date.now() - t0) / 1000, worker }));
    wrote++;
  }
  fs.closeSync(fd);
}

/** verifyItem's result from the checkpoints, or {complete: false, ...}. */
export function finish(it, dir) {
  const meta = readLines(path.join(dir, 'meta.jsonl'));
  meta.forEach((x) => checkStamp(it, x, 'meta.jsonl'));
  const root = replay(it.moves);
  const moves = root.legalMoves();
  const done = doneReplies(it, dir);
  const missing = moves.map((_, i) => i).filter((i) => !done.has(i));
  if (!meta.length || missing.length) return { complete: false, meta: meta.length > 0, replies_missing: missing.length };
  const L = [], A = [];
  let nodes = 0, secs = meta[0].seconds;
  moves.forEach((r, i) => {
    const x = done.get(i);
    if (key(...x.move) !== key(r[0], r[1])) throw new Error(`reply ${i}: move differs`);
    (x.lost ? L : A).push(r);
    nodes += x.nodes;
    secs += x.seconds;
  });
  const out = { id: it.id, replay_ok: meta[0].replay_ok, class_js: meta[0].class_js };
  out.A_js = sortKeys(A);
  out.partition_equal = out.class_js === it.class
    && JSON.stringify(out.A_js) === JSON.stringify(sortKeys(it.A))
    && JSON.stringify(sortKeys(L)) === JSON.stringify(sortKeys(it.L));
  // certificates: every stored L reply. A stored L move that is not a legal root reply is replayed here, as
  // verifyItem would.
  const att = OTHER[root.toMove];
  const byKey = new Map([...done.values()].map((x) => [key(...x.move), x]));
  let bad = 0;
  for (const [r, c] of it.L) {
    const x = byKey.get(key(r, c));
    let good;
    if (x && x.cert !== null) good = x.cert;
    else {
      const idx = it.cert_roots[key(r, c)];
      good = idx !== undefined && certOk(root.applyMove([r, c]), it.cert_nodes, idx, att);
    }
    if (!good) bad++;
  }
  out.certs_bad = bad;
  out.certs_ok = bad === 0 && Object.keys(it.cert_roots).length === it.L.length;
  out.nodes_js = nodes;
  out.seconds = secs;
  return { complete: true, result: out };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , mode, itemFile, dir, ...rest] = process.argv;
  const it = readItem(itemFile);
  fs.mkdirSync(dir, { recursive: true });
  if (mode === 'meta') {
    runMeta(it, dir);
  } else if (mode === 'work') {
    const opt = {};
    const sa = rest.indexOf('--stop-after');
    if (sa >= 0) opt.stopAfter = Number(rest[sa + 1]);
    const rh = rest.indexOf('--reset-heap-mb');
    if (rh >= 0) opt.resetHeapMb = Number(rest[rh + 1]);
    runWork(it, dir, Number(rest[0]), opt);
  } else if (mode === 'release') {
    process.stdout.write(JSON.stringify({ released: releaseClaims(it, dir) }) + '\n');
  } else if (mode === 'finish') {
    const f = finish(it, dir);
    if (!f.complete) {
      process.stderr.write(JSON.stringify(f) + '\n');
      process.exit(4);
    }
    fs.appendFileSync(rest[0], JSON.stringify(f.result) + '\n');
  } else {
    process.stderr.write('mode: meta | work | release | finish\n');
    process.exit(2);
  }
}

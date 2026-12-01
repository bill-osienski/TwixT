/**
 * Hard-teacher same-position divergence study (card revision 1, §6.1): ONE move's tactical check by the independent
 * JavaScript implementation (tests/hdd/hdd_verify.mjs: the product's TwixtState and win check, every defender move
 * scanned, no Chebyshev reduction, Lemma 1's set from its definition, the card-revision-2 order at every attacker node).
 * No code is shared with the Python solver. Model-free.
 *
 *   node tests/hdd/hsp_verify_move.mjs '<task json>'
 *     task = {"moves": [[r, c], ...], "move": [r, c], "kind": "refute" | "win"}
 * Prints one JSON line:
 *   {"mover_won": true}                                  m completes the mover's connection
 *   kind refute: {"refuted": bool, "nodes": n}           the opponent (to move after m) wins at once or within F12
 *   kind win:    {"applicable": false}                   after m the opponent has an immediate win, or the mover none
 *                {"win": bool, "nodes": n}              every opponent reply loses within F12 to the mover
 * The per-move wall cap is the caller's (the process is killed); there is no node cap here.
 */
import { fileURLToPath } from 'node:url';
import path from 'node:path';

import { HORIZON, OTHER, Search, immediateWins, replay } from './hdd_verify.mjs';

export const F12 = HORIZON.L3;

export function checkMove(task) {
  const s = replay(task.moves);
  const mover = s.toMove;
  const opp = OTHER[mover];
  const [r, c] = task.move;
  if (!s.isValidPlacement(r, c)) throw new Error(`illegal move ${r},${c} at ply ${s.ply}`);
  const s1 = s.applyMove([r, c]);
  if (s1.winner() === mover) return { mover_won: true };
  if (task.kind === 'refute') {
    const S = new Search(opp);
    return { refuted: S.win(s1, F12), nodes: S.nodes };
  }
  if (task.kind === 'win') {
    if (immediateWins(s1, opp).length || !immediateWins(s1, mover).length) return { applicable: false };
    const S = new Search(mover);
    for (const reply of s1.legalMoves()) {
      const s2 = s1.applyMove(reply);
      if (s2.winner() === opp) return { win: false, nodes: S.nodes };
      if (!S.win(s2, F12)) return { win: false, nodes: S.nodes };
    }
    return { win: true, nodes: S.nodes };
  }
  throw new Error(`unknown kind ${task.kind}`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const t = Date.now();
  const out = checkMove(JSON.parse(process.argv[2]));
  process.stdout.write(`${JSON.stringify({ ...out, seconds: (Date.now() - t) / 1000 })}\n`);
}

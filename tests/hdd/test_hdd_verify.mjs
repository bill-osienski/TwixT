/**
 * Self-test of the independent verifier: the goal-reach immediate-win scan equals the naive scan on every position
 * of seeded random games (both colours), and the gameLogic replay is legal. Model-free.
 *
 *   node --test tests/hdd/test_hdd_verify.mjs
 */
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { TwixtState } from '../../server/gameLogic.js';
import { immediateWins, immediateWinsNaive } from './hdd_verify.mjs';

function lcg(seed) {
  let x = seed >>> 0;
  return () => ((x = (Math.imul(x, 1664525) + 1013904223) >>> 0) / 2 ** 32);
}

test('goal-reach immediate wins equal the naive scan', () => {
  let checked = 0, wins = 0;
  for (let g = 0; g < 12; g++) {
    const rnd = lcg(1000 + g);
    let s = new TwixtState({});
    while (s.winner() === null && s.ply < 300) {
      for (const col of ['red', 'black']) {
        const a = immediateWins(s, col), b = immediateWinsNaive(s, col);
        assert.deepEqual(a, b);
        checked++;
        wins += a.length > 0;
      }
      // bias towards a local, connected game so threats arise
      const legal = s.legalMoves();
      const own = [...s.pegs].filter(([, p]) => p === s.toMove).map(([k]) => k.split(',').map(Number));
      let m = legal[Math.floor(rnd() * legal.length)];
      if (own.length && rnd() < 0.7) {
        const [r, c] = own[Math.floor(rnd() * own.length)];
        const near = legal.filter(([x, y]) => Math.abs(x - r) + Math.abs(y - c) === 3 && x !== r && y !== c);
        if (near.length) m = near[Math.floor(rnd() * near.length)];
      }
      s = s.applyMove(m);
    }
  }
  assert.ok(checked > 500 && wins > 10, `checked ${checked}, positions with wins ${wins}`);
});

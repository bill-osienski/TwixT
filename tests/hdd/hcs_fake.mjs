/**
 * Test-only fakes for the Hard context-sensitivity scorer (tests/hdd/hcs_hard_score.mjs). No model is loaded.
 *
 * makeFakeSession: an ONNX-session stand-in with the real feed layout (board NCHW [1,30,24,24], move_rows/move_cols/
 * move_mask of 576). Each move's logit is a fixed function of the board within +/-13 of the move (pegs, two link
 * directions, two connectivity planes) -- a receptive field like Hard's. `leak` adds a move-dependent whole-board term
 * (a fake that uses distant information: the premise must fail); `nondet` adds noise (determinism controls must fail).
 *
 * As a CLI it runs hcs_hard_score.main with the fake inference and pins (for the Python end-to-end test):
 *   node tests/hdd/hcs_fake.mjs <root-with-gate> [--leak x] [--nondet 1] -- <hcs_hard_score args...>
 */
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { AlphaZeroInference } from '../../server/inference.js';
import { main } from './hcs_hard_score.mjs';

const S = 24;
const CH = [0, 1, 2, 10, 24, 27];
const weight = (dr, dc, ch) => (((dr * 31 + dc * 17 + ch * 7) % 13) + 13) % 13 / 13 - 0.5;

/** The fake's logit at (r, c), from a value getter (ch, r, c) -> number. */
export function localLogit(get, r, c, R = 13) {
  let s = 0.01 * r - 0.02 * c;
  for (let dr = -R; dr <= R; dr++) {
    for (let dc = -R; dc <= R; dc++) {
      const rr = r + dr, cc = c + dc;
      if (rr < 0 || rr >= S || cc < 0 || cc >= S) continue;
      for (const ch of CH) s += weight(dr, dc, ch) * get(ch, rr, cc) * (1 + ch * 0.01);
    }
  }
  return s;
}

export function globalTerm(get) {
  let g = 0;
  for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) g += (get(0, r, c) + get(1, r, c)) * (r * S + c + 1);
  return g * 1e-4;
}

export function makeFakeSession({ leak = 0, nondet = 0 } = {}) {
  const session = {
    calls: 0,
    inputNames: ['board', 'move_rows', 'move_cols', 'move_mask'],
    outputNames: ['policy_logits', 'value'],
    async run(feeds) {
      session.calls++;
      const b = feeds.board.data;
      const get = (ch, r, c) => b[ch * S * S + r * S + c];
      const rows = feeds.move_rows.data, cols = feeds.move_cols.data, mask = feeds.move_mask.data;
      const g = leak ? leak * globalTerm(get) : 0;
      const out = new Float32Array(rows.length);
      for (let j = 0; j < rows.length; j++) {
        if (!mask[j]) continue;
        const r = Number(rows[j]), c = Number(cols[j]);   // the leak is move-dependent: a common term cancels in a gap
        out[j] = localLogit(get, r, c) + g * (r + 1) * (c + 3) + (nondet ? Math.random() * nondet : 0);
      }
      return { policy_logits: { data: out }, value: { data: new Float32Array([0.123]) } };
    },
  };
  return session;
}

export function fakeInference(opts) {
  const inf = new AlphaZeroInference('/nonexistent/fake.onnx');   // never loaded
  inf.session = makeFakeSession(opts);
  return inf;
}

export const fakePins = () => ({ onnxruntime_node: 'fake', model_id: 'fake', graph_sha256: 'fake', data_sha256: 'fake' });

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const argv = process.argv.slice(2);
  const root = argv[0];
  const sep = argv.indexOf('--');
  const opts = {};
  for (let i = 1; i < sep; i += 2) opts[argv[i].replace(/^--/, '')] = Number(argv[i + 1]);
  main(argv.slice(sep + 1), { root, load: async () => fakeInference(opts), pins: fakePins }).then(
    (r) => console.log(`fake hard units ${r.units.length}`),
    (e) => { console.error(`${e.constructor.name}: ${e.message}`); process.exit(e.constructor.name === 'Refused' ? 4 : 3); },
  );
}

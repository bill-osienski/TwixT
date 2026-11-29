/**
 * FAKE inference for the D2 trace build tests only (card revision 1, §8 stage 2): no model, no weights, no ONNX.
 *
 * - SaltedFake: the measurement's FakeInference with a per-cell, salt-dependent perturbation of the logits and the
 *   value. FakeInference's `offset` shifts every logit by one constant, which leaves the softmax priors (and so the
 *   search) unchanged; a salt gives genuinely different sessions.
 * - ConstFake: every legal move the same prior and every evaluation the value 0, so halving scores tie exactly and
 *   the tie rule decides (the reversed-tie mutation control).
 */
import { FakeInference } from './hdd_measure_fake.mjs';

export class SaltedFake extends FakeInference {
  constructor({ salt = 0 } = {}) {
    super();
    this.salt = salt;
  }

  _logits(hwc, moves) {
    const out = super._logits(hwc, moves);
    if (this.salt === 0) return out;
    const logits = out.logits.map((l, i) => {
      const [r, c] = moves[i];
      const x = Math.sin(r * 3.1 + c * 7.7 + this.salt * 11.3) * 9187.13;
      return Math.fround(l + 2 * (x - Math.floor(x)));
    });
    return { logits, value: Math.fround(Math.max(-0.95, Math.min(0.95, out.value + 0.3 * Math.sin(this.salt + out.value * 5)))) };
  }
}

export class ConstFake {
  constructor() {
    this.maxMoves = 576;
  }

  async evaluate(hwc, moves) {
    return { priors: new Map(moves.map(([r, c]) => [`${r},${c}`, 1 / moves.length])), value: 0 };
  }
}

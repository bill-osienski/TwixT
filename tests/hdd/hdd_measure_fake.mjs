/**
 * FAKE inference for the measurement driver's build tests only (card revision 4): no model, no weights, no ONNX.
 * It has AlphaZeroInference's interface (evaluate -> softmax priors and value; evaluateRaw -> logits and value) and
 * is a deterministic function of the input tensor and the move cells, so the shipped path (MirrorAveragingInference,
 * protocolMove, ProtocolMCTS) runs on it unchanged. `offset` shifts every logit by a constant: a session whose outputs
 * differ from a default one while staying internally consistent (the determinism test's second session).
 */
export class FakeInference {
  constructor({ offset = 0, nonFinite = false } = {}) {
    this.offset = offset;
    this.nonFinite = nonFinite;
    this.calls = 0;
    this.maxMoves = 576;
  }

  _logits(hwc, moves) {
    this.calls += 1;
    let occ = 0;
    for (let r = 0; r < 24; r += 3) for (let c = 0; c < 24; c += 3) occ += hwc[r][c][0] * (r + 1) + hwc[r][c][1] * (c + 1);
    const logits = moves.map(([r, c]) => {
      const x = Math.sin(r * 12.9898 + c * 78.233 + occ * 0.37) * 43758.5453;
      return Math.fround(4 * (x - Math.floor(x)) + hwc[r][c][24] - hwc[r][c][25] + this.offset);
    });
    const value = Math.fround(0.5 * Math.sin(occ * 0.11));
    if (this.nonFinite) logits[0] = NaN;
    return { logits, value };
  }

  async evaluateRaw(hwc, moves) {
    return this._logits(hwc, moves);
  }

  async evaluate(hwc, moves) {
    const { logits, value } = this._logits(hwc, moves);
    let max = -Infinity;
    for (const l of logits) if (l > max) max = l;
    let sum = 0;
    const exps = logits.map((l) => {
      const e = Math.exp(l - max);
      sum += e;
      return e;
    });
    const priors = new Map();
    moves.forEach(([r, c], i) => priors.set(`${r},${c}`, exps[i] / sum));
    return { priors, value };
  }
}

/** A stand-in for verifyHardPin's result: nothing on disk is touched. */
export const FAKE_MODEL = Object.freeze({
  manifest: { model_id: 'FAKE' },
  ort: 'fake',
  graphPath: null,
  assertSessionContract() {},
});

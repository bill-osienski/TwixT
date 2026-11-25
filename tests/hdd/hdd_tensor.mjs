/**
 * Hard defence diagnostic (card revision 2, C4): the product's raw input tensor for each record.
 *
 *   node tests/hdd/hdd_tensor.mjs <records.json> <out.json>
 *
 * records.json: {"records": [{"id", "moves"}]}. For each, the record is replayed with server/gameLogic.js and the
 * sha256 of toTensorHWC() laid out channel-major (C, H, W) as little-endian float32 is written, so it can be compared
 * with Python's TwixtState.to_tensor() bytes. Model-free.
 */
import fs from 'node:fs';
import crypto from 'node:crypto';
import { TwixtState, NUM_CHANNELS, BOARD_SIZE } from '../../server/gameLogic.js';

const [, , inFile, outFile] = process.argv;
const recs = JSON.parse(fs.readFileSync(inFile, 'utf8')).records;
const out = {};
for (const rec of recs) {
  let s = new TwixtState({});
  for (const [r, c] of rec.moves) {
    if (!s.isValidPlacement(r, c)) throw new Error(`${rec.id}: illegal ${r},${c}`);
    s = s.applyMove([r, c]);
  }
  const hwc = s.toTensorHWC();
  const S = BOARD_SIZE;
  const buf = new Float32Array(NUM_CHANNELS * S * S);
  for (let ch = 0; ch < NUM_CHANNELS; ch++) {
    for (let r = 0; r < S; r++) for (let c = 0; c < S; c++) buf[ch * S * S + r * S + c] = hwc[r][c][ch];
  }
  out[rec.id] = crypto.createHash('sha256').update(Buffer.from(buf.buffer)).digest('hex');
}
fs.writeFileSync(outFile, JSON.stringify(out) + '\n');

/**
 * TEST-ONLY: writes a constructed live-run directory for the analyser's tests (tests/test_hdd_oneloss_analyse.py).
 * Model-free: the 11 regression rows use the committed search outputs (choice, rounds) and committed root priors;
 * the 160 control rows use synthetic search results (16 legal moves as one round, uniform priors) with a fixed choice
 * per class. Every row's `check` is the real JavaScript rule (tests/hdd/hdd_oneloss.mjs). Never written to the
 * evidence tree.
 *
 *   node tests/hdd/make_oneloss_fake_run.mjs <out_dir> <variant>
 * variant: good | unwanted (a Q row's move altered) | slow (non-firing checks 30 ms) | wrongreg (a regression's move
 * altered) | void (record VOID) | nodet (determinism FAIL) | badsha (record sha wrong)
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { keyOf, losesInOne, oneMoveLossCheck, unkey } from './hdd_oneloss.mjs';
import { BUILD_REL, REPO_ROOT, committedInputs, committedPriors } from './hdd_oneloss_verify.mjs';
import { sha256 } from './hdd_measure.mjs';
import { replay } from './hdd_verify.mjs';

const [out, variant] = process.argv.slice(2);
const rd = (rel) => JSON.parse(readFileSync(join(REPO_ROOT, rel), 'utf8'));
const inp = committedInputs();
const fix = new Map(inp.items.map((it) => [it.id, it]));
const regression = rd(`${BUILD_REL}/regression.json`).items;
const controls = rd(`${BUILD_REL}/controls.json`).items;

const rows = [];
const mk = (p, set, state, choice, rounds, priors, extra = {}) => {
  const check = oneMoveLossCheck({ state, choice, rounds, priors });
  const fire = check.fired || check.step === 'UNDEFENDABLE';
  const slow = variant === 'slow' && !check.fired;
  return { kind: 'ONELOSS', set, id: p.id, class: p.class, colour: p.colour, ply: p.ply, seed: 0,
    choice: unkey(keyOf(choice)), visits: {}, rounds: rounds.map((rd) => rd.map((k) => unkey(keyOf(k)))), evaluations: 1,
    check, ...(fire ? { priors: Object.fromEntries([...priors]) } : {}), search_seconds: 1.2,
    check_seconds: Array.from({ length: 21 }, () => (slow ? 0.03 : check.fired ? 0.05 : 0.001)), ...extra };
};
for (const x of regression) {
  const it = fix.get(x.id);
  const r = inp.shipped.get(`${x.id}/0`);
  rows.push(mk({ id: x.id, class: it.class, colour: it.colour, ply: it.ply }, 'regression', replay(it.moves), r.choice,
    r.rounds, committedPriors(inp.m1.get(x.id)), { reproduces: true, expected: { c: x.c, move: x.move, step: x.step } }));
}
for (const c of controls) {
  const s = replay(c.moves);
  const legal = s.legalMoves().map(keyOf);
  const priors = new Map(legal.map((k) => [k, 1 / legal.length]));
  let choice = legal[0];
  if (c.class === 'T') {
    const saving = new Set(c.saving.map(keyOf));
    // even game numbers: a losing choice (the check fires); odd: a saving one
    choice = c.game % 2 === 0 ? legal.find((k) => !saving.has(k) && losesInOne(s, k)) : keyOf(c.saving[0]);
  }
  if (c.class === 'W' && c.game % 2 === 0) choice = keyOf(c.wins_hard[0]);
  const top = [choice, ...legal.filter((k) => k !== choice).slice(0, 15)];
  rows.push(mk(c, 'control', s, choice, [top], priors));
}
if (variant === 'unwanted') {
  const q = rows.find((r) => r.class === 'Q');
  q.check = { ...q.check, move: keyOf(q.rounds[0][1]), fired: true, step: 'REPLACED_P' };
}
if (variant === 'wrongreg') rows[0].check = { ...rows[0].check, move: rows[0].check.examined[1].move };
mkdirSync(out, { recursive: true });
const body = `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`;
writeFileSync(join(out, 'rows.jsonl'), body);
writeFileSync(join(out, 'determinism.json'), JSON.stringify({ status: variant === 'nodet' ? 'FAIL' : 'PASS' }));
writeFileSync(join(out, 'record.json'), JSON.stringify({ status: variant === 'void' ? 'VOID' : 'COMPLETED', head: 'f'.repeat(40),
  rows_sha256: variant === 'badsha' ? '0'.repeat(64) : sha256(body) }));
console.log(JSON.stringify({ rows: rows.length, fired: rows.filter((r) => r.check.fired).length }));

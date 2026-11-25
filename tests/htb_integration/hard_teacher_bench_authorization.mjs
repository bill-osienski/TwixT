/**
 * Hard-vs-teacher benchmark launch gates (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3,
 * §2, §8, §12; the narrow #52/#195 exception covers exactly 4 smoke and 1,200 scored games).
 *
 * Both are CLOSED in every committed state except a launch commit. A launch commit changes exactly one line of this
 * file, `false` to `true`, and nothing else; the stage's wrapper refuses any other HEAD and restores the gate on every
 * exit. hard_teacher_bench.mjs and hard_bench_teacher.py refuse to run a stage whose gate is closed.
 */
export const HARD_BENCH_SMOKE_AUTHORIZED = false;
export const HARD_BENCH_MATCH_AUTHORIZED = false;

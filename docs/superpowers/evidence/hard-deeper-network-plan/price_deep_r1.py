"""Revision 1 price: corrected move-time baseline, nine- and twelve-block designs, and the two cheap stages.

Model-free; no model, game or evidence file read. Reuses price_deep.py's architecture counts (imported, not edited).

Correction: revision 0 used 0.6905 s as Hard's move time at 200 simulations. That figure (pricing_r2.json
generation.per_ply_s) is the same-position smoke's generation seconds divided by plies played in Hard-vs-teacher
prefixes: it is pooled over BOTH players' plies, and the teacher's argmax moves are nearly free. It is not Hard's
own move time. The only recorded per-move figure is entry 65's 1,346 ms per Hard move (the previous Hard, against
the teacher, in that benchmark's harness); the deployed Hard's move time on the shipped path has not been measured
on fixed boards. Stage T measures it. Budget ratios (B) do not depend on the baseline; absolute times do.

Run:  .venv/bin/python docs/superpowers/evidence/hard-deeper-network-plan/price_deep_r1.py
"""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location("price_deep", pathlib.Path(__file__).with_name("price_deep.py"))
R0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R0)

H = 3600.0
MOVE6 = 1.346       # s per Hard move, entry 65 (planning; replaced by Stage T's measurement)
F_BAND = (0.71, 0.85, 0.95)
LADDER = (200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80)
FLOOR = 120         # card rule: a depth is admissible iff its time-matched budget B >= 120 (>= 60% of 200)
PER6 = 5875.0 / 7500  # s per update, H-MX replay (entry 74)
BUILD = 32 * 1.4e-3


def ratio(d):
    return R0.macs(d) / R0.macs(6)


def main():
    print("Correction: revision 0's 0.69 s is per ply pooled over Hard and teacher plies (same-position smoke), not")
    print(f"Hard's move time. Planning baseline now {MOVE6} s per Hard move at 200 simulations (entry 65; unmeasured for")
    print("deployed Hard on the shipped path).")
    print()
    print("depth | MAC ratio | params | move at 200 sims (f band) | time-matched B (f band) | admissible at B >= 120")
    for d in (9, 12):
        r = ratio(d)
        mv = [MOVE6 * (1 + f * (r - 1)) for f in F_BAND]
        bs = [200 / (1 + f * (r - 1)) for f in F_BAND]
        adm = "yes" if min(bs) >= FLOOR else ("no" if max(bs) < FLOOR else "depends on f")
        print(f"  {d:>2}  | {r:.3f}     | {R0.params(d) / 1e6:.2f} M | "
              + "/".join(f"{m:.2f}" for m in mv) + " s | " + "/".join(f"{b:.0f}" for b in bs) + f" | {adm}")
    print("  (f = network share of move time, 0.71 / 0.85 / 0.95; unmeasured on the Node path)")
    print()

    # Stage T: timing through protocolMove on fixed boards
    boards, reps = 64, 2
    per_board = MOVE6  # H at 200
    for d in (9, 12):
        r = ratio(d)
        per_board += sum(b * MOVE6 / 200 * (1 + 0.95 * r - 0.95) for b in LADDER)
    per_board += 3 * 50 * 0.004 * 2.0  # network-only latency: 50 mirrored evaluations per graph (planning 4 ms x ratio)
    t_s = boards * reps * per_board
    setup = 0.25 * H  # build the timing graphs from the deployed MLX state, export (3 graphs + identity check), load
    print(f"Stage T (timing): {boards} boards x {reps} reps; H at 200, 9- and 12-block graphs over the ladder "
          f"{LADDER[0]}..{LADDER[-1]} (plus identity-graph check): {t_s / H:.2f} h + setup {setup / H:.2f} h "
          f"= {(t_s + setup) / H:.2f} h; ceiling 4 h")
    print()

    # Stage L: paired learnability pilot on existing labelled rows
    upd = 2000
    val = 8000 * 2
    score_row = (6527.0 - 5875.0) / (2 * 36000)  # s per row-orientation pair scored (entries 73/74)
    for d in (9, 12):
        r = ratio(d)
        per_d = BUILD + (PER6 - BUILD) * r
        fit = upd * PER6 + upd * per_d
        score = val / 2 * score_row * (2 + 2 * r)  # S, C6, Cd, Cd ablated
        calib = 64 * 32 * 2 * 2e-3 * r
        tot = fit + score + calib + 0.1 * H
        print(f"Stage L with d = {d}: C6 {upd * PER6 / 60:.0f} min + C{d} {upd * per_d / 60:.0f} min "
              f"({per_d:.2f} s/update scaled) + scoring {score / 60:.0f} min + setup ~6 min = {tot / H:.2f} h; ceiling 4 h")
    print()

    # Full design, per depth
    gen = (80669.0, 80669.0 * 1.13)
    label = 4148.0
    for d in (9, 12):
        r = ratio(d)
        per_d = BUILD + (PER6 - BUILD) * r
        fits = 14998 * (PER6 + per_d)
        match = (800 * 29581.0 / 800, 800 * 38.3)
        lo = gen[0] + 549 + label + fits + 0.25 * H + 300 + match[0]
        hi = gen[1] + 549 + label + fits * 1.1 + 0.25 * H + 300 + match[1]
        print(f"full design, d = {d}: fits {fits / H:.1f} h; through M1 {lo / H:.1f}-{hi / H:.1f} h; with M2 "
              f"{(lo + match[0]) / H:.1f}-{(hi + match[1]) / H:.1f} h")
    print()
    print("Product inference at the chosen B: about deployed Hard's move time by construction; at 200 simulations "
          "the 9-block graph is ~1.35-1.47x and the 12-block ~1.70-1.93x slower per move (planning).")


if __name__ == "__main__":
    main()

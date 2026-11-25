"""Revision 3 planning checks for the Hard-vs-teacher card (model-free). CLOSER now requires BOTH the plug-in betting
wealth to reach 1/alpha at some opening in schedule order (Ville) AND a positive full-sample mean D. The extra
condition can only remove rejections, so the betting test's level bound is unchanged.

Scenarios: power4.py's game-model cases (sym0, asymA, asymB, sparseS, sparseK, d3, d5 at rho 0 / 0.36 / 0.6), plus
the user's original sparse case, drawn directly as a distribution of D (no game model, so rho does not apply):
  sparseU  D = +0.25 with probability 0.02, -1 with probability 0.005, 0 otherwise (E[D] = 0)
Rules: plugV (revision 2), closer (plugV and mean D > 0; revision 3's rule), t (one-sided t-test, reported only).
"""
import sys
import numpy as np
import power4 as P

def sparse_u(reps, n, rng):
    r = rng.random((reps, n))
    return np.where(r < 0.02, 0.25, np.where(r < 0.025, -1.0, 0.0))

def rates(d):
    v = P.betting(d, "plugV"); return v, v & (d.mean(axis=1) > 0), P.ttest(d)

if __name__ == "__main__":
    reps = int(sys.argv[1]); n = 300
    print(f"n {n}, reps {reps} per cell, alpha 0.05 one-sided; P(rule rejects)")
    for scen in ("sym0", "asymA", "asymB", "sparseS", "sparseK", "d3", "d5"):
        for rho in (0.0, 0.36, 0.6):
            rng = np.random.default_rng(20261125 + 17 * ["sym0", "asymA", "asymB", "sparseS", "sparseK", "d3", "d5"].index(scen) + int(rho * 100))
            c = np.zeros(3); md = 0.0
            for k in range(0, reps, 500):
                r = min(500, reps - k); d = P.sim(r, n, scen, rho, rng); md += d.mean() * r
                c += [x.sum() for x in rates(d)]
            print(f"{scen:8s} rho {rho:<4}: mean D {md / reps:+.4f} | plugV {c[0] / reps:.3f} closer {c[1] / reps:.3f} t {c[2] / reps:.3f}", flush=True)
    rng = np.random.default_rng(20261126); c = np.zeros(3); md = 0.0; meanpos = 0.0; noneg = 0.0
    for k in range(0, reps, 500):
        r = min(500, reps - k); d = sparse_u(r, n, rng); md += d.mean() * r
        meanpos += (d.mean(axis=1) > 0).sum(); noneg += ((d == -1).sum(axis=1) == 0).sum()
        c += [x.sum() for x in rates(d)]
    print(f"sparseU  (direct D): mean D {md / reps:+.4f} | plugV {c[0] / reps:.3f} closer {c[1] / reps:.3f} t {c[2] / reps:.3f}"
          f" | P(mean D > 0) {meanpos / reps:.3f}, P(no -1 among 300) {noneg / reps:.3f} (exact 0.995^300 = {0.995 ** 300:.3f})")

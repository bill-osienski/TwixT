"""Planning only (move-substitution proposal, 2026-12-02): power of the paired one-substitution design. Model-free.

Model. One pair = one fresh source game stopped at a pre-drawn Hard-to-move ply d in 20-39 where T != S. Arm H plays
S at d, arm X plays T; both continue Hard (as shipped) vs the teacher to the end. D = score_X - score_H (1 win,
0.5 draw, 0 loss; draws ignored here). Colours balanced (half the pairs Hard is Red).
Baseline continuation win rates per colour: entry 65 arm P (old Hard 78c16a31 vs this teacher, as cited in the
benchmark card section 7): Red 0.191, Black 0.045 (mean score incl. draws). The new Hard's rate is NOT known here
(#232); this is planning only. Arm X's rate = baseline + delta in each colour.
Within-pair dependence: a Gaussian copula with correlation rho between the two arms' outcomes (same board, one move
different, both players deterministic or near-deterministic): rho 0.5 / 0.7 / 0.85 / 0.95 (higher rho = fewer
discordant pairs). Rows also give the discordance rate P(D != 0).
Tests (one-sided, level 0.05): (a) the benchmark card's betting rule (predictable plug-in bets, Ville threshold 20 in
schedule order, AND positive full-sample mean); (b) the paired t-test (approximate), for reference.
"""
import math, random, statistics, sys
from statistics import NormalDist

N01 = NormalDist()
BASE = {"red": 0.191, "black": 0.045}


def pair_probs(p, q, rho):
    """P(H win, X win) under a Gaussian copula; returns (p_plus = X wins & H loses, p_minus = H wins & X loses)."""
    a, b = N01.inv_cdf(p), N01.inv_cdf(q)
    # bivariate normal CDF by numeric integration over the first coordinate
    n = 4000
    lo = -8.0
    h = (a - lo) / n
    s = 0.0
    sd = math.sqrt(1 - rho * rho)
    for i in range(n + 1):
        x = lo + i * h
        w = 0.5 if i in (0, n) else 1.0
        s += w * N01.pdf(x) * N01.cdf((b - rho * x) / sd)
    both = s * h
    return q - both, p - both          # X only, H only


def betting(xs, n):
    wealth, mx = 1.0, 1.0
    m, v, k = 0.5, 0.25, 1.0          # shrunk running mean/variance: prior weight 1 at mean 1/2, variance 1/4
    ssum, ssq = 0.5, 0.25 + 0.25
    for i, x in enumerate(xs):
        var = max(ssq / k - (ssum / k) ** 2, 1e-6)
        lam = min(math.sqrt(2 * math.log(20) / (n * var)), 1.0)
        wealth *= 1 + lam * (x - 0.5)
        mx = max(mx, wealth)
        k += 1; ssum += x; ssq += x * x
    return mx >= 20


def run(n, delta, rho, reps, rng):
    cells = {}
    for col, p in BASE.items():
        cells[col] = pair_probs(p, min(p + delta, 0.999), rho)
    hb = ht = 0
    disc = []
    for _ in range(reps):
        ds = []
        for i in range(n):
            pp, pm = cells["red" if i % 2 == 0 else "black"]
            u = rng.random()
            ds.append(1.0 if u < pp else (-1.0 if u < pp + pm else 0.0))
        mean = sum(ds) / n
        xs = [(d + 1) / 2 for d in ds]
        if betting(xs, n) and mean > 0:
            hb += 1
        sdv = statistics.pstdev(ds)
        if sdv > 0 and mean / (sdv / math.sqrt(n - 1)) > 1.6463:
            ht += 1
    disc_rate = sum(sum(cells[c]) for c in cells) / 2
    return hb / reps, ht / reps, disc_rate


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    rng = random.Random(20261202)
    print(f"reps per cell {reps}; seed 20261202")
    print("delta  rho   P(D!=0)  n      betting  t-test")
    GRID = {0.0: (600, 1600), 0.02: (1600, 3200), 0.03: (800, 1200, 1600, 2000), 0.05: (400, 600, 800)}
    for delta, ns in GRID.items():
        for rho in (0.5, 0.7, 0.85, 0.95):
            for n in ns:
                b, t, dr = run(n, delta, rho, reps, rng)
                print(f"{delta:+.2f}  {rho:.2f}  {dr:.3f}    {n:<5}  {b:.3f}    {t:.3f}")
    sys.stdout.flush()

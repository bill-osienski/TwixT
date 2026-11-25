"""Revision 1 planning checks for the Hard-vs-teacher card: which pass rule should answer "did the mean paired score
improve?". Model-free: no model, teacher or game.

Outcome model (as power.py): per opening, each version plays the teacher as Red and as Black. The previous Hard's
per-colour W/D rates are entry 65 arm P's (Red 18/6/86, Black 5/0/105). A shared Gaussian latent per (opening,
colour) correlates the two versions' games (rho). The new version's win probabilities are set per scenario:

  sym0   identical to the previous Hard (E[D] = 0, D symmetric about 0)
  asymA  colour shift, E[D] = 0: as Red the new Hard wins with p_R + p_B, as Black never (D skewed)
  asymB  opening mixture, E[D] = 0: at 80% of openings win probabilities x1.25, at 20% x0 (D skewed: many small
         gains, a few large losses)
  d3     +0.03 in mean score (win probabilities scaled evenly)
  d5     +0.05 in mean score (win probabilities scaled evenly)

Rules, all one-sided at alpha 0.05 for E[D] > 0, D in [-1, 1], n openings:
  flip   exact paired sign-flip test on sum D (conditional on |D|; null: D symmetric about 0) and mean D > 0
  t      one-sided paired t-test on mean D (CLT approximation)
  hoeff  Hoeffding: mean D - 2*sqrt(ln(1/alpha)/(2n)) > 0
  bern   empirical Bernstein (Maurer & Pontil 2009) on X = (D+1)/2 in [0,1]:
         mean X - sqrt(2 V ln(2/alpha)/n) - 7 ln(2/alpha)/(3(n-1)) > 1/2
  bet    betting test on X (Waudby-Smith & Ramdas 2023 style, fixed n): wealth prod(1 + lam_i (X_i - 1/2)),
         lam_i = min(sqrt(2 ln(1/alpha) / (n s2_{i-1})), 1) predictable, s2 the shrunk running variance;
         reject iff final wealth >= 1/alpha (Markov; valid when every E[X_i] <= 1/2, no symmetry needed)
  bet15  the same with the bet cap raised from 1.0 to 1.5 (wealth stays positive since X - 1/2 >= -1/2)
"""
import math, sys
import numpy as np
from statistics import NormalDist

ND = NormalDist(); IQ = ND.inv_cdf
RED_W, RED_D, BLK_W, BLK_D = 18/110, 6/110, 5/110, 0.0
ALPHA = 0.05

def thr(p):
    return IQ(min(max(p, 1e-12), 1 - 1e-12))

def outcome(x, pw, pd):
    pw = np.broadcast_to(pw, x.shape)
    t1 = np.vectorize(thr)(pw); t2 = np.vectorize(thr)(pw + pd)
    return np.where(x < t1, 1.0, np.where(x < t2, 0.5, 0.0))

def new_rates(scenario, n, rng):
    """Per-opening win probabilities of the new version, (red[n], black[n])."""
    one = np.ones(n)
    if scenario == "sym0":
        return RED_W * one, BLK_W * one
    if scenario == "asymA":
        return (RED_W + BLK_W) * one, 0 * one
    if scenario == "asymB":
        f = np.where(rng.random(n) < 0.8, 1.25, 0.0)
        return RED_W * f, BLK_W * f
    delta = {"d3": 0.03, "d5": 0.05}[scenario]
    k = 1 + delta / ((RED_W + BLK_W) / 2)
    return RED_W * k * one, BLK_W * k * one

def sim(n, scenario, rho, rng):
    z = rng.standard_normal((n, 2)); e = rng.standard_normal((n, 2, 2))
    u = math.sqrt(rho) * z[:, :, None] + math.sqrt(1 - rho) * e
    nr, nb = new_rates(scenario, n, rng)
    prev = (outcome(u[:, 0, 0], RED_W, RED_D) + outcome(u[:, 1, 0], BLK_W, BLK_D)) / 2
    new = (outcome(u[:, 0, 1], nr, RED_D) + outcome(u[:, 1, 1], nb, BLK_D)) / 2
    return new - prev

def flip(d):
    if d.mean() <= 0: return False
    a = np.rint(np.abs(d) * 4).astype(int); a = a[a > 0]
    obs = int(np.rint(d.sum() * 4)); tot = int(a.sum())
    if tot == 0: return False
    dist = np.zeros(2 * tot + 1); dist[tot] = 1.0
    for x in a:
        nd = np.zeros_like(dist); nd[x:] += dist[:len(dist) - x] / 2; nd[:len(dist) - x] += dist[x:] / 2; dist = nd
    return float(dist[obs + tot:].sum()) <= ALPHA

def ttest(d):
    n = len(d); s = d.std(ddof=1)
    if s == 0: return d.mean() > 0
    return d.mean() / (s / math.sqrt(n)) > 1.6499  # t_{0.95, 299}

def hoeff(d):
    n = len(d); return d.mean() - 2 * math.sqrt(math.log(1 / ALPHA) / (2 * n)) > 0

def bern(d):
    x = (d + 1) / 2; n = len(x); v = x.var(ddof=1); L = math.log(2 / ALPHA)
    return x.mean() - math.sqrt(2 * v * L / n) - 7 * L / (3 * (n - 1)) > 0.5

def bet(d, cap=1.0):
    x = (d + 1) / 2; n = len(x); m = 0.5; logw = 0.0
    mu_hat, s2_hat, s_mu, s_sq = 0.5, 0.25, 0.5, 0.25  # shrunk running mean and variance (prior weight 1)
    for i, xi in enumerate(x, start=1):
        lam = min(math.sqrt(2 * math.log(1 / ALPHA) / (n * s2_hat)), cap)
        logw += math.log1p(lam * (xi - m))
        s_sq += (xi - mu_hat) ** 2; s_mu += xi
        mu_hat = s_mu / (i + 1); s2_hat = s_sq / (i + 1)
    return logw >= math.log(1 / ALPHA)

RULES = {"flip": flip, "t": ttest, "hoeff": hoeff, "bern": bern, "bet": bet, "bet15": lambda d: bet(d, 1.5)}

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    print(f"n {n}, reps {reps} per cell, alpha {ALPHA} one-sided; cells: P(rule rejects)")
    for scen in ("sym0", "asymA", "asymB", "d3", "d5"):
        for rho in (0.0, 0.36, 0.6):
            rng = np.random.default_rng(1000 + 7 * n + int(rho * 100) + 13 * "sym0 asymA asymB d3 d5".split().index(scen))
            hits = {k: 0 for k in RULES}; md = 0.0
            for _ in range(reps):
                d = sim(n, scen, rho, rng); md += d.mean()
                for k, f in RULES.items(): hits[k] += f(d)
            print(f"{scen:6s} rho {rho:<4}: mean D {md / reps:+.4f} | " + " ".join(f"{k} {hits[k] / reps:.3f}" for k in RULES), flush=True)

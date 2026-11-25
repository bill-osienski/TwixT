"""Revision 2 planning checks for the Hard-vs-teacher card: CLOSER is decided by a finite-sample betting test.
Model-free: no model, teacher or game. Vectorised over runs.

Outcome model (as power.py / power3.py): per opening, each version plays the teacher as Red and as Black. The
previous Hard's per-colour W/D rates are entry 65 arm P's (Red 18/6/86, Black 5/0/105). A shared Gaussian latent per
(opening, colour) correlates the two versions' games (rho). Scenarios for the new version:

  sym0     identical rates (E[D] = 0, D symmetric)
  asymA    colour shift, E[D] = 0: as Red wins with p_R + p_B, as Black never
  asymB    opening mixture, E[D] = 0: win probabilities x1.25 at 80% of openings, x0 at 20%
  sparseS  sparse, symmetric, E[D] = 0: at 90% of openings the new version's games repeat the previous version's
           exactly (D = 0); at 10%, win probabilities x1.6 or x0.4 with equal chance
  sparseK  sparse, skewed, E[D] = 0: at 90% of openings games repeat exactly; at 8%, x1.25; at 2%, x0
  d3, d5   +0.03 / +0.05 in mean score, win probabilities scaled evenly

Rules on X = (D + 1)/2 in [0, 1], H0: E[X] <= 1/2 (mean paired gain <= 0), alpha 0.05, one-sided:
  t        one-sided paired t-test on mean D (approximate; reported, not deciding)
  plug     betting, predictable plug-in bets lam_i = min(sqrt(2 ln(1/alpha) / (n s2_{i-1})), 1); reject iff the
           FINAL wealth >= 1/alpha (Markov)
  plugV    the same bets; reject iff the wealth EVER reaches 1/alpha within the n openings (Ville's inequality)
  agrapa   betting, approximate-GRAPA bets lam_i = clip((mu_{i-1} - 1/2) / (s2_{i-1} + (mu_{i-1} - 1/2)^2), 0, 1.5)
           from shrunk running estimates; Ville
  mix      the average of the wealth processes of constant bets lam in {0.5, 1.0, 1.5}; Ville
All betting rules are valid at level alpha whenever each opening's conditional mean E[X_i | past] <= 1/2.
"""
import math, sys
import numpy as np
from statistics import NormalDist

IQ = NormalDist().inv_cdf
RED_W, RED_D, BLK_W, BLK_D = 18/110, 6/110, 5/110, 0.0
ALPHA = 0.05
LOG_TARGET = math.log(1 / ALPHA)

def thr(p):
    return IQ(min(max(p, 1e-12), 1 - 1e-12))

def outcome(x, pw, pd):
    pw = np.broadcast_to(pw, x.shape)
    t1 = np.empty(x.shape); t2 = np.empty(x.shape)
    for v in np.unique(pw):
        m = pw == v; t1[m] = thr(v); t2[m] = thr(v + pd)
    return np.where(x < t1, 1.0, np.where(x < t2, 0.5, 0.0))

def sim(reps, n, scen, rho, rng):
    z = rng.standard_normal((reps, n, 2)); e = rng.standard_normal((reps, n, 2, 2))
    u = math.sqrt(rho) * z[..., None] + math.sqrt(1 - rho) * e
    shape = (reps, n); one = np.ones(shape); same = np.zeros(shape, bool)
    if scen == "sym0":
        fr = fb = one
    elif scen == "asymA":
        fr = one * (RED_W + BLK_W) / RED_W; fb = one * 0.0
    elif scen == "asymB":
        fr = fb = np.where(rng.random(shape) < 0.8, 1.25, 0.0)
    elif scen == "sparseS":
        r = rng.random(shape); same = r >= 0.10
        fr = fb = np.where(r < 0.05, 1.6, np.where(r < 0.10, 0.4, 1.0))
    elif scen == "sparseK":
        r = rng.random(shape); same = r >= 0.10
        fr = fb = np.where(r < 0.08, 1.25, np.where(r < 0.10, 0.0, 1.0))
    else:
        k = 1 + {"d3": 0.03, "d5": 0.05}[scen] / ((RED_W + BLK_W) / 2); fr = fb = one * k
    prev = (outcome(u[..., 0, 0], RED_W, RED_D) + outcome(u[..., 1, 0], BLK_W, BLK_D)) / 2
    new = (outcome(u[..., 0, 1], RED_W * fr, RED_D) + outcome(u[..., 1, 1], BLK_W * fb, BLK_D)) / 2
    new = np.where(same, prev, new)
    return new - prev

def ttest(d):
    n = d.shape[1]; s = d.std(axis=1, ddof=1); m = d.mean(axis=1)
    crit = {300: 1.6499}.get(n, NormalDist().inv_cdf(0.95) * (1 + 1 / (4 * (n - 1))))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s > 0, m / (s / math.sqrt(n)) > crit, m > 0)

def betting(d, rule):
    x = (d + 1) / 2; reps, n = x.shape; m = 0.5
    mu = np.full(reps, 0.5); s2 = np.full(reps, 0.25); smu = np.full(reps, 0.5); ssq = np.full(reps, 0.25)
    if rule == "mix":
        lams = np.array([0.5, 1.0, 1.5]); logw = np.zeros((reps, 3))
    else:
        logw = np.zeros(reps)
    best = np.full(reps, -np.inf)
    for i in range(n):
        xi = x[:, i]
        if rule == "mix":
            logw += np.log1p(lams[None, :] * (xi[:, None] - m))
            cur = np.log(np.exp(logw).mean(axis=1))
        else:
            if rule in ("plug", "plugV"):
                lam = np.minimum(np.sqrt(2 * LOG_TARGET / (n * s2)), 1.0)
            else:  # agrapa
                g = mu - m; lam = np.clip(g / (s2 + g * g), 0.0, 1.5)
            logw += np.log1p(lam * (xi - m)); cur = logw
        best = np.maximum(best, cur)
        ssq += (xi - mu) ** 2; smu += xi; mu = smu / (i + 2); s2 = ssq / (i + 2)
    return (cur if rule == "plug" else best) >= LOG_TARGET

RULES = ("t", "plug", "plugV", "agrapa", "mix")

def run(reps, n, scen, rho, seed):
    rng = np.random.default_rng(seed); out = {k: 0 for k in RULES}; md = 0.0; zeros = 0.0
    for chunk in range(0, reps, 500):
        r = min(500, reps - chunk); d = sim(r, n, scen, rho, rng)
        md += d.mean() * r; zeros += (d == 0).mean() * r
        out["t"] += ttest(d).sum()
        for k in RULES[1:]: out[k] += betting(d, k).sum()
    return {k: v / reps for k, v in out.items()}, md / reps, zeros / reps

if __name__ == "__main__":
    reps = int(sys.argv[1]); ns = [int(v) for v in sys.argv[2].split(",")]
    scens = sys.argv[3].split(",") if len(sys.argv) > 3 else ["sym0", "asymA", "asymB", "sparseS", "sparseK", "d3", "d5"]
    print(f"reps {reps} per cell, alpha {ALPHA} one-sided; P(rule rejects); zero = share of openings with D = 0")
    for n in ns:
        for scen in scens:
            for rho in (0.0, 0.36, 0.6):
                seed = 20261124 + 1000 * n + 17 * ["sym0", "asymA", "asymB", "sparseS", "sparseK", "d3", "d5"].index(scen) + int(rho * 100)
                res, md, zr = run(reps, n, scen, rho, seed)
                print(f"n {n} {scen:7s} rho {rho:<4}: mean D {md:+.4f} zero {zr:.2f} | " + " ".join(f"{k} {res[k]:.3f}" for k in RULES), flush=True)

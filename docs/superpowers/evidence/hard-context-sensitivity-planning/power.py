"""Planning for the context-sensitivity probe card (docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md).
Model-free arithmetic only. Exact binomial; one-sided 95% Clopper-Pearson bounds.

SIGNAL iff lower95(S/N) >= 0.10 and lower95(R/N) >= 0.02.
SMALL  iff upper95(S/N) <  0.10.
Otherwise UNRESOLVED.
S = material shifts (|delta| >= log 2), R = reversals (both gaps at least 0.2 nats, opposite signs, so |delta| >= 0.4).
A reversal need not be a material shift. Planning approximation: S and R are drawn jointly as R ~ Bin(N, pR) and
S - R ~ Bin(N - R, (pS - pR) / (1 - pR)), i.e. every reversal is also counted as a material shift."""
import math


def pmf(k, n, p):
    if p <= 0:
        return 1.0 if k == 0 else 0.0
    if p >= 1:
        return 1.0 if k == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


def cdf(k, n, p):  # P(X <= k)
    return sum(pmf(i, n, p) for i in range(0, min(k, n) + 1)) if k >= 0 else 0.0


def sf_ge(k, n, p):  # P(X >= k)
    return 1.0 if k <= 0 else 1.0 - cdf(k - 1, n, p)


def _bisect(f, lo=0.0, hi=1.0):
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def lower(k, n):  # one-sided 95% Clopper-Pearson: smallest p with P(X >= k | p) >= 0.05
    return 0.0 if k == 0 else _bisect(lambda q: sf_ge(k, n, q) >= 0.05)


def upper(k, n):  # largest p with P(X <= k | p) >= 0.05
    return 1.0 if k == n else _bisect(lambda q: cdf(k, n, q) < 0.05)


class binom:
    pmf = staticmethod(pmf)
    cdf = staticmethod(cdf)
    sf = staticmethod(lambda k, n, p: 1.0 - cdf(k, n, p))

def crit(n):
    s_min = next(k for k in range(n + 1) if lower(k, n) >= 0.10)
    r_min = next(k for k in range(n + 1) if lower(k, n) >= 0.02)
    s_small = max(k for k in range(n + 1) if upper(k, n) < 0.10) if upper(0, n) < 0.10 else None
    return s_min, r_min, s_small

def probs(n, pS, pR):
    s_min, r_min, s_small = crit(n)
    sig = small = 0.0
    q = (pS - pR) / (1 - pR)
    for r in range(n + 1):
        pr = binom.pmf(r, n, pR)
        if pr < 1e-15:
            continue
        # S = r + Bin(n - r, q)
        p_s_ge = binom.sf(s_min - r - 1, n - r, q) if s_min - r > 0 else 1.0
        if r >= r_min:
            sig += pr * p_s_ge
        if s_small is not None and r <= s_small:
            small += pr * binom.cdf(s_small - r, n - r, q)
    return sig, small

for n in (200, 300):
    s_min, r_min, s_small = crit(n)
    print(f"N={n}: SIGNAL needs S >= {s_min} ({s_min/n:.3f}) and R >= {r_min} ({r_min/n:.3f}); SMALL iff S <= {s_small} ({s_small/n:.3f})")
    for pS, pR in ((0.05, 0.01), (0.10, 0.02), (0.15, 0.03), (0.15, 0.05), (0.20, 0.04), (0.20, 0.06), (0.25, 0.08), (0.30, 0.10)):
        sig, small = probs(n, pS, pR)
        print(f"  pS={pS:.2f} pR={pR:.2f}: P(SIGNAL)={sig:.3f} P(SMALL)={small:.3f} P(UNRESOLVED)={1-sig-small:.3f}")

"""Planning power for the deeper-network card (model-free, no file read, no randomness).

Planning model: H-MX card section 10, re-derived here from its stated calibration only
(at D = 0, P(Red wins) = 0.864 and P(decisive pair) = 0.114). No match evidence is read.

  Each opening has a Red advantage F ~ Normal(mu, s) in Elo units; a strength edge D adds to
  whichever side C plays; games within a pair are independent given F; draws ignored.
  L(x) = 1 / (1 + 10^(-x/400)).
  C as Red wins with L(F + D); C as Black wins with 1 - L(F - D).

Test per match (H-MX rule): exact one-sided sign test over decisive pairs at 0.05
(mean guard not modelled). The card's claim needs BOTH matches to pass (intersection-union);
joint power is reported as the product, treating the two matches as independent.

Run:  .venv/bin/python docs/superpowers/evidence/hard-deeper-network-plan/power_deep.py
"""
import math

GH_N = 80


def gauss_hermite(n):
    # Golub-Welsch via numpy-free power: use known recurrence with Newton refinement.
    xs, ws = [], []
    for i in range(1, n + 1):
        # initial guesses (Numerical Recipes gauher)
        if i == 1:
            z = math.sqrt(2 * n + 1) - 1.85575 * (2 * n + 1) ** (-0.16667)
        elif i == 2:
            z = z - 1.14 * n ** 0.426 / z
        elif i == 3:
            z = 1.86 * z - 0.86 * xs[0]
        elif i == 4:
            z = 1.91 * z - 0.91 * xs[1]
        else:
            z = 2.0 * z - xs[i - 3]
        for _ in range(100):
            p1, p2 = math.pi ** -0.25, 0.0
            for j in range(1, n + 1):
                p3, p2 = p2, p1
                p1 = z * math.sqrt(2.0 / j) * p2 - math.sqrt((j - 1) / j) * p3
            pp = math.sqrt(2 * n) * p2
            z1, z = z, z - p1 / pp
            if abs(z - z1) < 1e-14:
                break
        xs.append(z)
        ws.append(2.0 / (pp * pp))
    nodes = xs + [-x for x in xs[: n // 2]] if n % 2 == 0 else None
    full_x = xs[: n // 2] + [-x for x in xs[: n // 2]]
    full_w = ws[: n // 2] + ws[: n // 2]
    return full_x, full_w


GX, GW = gauss_hermite(GH_N)


def L(x):
    return 1.0 / (1.0 + 10.0 ** (-x / 400.0))


def expect(f, mu, s):
    # E[f(F)], F ~ N(mu, s)
    return sum(w * f(mu + math.sqrt(2.0) * s * x) for x, w in zip(GX, GW)) / math.sqrt(math.pi)


def pair_probs(D, mu, s):
    win = expect(lambda F: L(F + D) * (1 - L(F - D)), mu, s)
    loss = expect(lambda F: (1 - L(F + D)) * L(F - D), mu, s)
    return win, loss


def calibrate():
    # solve P(Red)=0.864, d=0.114 at D=0 by 2-D Newton on (mu, s)
    mu, s = 700.0, 550.0
    for _ in range(60):
        def g(mu_, s_):
            pr = expect(L, mu_, s_)
            w, l = pair_probs(0.0, mu_, s_)
            return pr - 0.864, (w + l) - 0.114
        f0 = g(mu, s)
        h = 1e-3
        fm = g(mu + h, s)
        fs = g(mu, s + h)
        J = [[(fm[0] - f0[0]) / h, (fs[0] - f0[0]) / h], [(fm[1] - f0[1]) / h, (fs[1] - f0[1]) / h]]
        det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
        dmu = (f0[0] * J[1][1] - f0[1] * J[0][1]) / det
        ds = (J[0][0] * f0[1] - J[1][0] * f0[0]) / det
        mu, s = mu - dmu, s - ds
        if abs(dmu) + abs(ds) < 1e-9:
            break
    return mu, s


def binom_pmf_row(m, p):
    return [math.comb(m, k) * p ** k * (1 - p) ** (m - k) for k in range(m + 1)]


_crit = {}


def crit(m):
    # smallest W with P(Bin(m, 1/2) >= W) <= 0.05; m+1 if none
    if m in _crit:
        return _crit[m]
    tail, c = 0.0, m + 1
    for w in range(m, -1, -1):
        tail += math.comb(m, w) / 2.0 ** m
        if tail <= 0.05:
            c = w
        else:
            break
    _crit[m] = c
    return c


def power(n, d, q):
    pm = binom_pmf_row(n, d)
    tot = 0.0
    for m in range(1, n + 1):
        if pm[m] < 1e-15:
            continue
        c = crit(m)
        if c > m:
            continue
        tail = sum(math.comb(m, w) * q ** w * (1 - q) ** (m - w) for w in range(c, m + 1))
        tot += pm[m] * tail
    return tot


def main():
    mu, s = calibrate()
    print(f"planning model calibration: mu {mu:.1f}, s {s:.1f} (H-MX card: ~725, ~583)")
    print(f"check at D=0: P(Red) {expect(L, mu, s):.4f}, decisive {sum(pair_probs(0, mu, s)):.4f}")
    print()
    print("D (Elo-eq) | q = P(C wins | decisive) | model decisive rate | model mean pair score")
    rows = {}
    for D in (0, 50, 70, 100, 130, 160):
        w, l = pair_probs(D, mu, s)
        q, d = w / (w + l), w + l
        mean = 0.5 + 0.5 * (w - l)
        rows[D] = (q, d)
        print(f"  +{D:<4}     | {q:.3f}                     | {d:.3f}               | {mean:.4f}")
    print()
    print("Per-match power, exact sign test over decisive pairs (alpha 0.05), q from the model, d held fixed:")
    ns = (200, 250, 300, 350, 400, 500, 600)
    for D in (0, 70, 100, 130):
        q = rows[D][0]
        for d in (0.08, 0.114, 0.16):
            cells = "  ".join(f"n{n}:{power(n, d, q):.3f}" for n in ns)
            print(f"  +{D:<3} q {q:.3f} d {d:.3f}  {cells}")
    print()
    print("Joint power (both matches pass; product), same D against both opponents:")
    for D in (70, 100, 130):
        q = rows[D][0]
        for d in (0.08, 0.114, 0.16):
            cells = "  ".join(f"n{n}:{power(n, d, q) ** 2:.3f}" for n in ns)
            print(f"  +{D:<3} d {d:.3f}  {cells}")
    print()
    print("False 'beats both' under the null (D = 0 against both): per match <= 0.05 by the exact test;")
    for d in (0.08, 0.114, 0.16):
        p0 = power(300, d, 0.5)
        print(f"  n300 d {d:.3f}: per match {p0:.4f}, both (independent) {p0 * p0:.5f}")
    print()
    # gap translation, planning model only (entry 65: old Hard vs teacher, colour-balanced 0.118)
    def hard_score(G):
        red = expect(lambda F: L(F - G), mu, s)
        black = expect(lambda F: 1 - L(F + G), mu, s)
        return red, black, 0.5 * (red + black)
    lo, hi = 0.0, 3000.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if hard_score(mid)[2] > 0.118:
            lo = mid
        else:
            hi = mid
    r, b, m = hard_score(lo)
    print(f"gap translation (planning model only; entry 65 matchup, old Hard): colour-balanced 0.118 <-> "
          f"G ~ {lo:.0f} Elo-eq (model Red {r:.3f} / Black {b:.3f}; observed 0.191 / 0.045)")
    for D in (70, 100, 130):
        print(f"  +{D} is {D / lo:.1%} of that G")


if __name__ == "__main__":
    main()

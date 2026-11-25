"""How many openings would the betting test need for 80% power at +0.05? (power3.py's model and rules; the t-test's
critical value is recomputed for each n.) Model-free."""
import sys
import numpy as np
from statistics import NormalDist
import power3 as P

reps = int(sys.argv[1])
for n in (450, 600, 750):
    for rho in (0.0, 0.36):
        rng = np.random.default_rng(5000 + n + int(rho * 100))
        b = t = 0
        for _ in range(reps):
            d = P.sim(n, "d5", rho, rng)
            b += P.bet(d)
            s = d.std(ddof=1); t += d.mean() / (s / n ** 0.5) > NormalDist().inv_cdf(0.95) * (1 + 1 / (4 * (n - 1)))
        print(f"n {n} rho {rho}: bet {b / reps:.3f}  t {t / reps:.3f}", flush=True)

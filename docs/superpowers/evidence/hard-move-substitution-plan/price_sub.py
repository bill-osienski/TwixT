"""Planning only (move-substitution proposal, 2026-12-02): serial compute for the one-substitution-per-game design.
Model-free; reads one committed planning file (the same-position repricing, permitted pricing figures only).

Inputs (all planning; see the card section 8):
  * per-ply time and the cost of one frozen Hard-to-move position at plies 20-39 (prefix play incl. games that end
    first): hard-same-position-reprice/pricing_r2.json, group middle/hard (projected at the yield's lower bound; the
    point-yield figure rescales it by lower bound / point);
  * T != S share at plies 20-39: 1 - a_S, a_S 0.619 pooled, Wilson 0.564-0.670 (ledger entry 110, a reported
    descriptive figure, used here only to price);
  * plies left after the decision point: 38 central, 60 conservative (entry 65 arm P, old Hard: mean 53.9, median 35,
    six 560-572-ply draws of 220 games, 2.7%); 0.74 s other overhead per game (entry 65 via the benchmark card section 8).
"""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[4]
pr = json.loads((ROOT / "docs/superpowers/evidence/hard-same-position-reprice/pricing_r2.json").read_text())
g = pr["generation"]["groups"]["middle/hard"]
tau = pr["generation"]["per_ply_s"]
quota = 160
pos_lb = g["projected_s"] / quota
pos_pt = pos_lb * g["yield_lower95"] / g["yield"]
OVER = 0.74
cases = {
    "point": dict(pos=pos_pt, dis=1 - 0.619, left=38, extra_hard_moves=0.619 / 0.381),
    "conservative": dict(pos=pos_lb, dis=1 - 0.670, left=60, extra_hard_moves=0.670 / 0.330),
}
print(f"per-ply {tau:.4f} s; frozen middle Hard-to-move position: {pos_pt:.1f} s (point yield {g['yield']:.3f}), "
      f"{pos_lb:.1f} s (yield lower95 {g['yield_lower95']:.3f})")
per = {}
for name, c in cases.items():
    cont = 2 * (c["left"] * tau + OVER)
    a = c["pos"] / c["dis"] + cont                                   # A: pre-drawn ply; an agreement yields no pair
    b = c["pos"] + 2 * c["extra_hard_moves"] * tau + cont            # B: first disagreement at or after the drawn ply
    per[name] = (a, b)
    print(f"{name:<12} source/pair A {c['pos'] / c['dis']:.1f} s, B {c['pos'] + 2 * c['extra_hard_moves'] * tau:.1f} s; "
          f"two continuations {cont:.1f} s; per pair A {a:.1f} s, B {b:.1f} s")
print("\ndelta  pairs  power(betting, rho 0.5-0.95)  A point/cons (h)  x1.5      B point/cons (h)  x1.5")
for d, n, pw in ((0.02, 3200, "0.78-1.00"), (0.03, 1600, "0.79-1.00"), (0.03, 1200, "0.68-0.99"), (0.05, 600, "0.79-1.00"), (0.05, 400, "0.60-0.97")):
    A = [n * per[k][0] / 3600 for k in ("point", "conservative")]
    B = [n * per[k][1] / 3600 for k in ("point", "conservative")]
    print(f"+{d:.2f}  {n:<5}  {pw:<29} {A[0]:5.1f} / {A[1]:5.1f}     {1.5*A[0]:5.1f}/{1.5*A[1]:5.1f}  "
          f"{B[0]:5.1f} / {B[1]:5.1f}     {1.5*B[0]:5.1f}/{1.5*B[1]:5.1f}")

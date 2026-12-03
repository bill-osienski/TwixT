"""Revision 1 power: each match separately, and the joint estimate bounded rather than multiplied.

Model-free. Reuses power_deep.py's planning model and exact sign-test power unchanged (imported, not edited).
Both matches use the same openings and per-ply seed rule, and share the challenger, so their PASS events can be
dependent; the product of the two powers is NOT a valid joint estimate. Only the Frechet bounds hold without an
assumption on dependence:  max(0, p1 + p2 - 1) <= P(both pass) <= min(p1, p2).
The false-claim bound (<= 0.05 for "beats both", intersection-union) holds whatever the dependence.

Run:  .venv/bin/python docs/superpowers/evidence/hard-deeper-network-plan/power_deep_r1.py
"""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location("power_deep", pathlib.Path(__file__).with_name("power_deep.py"))
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

N = 400
DS = (0.08, 0.114, 0.16)


def main():
    mu, s = P.calibrate()
    q = {}
    for D in (0, 50, 70, 100, 130):
        w, l = P.pair_probs(D, mu, s)
        q[D] = w / (w + l)
    print(f"planning model mu {mu:.1f} s {s:.1f}; q(+70) {q[70]:.3f} q(+100) {q[100]:.3f} q(+130) {q[130]:.3f}")
    print(f"n = {N} pairs per match; decisive rate d in {DS}")
    print()
    print("Per-match power (each match on its own):")
    pw = {}
    for D in (0, 50, 70, 100, 130):
        pw[D] = [P.power(N, d, q[D]) for d in DS]
        print(f"  +{D:<3}  " + "  ".join(f"d {d:.3f}: {p:.3f}" for d, p in zip(DS, pw[D])))
    print()
    print("Joint 'beats both' (M1 and M2 pass): Frechet bounds [max(0, p1+p2-1), min(p1, p2)], no dependence assumed:")
    for D1, D2 in ((100, 100), (100, 70), (100, 50), (130, 100), (70, 70)):
        cells = []
        for i, d in enumerate(DS):
            p1, p2 = pw[D1][i], pw[D2][i]
            cells.append(f"d {d:.3f}: [{max(0.0, p1 + p2 - 1):.3f}, {min(p1, p2):.3f}]")
        print(f"  M1 +{D1:<3} M2 +{D2:<3}  " + "  ".join(cells))
    print()
    print("Same d assumed in both matches; d at the time-matched budget is unmeasured.")
    print("False 'beats both' <= 0.05 (each match's exact test <= 0.05; intersection-union), any dependence.")


if __name__ == "__main__":
    main()

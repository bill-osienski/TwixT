"""Stage L planning (model-free): what the recipe's coupled L2 does to a new block's parameters when the data
gradient into them is zero (the identity start, before gamma2 leaves zero).

Recipe (htb_pilot.Recipe, htb_onpolicy.fit): loss + 1e-4 * sum(p**2) over every trainable parameter; MLX Adam,
lr 1e-4, betas (0.9, 0.999), eps 1e-8, bias_correction False (htb_pilot.ADAM_DEFAULTS); global clip 1.0.
MLX Conv2d init: weight ~ U(-s, s), s = sqrt(1 / (128 * 3 * 3)); bias 0. BatchNorm: gamma 1, beta 0.

Pure decay path: g = c * 2 * lambda * p, c = 1 (Adam is scale-invariant up to eps; the clip scale c <= 1 only
matters through eps). No model, data or evidence file is read. numpy only.
"""
import numpy as np

LR, B1, B2, EPS, LAM = 1e-4, 0.9, 0.999, 1e-8, 1e-4
UPDATES = 2000
CHECK = (1, 5, 10, 20, 30, 50, 100, 200, 500, 1000, 2000)


def decay_path(p0, c=1.0):
    p = p0.astype(np.float32).copy()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    out = {}
    for t in range(1, UPDATES + 1):
        g = (c * 2 * LAM * p).astype(np.float32)
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        p = p - LR * m / (np.sqrt(v) + EPS)
        if t in CHECK:
            out[t] = p.copy()
    return out


def main():
    rng = np.random.default_rng(20261203)
    s = np.sqrt(1 / (128 * 9))
    w0 = rng.uniform(-s, s, 128 * 9 * 128).astype(np.float32)
    gamma1 = np.ones(128, dtype=np.float32)
    print(f"conv weight init U(-{s:.5f}, {s:.5f}); mean |w0| {np.mean(np.abs(w0)):.5f}, norm {np.linalg.norm(w0):.4f}")
    print("Adam step multiplier for a constant gradient (no bias correction), (1-b1^t)/sqrt(1-b2^t):")
    print("  " + ", ".join(f"t={t}: {(1 - B1**t) / np.sqrt(1 - B2**t):.2f}" for t in CHECK))
    for c in (1.0, 0.1):
        pw, pg = decay_path(w0, c), decay_path(gamma1, c)
        print(f"\nclip scale c = {c}")
        print(" update | conv w: norm/norm0  mean|w|   frac |w|<1e-3 | BN1 gamma")
        for t in CHECK:
            w = pw[t]
            print(f" {t:6d} | {np.linalg.norm(w) / np.linalg.norm(w0):17.4f}  {np.mean(np.abs(w)):.5f}  "
                  f"{np.mean(np.abs(w) < 1e-3):13.3f} | {float(np.mean(pg[t])):.4f}")


if __name__ == "__main__":
    main()

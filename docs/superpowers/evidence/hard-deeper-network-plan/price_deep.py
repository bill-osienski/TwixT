"""Planning price for the deeper-network card (model-free; no model, game or evidence file is read).

Every input is a figure already recorded in the ledger (cited inline) or an architecture count
derived from scripts/GPU/alphazero/network.py. Nothing here is a measurement of the 12-block
network; its costs are scaled from the 6-block figures by multiply-accumulate counts.

Run:  .venv/bin/python docs/superpowers/evidence/hard-deeper-network-plan/price_deep.py
"""

H = 3600.0
CELLS, HID, INCH = 576, 128, 30  # 24 x 24 board, 128 channels, 30 input planes (network.py)


def macs(n_blocks):
    stem = CELLS * 9 * INCH * HID                 # conv 3x3, 30 -> 128
    block = 2 * CELLS * 9 * HID * HID             # two conv 3x3, 128 -> 128
    pol = CELLS * HID * 2 + CELLS * (2 * 64 + 64)  # 1x1 conv 128 -> 2, per-move MLP 2 -> 64 -> 1
    val = 2 * HID * 64 + 64                        # pooled 256 -> hidden -> 1 (upper bound, hidden <= 64 assumed)
    return stem + n_blocks * block + pol + val


def params(n_blocks):
    stem = 9 * INCH * HID + HID + 4 * HID
    block = 2 * (9 * HID * HID + HID + 4 * HID)
    pol = HID * 2 + 2 + 4 * 2 + 2 * 64 + 64 + 64 + 1
    val = 2 * HID * 64 + 64 + 64 + 1
    return stem + n_blocks * block + pol + val


def main():
    m6, m12 = macs(6), macs(12)
    r = m12 / m6
    print(f"network multiply-accumulates per position: 6 blocks {m6 / 1e6:.0f} M, 12 blocks {m12 / 1e6:.0f} M, ratio {r:.3f}")
    print(f"parameters (approx.): 6 blocks {params(6) / 1e6:.2f} M (deployed file 7,524,333 B ~ 1.88 M float32), "
          f"12 blocks {params(12) / 1e6:.2f} M (~{params(12) * 4 / 1e6:.1f} MB float32)")
    print("receptive field of the shared features: 6 blocks +/-13 cells (stem + 12 convs), 12 blocks +/-25 (stem + 24 convs)")
    print()

    # --- inference (product path: Node, onnxruntime-node 1.23.2, protocolMove, mirror averaging) ---
    ply6 = 0.6905  # s per Hard ply at 200 simulations, committed repricing pricing_r2.json (entry 106)
    print("inference at 200 simulations, per move (f = share of move time spent in the network; unmeasured on")
    print("the Node path; 0.71 is the Python play-path profile of entry 19, 0.95 an upper planning value):")
    budgets = {}
    for f in (0.71, 0.85, 0.95):
        ratio = 1 + f * (r - 1)
        b = 200 / ratio
        budgets[f] = b
        print(f"  f {f:.2f}: 12-block move {ply6 * ratio:.3f} s ({ratio:.2f}x); time-matched budget ~{b:.0f} simulations")
    print()

    # --- data: fresh on-policy generation and labelling, H-OP's measured paces ---
    gen_s, gen_games = 80669.0, 5197  # entry 67: wall, games to reach 138,000 / 13,800 usable rows
    smoke_s = 40 * 13.73              # entry 66 smoke pace (13.73 s per game), 40 games
    label_s = 4148.0                  # entry 68: 132,000 rows labelled on CPU
    print(f"generation (H-OP pace, entry 67): {gen_s / H:.1f} h point; x1.13 (entry 67 vs its smoke) {gen_s * 1.13 / H:.1f} h; "
          f"ceiling precedent 40 h (KILL 144,000 s)")
    print(f"generation smoke 40 games: {smoke_s / 60:.0f} min; labelling 132,000 rows: {label_s / H:.2f} h")
    print()

    # --- fits: H-MX recovery pace (entry 74: 5,875 s for 7,500 updates, no validation scoring) ---
    per6 = 5875.0 / 7500
    build = 32 * 1.4e-3  # example building ~1.4 ms per row (H-MX card section 4), not scaled
    per12 = build + (per6 - build) * r
    upd = 2 * 7499
    val_rows = 12000 * 2  # fresh validation rows, both orientations
    score6 = (6527.0 - 5875.0) / (2 * 36000)  # entry 73 minus entry 74: S and C scored on 36,000 rows
    fit6 = upd * per6 + 2 * val_rows / 2 * score6        # C6 and S scored
    fit12 = upd * per12 + val_rows / 2 * score6 * r
    print(f"fit pace: C6 {per6:.3f} s/update (measured, 6 blocks); C12 {per12:.3f} s/update (scaled)")
    print(f"fits, {upd:,} updates each: C6 {fit6 / H:.2f} h, C12 {fit12 / H:.2f} h, together {(fit6 + fit12) / H:.2f} h; "
          f"x1.5 {(fit6 + fit12) * 1.5 / H:.1f} h")
    print()

    # --- export, timing calibration, smoke ---
    export_s = 0.25 * H
    ladder = (200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80)
    per_sim12 = ply6 / 200 * (1 + 0.95 * (r - 1))
    t_pos = 2 * ply6 + sum(ladder) * per_sim12
    timing_s = 64 * 2 * t_pos
    print(f"export + parity (two networks): ~{export_s / H:.2f} h; timing calibration (64 positions x 2 reps, ladder "
          f"{ladder[0]}..{ladder[-1]}): {timing_s / H:.2f} h")

    # --- matches: H-MX match pace (entry 78: 29,581 s for 800 games) and H-OP match (38.3 s per game) ---
    for pairs in (300, 400, 600):
        g = 2 * pairs
        lo, hi = g * 29581.0 / 800, g * 38.3
        print(f"one match, {pairs} pairs ({g} games): {lo / H:.1f}-{hi / H:.1f} h; x1.5 {1.5 * lo / H:.1f}-{1.5 * hi / H:.1f} h")
    smoke_m = 8 * 38.3
    print(f"match smoke (2 pairs per opponent, 8 games): {smoke_m / 60:.0f} min")
    print()

    m1 = (800 * 29581.0 / 800, 800 * 38.3)
    fixed = gen_s + smoke_s + label_s + fit6 + fit12 + export_s + timing_s + smoke_m
    fixed_hi = gen_s * 1.13 + smoke_s + label_s + (fit6 + fit12) * 1.1 + export_s + timing_s + smoke_m
    print("TOTAL machine time at 400 pairs per match:")
    print(f"  stop after M1 (M1 NON_PASS): {(fixed + m1[0]) / H:.1f}-{(fixed_hi + m1[1]) / H:.1f} h")
    print(f"  both matches played:         {(fixed + 2 * m1[0]) / H:.1f}-{(fixed_hi + 2 * m1[1]) / H:.1f} h")
    print(f"  stop at the fit screen:      {(gen_s + smoke_s + label_s + fit6 + fit12) / H:.1f} h")
    print()
    print("largest stage, its ceiling precedent: generation ~22-25 h under 40 h (H-OP, entry 67); each match "
          "8.2-8.5 h under 18 h (H-MX, entry 78)")


if __name__ == "__main__":
    main()

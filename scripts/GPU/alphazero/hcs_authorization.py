"""Hard context-sensitivity probe gates (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md,
revision 1, §7). Each is opened only by its own one-line gate-open commit in a clean launch tree, after the user's
approval of that stage; read as text at call time (hcs_probe.gate_open, hcs_teacher.gate_open, hcs_hard_score.mjs)."""
HCS_FEASIBILITY_AUTHORIZED = False
HCS_CONSTRUCT_AUTHORIZED = False
HCS_SCORE_AUTHORIZED = False

#!/bin/bash
# SAME-POSITION DIVERGENCE STUDY, MEASURE, ONCE -- OUTER WRAPPER (card revision 2, §9-§11). Opens only HSP_MEASURE_AUTHORIZED
# (its one-line gate-open commit in a clean launch tree, after the user's approval of this stage). TERM at 3590 s, KILL
# 10 s later. The body is docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh.
# PREV_PIN is PENDING: this wrapper refuses until the generate stage's record.json is pinned here by a one-line commit at
# this stage's approval.
STAGE=measure
GATE=HSP_MEASURE_AUTHORIZED
TERM_S=3590
KILL_S=3600
RUN_REL=docs/superpowers/evidence/hard-same-position-measure
OUT_REL=docs/superpowers/evidence/hard-same-position-measure-run
PREV_PIN=72a63e3763105de6d7caf91505e903529a35859b1973e26a659bfad7d27b8bb0
PREV_RUN_REL=docs/superpowers/evidence/hard-same-position-generate
PREV_OUT_REL=docs/superpowers/evidence/hard-same-position-generate-run
NEEDS_TEACHER=1
NEEDS_HARD=1
W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
source "$W/docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"

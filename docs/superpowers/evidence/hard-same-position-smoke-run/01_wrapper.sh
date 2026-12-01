#!/bin/bash
# SAME-POSITION DIVERGENCE STUDY, SMOKE, ONCE -- OUTER WRAPPER (card revision 1, §9-§11). Opens only HSP_SMOKE_AUTHORIZED
# (its one-line gate-open commit in a clean launch tree, after the user's approval of this stage). TERM at 10790 s, KILL
# 10 s later. The body is docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh.
STAGE=smoke
GATE=HSP_SMOKE_AUTHORIZED
TERM_S=10790
KILL_S=10800
RUN_REL=docs/superpowers/evidence/hard-same-position-smoke
OUT_REL=docs/superpowers/evidence/hard-same-position-smoke-run
PREV_PIN=NONE
PREV_RUN_REL=
PREV_OUT_REL=
NEEDS_TEACHER=1
NEEDS_HARD=1
W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
source "$W/docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"

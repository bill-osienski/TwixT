#!/bin/bash
# SAME-POSITION DIVERGENCE STUDY, GENERATE, ONCE -- OUTER WRAPPER (card revision 2, §9-§11). Opens only HSP_GENERATE_AUTHORIZED
# (its one-line gate-open commit in a clean launch tree, after the user's approval of this stage). TERM at 28790 s, KILL
# 10 s later. The body is docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh.
# PREV_PIN is PENDING: this wrapper refuses until the smoke stage's record.json is pinned here by a one-line commit at
# this stage's approval.
STAGE=generate
GATE=HSP_GENERATE_AUTHORIZED
TERM_S=28790
KILL_S=28800
RUN_REL=docs/superpowers/evidence/hard-same-position-generate
OUT_REL=docs/superpowers/evidence/hard-same-position-generate-run
PREV_PIN=da445dd852dacc925d9584daa0a2f88224962905534717eea5ec0ce84da8c6c7
PREV_RUN_REL=docs/superpowers/evidence/hard-same-position-smoke
PREV_OUT_REL=docs/superpowers/evidence/hard-same-position-smoke-run
NEEDS_TEACHER=1
NEEDS_HARD=1
W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
source "$W/docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"

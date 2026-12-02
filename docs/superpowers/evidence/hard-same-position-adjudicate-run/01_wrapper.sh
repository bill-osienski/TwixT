#!/bin/bash
# SAME-POSITION DIVERGENCE STUDY, ADJUDICATE, ONCE -- OUTER WRAPPER (card revision 2, §9-§11). Opens only HSP_ADJUDICATE_AUTHORIZED
# (its one-line gate-open commit in a clean launch tree, after the user's approval of this stage). TERM at 14390 s, KILL
# 10 s later. The body is docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh.
# PREV_PIN is PENDING: this wrapper refuses until the measure stage's record.json is pinned here by a one-line commit at
# this stage's approval.
STAGE=adjudicate
GATE=HSP_ADJUDICATE_AUTHORIZED
TERM_S=14390
KILL_S=14400
RUN_REL=docs/superpowers/evidence/hard-same-position-adjudicate
OUT_REL=docs/superpowers/evidence/hard-same-position-adjudicate-run
PREV_PIN=397ca1220e42f767ac0ddd1d73624772420fa94eb7e24a3683c8c1ff76af8d9b
PREV_RUN_REL=docs/superpowers/evidence/hard-same-position-measure
PREV_OUT_REL=docs/superpowers/evidence/hard-same-position-measure-run
NEEDS_TEACHER=0
NEEDS_HARD=0
W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
source "$W/docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"

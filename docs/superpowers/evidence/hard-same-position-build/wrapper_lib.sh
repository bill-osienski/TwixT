#!/bin/bash
# SAME-POSITION DIVERGENCE STUDY -- the shared OUTER WRAPPER body (card
# docs/superpowers/2026-11-30-hard-teacher-same-position-divergence-card.md, revision 2, §9-§11; ledger build
# clarifications 2026-11-30; the revision-2 quota amendment, ledger entry 106). Sourced by docs/superpowers/evidence/hard-same-position-<stage>-run/01_wrapper.sh, which
# sets STAGE, GATE, TERM_S, KILL_S, RUN_REL, OUT_REL, PREV_PIN (NONE, PENDING or the sha256 of the previous stage's
# record.json), PREV_RUN_REL, PREV_OUT_REL, NEEDS_TEACHER and NEEDS_HARD. A wrapper whose PREV_PIN is PENDING refuses:
# the previous stage's record is pinned by its own one-line commit at this stage's approval, after that stage ran.
# The driver (scripts.GPU.alphazero.hsp_run <stage>) runs in its own process group under a TERM/KILL ceiling; a run
# the ceiling stops is VOID, with no partial reading and no automatic retry. The local product keeps running and is
# never stopped, restarted or queried; its processes are recorded before and after. Adapted from
# docs/superpowers/evidence/hard-context-sensitivity-score-run/01_wrapper.sh.
set -u
PLAN_REL=docs/superpowers/2026-11-30-hard-teacher-same-position-divergence-card.md
PLAN_SHA256=883da3ce3029a8875b0f34cb75719440632adbaee14e05e5af77db241a93c5fc
GATE_REL=scripts/GPU/alphazero/hsp_authorization.py
BUILD_REL=docs/superpowers/evidence/hard-same-position-build
# Build records: tests revision 3 (ledger entry 106: the quota amendment); wiring revision 2 (entry 104: the pricing and
# shared-allowance fixes; no adjudication file changed since). Earlier records stay committed, unread.
TESTS_REL=$BUILD_REL/build_tests_r3.txt
WIRING_REL=$BUILD_REL/wiring_r2.json
MODEL_DIR_REL=models/627c8d774df838a8
MANIFEST_SHA256=abf3931d920f788de146cf8dafbd213581f682a754b65df1520d42eae954071d
GRAPH_SHA256=3beaeed15a97f28c69e639b6c5ab2466f961a1aa75f232755e581d592fcb55af
DATA_SHA256=cf78b17f7e9368e5be850ded8b41d3c13921f32bf54c3fab0273cfcb8489822f
TEACHER_COMMIT=83749f230a0bae1766b46a05bfde0ed87f0a9a0a
TEACHER_WEIGHTS_SHA256=1958f8476e9d56cbb87fa570db88f9cc9d389b30e20571fd66e8e779a4cefbab
TEACHER_SAVED_MODEL_SHA256=e0c2b882bc97c4661ac92af47ae5ef78443e57b42d0cb7c9c3a8cb7e8d01993b
TEACHER_INDEX_SHA256=1d4073c4da30e515a984faef2c3cc9c8b8ba402353a01933c8bb80e1f279f8cd
DRIVER=scripts.GPU.alphazero.hsp_run
GRACE_S=10
BUILD_FILES="scripts/GPU/alphazero/hsp_schedule.py scripts/GPU/alphazero/hsp_teacher.py scripts/GPU/alphazero/hsp_adjudicate.py scripts/GPU/alphazero/hsp_analyse.py scripts/GPU/alphazero/hsp_run.py scripts/GPU/alphazero/hsp_authorization.py tests/hdd/hsp_common.mjs tests/hdd/hsp_generate.mjs tests/hdd/hsp_measure.mjs tests/hdd/hsp_verify_move.mjs tests/test_hsp.py tests/hdd/test_hsp.mjs tests/hsp_teacher_venv_check.py docs/superpowers/evidence/hard-same-position-schedule/schedule.json docs/superpowers/evidence/hard-same-position-schedule/schedule_r2.json docs/superpowers/evidence/hard-same-position-schedule/exclusion_keys.txt docs/superpowers/evidence/hard-same-position-reprice/pricing_r2.json"

cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0; PRODUCT_BEFORE=""
TPY=""; CLONE=""
RECORD_KIND=hard-same-position-$STAGE-run/1

restore() {
  /usr/bin/sed -i '' "s/^${GATE} = True\$/${GATE} = False/" "$GATE_REL"
}

finish() {
  trap - EXIT INT TERM HUP
  restore
  restored=false
  REF=$PRE    # the pre-open commit; if it predates the gate file (no launch tree: the run was refused), HEAD instead
  [ -n "$PRE" ] && ! git cat-file -e "$PRE:$GATE_REL" 2>/dev/null && REF=HEAD
  if grep -qx "${GATE} = False" "$GATE_REL" && { [ -z "$REF" ] || git diff --quiet "$REF" -- "$GATE_REL"; }; then
    restored=true
  fi
  survivors=$( pgrep -f -- "${DRIVER} ${STAGE}" | sort -un | tr '\n' ' ')
  if [ "$started" = true ]; then
    if PGID=$(cat "$OUT_REL/pgid.txt" 2>/dev/null) && [[ "$PGID" =~ ^[0-9]+$ ]]; then
      survivors=$( { printf '%s\n' $survivors; pgrep -g "$PGID"; } | grep -E '^[0-9]+$' | sort -un | tr '\n' ' ')
      if [ "$inner" = 125 ] || kill -0 -- "-$PGID" 2>/dev/null; then    # the supervisor gave up, or the group remains
        survivors="unconfirmed cleanup: process group $PGID ${survivors}"
      fi
    else
      survivors="unknown: no readable pgid.txt ${survivors}"
    fi
  fi
  final=$status
  record_by=none
  if [ "$started" = true ]; then
    if [ -f "$RUN_REL/record.json" ]; then
      record_by=script
    elif [ -z "$survivors" ]; then
      case "$outcome" in
        TIMEOUT) step=timeout ;;
        CRASHED) step=crashed ;;
        INTERRUPTED) step=interrupted ;;
        *) step="" ;;
      esac
      if [ -n "$step" ]; then
        mkdir -p "$RUN_REL" &&
          printf '{"schema": "%s", "written_by": "wrapper", "status": "VOID", "void": {"step": "%s", "detail": "inner exit %s; the script left no record.json (ceiling: TERM at %d s, KILL %d s later)"}, "inner_exit": %s, "term_s": %d, "grace_s": %d}\n' \
            "$RECORD_KIND" "$step" "${inner:-none}" "$TERM_S" "$GRACE_S" "${inner:-null}" "$TERM_S" "$GRACE_S" \
            > "$RUN_REL/record.json" && record_by=wrapper
        [ "$record_by" = wrapper ] || { echo "WRAPPER RECORD NOT WRITTEN: $RUN_REL/record.json" >&2; final=5; }
      fi
    fi
  fi
  if [ "$restored" != true ]; then
    echo "GATE NOT RESTORED: $GATE_REL" >&2
    final=5
  fi
  if [ "$started" = true ]; then
    printf '{"inner_exit": %s, "outcome": "%s", "outer_exit": %d, "gate_restored": %s, "survivors": "%s", "record_by": "%s", "wall_seconds": %d, "term_s": %d, "grace_s": %d, "tree": "%s", "head": "%s", "pre_open": "%s", "python": "%s", "node": "%s", "product_before": "%s", "product_after": "%s"}\n' \
      "${inner:-null}" "$outcome" "$final" "$restored" "$survivors" "$record_by" "$(( $(date +%s) - start ))" "$TERM_S" "$GRACE_S" \
      "$W" "$HEAD_C" "$PRE" "$PY" "$NODE" "$PRODUCT_BEFORE" "$(pgrep -f -- 'server/index\.js|scripts/startServer\.js' | sort -n | tr '\n' ' ')" > "$OUT_REL/outer.json" || final=5
  fi
  exit "$final"
}

refuse() {
  echo "REFUSED: $1" >&2
  status=1
  exit 1
}

trap finish EXIT
trap 'status=130; outcome=INTERRUPTED; exit 130' INT TERM HUP

PRE=$(git rev-parse --verify -q "HEAD~1^{commit}") || refuse "no pre-open commit HEAD~1"
HEAD_C=$(git rev-parse HEAD) || refuse "no HEAD"
MAIN=$(cd "$(git rev-parse --path-format=absolute --git-common-dir)/.." && pwd -P) || refuse "no main checkout"
PY="$MAIN/.venv/bin/python"
NODE=$(command -v node) || refuse "no node on PATH"
[ -z "$(git status --porcelain)" ] || refuse "the tree is not clean"
[ "$(git diff --name-only "$PRE" HEAD)" = "$GATE_REL" ] || refuse "HEAD does not change only $GATE_REL"
[ "$(git diff -U0 "$PRE" HEAD | grep -E '^[-+]' | grep -vE '^(---|\+\+\+) ')" = \
  "$(printf -- '-%s = False\n+%s = True' "$GATE" "$GATE")" ] || refuse "HEAD is not the one-line opening of $GATE"
grep -qx "${GATE} = True" "$GATE_REL" || refuse "$GATE is not open"
for f in idle_check.txt bg_check.txt preflight.txt pgid.txt run.stdout.txt run.stderr.txt outer.json; do
  [ -e "$OUT_REL/$f" ] && refuse "$OUT_REL/$f exists (one-shot)"
done
[ -e "$RUN_REL" ] && refuse "$RUN_REL exists (one-shot)"
[ -x "$PY" ] || refuse "$PY is not executable"
git ls-files --error-unmatch "$PLAN_REL" > /dev/null 2>&1 || refuse "$PLAN_REL is not committed"
[ "$(shasum -a 256 "$PLAN_REL" | cut -d' ' -f1)" = "$PLAN_SHA256" ] || refuse "$PLAN_REL is not revision 2 (sha256 $PLAN_SHA256)"
# THE BUILD, ITS TEST RECORD AND THE WIRING RECORD are committed (the tree being clean, unchanged).
for f in $BUILD_FILES "$TESTS_REL" "$WIRING_REL"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
grep -q "pytest exit 0" "$TESTS_REL" || refuse "pytest did not exit 0 in $TESTS_REL"
grep -q "node exit 0" "$TESTS_REL" || refuse "node --test did not exit 0 in $TESTS_REL"
grep -q "teacher-venv preflight exit 0" "$TESTS_REL" || refuse "the teacher-venv preflight did not exit 0 in $TESTS_REL"
grep -q '"ok": true' "$WIRING_REL" || refuse "the build's $WIRING_REL is not ok"
# THE PREVIOUS STAGE (§9.3): its record pinned by a one-line commit at this stage's approval, and a clean completion.
case "$PREV_PIN" in
  NONE) ;;
  PENDING) refuse "the previous stage's record is not pinned in this wrapper yet (PREV_PIN=PENDING)" ;;
  *)
    for f in "$PREV_RUN_REL/record.json" "$PREV_OUT_REL/outer.json"; do
      git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
    done
    [ "$(shasum -a 256 "$PREV_RUN_REL/record.json" | cut -d' ' -f1)" = "$PREV_PIN" ] || refuse "the previous stage's record is not the pinned one ($PREV_PIN)"
    for kv in '"inner_exit": 0,' '"outcome": "COMPLETED"' '"outer_exit": 0,' '"gate_restored": true' '"survivors": ""' '"record_by": "script"'; do
      grep -qF -- "$kv" "$PREV_OUT_REL/outer.json" || refuse "the previous stage did not complete cleanly (no $kv)"
    done ;;
esac
if [ "$NEEDS_HARD" = 1 ]; then
  # HARD: the manifest and both model files pinned; onnxruntime-node 1.23.2 resolved inside THIS tree.
  [ -d node_modules ] && [ ! -L node_modules ] || refuse "node_modules is not a real directory in this tree"
  git ls-files --error-unmatch "$MODEL_DIR_REL/manifest.json" "$MODEL_DIR_REL/model.onnx" "$MODEL_DIR_REL/model.onnx.data" > /dev/null 2>&1 || refuse "the Hard model files are not committed"
  [ "$(shasum -a 256 "$MODEL_DIR_REL/manifest.json" | cut -d' ' -f1)" = "$MANIFEST_SHA256" ] || refuse "the Hard manifest is not pinned"
  [ "$(shasum -a 256 "$MODEL_DIR_REL/model.onnx" | cut -d' ' -f1)" = "$GRAPH_SHA256" ] || refuse "model.onnx is not pinned"
  [ "$(shasum -a 256 "$MODEL_DIR_REL/model.onnx.data" | cut -d' ' -f1)" = "$DATA_SHA256" ] || refuse "model.onnx.data is not pinned"
  ORT_PKG=$("$NODE" -e 'console.log(require("module").createRequire(process.argv[1]).resolve("onnxruntime-node/package.json"))' "$W/server/inference.js") || refuse "cannot resolve onnxruntime-node"
  [ "$ORT_PKG" = "$W/node_modules/onnxruntime-node/package.json" ] || refuse "onnxruntime-node resolves outside this tree: $ORT_PKG"
  ORT_V=$("$NODE" -e 'console.log(require(process.argv[1]).version)' "$ORT_PKG") || refuse "cannot read the onnxruntime-node version"
  [ "$ORT_V" = "1.23.2" ] || refuse "onnxruntime-node $ORT_V, the card pins 1.23.2"
  "$NODE" --test server/test_ort_shutdown.js > /dev/null 2>&1 || refuse "the ONNX Runtime shutdown test fails (ledger entry 64)"
fi
PRE_LOG=""
if [ "$NEEDS_TEACHER" = 1 ]; then
  # THE TEACHER: the pinned venv's versions, the clone's commit, cleanliness and three model digests, and the
  # model-free teacher-venv preflight (tests/hsp_teacher_venv_check.py: test-namespace positions, network tripwired).
  TPY="$HOME/twixt-cache/htb-teacher/teacher-venv/bin/python"
  CLONE="$HOME/twixt-cache/htb-teacher/twixtbot-ui"
  [ -x "$TPY" ] || refuse "$TPY (the teacher venv) is not executable"
  [ -d "$CLONE/.git" ] || refuse "$CLONE (the pinned teacher clone) is missing"
  TENV=$("$TPY" -I -c 'import sys; from importlib import metadata as m; print(".".join(map(str, sys.version_info[:3])), m.version("tensorflow"), m.version("numpy"))') || refuse "cannot read the teacher runtime versions"
  [ "$TENV" = "3.13.15 2.21.0 2.5.2" ] || refuse "teacher runtime '$TENV', the card pins '3.13.15 2.21.0 2.5.2'"
  [ "$(git -C "$CLONE" rev-parse HEAD)" = "$TEACHER_COMMIT" ] || refuse "the teacher clone is not at $TEACHER_COMMIT"
  [ -z "$(git -C "$CLONE" status --porcelain)" ] || refuse "the teacher clone is not clean"
  [ "$(shasum -a 256 "$CLONE/model/pb/variables/variables.data-00000-of-00001" | cut -d' ' -f1)" = "$TEACHER_WEIGHTS_SHA256" ] || refuse "the teacher weights are not pinned"
  [ "$(shasum -a 256 "$CLONE/model/pb/saved_model.pb" | cut -d' ' -f1)" = "$TEACHER_SAVED_MODEL_SHA256" ] || refuse "the teacher saved model is not pinned"
  [ "$(shasum -a 256 "$CLONE/model/pb/variables/variables.index" | cut -d' ' -f1)" = "$TEACHER_INDEX_SHA256" ] || refuse "the teacher variables index is not pinned"
  PRE_LOG=$(env PYTHONPATH=. "$TPY" -B tests/hsp_teacher_venv_check.py "$CLONE" 2>&1) || refuse "the teacher-venv lockstep preflight failed: $PRE_LOG"
fi
# THE LOCAL PRODUCT KEEPS RUNNING: recorded before and after (outer.json), never stopped here.
PRODUCT_BEFORE=$(pgrep -f -- 'server/index\.js|scripts/startServer\.js' | sort -n | tr '\n' ' ')
pgrep -x UnrealEditor > /dev/null && refuse "Unreal Editor is running (the user keeps it closed during runs; not stopped here)"
[ $(( TERM_S + GRACE_S )) -eq "$KILL_S" ] || refuse "TERM_S + GRACE_S is not KILL_S"
# THE IDLE GATE (last precondition but one): the launch below is reached ONLY if it exits 0.
IDLE_LOG=$(env PYTHONPATH=. "$PY" -B -m scripts.GPU.alphazero.idle_gate wait 2>&1) || {
  idle_rc=$?
  printf '%s\n' "$IDLE_LOG" >&2
  refuse "the machine did not become idle (idle_gate exit $idle_rc): nothing launched"
}
# THE BACKGROUND-COMPUTE CHECK (after the idle gate): the launch below is reached ONLY if it exits 0.
BG_LOG=$(env PYTHONPATH=. "$PY" -B -m scripts.GPU.alphazero.background_compute check 2>&1) || {
  bg_rc=$?
  printf '%s\n' "$BG_LOG" >&2
  refuse "BOINC detected or the check failed (background_compute exit $bg_rc): nothing launched"
}

SUPERVISOR='
use strict; use warnings; use Fcntl; use POSIX ":sys_wait_h";
my ($pgid_file, $term, $grace, @cmd) = @ARGV;
my $pid = fork();
die "fork: $!" unless defined $pid;
if ($pid == 0) { setpgrp(0, 0); exec { $cmd[0] } @cmd; exit 127; }
setpgrp($pid, $pid);
my $pf;
sysopen($pf, $pgid_file, O_WRONLY | O_CREAT | O_EXCL) && print($pf "$pid\n") && close($pf)
  or do { kill "KILL", -$pid; waitpid($pid, 0); exit 126; };
my ($termed, $killed, $gave_up, $timed_out) = (0, 0, 0, 0);
my $stop = sub { if (!$termed) { $termed = 1; kill "TERM", -$pid; alarm $grace; }
                 elsif (!$killed) { $killed = 1; kill "KILL", -$pid; alarm $grace; } else { $gave_up = 1; } };
$SIG{ALRM} = sub { $timed_out = 1 unless $termed; $stop->(); };
$SIG{$_} = $stop for qw(INT TERM HUP);
alarm $term;
my $st;
until ($gave_up) {                     # the ceiling stays armed while the run or any of its group survives, and at
  $st = $? if !defined $st && waitpid($pid, WNOHANG) == $pid;    # most GRACE_S s after KILL
  last if defined $st && !kill(0, -$pid);
  select(undef, undef, undef, 0.1);
}
alarm 0;
exit 125 if $gave_up;
exit($killed ? 137 : 124) if $timed_out;
exit(($st & 127) ? 128 + ($st & 127) : ($st >> 8));
'

set -C                                   # create-only redirections from here on
started=true
mkdir -p "$OUT_REL"
printf '%s\n' "$IDLE_LOG" > "$OUT_REL/idle_check.txt"
printf '%s\n' "$BG_LOG" > "$OUT_REL/bg_check.txt"
start=$(date +%s)
printf '%s\n' "$PRE_LOG" > "$OUT_REL/preflight.txt"
DRIVER_ARGS=(--node "$NODE")
[ "$NEEDS_TEACHER" = 1 ] && DRIVER_ARGS+=(--teacher-python "$TPY" --clone-root "$CLONE")
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env -u MODEL_MANIFEST -u HARD_MODEL_MANIFEST -u HARD_MODE PYTHONPATH=. "$PY" -B -m "$DRIVER" "$STAGE" \
  "${DRIVER_ARGS[@]}" > "$OUT_REL/run.stdout.txt" 2> "$OUT_REL/run.stderr.txt"
inner=$?
case "$inner" in
  0) outcome=COMPLETED ;;
  4) outcome=REFUSED ;;
  2) outcome=USAGE ;;
  124|125|137) outcome=TIMEOUT ;;
  *) outcome=CRASHED ;;
esac
status=$inner
exit "$status"

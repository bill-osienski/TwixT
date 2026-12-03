#!/bin/bash
# DEEPER-NETWORK CARD, STAGE T (TIMING), ONCE -- OUTER WRAPPER (card docs/superpowers/2026-12-02-hard-deeper-network-card.md,
# revision 1, §6). Opens only HDN_TIMING_AUTHORIZED (its one-line gate-open commit in a clean launch tree, after the
# user's separate Stage T launch approval). TERM at 14390 s, KILL 10 s later (the card's 4 h ceiling). Adapted from
# docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh (no teacher, no previous stage). The driver
# (scripts.GPU.alphazero.hdn_timing run) runs in its own process group; a run the ceiling stops is VOID, with no partial
# reading and no automatic retry. The local product keeps running and is never stopped, restarted or queried.
set -u
STAGE=run
GATE=HDN_TIMING_AUTHORIZED
TERM_S=14390
KILL_S=14400
RUN_REL=docs/superpowers/evidence/hard-deeper-timing
OUT_REL=docs/superpowers/evidence/hard-deeper-timing-run
PLAN_REL=docs/superpowers/2026-12-02-hard-deeper-network-card.md
PLAN_SHA256=8add16d701fe0b05c69d6657a9c945ad5b972366841310affae97f211d4a431a
GATE_REL=scripts/GPU/alphazero/hdn_timing_authorization.py
BUILD_REL=docs/superpowers/evidence/hard-deeper-timing-build
TESTS_REL=$BUILD_REL/build_tests.txt
MODEL_DIR_REL=models/627c8d774df838a8
MANIFEST_SHA256=abf3931d920f788de146cf8dafbd213581f682a754b65df1520d42eae954071d
GRAPH_SHA256=3beaeed15a97f28c69e639b6c5ab2466f961a1aa75f232755e581d592fcb55af
DATA_SHA256=cf78b17f7e9368e5be850ded8b41d3c13921f32bf54c3fab0273cfcb8489822f
DEPLOYED_MLX="$HOME/twixt-cache/htb-mix/challenger.safetensors"
DEPLOYED_MLX_SHA256=5dafde1152bf83aff8d3c180396477eae625937619bd549ea04336f26c83d38a
TIMING_CACHE="$HOME/twixt-cache/hard-deeper/timing"
DRIVER=scripts.GPU.alphazero.hdn_timing
GRACE_S=10
BUILD_FILES="scripts/GPU/alphazero/hdn_timing.py scripts/GPU/alphazero/hdn_timing_authorization.py tests/hdd/hdn_timing.mjs tests/hdd/test_hdn_timing.mjs tests/test_hdn_timing.py $BUILD_REL/boards.json $BUILD_REL/schedule.json $BUILD_REL/pins.json"
W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1

cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0; PRODUCT_BEFORE=""
RECORD_KIND=hard-deeper-timing-run/1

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
[ "$(shasum -a 256 "$PLAN_REL" | cut -d' ' -f1)" = "$PLAN_SHA256" ] || refuse "$PLAN_REL is not revision 1 (sha256 $PLAN_SHA256)"
# THE BUILD AND ITS TEST RECORD are committed (the tree being clean, unchanged).
for f in $BUILD_FILES "$TESTS_REL"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
grep -q "pytest exit 0" "$TESTS_REL" || refuse "pytest did not exit 0 in $TESTS_REL"
grep -q "node exit 0" "$TESTS_REL" || refuse "node --test did not exit 0 in $TESTS_REL"
# THE DEPLOYED HARD: the ONNX pair pinned; the MLX state the timing graphs are built from, pinned; no earlier cache.
[ -d node_modules ] && [ ! -L node_modules ] || refuse "node_modules is not a real directory in this tree"
git ls-files --error-unmatch "$MODEL_DIR_REL/manifest.json" "$MODEL_DIR_REL/model.onnx" "$MODEL_DIR_REL/model.onnx.data" > /dev/null 2>&1 || refuse "the Hard model files are not committed"
[ "$(shasum -a 256 "$MODEL_DIR_REL/manifest.json" | cut -d' ' -f1)" = "$MANIFEST_SHA256" ] || refuse "the Hard manifest is not pinned"
[ "$(shasum -a 256 "$MODEL_DIR_REL/model.onnx" | cut -d' ' -f1)" = "$GRAPH_SHA256" ] || refuse "model.onnx is not pinned"
[ "$(shasum -a 256 "$MODEL_DIR_REL/model.onnx.data" | cut -d' ' -f1)" = "$DATA_SHA256" ] || refuse "model.onnx.data is not pinned"
[ -f "$DEPLOYED_MLX" ] && [ "$(shasum -a 256 "$DEPLOYED_MLX" | cut -d' ' -f1)" = "$DEPLOYED_MLX_SHA256" ] || refuse "the deployed MLX state is not pinned"
[ -e "$TIMING_CACHE" ] && refuse "$TIMING_CACHE exists (one-shot)"
ORT_PKG=$("$NODE" -e 'console.log(require("module").createRequire(process.argv[1]).resolve("onnxruntime-node/package.json"))' "$W/server/inference.js") || refuse "cannot resolve onnxruntime-node"
[ "$ORT_PKG" = "$W/node_modules/onnxruntime-node/package.json" ] || refuse "onnxruntime-node resolves outside this tree: $ORT_PKG"
ORT_V=$("$NODE" -e 'console.log(require(process.argv[1]).version)' "$ORT_PKG") || refuse "cannot read the onnxruntime-node version"
[ "$ORT_V" = "1.23.2" ] || refuse "onnxruntime-node $ORT_V, the card pins 1.23.2"
"$NODE" --test server/test_ort_shutdown.js > /dev/null 2>&1 || refuse "the ONNX Runtime shutdown test fails (ledger entry 64)"
PRE_LOG=""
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
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env -u MODEL_MANIFEST -u HARD_MODEL_MANIFEST -u HARD_MODE MLX_ENABLE_TF32=0 PYTHONPATH=. "$PY" -B -m "$DRIVER" "$STAGE" \
  --node "$NODE" > "$OUT_REL/run.stdout.txt" 2> "$OUT_REL/run.stderr.txt"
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

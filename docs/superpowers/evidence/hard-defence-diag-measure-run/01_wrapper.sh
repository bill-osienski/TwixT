#!/bin/bash
# HARD DEFENCE DIAGNOSTIC, MEASUREMENT RUN: 194 POSITIONS (M1 + 8 SHIPPED SEARCHES), M4 (COUNTERFACTUAL) ON THE 192
# STRATUM FIXTURES, 10 DETERMINISM REPEATS -- OUTER WRAPPER (card docs/superpowers/2026-11-25-hard-defence-
# diagnostic-card.md, revision 4, items 15-24; §5, §7). The deployed Hard 627c8d774df838a8 as shipped, in a separate
# Node process from this launch tree; no game, no teacher, no port. The local product keeps running and is never
# stopped here. CEILING FIXED IN THE CARD (§7): TERM at 14390 s, KILL 10 s later, 14400 s (4 h) in all, never
# raised. Launch only if the committed smoke timing.json re-derives byte-equal and says LAUNCH_OK. Idle waiting
# (idle_gate) is not part of the ceiling. A run the ceiling stops is VOID, with no partial reading and no automatic
# retry. BUILT ONLY: launching it needs the user's approval.
# DERIVED by tests/hdd_measure_wrapper_spec.py from docs/superpowers/evidence/hard-teacher-bench-match-run/01_wrapper.sh (its text from `set -u` on), with exact-once
# substitutions only: the paths, the card and its revision-4 sha256, the gate (a line of tests/hdd/hard_defence_diag_authorization.mjs), the driver
# (tests/hdd/hdd_measure.mjs), the frozen analyser and its sha256 pinned HERE, the record kind, the ceiling, the committed smoke evidence and its timing; the teacher
# removed; and the local-product refusal REPLACED by a record of the product's processes (card §5: it keeps
# running). Everything else is the benchmark's, unchanged: the idle gate, the BOINC check, the Unreal refusal, the
# one-line gate-open commit, the ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node pin, the perl
# process-group supervisor, outer.json, and gate restoration.
set -u
OUT_REL=docs/superpowers/evidence/hard-defence-diag-measure-run
RUN_REL=docs/superpowers/evidence/hard-defence-diag-measure
PLAN_REL=docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md
PLAN_SHA256=28a5c48f06b27e44db02ada71880ff7f79af094f4868d85519c206e3ea9c2d4a
ANALYSER=scripts/GPU/alphazero/hdd_analyse.py
ANALYSER_SHA256=21cf14bd72dd72ef850cc2f88cda5f3639af13076e5f300e5fef9b6206db1f50
GATE_REL=tests/hdd/hard_defence_diag_authorization.mjs
GATE=HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED
DRIVER=tests/hdd/hdd_measure.mjs
STAGE=run
TERM_S=14390
KILL_S=14400
GRACE_S=10

W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0; PRODUCT_BEFORE=""
RECORD_KIND=hard-defence-diag-measure-run/1

restore() {
  /usr/bin/sed -i '' "s/^export const ${GATE} = true;\$/export const ${GATE} = false;/" "$GATE_REL"
}

finish() {
  trap - EXIT INT TERM HUP
  restore
  restored=false
  REF=$PRE    # the pre-open commit; if it predates the gate file (no launch tree: the run was refused), HEAD instead
  [ -n "$PRE" ] && ! git cat-file -e "$PRE:$GATE_REL" 2>/dev/null && REF=HEAD
  if grep -qx "export const ${GATE} = false;" "$GATE_REL" && { [ -z "$REF" ] || git diff --quiet "$REF" -- "$GATE_REL"; }; then
    restored=true
  fi
  survivors=$( pgrep -f -- "${DRIVER} run ${STAGE}" | sort -un | tr '\n' ' ')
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
  "$(printf -- '-export const %s = false;\n+export const %s = true;' "$GATE" "$GATE")" ] || refuse "HEAD is not the one-line opening of $GATE"
grep -qx "export const ${GATE} = true;" "$GATE_REL" || refuse "$GATE is not open"
for f in idle_check.txt bg_check.txt pgid.txt run.stdout.txt run.stderr.txt outer.json; do
  [ -e "$OUT_REL/$f" ] && refuse "$OUT_REL/$f exists (one-shot)"
done
[ -e "$RUN_REL" ] && refuse "$RUN_REL exists (one-shot)"
[ -x "$PY" ] || refuse "$PY is not executable"
[ -d node_modules ] && [ ! -L node_modules ] || refuse "node_modules is not a real directory in this tree"
git ls-files --error-unmatch "$PLAN_REL" > /dev/null 2>&1 || refuse "$PLAN_REL is not committed"
[ "$(shasum -a 256 "$PLAN_REL" | cut -d' ' -f1)" = "$PLAN_SHA256" ] || refuse "$PLAN_REL is not revision 4 (sha256 $PLAN_SHA256)"
[ "$(shasum -a 256 "$ANALYSER" | cut -d' ' -f1)" = "$ANALYSER_SHA256" ] || refuse "$ANALYSER is not the frozen analyser (sha256 $ANALYSER_SHA256)"
"$NODE" --test server/test_ort_shutdown.js > /dev/null 2>&1 || refuse "the ONNX Runtime shutdown test fails (ledger entry 64)"
# THE PINNED RUNTIME (card revision 4 item 15), checked from package metadata before anything loads a model.
ORT_V=$("$NODE" -e 'console.log(require("module").createRequire(process.argv[1])("onnxruntime-node/package.json").version)' "$W/server/inference.js") || refuse "cannot read the onnxruntime-node version"
[ "$ORT_V" = "1.23.2" ] || refuse "onnxruntime-node $ORT_V, the card pins 1.23.2"
# THE SMOKE EVIDENCE must be committed (and, the tree being clean, unchanged and complete).
for f in docs/superpowers/evidence/hard-defence-diag-measure-smoke/record.json docs/superpowers/evidence/hard-defence-diag-measure-smoke/progress.jsonl \
         docs/superpowers/evidence/hard-defence-diag-measure-smoke-run/outer.json docs/superpowers/evidence/hard-defence-diag-measure-smoke-run/pgid.txt; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
[ -z "$(git ls-files -- docs/superpowers/evidence/hard-defence-diag-measure-smoke/rows.jsonl)" ] || refuse "the smoke committed measurement rows (it is timing only)"
# THE LAUNCH ESTIMATE, from the committed smoke timing, re-derived from the smoke's record by the driver (card revision 4 item 22).
TIMING_REL=docs/superpowers/evidence/hard-defence-diag-measure-smoke/timing.json
git ls-files --error-unmatch "$TIMING_REL" > /dev/null 2>&1 || refuse "$TIMING_REL is not committed"
RECOMPUTED=$("$NODE" "$DRIVER" timing) || refuse "the smoke's timing does not re-derive"
[ "$RECOMPUTED" = "$(cat "$TIMING_REL")" ] || refuse "$TIMING_REL is not what the driver derives from the smoke"
"$NODE" -e 'const t = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")); process.exit(t.verdict === "LAUNCH_OK" && t.run_cap_s === 14400 ? 0 : 1);' "$TIMING_REL" || refuse "$TIMING_REL is not LAUNCH_OK at the fixed 14400 s cap"
# THE LOCAL PRODUCT KEEPS RUNNING (card §5; revision 4 item 23): it is not a refusal and is never stopped here; its
# processes are recorded before the launch and after it (outer.json).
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
printf '%s\n' "$IDLE_LOG" > "$OUT_REL/idle_check.txt"
printf '%s\n' "$BG_LOG" > "$OUT_REL/bg_check.txt"
start=$(date +%s)
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env -u MODEL_MANIFEST -u HARD_MODEL_MANIFEST -u HARD_MODE "$NODE" "$DRIVER" run "$STAGE" --kill-s "$KILL_S" \
  > "$OUT_REL/run.stdout.txt" 2> "$OUT_REL/run.stderr.txt"
inner=$?
case "$inner" in
  0) outcome=COMPLETED ;;
  3) outcome=VOID ;;
  4) outcome=REFUSED ;;
  2) outcome=USAGE ;;
  124|125|137) outcome=TIMEOUT ;;
  *) outcome=CRASHED ;;
esac
status=$inner
exit "$status"

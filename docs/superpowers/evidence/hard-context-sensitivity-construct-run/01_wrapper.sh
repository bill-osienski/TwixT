#!/bin/bash
# HARD CONTEXT-SENSITIVITY PROBE, CONSTRUCTION AND FREEZE: MODEL-FREE, ON THE FRESH SAMPLE NAMESPACE -- OUTER WRAPPER
# (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1, §2 and §7 step 4).
# No network, no teacher, no Hard, no port. The local product keeps running and is never stopped here. The driver
# freezes exactly 200 / 16 / 16 items or nothing: its 30-minute cap (1,800 s) binds the JS checks too (each batch's
# timeout is the remaining budget; no batch starts once it is spent; a batch ending late sets the cap) and is checked
# again before the freeze, so a run that reaches it is STOP_CAP and freezes nothing. The ceiling below is a safety net
# only: TERM at 1,890 s, KILL 10 s later. A run the ceiling stops is VOID, with no partial reading and no automatic
# retry. Construction runs only after the committed FEASIBLE record (pinned below) from a cleanly completed
# feasibility wrapper (outer.json committed: COMPLETED, exit 0/0, gate restored, no survivors, record by the script).
# Adapted from docs/superpowers/evidence/hard-context-sensitivity-feasibility-run/01_wrapper.sh (the same idle gate,
# BOINC check, Unreal refusal, one-line gate-open commit, product kept running and recorded, perl process-group
# supervisor, outer.json and gate restoration); one process; node is required for the product's JS check.
set -u
OUT_REL=docs/superpowers/evidence/hard-context-sensitivity-construct-run
RUN_REL=docs/superpowers/evidence/hard-context-sensitivity-sample
FEAS_REL=docs/superpowers/evidence/hard-context-sensitivity-feasibility
FEAS_RUN_REL=docs/superpowers/evidence/hard-context-sensitivity-feasibility-run
FEAS_RECORD_SHA256=b85d2edc4131aca22746e73d8acc945d3b3ac4d9b768702f23557dfbf71f1f16
FEAS_OUTER_SHA256=522bd8eaf2bb1aedc737389857efd3e7158cec822858447f040e12340fb6756a
TESTS_REL=docs/superpowers/evidence/hard-context-sensitivity-build-tests/build_tests_construct.txt
PLAN_REL=docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md
PLAN_SHA256=d3450891a710107313650978df7b8b71d40bfbbac9c025520828a7567c78098a
GATE_REL=scripts/GPU/alphazero/hcs_authorization.py
GATE=HCS_CONSTRUCT_AUTHORIZED
DRIVER=scripts.GPU.alphazero.hcs_probe
STAGE=construct
TERM_S=1890
KILL_S=1900
GRACE_S=10

W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0; PRODUCT_BEFORE=""
RECORD_KIND=hard-context-sensitivity-sample-run/1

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
for f in idle_check.txt bg_check.txt pgid.txt run.stdout.txt run.stderr.txt outer.json; do
  [ -e "$OUT_REL/$f" ] && refuse "$OUT_REL/$f exists (one-shot)"
done
[ -e "$RUN_REL" ] && refuse "$RUN_REL exists (one-shot)"
[ -x "$PY" ] || refuse "$PY is not executable"
git ls-files --error-unmatch "$PLAN_REL" > /dev/null 2>&1 || refuse "$PLAN_REL is not committed"
[ "$(shasum -a 256 "$PLAN_REL" | cut -d' ' -f1)" = "$PLAN_SHA256" ] || refuse "$PLAN_REL is not revision 1 (sha256 $PLAN_SHA256)"
# THE BUILD, THE SCORING CODE, THE ANALYSER AND THE TEST RECORD must be committed (the tree being clean, unchanged).
for f in scripts/GPU/alphazero/hcs_probe.py scripts/GPU/alphazero/hpc_pairs.py scripts/GPU/alphazero/hcs_teacher.py \
         scripts/GPU/alphazero/hcs_analyse.py tests/hdd/hcs_check.mjs tests/hdd/hcs_hard_score.mjs \
         tests/hdd/hpc_verify.mjs tests/hdd/hdd_verify.mjs tests/test_hcs_probe.py tests/hdd/test_hcs.mjs "$TESTS_REL"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
# The test record for the construction build (ledger entry 101); the earlier records are kept unchanged.
grep -q " passed" "$TESTS_REL" || refuse "the build tests are not recorded as passed"
grep -q "pytest exit 0" "$TESTS_REL" || refuse "pytest did not exit 0"
grep -q "node exit 0" "$TESTS_REL" || refuse "node --test did not exit 0"
# THE FEASIBILITY RESULT (card §3): the committed FEASIBLE record and the wrapper's clean completion, both pinned.
for f in "$FEAS_REL/record.json" "$FEAS_REL/pilot_items.json" "$FEAS_RUN_REL/outer.json"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
[ "$(shasum -a 256 "$FEAS_REL/record.json" | cut -d' ' -f1)" = "$FEAS_RECORD_SHA256" ] || refuse "the feasibility record is not the committed one ($FEAS_RECORD_SHA256)"
[ "$(shasum -a 256 "$FEAS_RUN_REL/outer.json" | cut -d' ' -f1)" = "$FEAS_OUTER_SHA256" ] || refuse "the feasibility outer.json is not the committed one ($FEAS_OUTER_SHA256)"
grep -q '"verdict": "FEASIBLE"' "$FEAS_REL/record.json" || refuse "the feasibility verdict is not FEASIBLE"
for kv in '"inner_exit": 0,' '"outcome": "COMPLETED"' '"outer_exit": 0,' '"gate_restored": true' '"survivors": ""' '"record_by": "script"'; do
  grep -qF -- "$kv" "$FEAS_RUN_REL/outer.json" || refuse "the feasibility wrapper did not complete cleanly (no $kv)"
done
# THE LOCAL PRODUCT KEEPS RUNNING (card revision 1): it is not a refusal and is never stopped here; its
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
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env PYTHONPATH=. "$PY" -B -m "$DRIVER" "$STAGE" \
  > "$OUT_REL/run.stdout.txt" 2> "$OUT_REL/run.stderr.txt"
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

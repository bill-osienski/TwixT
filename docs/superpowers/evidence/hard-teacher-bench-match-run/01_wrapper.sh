#!/bin/bash
# HARD-VS-TEACHER BENCHMARK, MATCH: 300 OPENINGS x 2 VERSIONS x 2 COLOURS (1,200 SCORED GAMES) -- OUTER WRAPPER
# (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3, frozen, §5-§9). The new Hard
# 627c8d774df838a8 and the previous Hard 78c16a31c3dba37f, each as shipped, against entry 65's pinned twixtbot
# teacher, under our rules and the product's game-end rule. CEILING FIXED IN THE CARD (§8): TERM at 86390 s, KILL
# 10 s later, 86400 s (24 h) in all, never raised. Launch only if the committed smoke timing.json re-derives
# byte-equal with the frozen analyser and says LAUNCH_OK. Idle waiting (idle_gate) is not part of the ceiling. A
# run the ceiling stops is VOID, with no partial score and no automatic retry. BUILT ONLY: launching it needs the
# user's launch review and approval.
# DERIVED by tests/hard_teacher_bench_wrapper_spec.py from docs/superpowers/evidence/htb-teacher-bench-match-run/01_wrapper.sh (its text from `set -u` on), with exact-once
# substitutions only: the paths, the card and its frozen sha256, the gate (a line of tests/htb_integration/hard_teacher_bench_authorization.mjs),
# the driver (hard_teacher_bench.mjs) and the teacher module (hard_bench_teacher), the frozen analyser and its
# sha256 pinned HERE, the record kind, the ceiling, the committed smoke evidence and its timing, and ONE ADDITION: the refusal while the local
# product runs (card §8). Everything else is entry 65's, unchanged: the idle gate, the BOINC check, the Unreal
# refusal, the one-line gate-open commit, the ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node
# and teacher runtime pins, the perl process-group supervisor, outer.json, and gate restoration.
set -u
OUT_REL=docs/superpowers/evidence/hard-teacher-bench-match-run
RUN_REL=docs/superpowers/evidence/hard-teacher-bench-match
PLAN_REL=docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md
PLAN_SHA256=2c809eb4cf6ae375a1f0626cf77f8ce0188aff434bb62e71d5669eb98df777f6
ANALYSER=tests/htb_integration/hard_teacher_bench_analyse.mjs
ANALYSER_SHA256=a37ff2d6ed9d22310b1d8c2432e67bc2d8855d8af2ed1e3fc5ba5dc837a36d27
TEACHER_MOD=hard_bench_teacher
GATE_REL=tests/htb_integration/hard_teacher_bench_authorization.mjs
GATE=HARD_BENCH_MATCH_AUTHORIZED
DRIVER=tests/htb_integration/hard_teacher_bench.mjs
STAGE=match
TERM_S=86390
KILL_S=86400
GRACE_S=10

W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0
RECORD_KIND=hard-teacher-bench-record/1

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
  survivors=$( { pgrep -f -- "${DRIVER} run ${STAGE}"; pgrep -f -- "$TEACHER_MOD"; } | sort -un | tr '\n' ' ')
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
    printf '{"inner_exit": %s, "outcome": "%s", "outer_exit": %d, "gate_restored": %s, "survivors": "%s", "record_by": "%s", "wall_seconds": %d, "term_s": %d, "grace_s": %d, "tree": "%s", "head": "%s", "pre_open": "%s", "python": "%s", "node": "%s"}\n' \
      "${inner:-null}" "$outcome" "$final" "$restored" "$survivors" "$record_by" "$(( $(date +%s) - start ))" "$TERM_S" "$GRACE_S" \
      "$W" "$HEAD_C" "$PRE" "$PY" "$NODE" > "$OUT_REL/outer.json" || final=5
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
TPY="$HOME/twixt-cache/htb-teacher/teacher-venv/bin/python"
CLONE="$HOME/twixt-cache/htb-teacher/twixtbot-ui"
[ -x "$TPY" ] || refuse "$TPY (the teacher venv) is not executable"
[ -d "$CLONE" ] || refuse "$CLONE (the pinned teacher clone) is missing"
git ls-files --error-unmatch "$PLAN_REL" > /dev/null 2>&1 || refuse "$PLAN_REL is not committed"
[ "$(shasum -a 256 "$PLAN_REL" | cut -d' ' -f1)" = "$PLAN_SHA256" ] || refuse "$PLAN_REL is not the frozen revision 3 (sha256 $PLAN_SHA256)"
[ "$(shasum -a 256 "$ANALYSER" | cut -d' ' -f1)" = "$ANALYSER_SHA256" ] || refuse "$ANALYSER is not the frozen analyser (sha256 $ANALYSER_SHA256)"
"$NODE" --test server/test_ort_shutdown.js > /dev/null 2>&1 || refuse "the ONNX Runtime shutdown test fails (ledger entry 64)"
# THE PINNED RUNTIMES (card §4), checked from package metadata before anything loads a model.
ORT_V=$("$NODE" -e 'console.log(require("module").createRequire(process.argv[1])("onnxruntime-node/package.json").version)' "$W/server/inference.js") || refuse "cannot read the onnxruntime-node version"
[ "$ORT_V" = "1.23.2" ] || refuse "onnxruntime-node $ORT_V, the card pins 1.23.2"
TENV=$("$TPY" -I -c 'import sys; from importlib import metadata as m; print(".".join(map(str, sys.version_info[:3])), m.version("tensorflow"), m.version("numpy"))') || refuse "cannot read the teacher runtime versions"
[ "$TENV" = "3.13.15 2.21.0 2.5.2" ] || refuse "teacher runtime '$TENV', the card pins '3.13.15 2.21.0 2.5.2'"
# THE SMOKE EVIDENCE must be committed (and, the tree being clean, unchanged and complete).
for f in docs/superpowers/evidence/hard-teacher-bench-smoke/record.json docs/superpowers/evidence/hard-teacher-bench-smoke/progress.jsonl \
         docs/superpowers/evidence/hard-teacher-bench-smoke-run/outer.json docs/superpowers/evidence/hard-teacher-bench-smoke-run/pgid.txt; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
[ "$(git ls-files -- docs/superpowers/evidence/hard-teacher-bench-smoke/games | wc -l | tr -d ' ')" = 4 ] || refuse "the 4 smoke games are not committed"
# THE LAUNCH ESTIMATE, from the committed smoke timing, re-derived from the smoke's evidence by the frozen analyser.
TIMING_REL=docs/superpowers/evidence/hard-teacher-bench-smoke/timing.json
git ls-files --error-unmatch "$TIMING_REL" > /dev/null 2>&1 || refuse "$TIMING_REL is not committed"
RECOMPUTED=$("$NODE" "$ANALYSER" timing) || refuse "the smoke does not admit, or its timing does not re-derive"
[ "$RECOMPUTED" = "$(cat "$TIMING_REL")" ] || refuse "$TIMING_REL is not what the analyser derives from the smoke"
"$NODE" -e 'const t = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8")); process.exit(t.verdict === "LAUNCH_OK" && t.match_cap_s === 86400 ? 0 : 1);' "$TIMING_REL" || refuse "$TIMING_REL is not LAUNCH_OK at the fixed 86400 s cap"
# THE LOCAL PRODUCT must not be running (card §8): it is checked, never stopped here; stopping it is the user's call.
lsof -nP -iTCP:3001 -iTCP:5500 -sTCP:LISTEN > /dev/null 2>&1 && refuse "the local product is listening on 3001 or 5500 (stopping it is the user's call, not done here)"
pgrep -f -- 'server/index\.js|scripts/startServer\.js' > /dev/null && refuse "a local product process is running (server/index.js or scripts/startServer.js; not stopped here)"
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
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env -u MODEL_MANIFEST -u HARD_MODEL_MANIFEST -u HARD_MODE "$NODE" "$DRIVER" run "$STAGE" --teacher-python "$TPY" --clone-root "$CLONE" --kill-s "$KILL_S" \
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

#!/bin/bash
# HARD CONTEXT-SENSITIVITY PROBE, SCORING, ONCE -- OUTER WRAPPER (card
# docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1, §2.5, §4, §7 step 5).
# The frozen driver (hcs_probe.run_score, unchanged since the freeze) runs three separate processes in order: the
# teacher LOCKSTEP for every frozen item with twixtbot's rules and NO network loaded; the ADMISSION (any control failing
# lockstep, or more than 4 distant drops: VOID and no network is loaded); then Hard 627c8d774df838a8 read-only in a
# separate Node process (onnxruntime-node 1.23.2 resolved from THIS tree), then the pinned teacher network once
# (the narrow #52/#195 exception, this run only) in the pinned teacher venv; then the frozen analyser. At most 232 items
# x 2 positions x 2 orientations = 928 evaluations per network. The local product keeps running and is never stopped,
# restarted or queried here. Ceiling: TERM at 890 s, KILL 10 s later (the card's 15-minute cap). A run the ceiling stops
# is VOID, with no partial reading and no automatic retry.
# Before the launch it verifies: the committed construction record and items (pinned), the construction wrapper's
# clean completion (pinned outer.json), all 11 scoring-code and analyser files against the record's sha256, Hard's
# manifest and both file digests, the teacher venv's runtime versions, the clone's commit, cleanliness and three model
# digests, node_modules as a real directory with ORT 1.23.2 resolving inside this tree, the ORT shutdown check, and the
# model-free teacher-venv lockstep preflight (tests/hcs_teacher_venv_check.py: test-namespace items, tripwires on the
# network constructor).
# Adapted from docs/superpowers/evidence/hard-context-sensitivity-construct-run/01_wrapper.sh.
set -u
OUT_REL=docs/superpowers/evidence/hard-context-sensitivity-score-run
RUN_REL=docs/superpowers/evidence/hard-context-sensitivity-score
SAMPLE_REL=docs/superpowers/evidence/hard-context-sensitivity-sample
CONSTRUCT_RUN_REL=docs/superpowers/evidence/hard-context-sensitivity-construct-run
SAMPLE_RECORD_SHA256=0d6dbfdb00f2dcc5c90761dd5ad27e79d76913075e2c6ce196fb7f1a172930ab
ITEMS_SHA256=7ce64cd8f47e3952edb29668eafff0c3a9767571365864124900af8896cb4c37
CONSTRUCT_OUTER_SHA256=024d773e2bc82cdf1f4ddba707d26450f67ae06f76d1c434e66e2bc5812e9f79
MODEL_DIR_REL=models/627c8d774df838a8
MANIFEST_SHA256=abf3931d920f788de146cf8dafbd213581f682a754b65df1520d42eae954071d
GRAPH_SHA256=3beaeed15a97f28c69e639b6c5ab2466f961a1aa75f232755e581d592fcb55af
DATA_SHA256=cf78b17f7e9368e5be850ded8b41d3c13921f32bf54c3fab0273cfcb8489822f
TEACHER_COMMIT=83749f230a0bae1766b46a05bfde0ed87f0a9a0a
TEACHER_WEIGHTS_SHA256=1958f8476e9d56cbb87fa570db88f9cc9d389b30e20571fd66e8e779a4cefbab
TEACHER_SAVED_MODEL_SHA256=e0c2b882bc97c4661ac92af47ae5ef78443e57b42d0cb7c9c3a8cb7e8d01993b
TEACHER_INDEX_SHA256=1d4073c4da30e515a984faef2c3cc9c8b8ba402353a01933c8bb80e1f279f8cd
TESTS_REL=docs/superpowers/evidence/hard-context-sensitivity-build-tests/build_tests_score.txt
PLAN_REL=docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md
PLAN_SHA256=d3450891a710107313650978df7b8b71d40bfbbac9c025520828a7567c78098a
GATE_REL=scripts/GPU/alphazero/hcs_authorization.py
GATE=HCS_SCORE_AUTHORIZED
DRIVER=scripts.GPU.alphazero.hcs_probe
STAGE=score
TERM_S=890
KILL_S=900
GRACE_S=10

W=$(cd "$(dirname "$0")/../../../.." && pwd -P) || exit 1
cd "$W" || exit 1
status=1; inner=""; outcome="NOT_STARTED"; started=false; PRE=""; HEAD_C=""; PY=""; NODE=""; start=0; PRODUCT_BEFORE=""
TPY=""; CLONE=""
RECORD_KIND=hard-context-sensitivity-score-run/1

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
# THE BUILD AND ITS TEST RECORD must be committed (the tree being clean, unchanged).
for f in tests/hcs_teacher_venv_check.py tests/test_hcs_probe.py tests/hdd/test_hcs.mjs "$TESTS_REL"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
grep -q " passed" "$TESTS_REL" || refuse "the build tests are not recorded as passed"
grep -q "pytest exit 0" "$TESTS_REL" || refuse "pytest did not exit 0"
grep -q "node exit 0" "$TESTS_REL" || refuse "node --test did not exit 0"
grep -q "teacher-venv preflight exit 0" "$TESTS_REL" || refuse "the teacher-venv preflight did not exit 0"
# THE FROZEN SAMPLE (card §2.5): the committed construction record and items, both pinned, and a clean construction.
for f in "$SAMPLE_REL/record.json" "$SAMPLE_REL/items.json" "$CONSTRUCT_RUN_REL/outer.json"; do
  git ls-files --error-unmatch "$f" > /dev/null 2>&1 || refuse "$f is not committed"
done
[ "$(shasum -a 256 "$SAMPLE_REL/record.json" | cut -d' ' -f1)" = "$SAMPLE_RECORD_SHA256" ] || refuse "the construction record is not the committed one ($SAMPLE_RECORD_SHA256)"
[ "$(shasum -a 256 "$SAMPLE_REL/items.json" | cut -d' ' -f1)" = "$ITEMS_SHA256" ] || refuse "items.json is not the frozen sample ($ITEMS_SHA256)"
[ "$(shasum -a 256 "$CONSTRUCT_RUN_REL/outer.json" | cut -d' ' -f1)" = "$CONSTRUCT_OUTER_SHA256" ] || refuse "the construction outer.json is not the committed one ($CONSTRUCT_OUTER_SHA256)"
for kv in '"inner_exit": 0,' '"outcome": "COMPLETED"' '"outer_exit": 0,' '"gate_restored": true' '"survivors": ""' '"record_by": "script"'; do
  grep -qF -- "$kv" "$CONSTRUCT_RUN_REL/outer.json" || refuse "the construction wrapper did not complete cleanly (no $kv)"
done
# THE FROZEN SCORING CODE AND ANALYSER: every one of the record's files at its recorded sha256, and exactly 11; the
# record says FROZEN with exactly 200 / 16 / 16 items and the items hash above (232 items: at most 928 evaluations).
CODE_LOG=$("$PY" -I - "$SAMPLE_REL/record.json" "$SAMPLE_REL/items.json" "$ITEMS_SHA256" <<'PYEOF' 2>&1
import collections, hashlib, json, sys
rec = json.load(open(sys.argv[1]))
assert rec["status"] == "FROZEN" and rec["items_sha256"] == sys.argv[3], "not the frozen record"
assert rec["counts"] == {"distant": 200, "same": 16, "local": 16}, rec["counts"]
items = json.load(open(sys.argv[2]))["items"]
assert dict(collections.Counter(i["stream"] for i in items)) == {"distant": 200, "same": 16, "local": 16}
assert 2 * 2 * len(items) == 928, len(items)
code = rec["scoring_code_sha256"]
assert len(code) == 11, len(code)
bad = [rel for rel, h in code.items() if hashlib.sha256(open(rel, "rb").read()).hexdigest() != h]
assert not bad, f"changed since the freeze: {bad}"
print(f"frozen sample and {len(code)} scoring-code and analyser files verified")
PYEOF
) || refuse "the frozen sample or scoring code does not verify: $CODE_LOG"
# HARD (card §1): the manifest and both model files pinned; onnxruntime-node 1.23.2 resolved inside THIS tree.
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
# THE TEACHER (card §1): the pinned venv's versions, and the clone's commit, cleanliness and three model digests.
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
# THE MODEL-FREE TEACHER-VENV PREFLIGHT: the frozen lockstep path on test-namespace items, network constructor tripwired.
PRE_LOG=$(env PYTHONPATH=. "$TPY" -B tests/hcs_teacher_venv_check.py "$CLONE" 2>&1) || refuse "the teacher-venv lockstep preflight failed: $PRE_LOG"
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
printf '%s\n%s\n' "$CODE_LOG" "$PRE_LOG" > "$OUT_REL/preflight.txt"
/usr/bin/perl -e "$SUPERVISOR" "$OUT_REL/pgid.txt" "$TERM_S" "$GRACE_S" env -u MODEL_MANIFEST -u HARD_MODEL_MANIFEST -u HARD_MODE PYTHONPATH=. "$PY" -B -m "$DRIVER" "$STAGE" \
  --teacher-python "$TPY" --clone-root "$CLONE" --model-dir "$W/$MODEL_DIR_REL" --node "$NODE" \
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

"""The Hard defence diagnostic's two measurement wrappers, DERIVED from the Hard-vs-teacher benchmark's reviewed smoke
and match wrappers (themselves derived from entry 65's).

Card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 4, items 21-23 (§5, §7, §10). Each wrapper
is its benchmark parent's text from the `set -u` line on, with literal substitutions that must each match exactly
once, under a header written here. The card's revision-4 sha256 and the frozen analyser's sha256 are pinned HERE at
derivation time. Removed: the teacher (its venv, clone, runtime check, process pattern and launch arguments).
Changed: the local product is NOT a refusal; it keeps running (card §5) and is recorded before the launch and after it
(outer.json product_before / product_after), never stopped. Run once to write them (create-only);
tests/test_hdd_measure_wrappers.py re-derives both and compares bytes.

    .venv/bin/python -m tests.hdd_measure_wrapper_spec
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV = "docs/superpowers/evidence"
CARD = "docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md"
CARD_SHA256 = "28a5c48f06b27e44db02ada71880ff7f79af094f4868d85519c206e3ea9c2d4a"
ANALYSER = "scripts/GPU/alphazero/hdd_analyse.py"
GATE_FILE = "tests/hdd/hard_defence_diag_authorization.mjs"
DRIVER = "tests/hdd/hdd_measure.mjs"
PRODUCT_PATTERN = "'server/index\\.js|scripts/startServer\\.js'"

#: stage -> (benchmark parent stage, this card's run dir, benchmark gate, this gate, parent TERM/KILL, this TERM/KILL)
STAGES = {
    "smoke": ("smoke", "hard-defence-diag-measure-smoke", "HARD_BENCH_SMOKE_AUTHORIZED",
              "HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED", (3590, 3600), (3590, 3600)),
    "run": ("match", "hard-defence-diag-measure", "HARD_BENCH_MATCH_AUTHORIZED",
            "HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED", (86390, 86400), (14390, 14400)),
}

HEADERS = {
    "smoke": (
        "# HARD DEFENCE DIAGNOSTIC, MEASUREMENT SMOKE: 10 STRATUM FIXTURES x (M1 + 8 SHIPPED + 8 M4 SEARCHES), TIMING ONLY\n"
        "# -- OUTER WRAPPER (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 4, items 15-23; §5,\n"
        "# §7). The deployed Hard 627c8d774df838a8 as shipped, in a separate Node process from this launch tree; no game, no\n"
        "# teacher, no port. The local product keeps running and is never stopped here. CEILING FIXED IN THE CARD (item 21):\n"
        "# TERM at 3590 s, KILL 10 s later, 3600 s in all. Only timing is written: no move, round, visit count, logit, prior,\n"
        "# q or choice. Idle waiting (idle_gate) is not part of the ceiling. A run the ceiling stops is VOID, with no\n"
        "# automatic retry. BUILT ONLY: launching it needs the user's approval.\n"),
    "run": (
        "# HARD DEFENCE DIAGNOSTIC, MEASUREMENT RUN: 194 POSITIONS (M1 + 8 SHIPPED SEARCHES), M4 (COUNTERFACTUAL) ON THE 192\n"
        "# STRATUM FIXTURES, 10 DETERMINISM REPEATS -- OUTER WRAPPER (card docs/superpowers/2026-11-25-hard-defence-\n"
        "# diagnostic-card.md, revision 4, items 15-24; §5, §7). The deployed Hard 627c8d774df838a8 as shipped, in a separate\n"
        "# Node process from this launch tree; no game, no teacher, no port. The local product keeps running and is never\n"
        "# stopped here. CEILING FIXED IN THE CARD (§7): TERM at 14390 s, KILL 10 s later, 14400 s (4 h) in all, never\n"
        "# raised. Launch only if the committed smoke timing.json re-derives byte-equal and says LAUNCH_OK. Idle waiting\n"
        "# (idle_gate) is not part of the ceiling. A run the ceiling stops is VOID, with no partial reading and no automatic\n"
        "# retry. BUILT ONLY: launching it needs the user's approval.\n"),
}
DERIVED_NOTE = (
    "# DERIVED by tests/hdd_measure_wrapper_spec.py from {parent} (its text from `set -u` on), with exact-once\n"
    "# substitutions only: the paths, the card and its revision-4 sha256, the gate (a line of {gate_file}), the driver\n"
    "# ({driver}), the frozen analyser and its sha256 pinned HERE, the record kind, the ceiling{run_note}; the teacher\n"
    "# removed; and the local-product refusal REPLACED by a record of the product's processes (card §5: it keeps\n"
    "# running). Everything else is the benchmark's, unchanged: the idle gate, the BOINC check, the Unreal refusal, the\n"
    "# one-line gate-open commit, the ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node pin, the perl\n"
    "# process-group supervisor, outer.json, and gate restoration.\n")


def parent(stage: str) -> str:
    return f"{EV}/hard-teacher-bench-{STAGES[stage][0]}-run/01_wrapper.sh"


def target(stage: str) -> str:
    return f"{EV}/{STAGES[stage][1]}-run/01_wrapper.sh"


def analyser_sha256() -> str:
    return hashlib.sha256((ROOT / ANALYSER).read_bytes()).hexdigest()


def substitutions(stage: str):
    pst, hdir, pgate, hgate, (pterm, pkill), (hterm, hkill) = STAGES[stage]
    pdir = f"hard-teacher-bench-{pst}"
    subs = [
        (f"OUT_REL={EV}/{pdir}-run\n", f"OUT_REL={EV}/{hdir}-run\n"),
        (f"RUN_REL={EV}/{pdir}\n", f"RUN_REL={EV}/{hdir}\n"),
        ("PLAN_REL=docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md\n"
         "PLAN_SHA256=2c809eb4cf6ae375a1f0626cf77f8ce0188aff434bb62e71d5669eb98df777f6\n",
         f"PLAN_REL={CARD}\nPLAN_SHA256={CARD_SHA256}\n"),
        ("ANALYSER=tests/htb_integration/hard_teacher_bench_analyse.mjs\n"
         "ANALYSER_SHA256=a37ff2d6ed9d22310b1d8c2432e67bc2d8855d8af2ed1e3fc5ba5dc837a36d27\n",
         f"ANALYSER={ANALYSER}\nANALYSER_SHA256={analyser_sha256()}\n"),
        ("TEACHER_MOD=hard_bench_teacher\n", ""),
        ("GATE_REL=tests/htb_integration/hard_teacher_bench_authorization.mjs\n", f"GATE_REL={GATE_FILE}\n"),
        (f"GATE={pgate}\n", f"GATE={hgate}\n"),
        ("DRIVER=tests/htb_integration/hard_teacher_bench.mjs\n", f"DRIVER={DRIVER}\n"),
        (f"STAGE={pst}\n", f"STAGE={stage}\n"),
        (f"TERM_S={pterm}\n", f"TERM_S={hterm}\n"),
        (f"KILL_S={pkill}\n", f"KILL_S={hkill}\n"),
        ('PY=""; NODE=""; start=0\n', 'PY=""; NODE=""; start=0; PRODUCT_BEFORE=""\n'),
        ("RECORD_KIND=hard-teacher-bench-record/1\n", f"RECORD_KIND=hard-defence-diag-measure-{stage}/1\n"),
        ('survivors=$( { pgrep -f -- "${DRIVER} run ${STAGE}"; pgrep -f -- "$TEACHER_MOD"; } | sort -un | tr \'\\n\' \' \')\n',
         'survivors=$( pgrep -f -- "${DRIVER} run ${STAGE}" | sort -un | tr \'\\n\' \' \')\n'),
        ('"pre_open": "%s", "python": "%s", "node": "%s"}\\n\' \\\n',
         '"pre_open": "%s", "python": "%s", "node": "%s", "product_before": "%s", "product_after": "%s"}\\n\' \\\n'),
        ('"$W" "$HEAD_C" "$PRE" "$PY" "$NODE" > "$OUT_REL/outer.json" || final=5\n',
         '"$W" "$HEAD_C" "$PRE" "$PY" "$NODE" "$PRODUCT_BEFORE" "$(pgrep -f -- ' + PRODUCT_PATTERN
         + ' | sort -n | tr \'\\n\' \' \')" > "$OUT_REL/outer.json" || final=5\n'),
        ('TPY="$HOME/twixt-cache/htb-teacher/teacher-venv/bin/python"\n'
         'CLONE="$HOME/twixt-cache/htb-teacher/twixtbot-ui"\n'
         '[ -x "$TPY" ] || refuse "$TPY (the teacher venv) is not executable"\n'
         '[ -d "$CLONE" ] || refuse "$CLONE (the pinned teacher clone) is missing"\n', ""),
        ('refuse "$PLAN_REL is not the frozen revision 3 (sha256 $PLAN_SHA256)"',
         'refuse "$PLAN_REL is not revision 4 (sha256 $PLAN_SHA256)"'),
        ("# THE PINNED RUNTIMES (card §4), checked from package metadata before anything loads a model.\n",
         "# THE PINNED RUNTIME (card revision 4 item 15), checked from package metadata before anything loads a model.\n"),
        ("TENV=$(\"$TPY\" -I -c 'import sys; from importlib import metadata as m; print(\".\".join(map(str, sys.version_info[:3])), m.version(\"tensorflow\"), m.version(\"numpy\"))') || refuse \"cannot read the teacher runtime versions\"\n"
         "[ \"$TENV\" = \"3.13.15 2.21.0 2.5.2\" ] || refuse \"teacher runtime '$TENV', the card pins '3.13.15 2.21.0 2.5.2'\"\n", ""),
        ("# THE LOCAL PRODUCT must not be running (card §8): it is checked, never stopped here; stopping it is the user's call.\n"
         "lsof -nP -iTCP:3001 -iTCP:5500 -sTCP:LISTEN > /dev/null 2>&1 && refuse \"the local product is listening on 3001 or 5500 (stopping it is the user's call, not done here)\"\n"
         "pgrep -f -- 'server/index\\.js|scripts/startServer\\.js' > /dev/null && refuse \"a local product process is running (server/index.js or scripts/startServer.js; not stopped here)\"\n",
         "# THE LOCAL PRODUCT KEEPS RUNNING (card §5; revision 4 item 23): it is not a refusal and is never stopped here; its\n"
         "# processes are recorded before the launch and after it (outer.json).\n"
         f"PRODUCT_BEFORE=$(pgrep -f -- {PRODUCT_PATTERN} | sort -n | tr '\\n' ' ')\n"),
        ('"$DRIVER" run "$STAGE" --teacher-python "$TPY" --clone-root "$CLONE" --kill-s "$KILL_S" \\\n',
         '"$DRIVER" run "$STAGE" --kill-s "$KILL_S" \\\n'),
    ]
    if stage == "run":
        s, o = f"{EV}/hard-defence-diag-measure-smoke", f"{EV}/hard-defence-diag-measure-smoke-run"
        subs += [
            (f"for f in {EV}/hard-teacher-bench-smoke/record.json {EV}/hard-teacher-bench-smoke/progress.jsonl \\\n",
             f"for f in {s}/record.json {s}/progress.jsonl \\\n"),
            (f"         {EV}/hard-teacher-bench-smoke-run/outer.json {EV}/hard-teacher-bench-smoke-run/pgid.txt; do\n",
             f"         {o}/outer.json {o}/pgid.txt; do\n"),
            (f"[ \"$(git ls-files -- {EV}/hard-teacher-bench-smoke/games | wc -l | tr -d ' ')\" = 4 ] || refuse \"the 4 smoke games are not committed\"\n",
             f"[ -z \"$(git ls-files -- {s}/rows.jsonl)\" ] || refuse \"the smoke committed measurement rows (it is timing only)\"\n"),
            ("# THE LAUNCH ESTIMATE, from the committed smoke timing, re-derived from the smoke's evidence by the frozen analyser.\n",
             "# THE LAUNCH ESTIMATE, from the committed smoke timing, re-derived from the smoke's record by the driver (card revision 4 item 22).\n"),
            (f"TIMING_REL={EV}/hard-teacher-bench-smoke/timing.json\n", f"TIMING_REL={s}/timing.json\n"),
            ('RECOMPUTED=$("$NODE" "$ANALYSER" timing) || refuse "the smoke does not admit, or its timing does not re-derive"\n',
             'RECOMPUTED=$("$NODE" "$DRIVER" timing) || refuse "the smoke\'s timing does not re-derive"\n'),
            ('refuse "$TIMING_REL is not what the analyser derives from the smoke"',
             'refuse "$TIMING_REL is not what the driver derives from the smoke"'),
            ("t.verdict === \"LAUNCH_OK\" && t.match_cap_s === 86400 ? 0 : 1", "t.verdict === \"LAUNCH_OK\" && t.run_cap_s === 14400 ? 0 : 1"),
            ("is not LAUNCH_OK at the fixed 86400 s cap", "is not LAUNCH_OK at the fixed 14400 s cap"),
        ]
    return subs


STALE = ("teacher", "TPY", "CLONE", "hard-teacher-bench", "hard_teacher_bench", "HARD_BENCH", "86400", "86390",
         "match_cap", "STAGE=match", "lsof", "2026-11-24", "frozen revision 3")


def derive(stage: str) -> str:
    text = (ROOT / parent(stage)).read_text()
    body = text[text.index("set -u\n"):]
    for old, new in substitutions(stage):
        n = body.count(old)
        if n != 1:
            raise SystemExit(f"{stage}: substitution anchor matched {n} times: {old[:80]!r}")
        body = body.replace(old, new)
    for stale in STALE:
        if stale in body:
            raise SystemExit(f"{stage}: benchmark text survives the derivation: {stale!r}")
    note = DERIVED_NOTE.format(parent=parent(stage), gate_file=GATE_FILE, driver=DRIVER,
                               run_note=", the committed smoke evidence and its timing" if stage == "run" else "")
    return "#!/bin/bash\n" + HEADERS[stage] + note + body


def main() -> int:
    for stage in STAGES:
        out = ROOT / target(stage)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as f:
            f.write(derive(stage))
        out.chmod(0o755)
        print(target(stage), hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The Hard-vs-teacher benchmark's two wrappers, DERIVED from entry 65's reviewed smoke and match wrappers.

Card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3 (frozen), §8, §9, §12. Each wrapper is its
entry-65 parent's text from the `set -u` line on, with literal substitutions that must each match exactly once, under a
header written here. The frozen card's sha256 and the frozen analyser's sha256 are pinned HERE at derivation time (the
card itself stays byte-frozen). One addition beyond entry 65: the wrapper refuses while the local product is running
(card §8: listening on 3001 or 5500, or a server/index.js or scripts/startServer.js process) and never stops it.
Run once to write them (create-only); tests/test_hard_teacher_bench_wrappers.py re-derives both and compares bytes.

    .venv/bin/python -m tests.hard_teacher_bench_wrapper_spec
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV = "docs/superpowers/evidence"
CARD = "docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md"
CARD_SHA256 = "2c809eb4cf6ae375a1f0626cf77f8ce0188aff434bb62e71d5669eb98df777f6"
ANALYSER = "tests/htb_integration/hard_teacher_bench_analyse.mjs"
GATE_FILE = "tests/htb_integration/hard_teacher_bench_authorization.mjs"

#: stage -> (entry-65 parent dir, this card's run dir, entry-65 gate, this gate, entry-65 TERM/KILL, this TERM/KILL)
STAGES = {
    "smoke": ("htb-teacher-bench-smoke", "hard-teacher-bench-smoke", "BENCH_SMOKE_AUTHORIZED",
              "HARD_BENCH_SMOKE_AUTHORIZED", (1790, 1800), (3590, 3600)),
    "match": ("htb-teacher-bench-match", "hard-teacher-bench-match", "BENCH_MATCH_AUTHORIZED",
              "HARD_BENCH_MATCH_AUTHORIZED", (21590, 21600), (86390, 86400)),
}

HEADERS = {
    "smoke": (
        "# HARD-VS-TEACHER BENCHMARK, TIMING SMOKE: ONE OPENING x 2 VERSIONS x 2 COLOURS (4 GAMES, UNSCORED) -- OUTER WRAPPER\n"
        "# (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3, frozen, §5, §8, §9). The new Hard\n"
        "# 627c8d774df838a8 and the previous Hard 78c16a31c3dba37f, each as shipped, against entry 65's pinned twixtbot\n"
        "# teacher, under our rules and the product's game-end rule. CEILING FIXED IN THE CARD (§8): TERM at 3590 s, KILL\n"
        "# 10 s later, 3600 s in all. Outcomes are never read, scored or reported. Idle waiting (idle_gate) is not part of\n"
        "# the ceiling. A run the ceiling stops is VOID, with no automatic retry. BUILT ONLY: launching it needs the user's\n"
        "# launch review and approval.\n"),
    "match": (
        "# HARD-VS-TEACHER BENCHMARK, MATCH: 300 OPENINGS x 2 VERSIONS x 2 COLOURS (1,200 SCORED GAMES) -- OUTER WRAPPER\n"
        "# (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3, frozen, §5-§9). The new Hard\n"
        "# 627c8d774df838a8 and the previous Hard 78c16a31c3dba37f, each as shipped, against entry 65's pinned twixtbot\n"
        "# teacher, under our rules and the product's game-end rule. CEILING FIXED IN THE CARD (§8): TERM at 86390 s, KILL\n"
        "# 10 s later, 86400 s (24 h) in all, never raised. Launch only if the committed smoke timing.json re-derives\n"
        "# byte-equal with the frozen analyser and says LAUNCH_OK. Idle waiting (idle_gate) is not part of the ceiling. A\n"
        "# run the ceiling stops is VOID, with no partial score and no automatic retry. BUILT ONLY: launching it needs the\n"
        "# user's launch review and approval.\n"),
}
DERIVED_NOTE = (
    "# DERIVED by tests/hard_teacher_bench_wrapper_spec.py from {parent} (its text from `set -u` on), with exact-once\n"
    "# substitutions only: the paths, the card and its frozen sha256, the gate (a line of {gate_file}),\n"
    "# the driver (hard_teacher_bench.mjs) and the teacher module (hard_bench_teacher), the frozen analyser and its\n"
    "# sha256 pinned HERE, the record kind, the ceiling{smoke_note}, and ONE ADDITION: the refusal while the local\n"
    "# product runs (card §8). Everything else is entry 65's, unchanged: the idle gate, the BOINC check, the Unreal\n"
    "# refusal, the one-line gate-open commit, the ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node\n"
    "# and teacher runtime pins, the perl process-group supervisor, outer.json, and gate restoration.\n")

PRODUCT_CHECK = (
    "# THE LOCAL PRODUCT must not be running (card §8): it is checked, never stopped here; stopping it is the user's call.\n"
    "lsof -nP -iTCP:3001 -iTCP:5500 -sTCP:LISTEN > /dev/null 2>&1 && refuse \"the local product is listening on 3001 or 5500 (stopping it is the user's call, not done here)\"\n"
    "pgrep -f -- 'server/index\\.js|scripts/startServer\\.js' > /dev/null && refuse \"a local product process is running (server/index.js or scripts/startServer.js; not stopped here)\"\n"
)


def parent(stage: str) -> str:
    return f"{EV}/{STAGES[stage][0]}-run/01_wrapper.sh"


def target(stage: str) -> str:
    return f"{EV}/{STAGES[stage][1]}-run/01_wrapper.sh"


def analyser_sha256() -> str:
    return hashlib.sha256((ROOT / ANALYSER).read_bytes()).hexdigest()


def substitutions(stage: str):
    pdir, hdir, pgate, hgate, (pterm, pkill), (hterm, hkill) = STAGES[stage]
    subs = [
        (f"OUT_REL={EV}/{pdir}-run\n", f"OUT_REL={EV}/{hdir}-run\n"),
        (f"RUN_REL={EV}/{pdir}\n", f"RUN_REL={EV}/{hdir}\n"),
        ("PLAN_REL=docs/superpowers/2026-11-14-htb-teacher-benchmark-card.md\n",
         f"PLAN_REL={CARD}\nPLAN_SHA256={CARD_SHA256}\n"),
        ("ANALYSER=tests/htb_integration/teacher_bench_analyse.mjs\n",
         f"ANALYSER={ANALYSER}\nANALYSER_SHA256={analyser_sha256()}\n"),
        ("TEACHER_MOD=htb_bench_teacher\n", "TEACHER_MOD=hard_bench_teacher\n"),
        ("GATE_REL=tests/htb_integration/teacher_bench_authorization.mjs\n", f"GATE_REL={GATE_FILE}\n"),
        (f"GATE={pgate}\n", f"GATE={hgate}\n"),
        ("DRIVER=tests/htb_integration/teacher_bench.mjs\n", "DRIVER=tests/htb_integration/hard_teacher_bench.mjs\n"),
        (f"TERM_S={pterm}\n", f"TERM_S={hterm}\n"),
        (f"KILL_S={pkill}\n", f"KILL_S={hkill}\n"),
        ("RECORD_KIND=htb-teacher-bench-record/1\n", "RECORD_KIND=hard-teacher-bench-record/1\n"),
        ("WANT=$(grep -oE 'teacher_bench_analyse.mjs sha256 `[0-9a-f]{64}`' \"$PLAN_REL\" | grep -oE '[0-9a-f]{64}') || refuse \"the card records no analyser sha256\"\n",
         "[ \"$(shasum -a 256 \"$PLAN_REL\" | cut -d' ' -f1)\" = \"$PLAN_SHA256\" ] || refuse \"$PLAN_REL is not the frozen revision 3 (sha256 $PLAN_SHA256)\"\n"),
        ("[ \"$(shasum -a 256 \"$ANALYSER\" | cut -d' ' -f1)\" = \"$WANT\" ] || refuse \"$ANALYSER is not the analysis frozen in the card\"\n",
         "[ \"$(shasum -a 256 \"$ANALYSER\" | cut -d' ' -f1)\" = \"$ANALYSER_SHA256\" ] || refuse \"$ANALYSER is not the frozen analyser (sha256 $ANALYSER_SHA256)\"\n"),
        ("pgrep -x UnrealEditor > /dev/null && refuse",
         PRODUCT_CHECK + "pgrep -x UnrealEditor > /dev/null && refuse"),
    ]
    if stage == "match":
        subs += [
            (f"for f in {EV}/htb-teacher-bench-smoke/record.json {EV}/htb-teacher-bench-smoke/progress.jsonl \\\n",
             f"for f in {EV}/hard-teacher-bench-smoke/record.json {EV}/hard-teacher-bench-smoke/progress.jsonl \\\n"),
            (f"         {EV}/htb-teacher-bench-smoke-run/outer.json {EV}/htb-teacher-bench-smoke-run/pgid.txt; do\n",
             f"         {EV}/hard-teacher-bench-smoke-run/outer.json {EV}/hard-teacher-bench-smoke-run/pgid.txt; do\n"),
            (f"[ \"$(git ls-files -- {EV}/htb-teacher-bench-smoke/games | wc -l | tr -d ' ')\" = 4 ]",
             f"[ \"$(git ls-files -- {EV}/hard-teacher-bench-smoke/games | wc -l | tr -d ' ')\" = 4 ]"),
            (f"TIMING_REL={EV}/htb-teacher-bench-smoke/timing.json\n", f"TIMING_REL={EV}/hard-teacher-bench-smoke/timing.json\n"),
            ("t.verdict === \"LAUNCH_OK\" && t.match_cap_s === 21600 ? 0 : 1", "t.verdict === \"LAUNCH_OK\" && t.match_cap_s === 86400 ? 0 : 1"),
            ("is not LAUNCH_OK at the fixed 21600 s cap", "is not LAUNCH_OK at the fixed 86400 s cap"),
        ]
    return subs


def derive(stage: str) -> str:
    text = (ROOT / parent(stage)).read_text()
    body = text[text.index("set -u\n"):]
    for old, new in substitutions(stage):
        n = body.count(old)
        if n != 1:
            raise SystemExit(f"{stage}: substitution anchor matched {n} times: {old[:80]!r}")
        body = body.replace(old, new)
    for stale in ("htb-teacher-bench", "teacher_bench_analyse", "BENCH_SMOKE_AUTHORIZED=", "21600", "1800\n"):
        if stale in body.replace("hard-teacher-bench", "").replace("hard_teacher_bench", ""):
            raise SystemExit(f"{stage}: entry 65 text survives the derivation: {stale!r}")
    note = DERIVED_NOTE.format(parent=parent(stage), gate_file=GATE_FILE,
                               smoke_note=", the committed smoke evidence and its timing" if stage == "match" else "")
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

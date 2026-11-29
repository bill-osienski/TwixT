"""The Hard defence D2 trace's two wrappers, DERIVED from the Hard defence diagnostic's measurement smoke and run
wrappers (committed, reviewed, and launched once each: entries 89 and 90).

Card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1 (§7, §8). Each wrapper is its parent's
text from the `set -u` line on, with literal substitutions that must each match exactly once, under a header written
here. The card's revision-1 sha256 and the §5 analyser's sha256 are pinned HERE at derivation time. Changed: the
paths, the card, the gate, the driver, the analyser, the record kind, the run ceiling (TERM 21590 / KILL 21600, card
§7) and, for the run, the smoke evidence it admits on and the 21600 s cap in its timing check. Everything else is the
parent's, unchanged: the idle gate, the BOINC check, the Unreal refusal, the one-line gate-open commit, the ONNX
Runtime shutdown test, the onnxruntime-node pin, the product kept running and recorded, the perl process-group
supervisor, outer.json and gate restoration. Run once to write them (create-only); tests/test_hdd_d2trace_wrappers.py
re-derives both and compares bytes.

    .venv/bin/python -m tests.hdd_d2trace_wrapper_spec
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV = "docs/superpowers/evidence"
CARD = "docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md"
CARD_SHA256 = "52583dc00b132c84ab000b399e37fe6a297e03b3b011b661126b18379d574e12"
ANALYSER = "scripts/GPU/alphazero/hdd_d2trace_analyse.py"
GATE_FILE = "tests/hdd/hard_defence_d2trace_authorization.mjs"
DRIVER = "tests/hdd/hdd_d2trace.mjs"
PARENT_CARD_SHA256 = "28a5c48f06b27e44db02ada71880ff7f79af094f4868d85519c206e3ea9c2d4a"
PARENT_ANALYSER_SHA256 = "21cf14bd72dd72ef850cc2f88cda5f3639af13076e5f300e5fef9b6206db1f50"

#: stage -> (parent run dir, this run dir, parent gate, this gate, parent TERM/KILL, this TERM/KILL)
STAGES = {
    "smoke": ("hard-defence-diag-measure-smoke", "hard-defence-d2trace-smoke", "HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED",
              "HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED", (3590, 3600), (3590, 3600)),
    "run": ("hard-defence-diag-measure", "hard-defence-d2trace", "HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED",
            "HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED", (14390, 14400), (21590, 21600)),
}

HEADERS = {
    "smoke": (
        "# HARD DEFENCE D2 TRACE, TIMING SMOKE: 4 POSITIONS x SEEDS 0-1 x 200 / 800 / 3,200 SIMULATIONS, TRACED, TIMING\n"
        "# AND BOOLEANS ONLY -- OUTER WRAPPER (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1,\n"
        "# §7). The deployed Hard 627c8d774df838a8 in a separate Node process from this launch tree, searched by a dedicated\n"
        "# RootSequentialHalvingMCTS under the test-only tracer; no game, no port. The local product keeps running and is\n"
        "# never stopped here. CEILING FIXED IN THE CARD: TERM at 3590 s, KILL 10 s later, 3600 s in all. Written: seconds\n"
        "# per search, peak RSS, the T200 reproduction booleans and the tracer self-check booleans; no move, visit count,\n"
        "# q, prior, score or certificate finding. A run the ceiling stops is VOID, with no automatic retry. BUILT ONLY:\n"
        "# launching it needs the user's approval.\n"),
    "run": (
        "# HARD DEFENCE D2 TRACE, RUN: 56 POSITIONS x 8 SEED PAIRS AT 200 (REPRODUCTION GATE), THEN 800 AND 3,200, AND 4\n"
        "# DETERMINISM PAIRS -- OUTER WRAPPER (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1,\n"
        "# §4, §7). The deployed Hard 627c8d774df838a8 in a separate Node process from this launch tree, searched by a\n"
        "# dedicated RootSequentialHalvingMCTS under the test-only tracer; no game, no port. The local product keeps running\n"
        "# and is never stopped here. CEILING FIXED IN THE CARD (§7): TERM at 21590 s, KILL 10 s later, 21600 s (6 h) in\n"
        "# all, never raised. Launch only if the committed smoke timing.json re-derives byte-equal and says LAUNCH_OK. A run\n"
        "# the ceiling stops is VOID, with no partial reading and no automatic retry. BUILT ONLY: launching it needs the\n"
        "# user's approval.\n"),
}
DERIVED_NOTE = (
    "# DERIVED by tests/hdd_d2trace_wrapper_spec.py from {parent} (its text from `set -u` on), with exact-once\n"
    "# substitutions only: the paths, the card and its revision-1 sha256, the gate (a line of {gate_file}), the driver\n"
    "# ({driver}), the §5 analyser and its sha256 pinned HERE, the record kind, the ceiling{run_note}. Everything else\n"
    "# is the parent's, unchanged: the idle gate, the BOINC check, the Unreal refusal, the one-line gate-open commit, the\n"
    "# ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node pin, the product kept running and recorded,\n"
    "# the perl process-group supervisor, outer.json, and gate restoration.\n")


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
        ("PLAN_REL=docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md\n"
         f"PLAN_SHA256={PARENT_CARD_SHA256}\n", f"PLAN_REL={CARD}\nPLAN_SHA256={CARD_SHA256}\n"),
        ("ANALYSER=scripts/GPU/alphazero/hdd_analyse.py\n"
         f"ANALYSER_SHA256={PARENT_ANALYSER_SHA256}\n", f"ANALYSER={ANALYSER}\nANALYSER_SHA256={analyser_sha256()}\n"),
        ("GATE_REL=tests/hdd/hard_defence_diag_authorization.mjs\n", f"GATE_REL={GATE_FILE}\n"),
        (f"GATE={pgate}\n", f"GATE={hgate}\n"),
        ("DRIVER=tests/hdd/hdd_measure.mjs\n", f"DRIVER={DRIVER}\n"),
        (f"TERM_S={pterm}\n", f"TERM_S={hterm}\n"),
        (f"KILL_S={pkill}\n", f"KILL_S={hkill}\n"),
        (f"RECORD_KIND=hard-defence-diag-measure-{stage}/1\n", f"RECORD_KIND=hard-defence-d2trace-{stage}/1\n"),
        ('refuse "$PLAN_REL is not revision 4 (sha256 $PLAN_SHA256)"', 'refuse "$PLAN_REL is not revision 1 (sha256 $PLAN_SHA256)"'),
        ('refuse "$ANALYSER is not the frozen analyser (sha256 $ANALYSER_SHA256)"',
         'refuse "$ANALYSER is not the built analyser (sha256 $ANALYSER_SHA256)"'),
        ("# THE PINNED RUNTIME (card revision 4 item 15), checked from package metadata before anything loads a model.\n",
         "# THE PINNED RUNTIME (card revision 1 §4), checked from package metadata before anything loads a model.\n"),
        ("# THE LOCAL PRODUCT KEEPS RUNNING (card §5; revision 4 item 23): it is not a refusal and is never stopped here; its\n",
         "# THE LOCAL PRODUCT KEEPS RUNNING (card revision 1, §8): it is not a refusal and is never stopped here; its\n"),
    ]
    if stage == "run":
        s, o = f"{EV}/hard-defence-diag-measure-smoke", f"{EV}/hard-defence-diag-measure-smoke-run"
        hs, ho = f"{EV}/hard-defence-d2trace-smoke", f"{EV}/hard-defence-d2trace-smoke-run"
        subs += [
            (f"for f in {s}/record.json {s}/progress.jsonl \\\n", f"for f in {hs}/record.json {hs}/progress.jsonl \\\n"),
            (f"         {o}/outer.json {o}/pgid.txt; do\n", f"         {ho}/outer.json {ho}/pgid.txt; do\n"),
            (f'[ -z "$(git ls-files -- {s}/rows.jsonl)" ] || refuse "the smoke committed measurement rows (it is timing only)"\n',
             f'[ -z "$(git ls-files -- {hs}/rows.jsonl)" ] || refuse "the smoke committed trace rows (it is timing only)"\n'),
            ("re-derived from the smoke's record by the driver (card revision 4 item 22).\n",
             "re-derived from the smoke's record by the driver (card revision 1 §7).\n"),
            (f"TIMING_REL={s}/timing.json\n", f"TIMING_REL={hs}/timing.json\n"),
            ("t.verdict === \"LAUNCH_OK\" && t.run_cap_s === 14400 ? 0 : 1", "t.verdict === \"LAUNCH_OK\" && t.run_cap_s === 21600 ? 0 : 1"),
            ("is not LAUNCH_OK at the fixed 14400 s cap", "is not LAUNCH_OK at the fixed 21600 s cap"),
        ]
    return subs


STALE = ("hard-defence-diag", "HARD_DEFENCE_DIAG", "hdd_measure", "hdd_analyse.py", "14400", "14390", "revision 4",
         "2026-11-25", PARENT_CARD_SHA256, PARENT_ANALYSER_SHA256, "frozen analyser", "item 2")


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
            raise SystemExit(f"{stage}: parent text survives the derivation: {stale!r}")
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

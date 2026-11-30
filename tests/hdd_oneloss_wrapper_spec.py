"""The Hard one-move-loss check's live-run wrapper, DERIVED from the Hard defence D2 trace's run wrapper (committed,
reviewed and launched once: ledger entry 94).

Card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0 (§7). The wrapper is its parent's text
from the `set -u` line on, with literal substitutions that must each match exactly once, under a header written here.
The card's revision-0 sha256 and the analyser's sha256 are pinned HERE at derivation time. Changed: the paths, the
card, the gate, the driver and its command line (no stage argument; the survivor pattern follows it), the analyser, the record kind, the ceiling
(TERM 1790 / KILL 1800, card §7) and the admission block: there is no smoke (card §7), so the parent's smoke-evidence
and timing checks are replaced by a check that the frozen build evidence is committed and that the exhaustive
verification passed. Everything else is the parent's, unchanged: the idle gate, the BOINC check, the Unreal refusal,
the one-line gate-open commit, the ONNX Runtime shutdown test, the onnxruntime-node pin, the product kept running
and recorded, the perl process-group supervisor, outer.json and gate restoration. Run once to write it
(create-only); tests/test_hdd_oneloss_wrapper.py re-derives it and compares bytes.

    .venv/bin/python -m tests.hdd_oneloss_wrapper_spec
"""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EV = "docs/superpowers/evidence"
PARENT = f"{EV}/hard-defence-d2trace-run/01_wrapper.sh"
TARGET = f"{EV}/hard-oneloss-run/01_wrapper.sh"
CARD = "docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md"
CARD_SHA256 = "99c32f0d45d6c2465f8944f0cea82ac1d81d97542904bb4164cb888f4e96020c"
ANALYSER = "scripts/GPU/alphazero/hdd_oneloss_analyse.py"
GATE_FILE = "tests/hdd/hard_oneloss_authorization.mjs"
DRIVER = "tests/hdd/hdd_oneloss_driver.mjs"
BUILD = f"{EV}/hard-oneloss-build"
PARENT_CARD_SHA256 = "52583dc00b132c84ab000b399e37fe6a297e03b3b011b661126b18379d574e12"
PARENT_ANALYSER_SHA256 = "b143412c36b076d65760e058e3ebdbacdff5dc5c3099c465d356c0cd8cdbe458"

HEADER = (
    "# HARD ONE-MOVE-LOSS CHECK, LIVE RUN: 11 L1 REGRESSIONS AND 160 FRESH CONTROLS AT SEED PAIR 0, THE SHIPPED\n"
    "# 200-SIMULATION SEARCH AND THE TEST-ONLY POST-SEARCH CHECK, PLUS 8 DETERMINISM REPEATS -- OUTER WRAPPER (card\n"
    "# docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §2-§4, §7; the narrow #62 exception,\n"
    "# ledger #253). The deployed Hard 627c8d774df838a8 in a separate Node process from this launch tree, searched by a\n"
    "# dedicated RootSequentialHalvingMCTS; no game, no port, no benchmark game. The local product keeps running and is\n"
    "# never stopped here. CEILING FIXED IN THE CARD (§7): TERM at 1790 s, KILL 10 s later, 1800 s in all, never\n"
    "# raised. No smoke (card §7). A run the ceiling stops is VOID, with no partial reading and no automatic retry.\n"
    "# BUILT ONLY: launching it needs the user's approval.\n")
DERIVED_NOTE = (
    f"# DERIVED by tests/hdd_oneloss_wrapper_spec.py from {PARENT} (its text from `set -u` on),\n"
    "# with exact-once substitutions only: the paths, the card and its revision-0 sha256, the gate (a line of\n"
    f"# {GATE_FILE}), the driver ({DRIVER}) and its command line, the analyser and its sha256\n"
    "# pinned HERE, the record kind, the ceiling, and the admission block (the frozen build evidence in place of the\n"
    "# parent's smoke evidence). Everything else is the parent's, unchanged: the idle gate, the BOINC check, the Unreal\n"
    "# refusal, the one-line gate-open commit, the ONNX Runtime shutdown test (ledger entry 64), the onnxruntime-node\n"
    "# pin, the product kept running and recorded, the perl process-group supervisor, outer.json, and gate restoration.\n")

PARENT_ADMISSION = (
    "# THE SMOKE EVIDENCE must be committed (and, the tree being clean, unchanged and complete).\n"
    "for f in docs/superpowers/evidence/hard-defence-d2trace-smoke/record.json docs/superpowers/evidence/hard-defence-d2trace-smoke/progress.jsonl \\\n"
    "         docs/superpowers/evidence/hard-defence-d2trace-smoke-run/outer.json docs/superpowers/evidence/hard-defence-d2trace-smoke-run/pgid.txt; do\n"
    "  git ls-files --error-unmatch \"$f\" > /dev/null 2>&1 || refuse \"$f is not committed\"\n"
    "done\n"
    "[ -z \"$(git ls-files -- docs/superpowers/evidence/hard-defence-d2trace-smoke/rows.jsonl)\" ] || refuse \"the smoke committed trace rows (it is timing only)\"\n"
    "# THE LAUNCH ESTIMATE, from the committed smoke timing, re-derived from the smoke's record by the driver (card revision 1 §7).\n"
    "TIMING_REL=docs/superpowers/evidence/hard-defence-d2trace-smoke/timing.json\n"
    "git ls-files --error-unmatch \"$TIMING_REL\" > /dev/null 2>&1 || refuse \"$TIMING_REL is not committed\"\n"
    "RECOMPUTED=$(\"$NODE\" \"$DRIVER\" timing) || refuse \"the smoke's timing does not re-derive\"\n"
    "[ \"$RECOMPUTED\" = \"$(cat \"$TIMING_REL\")\" ] || refuse \"$TIMING_REL is not what the driver derives from the smoke\"\n"
    "\"$NODE\" -e 'const t = JSON.parse(require(\"fs\").readFileSync(process.argv[1], \"utf8\")); process.exit(t.verdict === \"LAUNCH_OK\" && t.run_cap_s === 21600 ? 0 : 1);' \"$TIMING_REL\" || refuse \"$TIMING_REL is not LAUNCH_OK at the fixed 21600 s cap\"\n")
ADMISSION = (
    "# THE FROZEN BUILD EVIDENCE must be committed (and, the tree being clean, unchanged and complete); the card prices the run from measured search cost (§7).\n"
    f"for f in {BUILD}/controls.json {BUILD}/controls_record.json {BUILD}/testcases.json \\\n"
    f"         {BUILD}/regression.json {BUILD}/committed.json {BUILD}/checks/exhaustive.json; do\n"
    "  git ls-files --error-unmatch \"$f\" > /dev/null 2>&1 || refuse \"$f is not committed\"\n"
    "done\n"
    f"\"$NODE\" -e 'const t = JSON.parse(require(\"fs\").readFileSync(process.argv[1], \"utf8\")); process.exit(t.status === \"PASS\" ? 0 : 1);' {BUILD}/checks/exhaustive.json || refuse \"the exhaustive verification did not pass\"\n"
    "# THE PLAN, model-free, from the frozen inputs.\n"
    "\"$NODE\" \"$DRIVER\" plan > /dev/null || refuse \"the driver cannot derive its plan\"\n")


def analyser_sha256() -> str:
    return hashlib.sha256((ROOT / ANALYSER).read_bytes()).hexdigest()


def substitutions():
    return [
        (f"OUT_REL={EV}/hard-defence-d2trace-run\n", f"OUT_REL={EV}/hard-oneloss-run\n"),
        (f"RUN_REL={EV}/hard-defence-d2trace\n", f"RUN_REL={EV}/hard-oneloss\n"),
        ("PLAN_REL=docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md\n"
         f"PLAN_SHA256={PARENT_CARD_SHA256}\n", f"PLAN_REL={CARD}\nPLAN_SHA256={CARD_SHA256}\n"),
        ("ANALYSER=scripts/GPU/alphazero/hdd_d2trace_analyse.py\n"
         f"ANALYSER_SHA256={PARENT_ANALYSER_SHA256}\n", f"ANALYSER={ANALYSER}\nANALYSER_SHA256={analyser_sha256()}\n"),
        ("GATE_REL=tests/hdd/hard_defence_d2trace_authorization.mjs\n", f"GATE_REL={GATE_FILE}\n"),
        ("GATE=HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED\n", "GATE=HARD_ONELOSS_RUN_AUTHORIZED\n"),
        ("DRIVER=tests/hdd/hdd_d2trace.mjs\n", f"DRIVER={DRIVER}\n"),
        ("TERM_S=21590\n", "TERM_S=1790\n"),
        ("KILL_S=21600\n", "KILL_S=1800\n"),
        ("RECORD_KIND=hard-defence-d2trace-run/1\n", "RECORD_KIND=hard-oneloss-run/1\n"),
        ('refuse "$PLAN_REL is not revision 1 (sha256 $PLAN_SHA256)"', 'refuse "$PLAN_REL is not revision 0 (sha256 $PLAN_SHA256)"'),
        ("# THE PINNED RUNTIME (card revision 1 §4), checked from package metadata before anything loads a model.\n",
         "# THE PINNED RUNTIME (card revision 0 §7), checked from package metadata before anything loads a model.\n"),
        (PARENT_ADMISSION, ADMISSION),
        ("# THE LOCAL PRODUCT KEEPS RUNNING (card revision 1, §8): it is not a refusal and is never stopped here; its\n",
         "# THE LOCAL PRODUCT KEEPS RUNNING (card revision 0, §7): it is not a refusal and is never stopped here; its\n"),
        ('"$NODE" "$DRIVER" run "$STAGE" --kill-s "$KILL_S"', '"$NODE" "$DRIVER" run --kill-s "$KILL_S"'),
        ('survivors=$( pgrep -f -- "${DRIVER} run ${STAGE}" | sort -un', 'survivors=$( pgrep -f -- "${DRIVER} run --kill-s" | sort -un'),
    ]


STALE = ("d2trace", "D2TRACE", "21600", "21590", "revision 1", "2026-11-29", PARENT_CARD_SHA256, PARENT_ANALYSER_SHA256,
         "smoke", "timing")


def derive() -> str:
    text = (ROOT / PARENT).read_text()
    body = text[text.index("set -u\n"):]
    for old, new in substitutions():
        n = body.count(old)
        if n != 1:
            raise SystemExit(f"substitution anchor matched {n} times: {old[:80]!r}")
        body = body.replace(old, new)
    for stale in STALE:
        if stale in body:
            raise SystemExit(f"parent text survives the derivation: {stale!r}")
    return "#!/bin/bash\n" + HEADER + DERIVED_NOTE + body


def main() -> int:
    out = ROOT / TARGET
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x") as f:
        f.write(derive())
    out.chmod(0o755)
    print(TARGET, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

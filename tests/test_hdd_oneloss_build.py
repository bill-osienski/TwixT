"""Hard one-move-loss check build (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0,
§7 stage 2): the frozen inputs and the shipped code are untouched since the approval commit, every pin is its file's
sha256, the build evidence is complete and passed, and the gate is closed. No model is loaded.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_oneloss_build.py
"""
import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
APPROVAL_COMMIT = "97f58467"
B = "docs/superpowers/evidence/hard-oneloss-build"
DRIVER = ROOT / "tests/hdd/hdd_oneloss_driver.mjs"
FROZEN = ["docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md",
          "docs/superpowers/evidence/hard-defence-diag-build/", "docs/superpowers/evidence/hard-defence-diag-measure/",
          "docs/superpowers/evidence/hard-teacher-bench-match/", "docs/superpowers/evidence/hard-defence-d2trace/",
          "server/", "tests/hdd/hdd_verify.mjs", "tests/hdd/hdd_measure.mjs", "tests/hdd/hdd_d2trace_tracer.mjs",
          "tests/hdd/hdd_d2trace.mjs", "scripts/GPU/alphazero/hdd_generate.py", "scripts/GPU/alphazero/hdd_board.py",
          "scripts/GPU/alphazero/hdd_solver.py", "scripts/GPU/alphazero/hdd_build.py", "scripts/GPU/ai/heuristics.py",
          "docs/superpowers/2026-11-29-hard-defence-below-root-trace-card.md"]
TABLE = {"black/game 34/L1": ("22,8", "18,10", "REPLACED_P"), "black/game 95/L1": ("9,23", "15,9", "REPLACED_P"),
         "red/game 123/L1": ("14,22", "14,21", "REPLACED_P"), "red/game 137/L1": ("21,21", "19,21", "REPLACED_P"),
         "red/game 33/L1": ("13,9", "17,10", "REPLACED_P"), "black/game 71/L1": ("17,23", "7,7", "REPLACED_R"),
         "black/game 75/L1": ("11,10", "13,10", "REPLACED_R"), "black/game 93/L1": ("16,18", "15,14", "REPLACED_R"),
         "black/game 101/L1": ("9,7", "7,9", "REPLACED_R"), "red/game 26/L1": ("13,10", "12,9", "REPLACED_R"),
         "red/game 99/L1": ("5,15", "11,11", "REPLACED_R")}


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def _json(rel):
    return json.loads((ROOT / rel).read_text())


def test_THE_FROZEN_INPUTS_AND_THE_SHIPPED_CODE_ARE_UNTOUCHED_SINCE_THE_APPROVAL():
    for rel in FROZEN:
        assert _git("diff", "--quiet", APPROVAL_COMMIT, "--", rel).returncode == 0, rel
        assert _git("diff", "--quiet", "HEAD", "--", rel).returncode == 0, rel


def test_EVERY_PIN_IS_ITS_FILES_HASH():
    text = DRIVER.read_text()
    assert "PENDING" not in text
    assert re.search(r"export const CARD_SHA256 = '([0-9a-f]{64})';", text).group(1) == _sha(
        "docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md")
    assert re.search(r"export const ANALYSER_SHA256 = '([0-9a-f]{64})';", text).group(1) == _sha(
        "scripts/GPU/alphazero/hdd_oneloss_analyse.py")
    pins = dict(re.findall(r"\[`\$\{B\}/([a-z_./]+)`, '([0-9a-f]{64})'\]", text))
    assert pins == {f: _sha(f"{B}/{f}") for f in ("controls.json", "regression.json", "committed.json", "checks/exhaustive.json")}
    rows = re.search(r"hard-defence-diag-measure/rows.jsonl', '([0-9a-f]{64})'", text).group(1)
    assert rows == _sha("docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl")


def test_THE_CONTROLS_ARE_FROZEN_COMPLETE_AND_RECORDED():
    rec = _json(f"{B}/controls_record.json")
    assert rec["controls_sha256"] == _sha(f"{B}/controls.json")
    assert rec["testcases_sha256"] == _sha(f"{B}/testcases.json")
    assert rec["counts"] == {"Q": {"red": 24, "black": 24}, "T": {"red": 32, "black": 32},
                             "W": {"red": 12, "black": 12}, "U": {"red": 12, "black": 12}}
    assert all(not s["shortfall"] for s in rec["stats"].values())
    c = _json(f"{B}/controls.json")
    assert len(c["items"]) == 160 and len({x["key"] for x in c["items"]}) == 160
    assert all(23 <= x["ply"] <= 560 for x in c["items"])
    for x in c["items"]:
        if x["class"] == "T":
            assert x["wins_opp"] and not x["wins_hard"] and x["saving"]
        if x["class"] == "U":
            assert x["wins_opp"] and not x["wins_hard"] and not x["saving"]
        if x["class"] == "Q":
            assert not x["wins_opp"] and not x["wins_hard"]
        if x["class"] == "W":
            assert x["wins_hard"]


def test_THE_REGRESSION_AND_COMMITTED_DECISIONS_ARE_THE_CARDS():
    r = _json(f"{B}/regression.json")
    assert {x["id"]: (x["c"], x["move"], x["step"]) for x in r["items"]} == TABLE
    assert all(x["in_A"] and x["seed_invariant"] and x["fired_seeds"] == 8 for x in r["items"])
    c = _json(f"{B}/committed.json")
    assert c["decisions"] == 1536 and c["fired_positions"] == 11 and c["fired_decisions"] == 88
    assert c["kept_recorded_move"] == c["kept_total"] == 1448


def test_THE_EXHAUSTIVE_VERIFICATION_PASSED_ON_EVERY_POSITION():
    e = _json(f"{B}/checks/exhaustive.json")
    assert e["status"] == "PASS" and e["positions"] == e["expected"] == 358
    assert e["missing"] == [] and e["failures"] == []
    by = e["by_set_class"]
    assert sum(v["rule_decisions"] for v in by.values()) == 1536
    assert {k: v["positions"] for k, v in by.items()} == {
        "fixture/L1": 64, "fixture/L2": 64, "fixture/L3": 64, "control/Q": 48, "control/T": 64, "control/W": 24,
        "control/U": 24, "testcase/MUTUAL": 6}


def test_THE_GATE_IS_CLOSED():
    text = (ROOT / "tests/hdd/hard_oneloss_authorization.mjs").read_text()
    assert "export const HARD_ONELOSS_RUN_AUTHORIZED = false;" in text
    assert "= true" not in text
    for g in ("tests/hdd/hard_defence_d2trace_authorization.mjs", "tests/hdd/hard_defence_diag_authorization.mjs"):
        assert "= true" not in (ROOT / g).read_text()


def test_NO_RUN_OR_ANALYSIS_OUTPUT_EXISTS():
    for rel in ("docs/superpowers/evidence/hard-oneloss", "docs/superpowers/evidence/hard-oneloss-analysis"):
        assert not (ROOT / rel).exists(), rel
    run_dir = ROOT / "docs/superpowers/evidence/hard-oneloss-run"
    assert sorted(p.name for p in run_dir.iterdir()) == ["01_wrapper.sh"]

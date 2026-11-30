"""Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0): the
analyser on constructed run directories (tests/hdd/make_oneloss_fake_run.mjs: the real JavaScript rule on the
committed outputs and on synthetic search results; no model), and the Python rule against the JavaScript rule on all
1,536 committed decisions. Nothing is written to the evidence tree.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_oneloss_analyse.py
"""
import json
import pathlib
import subprocess

import pytest

from scripts.GPU.alphazero import hdd_oneloss_analyse as A
from scripts.GPU.alphazero.hdd_board import Board

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "docs/superpowers/evidence/hard-oneloss-build"


def fake(tmp_path, variant):
    out = tmp_path / variant
    subprocess.run(["node", "tests/hdd/make_oneloss_fake_run.mjs", str(out), variant], cwd=ROOT, check=True,
                   capture_output=True)
    return out


def test_A_GOOD_RUN_IS_MATCH_PROPOSABLE_WITH_NO_MISMATCH(tmp_path):
    out = A.analyse(BUILD, fake(tmp_path, "good"))
    assert out["section6"]["verdict"] == "MATCH_PROPOSABLE"
    assert out["regression"]["live_pass"] == 11 and out["regression"]["committed"]["pass"]
    assert out["controls"]["unwanted_changes"] == [] and out["independent_mismatches"] == []
    assert out["controls"]["T_c_loses_at_once"] == out["controls"]["T_changed"] > 0
    assert out["controls"]["steps"]["U"] == {"UNDEFENDABLE": 24}
    assert out["controls"]["steps"]["Q"] == {"SAFE": 48}
    assert out["timing"]["verdict"] == "TIME_BAR_MET"
    assert len(out["timing"]["replaced_r_regressions"]) == 6


def test_AN_UNWANTED_CHANGE_ON_A_Q_CONTROL_IS_CAUGHT(tmp_path):
    out = A.analyse(BUILD, fake(tmp_path, "unwanted"))
    assert out["section6"]["verdict"] == "NOT_PROPOSABLE"
    assert [u["class"] for u in out["controls"]["unwanted_changes"]] == ["Q"]
    assert any("unwanted" in r for r in out["section6"]["reasons"])
    assert out["independent_mismatches"]


def test_A_WRONG_REGRESSION_MOVE_FAILS_THE_LIVE_REGRESSION(tmp_path):
    out = A.analyse(BUILD, fake(tmp_path, "wrongreg"))
    assert out["regression"]["live_pass"] == 10
    assert out["section6"]["verdict"] == "NOT_PROPOSABLE"


def test_A_SLOW_CHECK_MISSES_THE_TIME_BAR(tmp_path):
    out = A.analyse(BUILD, fake(tmp_path, "slow"))
    assert out["timing"]["verdict"] == "TIME_BAR_MISSED"
    assert out["timing"]["non_firing"]["p95_s"] == pytest.approx(0.03)
    assert out["section6"]["verdict"] == "NOT_PROPOSABLE"


@pytest.mark.parametrize("variant,msg", [("void", "not COMPLETED"), ("nodet", "determinism"), ("badsha", "sha256")])
def test_REFUSALS(tmp_path, variant, msg):
    with pytest.raises(A.Refusal, match=msg):
        A.analyse(BUILD, fake(tmp_path, variant))


def test_A_MISSING_ROW_IS_REFUSED(tmp_path):
    d = fake(tmp_path, "good")
    lines = (d / "rows.jsonl").read_text().splitlines()[:-1]
    body = "\n".join(lines) + "\n"
    (d / "rows.jsonl").write_text(body)
    rec = json.loads((d / "record.json").read_text())
    import hashlib
    rec["rows_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    (d / "record.json").write_text(json.dumps(rec))
    with pytest.raises(A.Refusal, match="exactly"):
        A.analyse(BUILD, d)


def test_P95_IS_NEAREST_RANK():
    assert A.p95(list(range(1, 21))) == 19
    assert A.p95([5.0]) == 5.0
    assert A.p95(list(range(1, 101))) == 95


def test_THE_PYTHON_RULE_EQUALS_THE_JAVASCRIPT_RULE_ON_ALL_1536_COMMITTED_DECISIONS():
    fixtures = {it["id"]: it for it in json.loads(
        (ROOT / "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json").read_text())["items"]}
    rows = [json.loads(x) for x in (ROOT / "docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl").read_text().splitlines() if x]
    shipped = {(r["id"], r["seed"]): r for r in rows if r["kind"] == "SEARCH" and r["arm"] == "shipped"}
    m1 = {r["id"]: r for r in rows if r["kind"] == "M1"}
    js = json.loads((BUILD / "committed.json").read_text())["rows"]
    assert len(js) == 1536
    for d in js:
        it = fixtures[d["id"]]
        r = shipped[(d["id"], d["seed"])]
        m = m1[d["id"]]
        legal = json.loads(m["legal"]) if isinstance(m["legal"], str) else m["legal"]
        pr = json.loads(m["shipped"]) if isinstance(m["shipped"], str) else m["shipped"]
        priors = {f"{a},{b}": p for (a, b), p in zip(legal, pr)}
        rounds = json.loads(r["rounds"]) if isinstance(r["rounds"], str) else r["rounds"]
        step, move = A.rule(Board.from_moves(it["moves"]), d["recorded"], rounds, priors)
        assert (step, move) == (d["step"], d["move"]), (d["id"], d["seed"])

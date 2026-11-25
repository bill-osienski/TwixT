"""Hard defence diagnostic (card revision 2): the model-free checks C1-C6 run on trial fixtures (indices >= 1,000,000)
and reject planted defects; the measurement gates are closed. Model-free (C3's network has random weights).

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_checks.py
"""
import copy
import pathlib
import re

import pytest

from scripts.GPU.alphazero import hdd_checks as C
from scripts.GPU.alphazero import hdd_generate as G

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRIAL = 1_000_000


@pytest.fixture(scope="module")
def recs():
    out = []
    for col in ("black", "red"):
        for i in range(40):
            g = G.process_game(col, TRIAL + i, pairs=False)
            for cls, f in g["fixtures"].items():
                out.append(dict(f, id=f"{col}/{i}/{cls}", colour=col))
            if sum(r["colour"] == col for r in out) >= 3:
                break
    assert {r["colour"] for r in out} == {"black", "red"}
    return out


def test_THE_MEASUREMENT_GATES_ARE_CLOSED():
    text = (ROOT / "tests/hdd/hard_defence_diag_authorization.mjs").read_text()
    assert re.findall(r"export const (\w+) = (\w+);", text) == [
        ("HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED", "false"), ("HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED", "false")]


def test_C1_C6_C2LEMMA_PASS_ON_TRUE_FIXTURES(recs):
    assert C.c1(recs, [])["status"] == "PASS"
    assert C.c6(recs, 2)["status"] == "PASS"
    r = C.c2lemma(recs, 2)
    assert r["status"] == "PASS" and r["property_creating_moves"] > 0


def test_C1_AND_C6_REJECT_PLANTED_DEFECTS(recs):
    bad = copy.deepcopy(recs[0])
    bad["links"] = bad["links"][1:]
    assert C.c1([bad], [])["status"] == "FAIL"
    bad = copy.deepcopy(recs[0])
    L = bad["L"]
    bad["A"], bad["L"] = bad["A"] + [L[0]], L[1:]        # a losing reply relabelled acceptable
    assert C.c6([bad], 1)["status"] == "FAIL"


def test_C4_TWIN_IS_THE_CLOCKWISE_ROTATION_AND_ENCODES_IDENTICALLY(recs, tmp_path):
    black = [r for r in recs if r["to_move"] == "black"]
    assert black
    tw = C.twin_state(black[0])
    s = C._ref_state(black[0]["moves"])
    assert tw.to_move == "red" and tw.ply == s.ply
    assert {(c, 23 - r): {"red": "black", "black": "red"}[col] for (r, c), col in s.pegs.items()} == dict(tw.pegs)
    assert C.c4(recs, tmp_path)["status"] == "PASS"


def test_C3_RECEPTIVE_FIELD_ON_A_RANDOM_NETWORK():
    r = C.c3([])
    assert r["status"] == "PASS"
    assert not any(r["field"]["distance_14_changes_probe"]) and any(r["field"]["distance_13_changes_probe"])

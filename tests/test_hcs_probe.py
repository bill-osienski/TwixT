"""Hard context-sensitivity probe, model-free build (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md,
revision 1): the item constructor and its product-side JS check, the feasibility pricing, the freeze, the lockstep-first
scoring orchestration, the teacher's raw-logit readout (twixtbot's real game and naf with a FAKE evaluator), Hard's
scorer through its public entry with a FAKE session, and the frozen analyser. No network, teacher weights or Hard model
is loaded; no feasibility, construction or scoring run is made.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hcs_probe.py
"""
import collections
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

from scripts.GPU.alphazero import hcs_analyse as AN
from scripts.GPU.alphazero import hcs_probe as Q
from scripts.GPU.alphazero import hcs_teacher as TE
from scripts.GPU.alphazero import hpc_pairs as H
from scripts.GPU.alphazero import htb_pilot as P
from scripts.GPU.alphazero import twixtbot_adapter as A
from scripts.GPU.alphazero.game.twixt_state import TwixtState
from scripts.GPU.alphazero.hdd_board import BLACK, KN, N, RED, Board, cell, chebyshev, legal_for, rc

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLONE = pathlib.Path(os.path.expanduser("~/twixt-cache/htb-teacher/twixtbot-ui"))
needs_clone = pytest.mark.skipif(not (CLONE / "src/backend/twixt.py").exists(), reason="pinned twixtbot clone absent")
DEV_NS = "hcs-tests/not-a-sample"

# The hand-built fixtures (the same moves as tests/hdd/test_hcs.mjs): red (O) to move in P0; black (D) chooses A or B.
P0A = [[18, 10], [5, 10], [2, 2], [6, 14]]
_RED = [[9, 12], [11, 13], [13, 12], [15, 13], [17, 12], [19, 13], [21, 12]]
_BLK = [[5, 3], [7, 3], [9, 3], [11, 3], [13, 3], [15, 3], [17, 3]]
P0B = [m for pair in zip(_RED, _BLK) for m in pair]


def _item(id_, stream, P0, A_, B_, x1, x2, colour="black", ply=None):
    return {"id": id_, "stream": stream, "colour": colour, "ply": ply or len(P0), "P0": P0, "A": A_, "B": B_,
            "x1": x1, "x2": x2, "P1": [*P0, x1], "P2": [*P0, x2]}


def _check(P0, A_, B_, x1, x2, stream="distant"):
    b0 = Board.from_moves(P0)
    return Q.check_edit(stream, P0, b0, cell(*x1), cell(*x2), cell(*A_), cell(*B_), BLACK)


# ---------------------------------------------------------------------- gates and namespaces

def _evidence_snapshot():
    """Every file under the three stage directories, with its sha256: a refusal must change none of them. (Before
    entry 100 these tests asserted that the directories did not exist; that held only before the feasibility run.)"""
    snap = {}
    for rel in (Q.FEAS_REL, Q.FEAS_RUN_REL, Q.SAMPLE_REL, Q.SCORE_REL):
        d = ROOT / rel
        snap[rel] = sorted((str(f.relative_to(ROOT)), hashlib.sha256(f.read_bytes()).hexdigest())
                           for f in d.rglob("*") if f.is_file()) if d.exists() else None
    return snap


def test_ALL_THREE_GATES_ARE_CLOSED_AND_EVERY_ENTRY_REFUSES(capsys):
    before = _evidence_snapshot()
    text = (ROOT / Q.GATE_REL).read_text()
    for g in Q.GATES.values():
        assert f"{g} = False\n" in text
    assert "= True" not in text
    for stage in Q.GATES:
        assert not Q.gate_open(stage)
    assert not TE.gate_open()
    assert Q.main(["feasibility"]) == 4
    assert Q.main(["construct"]) == 4
    assert Q.main(["score", "--teacher-python", "x", "--clone-root", "x", "--model-dir", "x"]) == 4
    assert TE.main(["lockstep", "--items", "x", "--clone-root", "x", "--out", "/nonexistent/x"]) == 4
    assert _evidence_snapshot() == before
    assert not (ROOT / Q.SCORE_REL).exists()


def test_NAMESPACES_ARE_NEW_AND_SEPARATE_BY_STAGE_AND_STREAM():
    seeds = {(st, s): Q._seed(f"{Q.stream_ns(s, f'{Q.NS}/{st}')}/red/game 0/draw")
             for st in ("feasibility", "sample") for s in Q.STREAMS}
    assert len(set(seeds.values())) == 6
    assert Q.NS == "hard-context-sensitivity/20261130" and "hard-policy-context" not in Q.NS
    assert H.game_of(0) == ("red", 0) and H.game_of(1) == ("black", 0)


def test_THE_DRAWN_PLY_IS_IN_BAND_WITH_O_TO_MOVE():
    import random
    rng = random.Random(1)
    for D in (RED, BLACK):
        for L in (22, 40, 300):
            for _ in range(50):
                t = Q.draw_ply(L, D, rng)
                assert 20 <= t <= min(120, L - 1)
                assert (t % 2 == 0) == (D == BLACK)      # O = other(D) to move at t; red moves at even plies
    assert Q.draw_ply(20, RED, rng) is None and Q.draw_ply(21, RED, rng) is None   # L = 21: only ply 20, red to move
    assert Q.draw_ply(21, BLACK, rng) == 20


# ---------------------------------------------------------------------- the cell rules

def test_THE_CANDIDATE_FAR_AND_LOCAL_RULES_ON_A_HAND_BOARD():
    b = Board.from_moves(P0A)                     # red to move; D = black
    C = Q.candidates(b, BLACK, (cell(6, 14), cell(2, 2)))
    for x in range(N * N):
        want = (legal_for(b.peg, x, BLACK) and min(chebyshev(x, cell(6, 14)), chebyshev(x, cell(2, 2))) <= 3
                and any(b.peg[j] == BLACK for j in KN[x]))
        assert (x in C) == want
    assert C and all(any(b.peg[j] == BLACK for j in KN[x]) for x in C)
    A_, B_ = cell(5, 12), cell(4, 14)
    F = Q.far_cells(b, RED, A_, B_)
    assert F and all(chebyshev(x, A_) >= 14 and chebyshev(x, B_) >= 14 and legal_for(b.peg, x, RED)
                     and any(b.peg[j] == RED for j in KN[x]) for x in F)
    assert cell(20, 11) in F and cell(20, 4) not in F       # (20, 4) is a knight's move from no red peg
    Lc = Q.local_cells(b, RED, A_, B_)
    assert Lc and all(chebyshev(x, A_) <= 3 and x not in (A_, B_) and legal_for(b.peg, x, RED) for x in Lc)


def test_A_FAR_LINK_INSIDE_THE_WINDOW_IS_REJECTED_AND_A_CLEAN_PAIR_PASSES():
    assert _check(P0A, [5, 12], [4, 14], [20, 11], [20, 4]) == "window"    # the link lands on (18,10), 13 rows away
    assert _check(P0A, [5, 12], [4, 14], [21, 20], [20, 4]) == "ok"
    assert _check(P0A, [5, 12], [4, 14], [9, 4], [20, 4]) == "distance"


def test_A_CONNECTIVITY_ONLY_CHANGE_INSIDE_THE_WINDOW_IS_REJECTED():
    """x1 joins a red chain to the bottom edge 18+ rows from A: inside the window only the connectivity plane moves."""
    assert _check(P0B, [3, 12], [2, 9], [23, 13], [23, 2]) == "window"
    t1, t2 = H.tensor(P0B + [[23, 13]]), H.tensor(P0B + [[23, 2]])
    w = (slice(None), slice(0, 17), slice(0, 24))
    differ = sorted(set(np.argwhere(t1[w] != t2[w])[:, 0].tolist()))
    assert differ == [25] and all(ch >= 24 for ch in differ)


def test_PYTHON_AND_THE_PRODUCT_JS_CHECK_AGREE_ON_THE_FIXTURES():
    items = [_item("distant/ok", "distant", P0A, [5, 12], [4, 14], [21, 20], [20, 4]),
             _item("distant/link", "distant", P0A, [5, 12], [4, 14], [20, 11], [20, 4]),
             _item("distant/conn", "distant", P0B, [3, 12], [2, 9], [23, 13], [23, 2]),
             _item("same/0", "same", P0A, [5, 12], [4, 14], [21, 20], [21, 20]),
             _item("local/0", "local", P0A, [5, 12], [4, 14], [6, 11], [3, 13])]
    res = Q.js_check(items)["results"]
    assert [r["ok"] for r in res] == [True, False, False, True, True]
    assert res[1]["window_identity"] is False and res[2]["window_identity"] is False
    py = [_check(it["P0"], it["A"], it["B"], it["x1"], it["x2"], it["stream"]) == "ok" for it in items]
    assert py == [r["ok"] for r in res]


# ---------------------------------------------------------------------- items from real heuristic games

@pytest.mark.parametrize("stream", Q.STREAMS)
def test_REAL_ITEMS_MEET_THEIR_DEFINITION_AND_THE_JS_CHECK(stream):
    found = []
    for g in range(6):
        it, outcome, _ = Q.build_item(stream, g, DEV_NS)
        assert outcome in Q.GAME_STEPS
        if it:
            found.append(it)
        if len(found) == 2:
            break
    assert len(found) == 2
    for it in found:
        assert it == Q.build_item(stream, it["game"], DEV_NS)[0]            # deterministic
        assert it["colour"] == H.game_of(it["game"])[0] and it["P0"] == Q.game_moves(stream, it["game"], DEV_NS)[:it["ply"]]
        b1, b2 = Board.from_moves(it["P1"]), Board.from_moves(it["P2"])
        D = RED if it["colour"] == "red" else BLACK
        assert b1.to_move == D == b2.to_move and b1.winner() is None and b2.winner() is None
        A_, B_, x1, x2 = (cell(*it[k]) for k in ("A", "B", "x1", "x2"))
        assert all(legal_for(b.peg, y, D) for b in (b1, b2) for y in (A_, B_))
        if stream == "same":
            assert x1 == x2
        else:
            assert x1 != x2
        if stream == "local":
            assert max(chebyshev(x1, A_), chebyshev(x2, A_)) <= 3
        else:
            assert min(chebyshev(x, y) for x in (x1, x2) for y in (A_, B_)) >= 14
            assert H.windows_equal(H.tensor(it["P1"]), H.tensor(it["P2"]), [rc(A_), rc(B_)], 13)
    assert all(r["ok"] for r in Q.js_check(found)["results"])


def test_CONSTRUCTION_FREEZES_EXACTLY_THE_QUOTA_AND_REPLACES_JS_REJECTIONS():
    calls = []

    def js(items, timeout=None):
        calls.append([i["id"] for i in items])
        return {"results": [{"id": i["id"], "ok": not (i["game"] == 0)} for i in items], "seconds": 0.01}

    seen = set()
    r = Q.run_stream("same", None, 3, DEV_NS, seen, js=js)
    assert r["usable"] == 3 and r["quota_met"] and len(r["items"]) == 3
    assert [x["id"] for x in r["js_rejected"]] == ["same/0000"]
    assert len(calls) == 2 and len(calls[1]) == 1                      # the replacement batch is exactly one item
    assert [i["game"] for i in r["items"]] == sorted(i["game"] for i in r["items"])
    assert all(k in seen for it in r["items"] for k in it["keys"])


def test_A_DUPLICATE_POSITION_IS_NOT_TAKEN_TWICE():
    it, _, _ = Q.build_item("distant", 0, DEV_NS)
    again, outcome, _ = Q.build_item("distant", 0, DEV_NS, frozenset(it["keys"]))
    assert again is None and outcome == "duplicate"


# ---------------------------------------------------------------------- feasibility pricing (card §3, revision 1)

def _stream(games, py_items, usable, py_s, js_s):
    return {"games_tried": games, "python_items": py_items, "usable": usable, "python_s": py_s, "js_s": js_s,
            "js_rejected": [{}] * (py_items - usable)}


def test_PRICING_IS_BY_STREAM_AND_INCLUDES_THE_JS_TIME():
    st = {"distant": _stream(40, 30, 28, 20.0, 8.0), "same": _stream(10, 9, 9, 4.0, 0.5),
          "local": _stream(10, 10, 10, 4.0, 1.0)}
    p = Q.price(st, False)
    assert p["verdict"] == "FEASIBLE" and p["projection_established"]
    assert p["by_stream"]["distant"]["projected_s"] == round(200 * 28.0 / 28, 1)
    assert p["by_stream"]["same"]["projected_s"] == round(16 * 4.5 / 9, 1)
    assert p["by_stream"]["local"]["projected_s"] == round(16 * 5.0 / 10, 1)
    assert p["projected_total_s"] == round(200.0 + 8.0 + 8.0, 1)
    assert p["by_stream"]["distant"]["yield_usable"] == 0.7 and p["by_stream"]["distant"]["projected_games"] == 286


def test_A_STREAM_WITH_NO_USABLE_ITEM_LEAVES_THE_PROJECTION_UNESTABLISHED():
    st = {"distant": _stream(40, 30, 28, 20.0, 8.0), "same": _stream(10, 0, 0, 4.0, 0.0),
          "local": _stream(10, 10, 10, 4.0, 1.0)}
    p = Q.price(st, False)
    assert p["verdict"] == "PROJECTION_NOT_ESTABLISHED" and not p["projection_established"]
    assert p["projected_total_s"] is None and p["by_stream"]["same"]["projected_s"] is None
    assert "cannot be established" in p["by_stream"]["same"]["projection"] or "NOT ESTABLISHED" in p["by_stream"]["same"]["projection"]
    assert any("cannot be established" in r for r in p["reasons"])


def test_LOW_YIELD_A_LONG_PROJECTION_OR_THE_CAP_STOP_IT():
    ok_ctrl = {"same": _stream(10, 9, 9, 4.0, 0.5), "local": _stream(10, 10, 10, 4.0, 1.0)}
    assert Q.price({"distant": _stream(40, 9, 9, 20.0, 1.0), **ok_ctrl}, False)["verdict"] == "STOP_INFEASIBLE"
    assert Q.price({"distant": _stream(40, 10, 10, 20.0, 1.0), **ok_ctrl}, False)["verdict"] == "FEASIBLE"
    assert Q.price({"distant": _stream(40, 20, 20, 200.0, 2.0), **ok_ctrl}, False)["verdict"] == "STOP_INFEASIBLE"
    assert Q.price({"distant": _stream(40, 30, 28, 20.0, 8.0), **ok_ctrl}, True)["verdict"] == "STOP_INFEASIBLE"
    p = Q.price({"distant": _stream(40, 0, 0, 20.0, 0.0), **ok_ctrl}, False)
    assert p["verdict"] == "STOP_INFEASIBLE" and not p["projection_established"]


class _Clock:
    """A fake monotonic clock: only the fakes below move it."""

    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _fake_build(clock, per_game=1.0):
    def build(stream, g, ns, seen):
        clock.t += per_game
        return {"id": f"{stream}/{g:04d}", "stream": stream, "game": g, "keys": [f"{ns}/{stream}/{g}"]}, "accepted_py", {}
    return build


def _fake_js(clock, cost=lambda items: 0.5, timeouts=None):
    def js(items, timeout=None):
        if timeouts is not None:
            timeouts.append(timeout)
        clock.t += cost(items)
        return {"results": [{"id": i["id"], "ok": True} for i in items], "seconds": 0.0}
    return js


FIXED = {"distant": 40, "same": 10, "local": 10}


def test_FAKE_CLOCK_WITHIN_THE_BUDGET_THE_FIXED_PILOT_IS_FEASIBLE_AND_EACH_JS_BATCH_GETS_THE_REMAINING_BUDGET(tmp_path):
    """The control for the regression below: 60 games at 1 s and three JS batches at 0.5 s end at 61.5 s of 600."""
    clock, timeouts = _Clock(), []
    rec = Q.run_feasibility(root=_tmp_root(tmp_path, "feasibility"), ns=DEV_NS, games=FIXED, clock=clock,
                            build=_fake_build(clock), js=_fake_js(clock, timeouts=timeouts))
    assert rec["verdict"] == "FEASIBLE" and not rec["cap_reached"]
    assert timeouts == [600 - 40, 600 - 40.5 - 10, 600 - 51 - 10]       # the remaining budget, not a fixed timeout
    assert rec["by_stream"]["distant"]["js_s"] == 0.5 and rec["wall_s"] == 61.5


def test_FAKE_CLOCK_A_FINAL_JS_BATCH_CROSSING_THE_DEADLINE_CANNOT_PRODUCE_FEASIBLE(tmp_path):
    """Regression (feasibility fix): every game is tried and every item passes, but the last (local) JS batch ends past
    600 s. The stream and the re-check before the verdict both see it; the verdict is STOP_INFEASIBLE, not FEASIBLE."""
    clock = _Clock()
    cost = lambda items: 600.0 if items[0]["stream"] == "local" else 0.5
    rec = Q.run_feasibility(root=_tmp_root(tmp_path, "feasibility"), ns=DEV_NS, games=FIXED, clock=clock,
                            build=_fake_build(clock), js=_fake_js(clock, cost=cost))
    assert rec["verdict"] == "STOP_INFEASIBLE" and rec["cap_reached"]
    assert rec["streams"]["local"]["cap_reached"] and rec["by_stream"]["local"]["usable"] == 10
    assert any("cap was reached" in r for r in rec["reasons"])
    assert json.loads((tmp_path / Q.FEAS_REL / "record.json").read_text())["verdict"] == "STOP_INFEASIBLE"


def test_FAKE_CLOCK_THE_DEADLINE_IS_CHECKED_AGAIN_BEFORE_THE_VERDICT(tmp_path, monkeypatch):
    """Even if every stream reported in time, a clock past the deadline at verdict time stops it."""
    clock = _Clock()
    real = Q.run_stream

    def late(*a, **k):
        r = real(*a, **k)
        if a[0] == "local":
            clock.t += 10_000
            r["cap_reached"] = False               # a stream that failed to notice: the re-check must still catch it
        return r
    monkeypatch.setattr(Q, "run_stream", late)
    rec = Q.run_feasibility(root=_tmp_root(tmp_path, "feasibility"), ns=DEV_NS, games=FIXED, clock=clock,
                            build=_fake_build(clock), js=_fake_js(clock))
    assert rec["verdict"] == "STOP_INFEASIBLE" and rec["cap_reached"] and rec["verdict_deadline_check_s"] > 600


def test_FAKE_CLOCK_NO_JS_BATCH_STARTS_AFTER_THE_BUDGET_AND_A_JS_TIMEOUT_STOPS_IT(tmp_path):
    clock, calls = _Clock(), []

    def js(items, timeout=None):
        calls.append(items[0]["stream"])
        return {"results": [{"id": i["id"], "ok": True} for i in items], "seconds": 0.0}
    rec = Q.run_feasibility(root=_tmp_root(tmp_path / "a", "feasibility"), ns=DEV_NS, games=FIXED, clock=clock,
                            build=_fake_build(clock, per_game=15.0), js=js)
    assert rec["verdict"] == "STOP_INFEASIBLE" and calls == []             # 40 games x 15 s spend the budget first
    assert rec["streams"]["distant"]["js_not_checked"] == 40 and rec["by_stream"]["distant"]["usable"] == 0

    clock = _Clock()

    def js_timeout(items, timeout=None):
        clock.t += timeout
        raise subprocess.TimeoutExpired("node", timeout)
    rec = Q.run_feasibility(root=_tmp_root(tmp_path / "b", "feasibility"), ns=DEV_NS, games=FIXED, clock=clock,
                            build=_fake_build(clock), js=js_timeout)
    assert rec["verdict"] == "STOP_INFEASIBLE" and rec["streams"]["distant"]["js_not_checked"] == 40


def _tmp_root(tmp_path, open_stage=None):
    (tmp_path / pathlib.Path(Q.GATE_REL).parent).mkdir(parents=True)
    (tmp_path / Q.GATE_REL).write_text("".join(f"{g} = {'True' if s == open_stage else 'False'}\n"
                                               for s, g in Q.GATES.items()))
    (tmp_path / pathlib.Path(Q.CARD).parent).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / Q.CARD, tmp_path / Q.CARD)
    return tmp_path


def test_THE_FEASIBILITY_ENTRY_WITH_ITS_GATE_OPEN_PRICES_ALL_THREE_STREAMS_ONCE(tmp_path):
    root = _tmp_root(tmp_path, "feasibility")
    rec = Q.run_feasibility(root=root, ns=DEV_NS, games={"distant": 3, "same": 2, "local": 2})
    assert set(rec["by_stream"]) == set(Q.STREAMS) and rec["verdict"] in ("FEASIBLE", "STOP_INFEASIBLE",
                                                                         "PROJECTION_NOT_ESTABLISHED")
    for s in Q.STREAMS:
        row = rec["by_stream"][s]
        assert row["games_tried"] == {"distant": 3, "same": 2, "local": 2}[s] and row["js_s"] > 0
        assert rec["streams"][s]["outcomes"] and sum(rec["streams"][s]["outcomes"].values()) == row["games_tried"]
    saved = json.loads((root / Q.FEAS_REL / "record.json").read_text())
    assert saved["namespace"] == f"{DEV_NS}/feasibility" and saved["card_sha256"] == hashlib.sha256(
        (ROOT / Q.CARD).read_bytes()).hexdigest()
    assert json.loads((root / Q.FEAS_REL / "pilot_items.json").read_text())["note"].startswith("FEASIBILITY PILOT ONLY")
    with pytest.raises(Q.Refused):
        Q.run_feasibility(root=root, ns=DEV_NS, games={"distant": 1, "same": 1, "local": 1})


_CLEAN_OUTER = {"inner_exit": 0, "outcome": "COMPLETED", "outer_exit": 0, "gate_restored": True, "survivors": "",
                "record_by": "script"}


def _construct_root(tmp_path, verdict="FEASIBLE", outer=None, pilot=None):
    """A gate-open (construct) temporary root with a feasibility record, its pilot items and the wrapper's outer.json."""
    root = _tmp_root(tmp_path, "construct")
    (root / Q.FEAS_REL).mkdir(parents=True)
    (root / Q.FEAS_RUN_REL).mkdir(parents=True)
    raw = json.dumps({"note": "FEASIBILITY PILOT ONLY", "items": pilot or []}).encode()
    (root / Q.FEAS_REL / "pilot_items.json").write_bytes(raw)
    (root / Q.FEAS_REL / "record.json").write_text(json.dumps(
        {"verdict": verdict, "cap_reached": False, "pilot_items_sha256": hashlib.sha256(raw).hexdigest()}))
    (root / Q.FEAS_RUN_REL / "outer.json").write_text(json.dumps(outer or _CLEAN_OUTER))
    for rel in Q.SCORING_CODE:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    return root


def test_CONSTRUCT_REFUSES_WITHOUT_A_COMMITTED_FEASIBLE_RECORD_AND_FREEZES_EXACT_COUNTS(tmp_path):
    root = _construct_root(tmp_path / "a")
    with pytest.raises(Q.Refused, match="not committed"):
        Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: False)
    with pytest.raises(Q.Refused, match="not FEASIBLE"):
        Q.run_construct(root=_construct_root(tmp_path / "b", verdict="PROJECTION_NOT_ESTABLISHED"), ns=DEV_NS,
                        committed=lambda r, rel: True)
    for i, bad in enumerate(({"outcome": "TIMEOUT"}, {"outer_exit": 5}, {"gate_restored": False},
                             {"survivors": "123 "}, {"record_by": "wrapper"})):
        with pytest.raises(Q.Refused, match="did not complete cleanly"):
            Q.run_construct(root=_construct_root(tmp_path / f"c{i}", outer={**_CLEAN_OUTER, **bad}),
                            ns=DEV_NS, committed=lambda r, rel: True)
    assert not (root / Q.SAMPLE_REL).exists()
    rec = Q.run_construct(root=root, ns=DEV_NS, quota={"distant": 3, "same": 1, "local": 2},
                          committed=lambda r, rel: True)
    assert rec["status"] == "FROZEN" and rec["counts"] == {"distant": 3, "same": 1, "local": 2}
    raw = (root / Q.SAMPLE_REL / "items.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == rec["items_sha256"]
    assert rec["namespace"] == f"{DEV_NS}/sample" and rec["cap_s"] == 1800 and not rec["cap_reached"]
    assert rec["excluded"]["development_items"] == 12 and rec["excluded"]["pilot_items"] == 0
    with pytest.raises(Q.Refused, match="one-shot"):
        Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True)


def test_CONSTRUCTION_RECORDS_THE_SCORING_CODE_AND_ANALYSER_HASHES(tmp_path):
    root = _construct_root(tmp_path)
    clock = _Clock()
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock,
                          build=_fake_build(clock), js=_fake_js(clock), exclude=_no_exclusions)
    assert set(rec["scoring_code_sha256"]) == set(Q.SCORING_CODE)
    for rel in Q.SCORING_CODE:
        assert rec["scoring_code_sha256"][rel] == hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    assert "scripts/GPU/alphazero/hcs_analyse.py" in Q.SCORING_CODE and "tests/hdd/hcs_hard_score.mjs" in Q.SCORING_CODE
    (root / Q.SAMPLE_REL / "record.json").unlink()
    (root / Q.SAMPLE_REL / "items.json").unlink()
    (root / Q.SAMPLE_REL).rmdir()
    (root / "scripts/GPU/alphazero/hcs_analyse.py").unlink()
    with pytest.raises(Q.Refused, match="scoring code"):          # a missing file refuses; it is never skipped
        Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock, build=_fake_build(clock),
                        js=_fake_js(clock), exclude=_no_exclusions)


# ---------------------------------------------------------------------- construction under the 30-minute cap

def _no_exclusions(root):
    return {"keys": set(), "development_items": 0, "development_keys": 0, "pilot_items": 0, "pilot_keys": 0}


def test_FAKE_CLOCK_CONSTRUCTION_WITHIN_THE_CAP_FREEZES_200_16_16_AND_EACH_JS_BATCH_GETS_THE_REMAINING_BUDGET(tmp_path):
    """The control for the regression below: 232 games at 1 s and three JS batches at 0.5 s end at 233.5 s of 1,800."""
    clock, timeouts = _Clock(), []
    root = _construct_root(tmp_path)
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock,
                          build=_fake_build(clock), js=_fake_js(clock, timeouts=timeouts), exclude=_no_exclusions)
    assert rec["status"] == "FROZEN" and not rec["cap_reached"] and rec["counts"] == Q.QUOTA
    assert timeouts == [1800 - 200, 1800 - 200.5 - 16, 1800 - 217 - 16]
    assert rec["wall_s"] == 233.5 and rec["freeze_deadline_check_s"] == 233.5
    assert (root / Q.SAMPLE_REL / "items.json").exists()


def test_FAKE_CLOCK_A_FINAL_JS_BATCH_CROSSING_THE_CAP_CANNOT_PRODUCE_FROZEN(tmp_path):
    """Regression (construction): every stream meets its quota and every item passes, but the last (local) JS batch
    ends past 1,800 s. The stream and the re-check before the freeze both see it: STOP_CAP, and nothing is frozen."""
    clock = _Clock()
    root = _construct_root(tmp_path)
    cost = lambda items: 1800.0 if items[0]["stream"] == "local" else 0.5
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock,
                          build=_fake_build(clock), js=_fake_js(clock, cost=cost), exclude=_no_exclusions)
    assert all(rec["streams"][s]["quota_met"] for s in Q.STREAMS)
    assert rec["status"] == "STOP_CAP" and rec["cap_reached"] and "items_sha256" not in rec
    assert not (root / Q.SAMPLE_REL / "items.json").exists()
    assert json.loads((root / Q.SAMPLE_REL / "record.json").read_text())["status"] == "STOP_CAP"


def test_FAKE_CLOCK_THE_CAP_IS_CHECKED_AGAIN_BEFORE_THE_FREEZE(tmp_path, monkeypatch):
    clock = _Clock()
    real = Q.run_stream

    def late(*a, **k):
        r = real(*a, **k)
        if a[0] == "local":
            clock.t += 10_000
            r["cap_reached"] = False               # a stream that failed to notice: the re-check must still catch it
        return r
    monkeypatch.setattr(Q, "run_stream", late)
    root = _construct_root(tmp_path)
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock,
                          build=_fake_build(clock), js=_fake_js(clock), exclude=_no_exclusions)
    assert rec["status"] == "STOP_CAP" and rec["freeze_deadline_check_s"] > 1800
    assert not (root / Q.SAMPLE_REL / "items.json").exists()


def test_FAKE_CLOCK_NO_CONSTRUCTION_JS_BATCH_STARTS_AFTER_THE_CAP(tmp_path):
    clock, calls = _Clock(), []

    def js(items, timeout=None):
        calls.append(items[0]["stream"])
        return {"results": [{"id": i["id"], "ok": True} for i in items], "seconds": 0.0}
    root = _construct_root(tmp_path)
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock,
                          build=_fake_build(clock, per_game=10.0), js=js, exclude=_no_exclusions)
    assert rec["status"] == "STOP_CAP" and calls == [] and rec["streams"]["distant"]["js_not_checked"] > 0
    assert not (root / Q.SAMPLE_REL / "items.json").exists()


def test_EXCLUDED_ITEMS_ARE_DROPPED_AS_DUPLICATES_AND_REPLACED(tmp_path):
    """An item equal to a development or pilot item is dropped (card §2.3 dedup) and the next game replaces it."""
    clock = _Clock()

    def build(stream, g, ns, seen):
        k = f"{stream}/{g}"
        if k in seen:
            return None, "duplicate", {}
        return {"id": f"{stream}/{g:04d}", "stream": stream, "game": g, "keys": [k]}, "accepted_py", {}
    ex = lambda root: {"keys": {"distant/0", "same/3"}, "development_items": 1, "development_keys": 1,
                       "pilot_items": 1, "pilot_keys": 1}
    root = _construct_root(tmp_path)
    rec = Q.run_construct(root=root, ns=DEV_NS, committed=lambda r, rel: True, clock=clock, build=build,
                          js=_fake_js(clock), exclude=ex)
    assert rec["status"] == "FROZEN" and rec["counts"] == Q.QUOTA
    assert rec["streams"]["distant"]["outcomes"]["duplicate"] == 1 and rec["streams"]["distant"]["games_tried"] == 201
    assert rec["streams"]["same"]["outcomes"]["duplicate"] == 1 and rec["streams"]["same"]["games_tried"] == 17
    frozen = json.loads((root / Q.SAMPLE_REL / "items.json").read_text())["items"]
    assert not {k for it in frozen for k in it["keys"]} & {"distant/0", "same/3"}


def test_THE_REAL_EXCLUSION_SET_IS_THE_12_DEVELOPMENT_AND_60_PILOT_ITEMS():
    ex = Q.excluded_keys(ROOT)
    assert ex["development_items"] == 12 and ex["pilot_items"] == 60
    assert ex["pilot_keys"] == 40 * 2 + 10 + 10 * 2 and len(ex["keys"]) == ex["development_keys"] + ex["pilot_keys"]
    assert Q.DEV_CHECK_NS != f"{Q.NS}/sample" and not Q.DEV_CHECK_NS.startswith(Q.NS)


# ---------------------------------------------------------------------- admission and orchestration

def _items_for(n_d=200, n_s=16, n_l=16):
    mk = lambda s, n: [{"id": f"{s}/{i:04d}", "stream": s, "colour": "red" if i % 2 == 0 else "black",
                        "ply": 20 + i % 100, "A": [5, 5], "B": [6, 6]} for i in range(n)]
    return mk("distant", n_d) + mk("same", n_s) + mk("local", n_l)


def test_ADMISSION_ANY_CONTROL_LOCKSTEP_FAILURE_OR_MORE_THAN_FOUR_DISTANT_DROPS_IS_VOID():
    items = _items_for()
    ok = {it["id"]: {"ok": True, "reasons": []} for it in items}
    assert Q.admit(items, ok)["void"] == [] and len(Q.admit(items, ok)["admitted"]) == 232
    four = {**ok, **{f"distant/{i:04d}": {"ok": False, "reasons": ["x"]} for i in range(4)}}
    a = Q.admit(items, four)
    assert a["void"] == [] and len(a["dropped_distant"]) == 4 and len(a["admitted"]) == 228
    five = {**four, "distant/0004": {"ok": False, "reasons": ["x"]}}
    assert Q.admit(items, five)["void"]
    for ctrl in ("same/0003", "local/0015"):
        assert Q.admit(items, {**ok, ctrl: {"ok": False, "reasons": ["x"]}})["void"]


def test_THE_EVALUATION_ORDER_IS_SEEDED_AND_COVERS_EVERY_UNIT_ONCE():
    items = _items_for(5, 1, 1)
    o = Q.evaluation_order(items)
    assert sorted(map(tuple, o)) == sorted((it["id"], p) for it in items for p in ("P1", "P2"))
    assert o == Q.evaluation_order(list(reversed(items)))


class _Fakes:
    def __init__(self, lock_fail=()):
        self.calls, self.lock_fail = [], set(lock_fail)

    def lockstep(self, items_path, out):
        self.calls.append("lockstep")
        items = json.loads(items_path.read_text())["items"]
        rec = {"items": {it["id"]: {"ok": it["id"] not in self.lock_fail, "reasons": []} for it in items}}
        out.write_text(json.dumps(rec))
        return rec

    def _units(self, items_path, admitted, order, leak):
        items = {it["id"]: it for it in json.loads(items_path.read_text())["items"]}
        adm = set(json.loads(admitted.read_text())["admitted"])
        units = []
        for i, pos in json.loads(order.read_text())["order"]:
            if i not in adm:
                continue
            it = items[i]
            d = (0.0 if it["stream"] == "same" else 1.0 if it["stream"] == "local" else leak) * (pos == "P2")
            units.append({"id": i, "pos": pos, "rawA": 1.0 + d, "rawB": 0.5, "pmA": 0.3, "pmB": 0.2, "top1": it["A"]})
        return {"units": units}

    def hard(self, items_path, admitted, order, out):
        self.calls.append("hard")
        return self._units(items_path, admitted, order, 0.0)

    def teacher(self, items_path, admitted, order, out):
        self.calls.append("teacher")
        return self._units(items_path, admitted, order, -2.0)          # g: 0.5 -> -1.5, a shift and a reversal


def _frozen_root(tmp_path, items):
    root = _tmp_root(tmp_path, "score")
    (root / Q.SAMPLE_REL).mkdir(parents=True)
    raw = Q._write_new(root / Q.SAMPLE_REL / "items.json", {"items": items})
    (root / Q.SAMPLE_REL / "record.json").write_text(json.dumps({"status": "FROZEN",
                                                                  "items_sha256": hashlib.sha256(raw).hexdigest()}))
    return root


def test_SCORING_RUNS_EVERY_LOCKSTEP_CHECK_BEFORE_EITHER_NETWORK_AND_STOPS_AT_A_VOID_ADMISSION(tmp_path):
    items = _items_for()
    f = _Fakes(lock_fail=["same/0000"])
    rec = Q.run_score(f, root=_frozen_root(tmp_path / "a", items), committed=lambda r, rel: True)
    assert rec["verdict"] == "VOID" and f.calls == ["lockstep"] and "no network was loaded" in rec["note"]
    f = _Fakes()
    rec = Q.run_score(f, root=_frozen_root(tmp_path / "b", items), committed=lambda r, rel: True)
    assert f.calls == ["lockstep", "hard", "teacher"]
    assert rec["verdict"] == "CONTEXT_SIGNAL" and rec["N"] == 200 and rec["S"] == 200
    with pytest.raises(Q.Refused):
        Q.run_score(_Fakes(), root=_frozen_root(tmp_path / "c", items[:-1]), committed=lambda r, rel: True)


# ---------------------------------------------------------------------- the teacher's raw readout (fake evaluator)

def _clone_modules():
    if str(CLONE) not in sys.path:
        sys.path.insert(0, str(CLONE))
    from src.backend import naf, twixt, point  # noqa: E402  (the clone's pure-Python game and input encoder)
    return naf, twixt, point.Point


def _marker(nips) -> float:
    a = nips.naf.astype(np.int64)
    w = (np.arange(a.shape[0])[:, None, None] + 1) * (np.arange(a.shape[1])[None, :, None] + 2) ** 2
    return float(np.sum(a * w) * 1e-7)


class _Poison:
    """A value output that fails on any use: the readout must discard it unread."""

    def __getattr__(self, k):
        raise AssertionError("the value output was read")

    def __float__(self):
        raise AssertionError("the value output was read")

    def __array__(self, *a, **k):
        raise AssertionError("the value output was read")


class _FakeEv:
    """ml laid out by twixtbot's OWN naf.policy_index_point: slot i holds 0.03 x + 0.001 y (+ a position marker)."""

    def __init__(self, naf):
        self.naf = naf

    def eval_one(self, packed):
        turn, nips = packed
        ml = [0.03 * p.x + 0.001 * p.y + _marker(nips)
              for p in (self.naf.policy_index_point(turn, i) for i in range(A.POLICY_N))]
        return _Poison(), ml


class _FakeNaf:
    def __init__(self, naf):
        self.real = naf

    def NetInputs(self, tb):
        return tb.turn, self.real.NetInputs(tb)


class _FakeTeacher(P.TwixtbotTeacher):
    def __init__(self, rt):            # never loads a network
        naf, twixt, Point = _clone_modules()
        self.rt = {"twixt": twixt, "Point": Point}
        self.naf = _FakeNaf(naf)
        self.ev = _FakeEv(naf)
        self.calls = 0


def _real_items():
    out = []
    for g in (0, 1):                                    # g = 0: D red; g = 1: D black
        it, _, _ = Q.build_item("distant", g, DEV_NS)
        out.append(it)
    assert [i["colour"] for i in out] == ["red", "black"]
    return out


@needs_clone
def test_TEACHER_AB_INDEXING_FOR_BOTH_COLOURS_AND_BOTH_ORIENTATIONS():
    naf, twixt, Point = _clone_modules()
    teacher = _FakeTeacher(None)
    for it in _real_items():
        for pos in ("P1", "P2"):
            u = TE.score_unit(teacher, it, pos)
            (ar, ac), (br, bc) = it["A"], it["B"]
            exp = {}
            for o in ("identity", "reflected"):
                tb = twixt.Game(allow_scl=False)
                for r, c in it[pos]:
                    c = 23 - c if o == "reflected" else c
                    tb.play(Point(c, r))
                exp[o] = _marker(naf.NetInputs(tb))
            assert exp["identity"] != exp["reflected"]
            assert u["rawA"] == pytest.approx(0.03 * ac + 0.001 * ar + exp["identity"], abs=1e-12)
            assert u["rawB"] == pytest.approx(0.03 * bc + 0.001 * br + exp["identity"], abs=1e-12)
            assert u["refA"] == pytest.approx(0.03 * (23 - ac) + 0.001 * ar + exp["reflected"], abs=1e-12)
            assert u["refB"] == pytest.approx(0.03 * (23 - bc) + 0.001 * br + exp["reflected"], abs=1e-12)
            s = TwixtState.from_moves([tuple(m) for m in it[pos]])
            legal = list(s.legal_moves())
            zi = np.array([0.03 * c + 0.001 * r for r, c in legal])
            zr = np.array([0.03 * (23 - c) + 0.001 * r for r, c in legal])
            pi, pr = np.exp(zi - zi.max()), np.exp(zr - zr.max())
            pi, pr = pi / pi.sum(), pr / pr.sum()
            ia, ib = legal.index(tuple(it["A"])), legal.index(tuple(it["B"]))
            assert u["pmA"] == pytest.approx(0.5 * (pi[ia] + pr[ia]), rel=1e-9)
            assert u["pmB"] == pytest.approx(0.5 * (pi[ib] + pr[ib]), rel=1e-9)
            top = max(legal, key=lambda m: (0.03 * m[1] + 0.001 * m[0], -m[0], -m[1]))
            assert u["top1"] == list(top) and u["colour"] == it["colour"]
    assert teacher.calls == 2 * 2 * 2


@needs_clone
def test_TEACHER_LOCKSTEP_PASSES_REAL_ITEMS_AND_FAILS_A_TAMPERED_ONE_WITHOUT_ANY_EVALUATION():
    naf, twixt, Point = _clone_modules()
    rt = TE._Runtime({"twixt": twixt, "Point": Point})
    items = _real_items()
    rec = TE.run_lockstep(items, rt)
    assert all(v["ok"] for v in rec["items"].values()) and rec["network_loaded"] is False
    bad = dict(items[0], id="bad/colour", colour="black")
    occupied = dict(items[1], id="bad/A", A=items[1]["P0"][-1])
    rec = TE.run_lockstep([bad, occupied], rt)
    assert not rec["items"]["bad/colour"]["ok"] and not rec["items"]["bad/A"]["ok"]


@needs_clone
def test_THE_TEACHER_ENTRY_WITH_THE_GATE_OPEN_LOCKSTEPS_THEN_SCORES_AND_REFUSES_A_VOID_ADMISSION(tmp_path):
    root = _tmp_root(tmp_path, "score")
    naf, twixt, Point = _clone_modules()
    items = _real_items()
    (tmp_path / "items.json").write_text(json.dumps({"items": items}))
    kw = dict(root=root, load_runtime=lambda c: ({"twixt": twixt, "Point": Point}, {"fake": True}),
              make_teacher=_FakeTeacher, env_check=lambda: {"fake": "env"})
    assert TE.main(["lockstep", "--items", str(tmp_path / "items.json"), "--clone-root", "x", "--out",
                    str(tmp_path / "lock.json")], **kw) == 0
    lock = json.loads((tmp_path / "lock.json").read_text())
    adm = Q.admit(items, lock["items"])
    (tmp_path / "adm.json").write_text(json.dumps(adm))
    (tmp_path / "order.json").write_text(json.dumps({"order": Q.evaluation_order(items)}))
    args = ["score", "--items", str(tmp_path / "items.json"), "--admitted", str(tmp_path / "adm.json"), "--order",
            str(tmp_path / "order.json"), "--clone-root", "x", "--out", str(tmp_path / "t.json")]
    assert TE.main(args, **kw) == 0
    rec = json.loads((tmp_path / "t.json").read_text())
    assert len(rec["units"]) == 4 and rec["evaluations"] == 8
    assert TE.main(args, **kw) == 4                                  # create-only
    (tmp_path / "vadm.json").write_text(json.dumps({"admitted": [], "void": ["x"]}))
    args[4] = str(tmp_path / "vadm.json")
    args[-1] = str(tmp_path / "t2.json")
    assert TE.main(args, **kw) == 4


# ---------------------------------------------------------------------- Hard's scorer through its public entry

def test_HARDS_SCORER_ENTRY_WITH_THE_GATE_OPEN_KEEPS_DISTANT_GAPS_FIXED_AND_A_LEAKY_FAKE_BREAKS_THE_PREMISE(tmp_path):
    root = _tmp_root(tmp_path, "score")
    items = []
    for s, n in (("distant", 3), ("same", 1), ("local", 2)):
        for g in range(8):
            it, _, _ = Q.build_item(s, g, DEV_NS)
            if it:
                items.append(it)
            if sum(i["stream"] == s for i in items) == n:
                break
    (tmp_path / "items.json").write_text(json.dumps({"items": items}))
    (tmp_path / "adm.json").write_text(json.dumps({"admitted": [i["id"] for i in items], "void": []}))
    (tmp_path / "order.json").write_text(json.dumps({"order": Q.evaluation_order(items)}))
    lock = {i["id"]: {"ok": True} for i in items}

    def run(out, leak):
        p = subprocess.run(["node", str(ROOT / "tests/hdd/hcs_fake.mjs"), str(root), "--leak", str(leak), "--",
                            "--items", str(tmp_path / "items.json"), "--admitted", str(tmp_path / "adm.json"),
                            "--order", str(tmp_path / "order.json"), "--model-dir", str(tmp_path), "--out", str(out)],
                           capture_output=True, text=True, cwd=ROOT, timeout=300)
        assert p.returncode == 0, p.stderr
        return json.loads(out.read_text())

    hard = run(tmp_path / "hard.json", 0)
    assert hard["runs"] == 4 * len(items)
    res = AN.analyse(items, lock, hard, hard)
    assert res["validity"]["hard_max_abs_delta_distant"] == 0.0
    assert res["validity"]["same_max_abs_delta"]["hard"] == 0.0 and not res["validity"]["premise_failures"]
    assert res["validity"]["local_moved"] == 2
    leaky = run(tmp_path / "leaky.json", 1)
    res = AN.analyse(items, lock, leaky, leaky)
    assert res["verdict"] == "VOID" and res["validity"]["premise_failures"]


# ---------------------------------------------------------------------- the analyser (card §4)

def _power_crit():
    spec = importlib.util.spec_from_file_location(
        "power", ROOT / "docs/superpowers/evidence/hard-context-sensitivity-planning/power.py")
    m = importlib.util.module_from_spec(spec)
    src = spec.loader.get_data(spec.origin).decode()
    exec(compile(src.split("\nfor n in (200, 300):")[0], spec.origin, "exec"), m.__dict__)
    return m.crit


def test_THE_BOUNDS_MATCH_THE_PLANNING_SCRIPT_AT_N_200():
    assert _power_crit()(200) == (28, 8, 12)
    assert AN.verdict(28, 8, 200)["verdict"] == "CONTEXT_SIGNAL"
    assert AN.verdict(27, 8, 200)["verdict"] == "UNRESOLVED"
    assert AN.verdict(28, 7, 200)["verdict"] == "UNRESOLVED"
    assert AN.verdict(12, 0, 200)["verdict"] == "SMALL"
    assert AN.verdict(13, 0, 200)["verdict"] == "UNRESOLVED"


@pytest.mark.parametrize("n", [196, 197, 198, 199, 200])
def test_THE_BOUNDS_USE_THE_ACTUAL_ADMITTED_N(n):
    s_min, r_min, s_small = _power_crit()(n)
    assert AN.verdict(s_min, r_min, n)["verdict"] == "CONTEXT_SIGNAL"
    assert AN.verdict(s_min - 1, r_min, n)["verdict"] != "CONTEXT_SIGNAL"
    assert AN.verdict(s_small, 0, n)["verdict"] == "SMALL" and AN.verdict(s_small + 1, 0, n)["verdict"] != "SMALL"
    assert AN.verdict(s_min, r_min, n)["N"] == n


def test_MARGINS_A_SHIFT_IS_AT_LEAST_LOG_2_AND_NEAR_TIES_NEVER_REVERSE():
    assert AN.is_shift(math.log(2)) and not AN.is_shift(math.log(2) - 1e-9) and AN.is_shift(-0.7)
    assert AN.is_reversal(0.2, -0.2) and AN.is_reversal(-0.5, 0.3)
    assert not AN.is_reversal(0.19, -0.5) and not AN.is_reversal(0.5, -0.1999) and not AN.is_reversal(0.5, 0.9)


def _synthetic(t_delta=None, h_delta=None, local_moved=16, same_delta=0.0, drop=0, missing=None):
    items = _items_for()
    lock = {it["id"]: {"ok": True} for it in items}
    for i in range(drop):
        lock[f"distant/{i:04d}"] = {"ok": False}
    hard, teach = [], []
    for k, it in enumerate(items):
        if not lock[it["id"]]["ok"]:
            continue
        s = it["stream"]
        th = (t_delta or {}).get(it["id"], 0.0) if s == "distant" else same_delta if s == "same" else 1.0
        hh = (h_delta or {}).get(it["id"], 0.0) if s == "distant" else same_delta if s == "same" else (
            1.0 if int(it["id"][-4:]) < local_moved else 0.0)
        for pos in ("P1", "P2"):
            if missing == (it["id"], pos):
                continue
            hard.append({"id": it["id"], "pos": pos, "rawA": 0.5 + hh * (pos == "P2"), "rawB": 0.0, "pmA": 0.4,
                         "pmB": 0.3, "top1": it["A"]})
            teach.append({"id": it["id"], "pos": pos, "rawA": 0.5 + th * (pos == "P2"), "rawB": 0.0, "pmA": 0.4,
                          "pmB": 0.3, "top1": it["B"]})
    return items, lock, {"units": hard}, {"units": teach}


def test_ANALYSER_COUNTS_SHIFTS_AND_REVERSALS_ON_THE_ADMITTED_N():
    t = {f"distant/{i:04d}": -1.2 for i in range(30)}                     # g: 0.5 -> -0.7: shift and reversal
    t.update({f"distant/{i:04d}": 0.8 for i in range(30, 40)})          # shift only
    items, lock, hard, teach = _synthetic(t_delta=t, drop=4)
    r = AN.analyse(items, lock, hard, teach)
    assert r["verdict"] == "CONTEXT_SIGNAL" and r["N"] == 196
    assert r["counts"]["teacher"] == {"S": 36, "R": 26} and r["counts"]["hard"] == {"S": 0, "R": 0}
    assert r["descriptive"]["teacher_top1_distant_positions"]["B"] == 2 * 196


@pytest.mark.parametrize("case", ["same", "local", "premise", "drops", "missing", "control_lockstep"])
def test_ANALYSER_VOIDS_ON_EVERY_VALIDITY_FAILURE(case):
    kw = {"same": dict(same_delta=2e-6), "local": dict(local_moved=13),
          "premise": dict(h_delta={"distant/0100": 1.1e-3}), "drops": dict(drop=5),
          "missing": dict(missing=("distant/0007", "P2")), "control_lockstep": {}}[case]
    items, lock, hard, teach = _synthetic(**kw)
    if case == "control_lockstep":
        lock["local/0003"] = {"ok": False}
    r = AN.analyse(items, lock, hard, teach)
    assert r["verdict"] == "VOID" and r["void"]
    items, lock, hard, teach = _synthetic(local_moved=14, h_delta={"distant/0100": 0.9e-3}, same_delta=9e-7)
    assert AN.analyse(items, lock, hard, teach)["verdict"] != "VOID"


# ---------------------------------------------------------------------- the feasibility wrapper

WRAPPER = ROOT / "docs/superpowers/evidence/hard-context-sensitivity-feasibility-run/01_wrapper.sh"


def test_THE_FEASIBILITY_WRAPPER_PINS_REVISION_1_ITS_GATE_AND_THE_TEN_MINUTE_CAP():
    text = WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(WRAPPER)]).returncode == 0 and WRAPPER.stat().st_mode & 0o111
    sha = hashlib.sha256((ROOT / Q.CARD).read_bytes()).hexdigest()
    for line in (f"PLAN_SHA256={sha}\n", "GATE=HCS_FEASIBILITY_AUTHORIZED\n", f"GATE_REL={Q.GATE_REL}\n",
                 "DRIVER=scripts.GPU.alphazero.hcs_probe\n", "STAGE=feasibility\n", "TERM_S=690\n", "KILL_S=700\n",
                 "GRACE_S=10\n", f"RUN_REL={Q.FEAS_REL}\n"):
        assert line in text, line
    assert Q.FEAS_CAP_S < 690
    for kept in ("idle_gate wait", "background_compute check", "UnrealEditor", "SUPERVISOR=", "outer.json", "restore()",
                 '-m "$DRIVER" "$STAGE" \\'):
        assert kept in text, kept
    assert "HCS_SCORE_AUTHORIZED" not in text and "HCS_CONSTRUCT_AUTHORIZED" not in text
    assert "build_tests_deadline_fix.txt" in text and "pytest exit 0" in text and "node exit 0" in text


def test_THE_FEASIBILITY_WRAPPER_REFUSES_OUTSIDE_A_GATE_OPEN_LAUNCH_TREE_AND_LEAVES_THE_GATES_CLOSED():
    before, snap = (ROOT / Q.GATE_REL).read_text(), _evidence_snapshot()
    p = subprocess.run(["bash", str(WRAPPER)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert p.returncode != 0 and "REFUSED" in p.stderr
    assert (ROOT / Q.GATE_REL).read_text() == before
    assert _evidence_snapshot() == snap                 # a refusal writes nothing (before or after the run)


CONSTRUCT_WRAPPER = ROOT / "docs/superpowers/evidence/hard-context-sensitivity-construct-run/01_wrapper.sh"


def test_THE_CONSTRUCTION_WRAPPER_PINS_REVISION_1_ITS_GATE_THE_FEASIBLE_RECORD_AND_THE_30_MINUTE_CAP():
    text = CONSTRUCT_WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(CONSTRUCT_WRAPPER)]).returncode == 0
    assert CONSTRUCT_WRAPPER.stat().st_mode & 0o111
    sha = lambda rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    for line in (f"PLAN_SHA256={sha(Q.CARD)}\n", "GATE=HCS_CONSTRUCT_AUTHORIZED\n", f"GATE_REL={Q.GATE_REL}\n",
                 "DRIVER=scripts.GPU.alphazero.hcs_probe\n", "STAGE=construct\n", "TERM_S=1890\n", "KILL_S=1900\n",
                 "GRACE_S=10\n", f"RUN_REL={Q.SAMPLE_REL}\n", f"FEAS_REL={Q.FEAS_REL}\n",
                 f"FEAS_RUN_REL={Q.FEAS_RUN_REL}\n",
                 f"FEAS_RECORD_SHA256={sha(Q.FEAS_REL + '/record.json')}\n",
                 f"FEAS_OUTER_SHA256={sha(Q.FEAS_RUN_REL + '/outer.json')}\n"):
        assert line in text, line
    assert Q.CONSTRUCT_CAP_S == 1800 < 1890
    for kept in ("idle_gate wait", "background_compute check", "UnrealEditor", "SUPERVISOR=", "outer.json", "restore()",
                 '-m "$DRIVER" "$STAGE" \\', '"outcome": "COMPLETED"', '"gate_restored": true', '"verdict": "FEASIBLE"',
                 "build_tests_construct.txt", "pytest exit 0", "node exit 0"):
        assert kept in text, kept
    assert "HCS_SCORE_AUTHORIZED" not in text and "HCS_FEASIBILITY_AUTHORIZED" not in text


def test_THE_CONSTRUCTION_WRAPPER_REFUSES_OUTSIDE_A_GATE_OPEN_LAUNCH_TREE_AND_WRITES_NOTHING():
    before, snap = (ROOT / Q.GATE_REL).read_text(), _evidence_snapshot()
    listing = sorted(x.name for x in CONSTRUCT_WRAPPER.parent.iterdir())
    p = subprocess.run(["bash", str(CONSTRUCT_WRAPPER)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert p.returncode != 0 and "REFUSED" in p.stderr
    assert (ROOT / Q.GATE_REL).read_text() == before and _evidence_snapshot() == snap
    assert sorted(x.name for x in CONSTRUCT_WRAPPER.parent.iterdir()) == listing


SCORE_WRAPPER = ROOT / "docs/superpowers/evidence/hard-context-sensitivity-score-run/01_wrapper.sh"


def test_THE_SCORING_WRAPPER_PINS_THE_FROZEN_SAMPLE_CODE_MODELS_RUNTIMES_AND_THE_15_MINUTE_CAP():
    text = SCORE_WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(SCORE_WRAPPER)]).returncode == 0 and SCORE_WRAPPER.stat().st_mode & 0o111
    sha = lambda rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    rec = json.loads((ROOT / Q.SAMPLE_REL / "record.json").read_text())
    man = json.loads((ROOT / "models/627c8d774df838a8/manifest.json").read_text())
    for line in (f"PLAN_SHA256={sha(Q.CARD)}\n", "GATE=HCS_SCORE_AUTHORIZED\n", f"GATE_REL={Q.GATE_REL}\n",
                 "DRIVER=scripts.GPU.alphazero.hcs_probe\n", "STAGE=score\n", "TERM_S=890\n", "KILL_S=900\n",
                 "GRACE_S=10\n", f"RUN_REL={Q.SCORE_REL}\n", f"SAMPLE_REL={Q.SAMPLE_REL}\n",
                 f"SAMPLE_RECORD_SHA256={sha(Q.SAMPLE_REL + '/record.json')}\n",
                 f"ITEMS_SHA256={rec['items_sha256']}\n", f"ITEMS_SHA256={sha(Q.SAMPLE_REL + '/items.json')}\n",
                 f"CONSTRUCT_OUTER_SHA256={sha('docs/superpowers/evidence/hard-context-sensitivity-construct-run/outer.json')}\n",
                 f"MODEL_DIR_REL=models/{Q.HARD_MODEL_ID}\n",
                 f"MANIFEST_SHA256={sha('models/627c8d774df838a8/manifest.json')}\n",
                 f"GRAPH_SHA256={man['graph']['sha256']}\n", f"DATA_SHA256={man['external_data']['sha256']}\n",
                 f"TEACHER_COMMIT={P.TEACHER['commit']}\n", f"TEACHER_WEIGHTS_SHA256={P.TEACHER['weights_sha256']}\n",
                 f"TEACHER_SAVED_MODEL_SHA256={P.TEACHER['saved_model_sha256']}\n",
                 f"TEACHER_INDEX_SHA256={P.TEACHER['variables_index_sha256']}\n"):
        assert line in text, line
    assert man["graph"]["sha256"].startswith("3beaeed1") and man["external_data"]["sha256"].startswith("cf78b17f")
    assert Q.SCORE_TIMEOUTS["lockstep"] < 890
    for kept in ("idle_gate wait", "background_compute check", "UnrealEditor", "SUPERVISOR=", "outer.json", "restore()",
                 '-m "$DRIVER" "$STAGE"', '--teacher-python "$TPY" --clone-root "$CLONE" --model-dir "$W/$MODEL_DIR_REL"',
                 '"$W/node_modules/onnxruntime-node/package.json"', '"$ORT_V" = "1.23.2"', "test_ort_shutdown.js",
                 '"3.13.15 2.21.0 2.5.2"', "tests/hcs_teacher_venv_check.py", "teacher-venv preflight exit 0",
                 "assert len(code) == 11", "2 * 2 * len(items) == 928", '"gate_restored": true',
                 "build_tests_score.txt", "pytest exit 0", "node exit 0"):
        assert kept in text, kept
    assert "HCS_CONSTRUCT_AUTHORIZED" not in text and "HCS_FEASIBILITY_AUTHORIZED" not in text
    assert "pkill" not in text and "lsof" not in text                      # the product is recorded, never stopped
    assert all("pgrep" in ln for ln in text.splitlines() if "server/index" in ln)


def test_THE_SCORING_WRAPPER_REFUSES_OUTSIDE_A_GATE_OPEN_LAUNCH_TREE_AND_WRITES_NOTHING():
    before, snap = (ROOT / Q.GATE_REL).read_text(), _evidence_snapshot()
    listing = sorted(x.name for x in SCORE_WRAPPER.parent.iterdir())
    p = subprocess.run(["bash", str(SCORE_WRAPPER)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert p.returncode != 0 and "REFUSED" in p.stderr
    assert (ROOT / Q.GATE_REL).read_text() == before and _evidence_snapshot() == snap
    assert sorted(x.name for x in SCORE_WRAPPER.parent.iterdir()) == listing


def test_THE_FROZEN_SCORING_CODE_IS_UNCHANGED_SINCE_THE_FREEZE():
    rec = json.loads((ROOT / Q.SAMPLE_REL / "record.json").read_text())
    assert len(rec["scoring_code_sha256"]) == 11 and set(rec["scoring_code_sha256"]) == set(Q.SCORING_CODE)
    for rel, h in rec["scoring_code_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == h, rel


def test_THE_JS_SUITE_PASSES():
    p = subprocess.run(["node", "--test", "tests/hdd/test_hcs.mjs"], capture_output=True, text=True, cwd=ROOT,
                       timeout=300)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "# fail 0" in p.stdout or "ℹ fail 0" in p.stdout

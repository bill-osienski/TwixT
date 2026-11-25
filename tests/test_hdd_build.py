"""Hard defence diagnostic (card revision 2): generator determinism, freshness keys, selection and matching, the
pair rule, and the create-only refusal. Model-free.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_build.py
"""
import hashlib
import pathlib

import pytest

from scripts.GPU.alphazero import hdd_build as B
from scripts.GPU.alphazero import hdd_generate as G
from scripts.GPU.alphazero.hdd_board import Board, cell, chebyshev, rc

TRIAL = 1_000_000


def test_SEEDS_FOLLOW_THE_CARD_AND_PLAY_IS_DETERMINISTIC():
    h = hashlib.sha256(b"hard-defence-diag/20261125/black/game 7").hexdigest()
    assert G.game_seed("black", 7) == int(h[:16], 16)
    assert G.game_seed("black", 7) != G.game_seed("red", 7)
    assert G.play("red", TRIAL + 3) == G.play("red", TRIAL + 3)
    assert (G.EPSILON, G.TEMPERATURE, G.GAME_PLY_CAP) == (0.25, 50.0, 400)


def test_POSITION_KEYS_ARE_INVARIANT_UNDER_THE_FOUR_SYMMETRIES_ONLY():
    moves = G.play("black", TRIAL + 1)[:31]
    b = Board.from_moves(moves)
    k = B.position_key(b)
    for f in B.SYMS:
        assert B.position_key(Board.from_moves([f(r, c) for r, c in moves])) == k
    b2 = Board.from_moves(moves[:-2])
    assert B.position_key(b2) != k


def _fx(cls, ply, nA, i):
    moves = G.play("red", TRIAL + i)[:ply]
    return {"class": cls, "ply": ply, "A": [[5, 5]] * nA, "moves": moves, "L": [], "cert_roots": {},
            "cert_nodes": []}


def test_SELECTION_TAKES_THE_PREFIX_MATCHES_RED_BY_CELL_AND_DROPS_STALE_AND_DUPLICATES():
    sel = B.Selector(excluded=set())
    a = _fx("L2", 30, 2, 1)
    stale = _fx("L2", 40, 1, 2)
    sel.excluded.add(B.position_key(Board.from_moves(stale["moves"])))
    sel.add_game({"colour": "black", "game": 0, "fixtures": {"L2": a}, "pairs": {}})
    sel.add_game({"colour": "black", "game": 1, "fixtures": {"L2": stale}, "pairs": {}})
    sel.add_game({"colour": "black", "game": 2, "fixtures": {"L2": dict(a)}, "pairs": {}})      # duplicate
    assert [f["game"] for f in sel.black["L2"]] == [0]
    assert sel.rejected["stale"] == 1 and sel.rejected["duplicate"] == 1
    r_other_bin = _fx("L2", 33, 5, 3)
    r_same = _fx("L2", 35, 3, 4)
    sel.add_game({"colour": "red", "game": 0, "fixtures": {"L2": r_other_bin}, "pairs": {}})
    sel.add_game({"colour": "red", "game": 1, "fixtures": {"L2": r_same}, "pairs": {}})
    red, short = sel.red_matched()
    assert [(f["game"], f["matched_to"]) for f in red] == [(1, "black/game 0/L2")] and short == []
    st = sel.strata()
    assert st["L2 ply>=20"] == {"black": 1, "red": 1, "black_filled": False, "red_filled": False}
    assert st["L3 opening band (ply<=19)"]["black_filled"] is False
    assert not sel.complete()


def test_BANDS_AND_BINS():
    assert [B.band(p) for p in (20, 21, 39, 40, 59, 60, 560, 561)] == [None, 0, 0, 1, 1, 2, 2, None]
    assert [B.a_bin(n) for n in (1, 2, 3, 4, 8)] == ["1", "2-3", "2-3", "4-8", "4-8"]


def test_THE_PAIR_RULE_EDITS_ONLY_FAR_EMPTY_LEGAL_CELLS_IN_ORDER_AND_REPLAYS():
    moves = G.play("red", TRIAL + 2)
    ply = 101
    A = [cell(10, 21), cell(11, 21)]
    ps = G.PairSearch(moves, ply, A)
    last = (-1, -1)
    for n, (i, o, x) in enumerate(ps.edits()):
        assert (i, x) > last
        last = (i, x)
        assert min(chebyshev(o, a) for a in A) >= 8 and min(chebyshev(x, a) for a in A) >= 8
        assert not ps.P.peg[x]
        Board.from_moves([rc(y) for y in ps.rec[:i] + [x] + ps.rec[i + 1:]])     # every edited record replays
        if n > 300:
            break


def test_THE_BUILD_IS_CREATE_ONLY(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    assert B.generate(1, tmp_path / "pool.gz", out_rel=str(out), wall_cap_s=1) == 2
    assert "REFUSED" in capsys.readouterr().err

"""Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): the fast
board and the exact labeller against the reference rules (`game/twixt_state.py`, H5's one-ply tools). Model-free.

Trial games use indices >= 1,000,000 of the namespace, outside any production range (production stops at 200,000).

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_solver.py
"""
import random

import pytest

from scripts.GPU.alphazero import d0_postmortem as D0
from scripts.GPU.alphazero import h5_weakness_review as WR
from scripts.GPU.alphazero import hdd_generate as G
from scripts.GPU.alphazero import hdd_solver as SV
from scripts.GPU.alphazero.game.twixt_state import TwixtState
from scripts.GPU.alphazero.hdd_board import (BLACK, NAME, RED, Board, cell, chebyshev, other, rc)

TRIAL = 1_000_000


def _ref(moves):
    s = TwixtState(active_size=24, to_move="red")
    out = [s]
    for m in moves:
        s = s.apply_move(tuple(m))
        out.append(s)
    return out


@pytest.fixture(scope="module")
def games():
    return [G.play(col, TRIAL + i) for col in ("black", "red") for i in range(4)]


def _same(b: Board, s: TwixtState):
    pegs = {(r, c): col for r, c, col in b.pegs_rc()}
    assert pegs == dict(s.pegs)
    assert sorted(map(tuple, b.links_rc())) == sorted((a[0], a[1], c[0], c[1]) for a, c in s.bridges)
    assert NAME[b.to_move] == s.to_move and b.ply == s.ply


def test_THE_BOARD_REPLAYS_EVERY_PLY_AS_THE_REFERENCE_ENGINE_AND_UNDO_RESTORES_IT(games):
    for moves in games:
        ref = _ref(moves)
        b = Board()
        for i, m in enumerate(moves):
            _same(b, ref[i])
            snap = (bytes(b.peg), set(b.bridges), [list(a) for a in b.adj])
            b.place(cell(*m))
            b.undo()
            assert (bytes(b.peg), set(b.bridges), [list(a) for a in b.adj]) == snap
            b.place(cell(*m))
        _same(b, ref[-1])
        assert (b.winner() and NAME[b.winner()]) == ref[-1].winner()


def test_IMMEDIATE_WINS_AND_SAVING_SETS_EQUAL_THE_H5_FULL_SCANS(games):
    checked = threats = 0
    rng = random.Random(7)
    for moves in games:
        ref = _ref(moves)
        for ply in sorted(rng.sample(range(len(moves)), min(40, len(moves)))):
            s = ref[ply]
            if s.winner():
                continue
            b = Board.from_moves(moves[:ply])
            for col in (RED, BLACK):
                st = s.copy()
                st.to_move = NAME[col]
                want = sorted(D0.one_ply_threats(st))
                assert [rc(x) for x in b.immediate_wins(col)] == want
            T = [rc(x) for x in b.immediate_wins(other(b.to_move))]
            if T and not b.immediate_wins(b.to_move):
                threats += 1
                sv = SV.Solver(b, other(b.to_move))
                assert [rc(x) for x in sv.saving([cell(*t) for t in T])] == WR.saving_moves_of(s, T)
            checked += 1
    assert checked > 100 and threats > 0


def test_LEMMA_1_PROPERTY_EVERY_MOVE_CREATING_A_WIN_IS_IN_THE_SET_AND_THROUGH_IS_EXACT(games):
    """Card C2 property test: on positions with no immediate win for X, every X move after which X has an immediate
    win lies in Lemma 1's set; the `through` reduction returns exactly the full scan."""
    rng = random.Random(11)
    creating = 0
    for moves in games:
        for ply in sorted(rng.sample(range(len(moves)), min(12, len(moves)))):
            b = Board.from_moves(moves[:ply])
            if b.winner():
                continue
            for X in (RED, BLACK):
                if b.immediate_wins(X):
                    continue
                saved = b.to_move
                b.to_move = X
                lem = set(b.lemma1(X))
                for a in b.legal_moves(X):
                    b.place(a)
                    full = b.immediate_wins(X)
                    if full:
                        creating += 1
                        assert a in lem
                        assert b.immediate_wins(X, through=a) == full
                    b.undo()
                b.to_move = saved
    assert creating > 0


def test_THE_SOLVER_CHECKS_TERMINAL_AND_IMMEDIATE_WINS_BEFORE_LEMMA_1(monkeypatch):
    """Card revision 2 item 2: a node with an immediate attacker win returns it without enumerating Lemma 1."""
    moves = G.play("red", TRIAL + 2)
    for ply in range(len(moves)):
        b = Board.from_moves(moves[:ply])
        X = other(b.to_move)
        if b.winner() is None and b.immediate_wins(X):
            break
    b.to_move = X
    called = []
    monkeypatch.setattr(Board, "lemma1", lambda self, col: called.append(1) or [])
    ok, cert = SV.Solver(b, X).search(12)
    assert ok and "win" in cert and called == []
    b.place(cert["win"])                  # a won position: terminal, no attacker win, no enumeration
    b.to_move = X
    assert SV.Solver(b, X).search(12) == (False, None) and called == []


def _unpruned_L2(board, X):
    """Depth-1 attacker win by EVERY legal X move (no Lemma 1), with the reference classify."""
    from scripts.GPU.alphazero import h5_incumbent_tactics as TAC
    for a in board.legal_moves(X):
        board.place(a)
        st = TwixtState(active_size=24, to_move=NAME[board.to_move],
                        pegs={(r, c): col for r, c, col in board.pegs_rc()},
                        bridges={((l[0], l[1]), (l[2], l[3])) for l in board.links_rc()}, ply=board.ply)
        c = TAC.classify(st, semantics="board")
        board.undo()
        if c is not None and c["class"] == "UNDEFENDABLE":
            return True
    return False


def test_LEMMA_REGRESSION_UNPRUNED_DEPTH_1_AGREES_ON_A_SAMPLE():
    """Card C2 lemma regression in miniature (the build runs it on a seeded 25% sample of L2 replies)."""
    found = 0
    for i in range(30):
        r = G.process_game("red", TRIAL + i, pairs=False)
        f = r["fixtures"].get("L2")
        if not f:
            continue
        b = Board.from_moves(f["moves"])
        X = other(b.to_move)
        rng = random.Random(i)
        replies = [cell(*a) for a in f["A"]] + rng.sample([cell(*l) for l in f["L"]], 3)
        for rp in replies:
            b.place(rp)
            pruned = bool(b.immediate_wins(X)) or SV.Solver(b, X).search(1)[0]
            assert pruned == (bool(b.immediate_wins(X)) or _unpruned_L2(b, X))
            b.undo()
        found += 1
        if found == 2:
            break
    assert found >= 1


def test_PARTITION_CERTIFICATES_REPLAY_UNDER_THE_REFERENCE_ENGINE():
    for i in range(30):
        r = G.process_game("red", TRIAL + i, pairs=False)
        if r["fixtures"]:
            break
    f = next(iter(r["fixtures"].values()))
    nodes = f["cert_nodes"]
    root = _ref(f["moves"])[-1]

    def att_node(s, idx):
        n = nodes[idx]
        X = s.to_move
        if "win" in n:
            return s.apply_move(tuple(n["win"])).winner() == X
        s2 = s.apply_move(tuple(n["move"]))
        reps = {tuple(m): j for m, j in n["replies"]}
        for rp in s2.legal_moves():
            s3 = s2.apply_move(rp)
            if s3.winner() is not None:
                return False
            if rp in reps:
                if not att_node(s3, reps[rp]):
                    return False
            elif not D0.one_ply_threats(s3):
                return False
        return True

    L = [tuple(x) for x in f["L"]]
    assert set(map(tuple, f["A"])).isdisjoint(L)
    assert len(L) + len(f["A"]) == len(root.legal_moves())
    for rp in L[:25]:
        assert att_node(root.apply_move(rp), f["cert_roots"][f"{rp[0]},{rp[1]}"])


def test_THREAT_CANDIDATES_ARE_A_SUPERSET_OF_THE_NEW_WINS(games):
    """The pre-placement filter `threat_candidates` never drops a winning reply (exactness of the search)."""
    rng = random.Random(13)
    seen = 0
    for moves in games:
        for ply in sorted(rng.sample(range(len(moves)), min(10, len(moves)))):
            b = Board.from_moves(moves[:ply])
            if b.winner():
                continue
            for X in (RED, BLACK):
                if b.immediate_wins(X):
                    continue
                comp, flags, members = b.components(X)
                r1, r2 = b.goal_reach(X, comp, flags, members)
                saved = b.to_move
                b.to_move = X
                for a in b.lemma1(X):
                    cand, ca, fa = b.threat_candidates(a, X, comp, flags, members, r1, r2)
                    b.place(a)
                    full = set(b.immediate_wins(X))
                    assert {x for x in cand if b.wins_overlay(x, X, comp, flags, ca, fa)} == full
                    b.undo()
                    assert full <= cand
                    seen += bool(full)
                b.to_move = saved
    assert seen > 0

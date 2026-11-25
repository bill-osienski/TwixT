"""Hard defence diagnostic (card revision 2, §3.1): the model-free generator and per-game fixture scan.

Each game i of colour stream Y ("black" fixtures or "red" controls) is played by the repository's heuristic scorer
(`scripts/GPU/ai/heuristics.py` `evaluate_move`): with probability 0.25 a uniform legal move, otherwise a draw from
softmax(score / 50). The game's `random.Random` is seeded by the first 16 hex digits of
sha256("hard-defence-diag/20261125/<Y>/game <i>"). Games stop at a win, no legal move, or ply 400.

Every position with Y to move is scanned in ply order; the first admitted position of each class is the game's
fixture of that class (card §3.4). No network, teacher or Hard is consulted.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .hdd_board import BLACK, COLOUR, NAME, N, RED, Board, Cell, cell, chebyshev, other, rc
from . import hdd_solver as SV

NS = "hard-defence-diag/20261125"
EPSILON = 0.25
TEMPERATURE = 50.0
GAME_PLY_CAP = 400
CLASSES = ("L1", "L2", "L3")
OPENING_MAX_PLY = 19
PAIR_MIN_DIST = 8
PAIR_NEAR = 7
PAIR_EDIT_BUDGET = 12
PAIR_PER_PEG = 2


def game_seed(colour: str, i: int) -> int:
    return int(hashlib.sha256(f"{NS}/{colour}/game {i}".encode()).hexdigest()[:16], 16)


# ---------------------------------------------------------------------- the heuristic player

def _game_state(board: Board, history: List[Tuple[str, int, int]]):
    from scripts.GPU.game.state import GameState
    from .hdd_board import LINKS
    pegs = {rc(x): NAME[board.peg[x]] for x in range(N * N) if board.peg[x]}
    bridges = set()
    for k in board.bridges:
        a, b = LINKS[k]
        bridges.add(tuple(sorted((rc(a), rc(b)))))
    return GameState(board_size=N, to_move=NAME[board.to_move], pegs=pegs, bridges=bridges,
                     move_history=list(history))


def choose(board: Board, history, rng: random.Random) -> Cell:
    from scripts.GPU.ai.heuristics import evaluate_move
    legal = board.legal_moves()
    if rng.random() < EPSILON:
        return legal[rng.randrange(len(legal))]
    gs = _game_state(board, history)
    player = NAME[board.to_move]
    scores = [evaluate_move(gs, *rc(x), player) for x in legal]
    top = max(scores)
    w = [math.exp((s - top) / TEMPERATURE) for s in scores]
    u = rng.random() * sum(w)
    acc = 0.0
    for x, wi in zip(legal, w):
        acc += wi
        if u < acc:
            return x
    return legal[-1]


def play(colour: str, i: int) -> List[List[int]]:
    rng = random.Random(game_seed(colour, i))
    b = Board()
    history: List[Tuple[str, int, int]] = []
    moves: List[List[int]] = []
    while b.ply < GAME_PLY_CAP and b.winner() is None and b.has_legal(b.to_move):
        x = choose(b, history, rng)
        history.append((NAME[b.to_move], *rc(x)))
        moves.append(list(rc(x)))
        b.place(x)
    return moves


# ---------------------------------------------------------------------- labelling one root

def label(board: Board) -> Dict[str, Any]:
    """Class and, if admissible, the full partition. Keys: class, status, A, L (certs), why."""
    cls, info = SV.root_class(board)
    if cls is None:
        return {"class": None, "why": info["why"]}
    part = SV.partition(board, cls, killers=info.get("killers"))
    out = {"class": cls, "status": part["status"], "A": part["A"], "L": part["L"]}
    if part["status"] == "OK" and not (1 <= len(part["A"]) <= SV.MAX_A):
        out["status"] = "TOO_MANY_A"
    return out


def fixture_record(moves: Sequence, ply: int, lab: Dict[str, Any]) -> Dict[str, Any]:
    roots, nodes = SV.cert_table(lab["L"])
    b = Board.from_moves(moves[:ply])
    return {"moves": [list(m) for m in moves[:ply]], "ply": ply, "to_move": NAME[b.to_move],
            "class": lab["class"], "A": [list(rc(a)) for a in lab["A"]],
            "L": sorted([list(rc(r)) for r in lab["L"]]), "cert_roots": roots, "cert_nodes": nodes,
            "pegs": b.pegs_rc(), "links": b.links_rc()}


# ---------------------------------------------------------------------- distant pairs (card §3.3, revision 2)

def _near_contact(board: Board, A: Sequence[Cell]) -> Dict[Cell, int]:
    """For every peg (either colour) within PAIR_NEAR of A: its component's goal contact (flags)."""
    out: Dict[Cell, int] = {}
    for col in (RED, BLACK):
        comp, flags, _ = board.components(col)
        for p in board.pegs_of[col]:
            if min(chebyshev(p, a) for a in A) <= PAIR_NEAR:
                out[p] = flags[comp[p]]
    return out


class PairSearch:
    """Card revision 2 §3.3 pair search for one admitted L2/L3 fixture P = moves[:ply]."""

    def __init__(self, moves: Sequence, ply: int, A_P: Sequence[Cell]) -> None:
        self.rec = [cell(*m) for m in moves[:ply]]
        self.A_P = list(A_P)
        self.P = Board.from_moves(moves[:ply])
        self.base = _near_contact(self.P, self.A_P)
        self.far = [x for x in range(N * N) if min(chebyshev(x, a) for a in self.A_P) >= PAIR_MIN_DIST]

    def edits(self):
        """Every edit meeting the distance rule, in the fixed order (record index, then cell)."""
        from .hdd_board import legal_for
        for i, o in enumerate(self.rec):
            if min(chebyshev(o, a) for a in self.A_P) < PAIR_MIN_DIST:
                continue
            colour = RED if i % 2 == 0 else BLACK
            for x in self.far:
                if x != o and not self.P.peg[x] and legal_for(self.P.peg, x, colour):
                    yield i, o, x

    def passes(self, Q: Board) -> bool:
        """The prefilter: some component with a peg within PAIR_NEAR of A(P) changes goal contact."""
        return _near_contact(Q, self.A_P) != self.base

    def run(self, deadline: float) -> Tuple[Optional[Dict[str, Any]], bool]:
        """(pair or None, truncated). At most PAIR_EDIT_BUDGET labelled edits, at most PAIR_PER_PEG per moved peg."""
        tried, per_peg = 0, {}
        for i, o, x in self.edits():
            if per_peg.get(i, 0) >= PAIR_PER_PEG:
                continue
            edited = self.rec[:i] + [x] + self.rec[i + 1:]
            Q = Board.from_moves([rc(y) for y in edited])
            if not self.passes(Q):
                continue
            if time.monotonic() > deadline:
                return None, True
            tried += 1
            per_peg[i] = per_peg.get(i, 0) + 1
            lab = label(Q)
            if lab["class"] in ("L2", "L3") and lab["status"] == "OK":
                A_Q = lab["A"]
                if not set(A_Q) & set(self.A_P) and all(
                        min(chebyshev(z, a) for a in self.A_P + list(A_Q)) >= PAIR_MIN_DIST for z in (o, x)):
                    return ({"edit": {"index": i, "from": list(rc(o)), "to": list(rc(x))},
                             "moves": [list(rc(y)) for y in edited], "label": lab, "edits_labelled": tried}, False)
            if tried >= PAIR_EDIT_BUDGET:
                break
        return None, False


# ---------------------------------------------------------------------- one game

def process_game(colour: str, i: int, deadline: float = math.inf, pairs: bool = True) -> Dict[str, Any]:
    t0 = time.monotonic()
    moves = play(colour, i)
    Y = COLOUR[colour]
    b = Board()
    taken: Dict[str, Dict[str, Any]] = {}
    scan = {"positions": 0, "opening_positions": 0, "classes": {}, "rejected": {}}
    for ply in range(len(moves) + 1):
        if ply > 0:
            b.place(cell(*moves[ply - 1]))
        if b.to_move != Y or ply > SV.MAX_PLY or len(taken) == len(CLASSES):
            continue
        scan["positions"] += 1
        if ply <= OPENING_MAX_PLY:
            scan["opening_positions"] += 1
        cls, info = SV.root_class(b, want=tuple(c for c in CLASSES if c not in taken))
        key = cls or info["why"]
        scan["classes"][key] = scan["classes"].get(key, 0) + 1
        if cls is None or cls in taken:
            continue
        part = SV.partition(b, cls, killers=info.get("killers"))
        st = part["status"]
        if st == "OK" and 1 <= len(part["A"]) <= SV.MAX_A:
            taken[cls] = fixture_record(moves, ply, {"class": cls, "A": part["A"], "L": part["L"]})
            taken[cls]["opening_band"] = ply <= OPENING_MAX_PLY
        else:
            scan["rejected"][f"{cls}:{st}"] = scan["rejected"].get(f"{cls}:{st}", 0) + 1
    out_pairs = {}
    truncated = False
    if pairs:
        for cls in ("L2", "L3"):
            f = taken.get(cls)
            if f is None:
                continue
            pr, cut = PairSearch(moves, f["ply"], [cell(*a) for a in f["A"]]).run(deadline)
            truncated |= cut
            if pr is not None:
                lab = pr.pop("label")
                pr["fixture"] = fixture_record(pr["moves"], f["ply"], lab)
                out_pairs[cls] = pr
    return {"colour": colour, "game": i, "plies": len(moves), "moves": moves, "fixtures": taken,
            "pairs": out_pairs, "scan": scan, "truncated": truncated,
            "seconds": round(time.monotonic() - t0, 3)}

"""Hard defence diagnostic (card revision 2, §3.2): the exact labeller.

Defender Y is to move at a root R; X is the attacker.

`att_win(board, k)`: with X to move after a defender move, does X win within forcing family F_k (at most k attacker
moves, each leaving Y facing an immediate win, every saving reply followed)? Card revision 2 order at every
attacker node:
  1. terminal (a winner -- the defender's last move -- no legal move, or the ply-600 draw): no attacker win;
  2. an immediate attacker win: the defender's last reply lost;
  3. k == 0: no win within the horizon;
  4. only then Lemma 1's moves, whose premise (no immediate attacker win) step 2 guarantees.
After an attacker move a: X's new wins T must contain a's component (Lemma 1's proof); if T is empty the move is no
threat. If Y has an immediate win, the position is OWN_WIN and the move is no threat. Y's saving set D is every Y
move after which no t in T wins; a Y move can only affect t by occupying it or by a new link crossing one of t's
links, so only cells within Chebyshev 4 of every t are tested (exact). D empty: UNDEFENDABLE, X wins. Otherwise X
wins iff every r in D loses within k - 1.

Certificates: {"win": cell} | {"move": cell, "replies": {cell: node}} (replies empty = UNDEFENDABLE).

Model-free.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .hdd_board import (BLACK, MAX_PLIES, N, RED, Board, Cell, KN, chebyshev, other, rc)

NODE_CAP = 200_000
HORIZON = {"L1": 0, "L2": 1, "L3": 12}
MAX_A = 8
MAX_PLY = 560


class CapHit(Exception):
    pass


class Solver:
    """One attacker colour; a transposition table shared over one fixture's searches (deterministic order)."""

    def __init__(self, board: Board, attacker: int, cap: int = NODE_CAP) -> None:
        self.b = board
        self.X = attacker
        self.Y = other(attacker)
        self.cap = cap
        self.nodes = 0
        self.tt_true: Dict[Tuple, Tuple[int, Any]] = {}
        self.tt_false: Dict[Tuple, int] = {}
        self.killers: List[Cell] = []

    # ------------------------------------------------------------------ pieces
    def saving(self, T: List[Cell], overlay=None) -> List[Cell]:
        """Y (to move) moves after which X has no immediate win. Exact (module docstring). `overlay` =
        (comp, flags, C_a, fa) from before X's last move a (`Board.wins_overlay`)."""
        b, X, Y = self.b, self.X, self.Y
        if overlay is None:
            comp, flags, _ = b.components(X)
            win = lambda t: b.wins_with(t, X, comp, flags)
        else:
            comp, flags, ca, fa = overlay
            win = lambda t: b.wins_overlay(t, X, comp, flags, ca, fa)
        cand = None
        for t in T:
            r0, c0 = rc(t)
            near = {(r0 + dr) * N + (c0 + dc) for dr in range(-4, 5) for dc in range(-4, 5)
                    if 0 <= r0 + dr < N and 0 <= c0 + dc < N}
            cand = near if cand is None else cand & near
        out = []
        for m in sorted(cand or ()):
            if not b.legal(m, Y):
                continue
            b.place(m)
            ok = not any(t != m and win(t) for t in T)
            b.undo()
            if ok:
                out.append(m)
        return out

    def classify_after(self, a: Cell, pre=None) -> Optional[List[Cell]]:
        """X has just placed a (Y to move). None if a is no threat (QUIET or OWN_WIN); else Y's saving set D.
        `pre` = (candidates, C_a, fa, comp, flags) from `threat_candidates` before a: the candidates are a superset
        of X's new wins and each is tested exactly."""
        b = self.b
        if pre is None:
            T = b.immediate_wins(self.X, through=a)
            overlay = None
        else:
            cand, ca, fa, comp, flags = pre
            overlay = (comp, flags, ca, fa)
            T = sorted(x for x in cand if b.wins_overlay(x, self.X, comp, flags, ca, fa))
        if not T:
            return None
        if b.immediate_wins(self.Y):
            return None
        return self.saving(T, overlay)

    # ------------------------------------------------------------------ search
    def att_win(self, k: int) -> Tuple[bool, Any]:
        b, X = self.b, self.X
        self.nodes += 1
        if self.nodes > self.cap:
            raise CapHit()
        # 1. terminal
        if b.winner() is not None or b.ply >= MAX_PLIES or not b.has_legal(X):
            return False, None
        # 2. immediate attacker win
        W = b.immediate_wins(X)
        if W:
            return True, {"win": W[0]}
        # 3. horizon
        if k == 0:
            return False, None
        key = b.key()
        hit = self.tt_true.get(key)
        if hit is not None and hit[0] <= k:
            return True, hit[1]
        if self.tt_false.get(key, -1) >= k:
            return False, None
        # 4. Lemma 1 (each move pre-tested by the exact necessary condition `threat_candidates`)
        comp, flags, members = b.components(X)
        r1, r2 = b.goal_reach(X, comp, flags, members)
        r12 = r1 & r2
        near_cache: Dict[int, Any] = {}
        moves = b.lemma1(X)
        mset = set(moves)
        order = [m for m in self.killers if m in mset]
        seen = set(order)
        order += [m for m in moves if m not in seen]
        for a in order:
            cand, ca, fa = b.threat_candidates(a, X, comp, flags, members, r1, r2, r12, near_cache)
            if not cand:
                continue
            b.place(a)
            D = self.classify_after(a, (cand, ca, fa, comp, flags))
            if D is None:
                b.undo()
                continue
            if not D:
                b.undo()
                cert = {"move": a, "replies": {}}
                self._killer(a)
                self.tt_true[key] = (k, cert)
                return True, cert
            if k == 1:
                b.undo()
                continue
            replies = {}
            won = True
            for r in D:
                b.place(r)
                ok, sub = self.att_win(k - 1)
                b.undo()
                if not ok:
                    won = False
                    break
                replies[r] = sub
            b.undo()
            if won:
                cert = {"move": a, "replies": replies}
                self._killer(a)
                self.tt_true[key] = (k, cert)
                return True, cert
        self.tt_false[key] = max(k, self.tt_false.get(key, -1))
        return False, None

    def _killer(self, a: Cell) -> None:
        if a in self.killers:
            self.killers.remove(a)
        self.killers.insert(0, a)
        del self.killers[32:]

    def search(self, k: int) -> Tuple[bool, Any]:
        self.nodes = 0
        return self.att_win(k)


# ---------------------------------------------------------------------- the root

def root_class(board: Board, want=("L1", "L2", "L3")) -> Tuple[Optional[str], Dict[str, Any]]:
    """Card revision 2 §3.2 class of a root (defender to move). Returns (class or None, info).

    None with info["why"] in OWN_WIN / QUIET / TERMINAL / CAP / PLY / NOT_WANTED. With "L3" not in `want` the
    12-move search is skipped (a game already holding its L3 fixture): the class is then L1, L2 or NOT_WANTED,
    which changes no other class's first position."""
    Y = board.to_move
    X = other(Y)
    if board.winner() is not None or not board.has_legal(Y):
        return None, {"why": "TERMINAL"}
    if board.ply > MAX_PLY:
        return None, {"why": "PLY"}
    if board.immediate_wins(Y):
        return None, {"why": "OWN_WIN"}
    if board.immediate_wins(X):
        return "L1", {}
    s = Solver(board, X)
    board.to_move = X                     # flip(R): the same pegs, X to move
    try:
        ok1, c1 = s.search(1)
        if ok1:
            return "L2", {"flip_cert": c1, "killers": list(s.killers)}
        if "L3" not in want:
            return None, {"why": "NOT_WANTED"}
        ok, c = s.search(12)
        if ok:
            return "L3", {"flip_cert": c, "killers": list(s.killers)}
        return None, {"why": "QUIET"}
    except CapHit:
        return None, {"why": "CAP"}
    finally:
        board.to_move = Y


def partition(board: Board, cls: str, killers: Optional[List[Cell]] = None,
              stop_above: int = MAX_A) -> Dict[str, Any]:
    """Every legal defender reply labelled L (with certificate) or A at the class horizon.

    Returns {"status": "OK"|"TOO_MANY_A"|"CAP"|"NO_A", "L": {cell: cert}, "A": [cells], "nodes": {...}}.
    Replies are processed nearest-first to the killers (then by cell) so a fixture with |A| > stop_above is
    abandoned early; the full partition is computed only for admitted fixtures."""
    Y = board.to_move
    X = other(Y)
    k = HORIZON[cls]
    s = Solver(board, X)
    if killers:
        s.killers = list(killers)
    replies = board.legal_moves(Y)
    focus = killers[:4] if killers else []
    if focus:
        replies.sort(key=lambda r: (min(chebyshev(r, f) for f in focus), r))
    L: Dict[Cell, Any] = {}
    A: List[Cell] = []
    nodes = {}
    for r in replies:
        board.place(r)
        try:
            if board.has_won(Y):          # cannot happen at an admitted root (not OWN_WIN); kept exact
                ok, cert = False, None
            else:
                ok, cert = s.search(k)
        except CapHit:
            board.undo()
            return {"status": "CAP", "L": L, "A": sorted(A), "at": r}
        board.undo()
        nodes[r] = s.nodes
        if ok:
            L[r] = cert
        else:
            A.append(r)
            if len(A) > stop_above:
                return {"status": "TOO_MANY_A", "L": L, "A": sorted(A)}
    status = "OK" if A else "NO_A"
    return {"status": status, "L": L, "A": sorted(A), "nodes": nodes}


# ---------------------------------------------------------------------- certificates as a DAG

def cert_table(L: Dict[Cell, Any]) -> Tuple[Dict[str, int], List[Dict[str, Any]]]:
    """Serialise the reply certificates as a node table, shared sub-certificates once. Cells as [r, c]."""
    ids: Dict[int, int] = {}
    nodes: List[Dict[str, Any]] = []

    def visit(node) -> int:
        if id(node) in ids:
            return ids[id(node)]
        if "win" in node:
            rec = {"win": list(rc(node["win"]))}
            ids[id(node)] = len(nodes)
            nodes.append(rec)
            return ids[id(node)]
        idx = len(nodes)
        ids[id(node)] = idx
        nodes.append(None)
        reps = sorted((list(rc(r)), visit(sub)) for r, sub in node["replies"].items())
        nodes[idx] = {"move": list(rc(node["move"])), "replies": reps}
        return idx

    roots = {f"{rc(r)[0]},{rc(r)[1]}": visit(c) for r, c in sorted(L.items())}
    return roots, nodes

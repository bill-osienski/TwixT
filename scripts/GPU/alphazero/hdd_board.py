"""Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): a mutable
24x24 TwixT board with undo, for the exact labeller.

The rules are the product's: Red joins rows 0 and 23, Black joins columns 0 and 23; corners are forbidden, Red may
not place in columns 0/23 and Black not in rows 0/23. Links form only from the peg just placed, to knight-adjacent
pegs of the same colour, and are skipped when they would properly cross an existing link (shared endpoints do not
cross). This mirrors `game/twixt_state.py` (`_find_new_bridges_on_new_state`, `_crosses_existing_bridge`); the
crossing geometry is that module's own `_proper_intersect_knight`. Tests replay random games under both engines and
compare pegs and links after every ply.

Model-free: no network, no search of any model.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .game.twixt_state import KNIGHT_MOVES, _proper_intersect_knight

N = 24
RED, BLACK = 1, 2
NAME = {RED: "red", BLACK: "black"}
COLOUR = {"red": RED, "black": BLACK}
MAX_PLIES = 600            # gameLogic.js MAX_PLIES: the product draws at this ply

Cell = int


def cell(r: int, c: int) -> Cell:
    return r * N + c


def rc(x: Cell) -> Tuple[int, int]:
    return divmod(x, N)


def other(colour: int) -> int:
    return BLACK if colour == RED else RED


def _knights() -> List[Tuple[Cell, ...]]:
    out = []
    for x in range(N * N):
        r, c = divmod(x, N)
        out.append(tuple(cell(r + dr, c + dc) for dr, dc in KNIGHT_MOVES
                         if 0 <= r + dr < N and 0 <= c + dc < N))
    return out


KN: List[Tuple[Cell, ...]] = _knights()
LINK_ID: Dict[Tuple[Cell, Cell], int] = {}
LINKS: List[Tuple[Cell, Cell]] = []
for _a in range(N * N):
    for _b in KN[_a]:
        if _a < _b:
            LINK_ID[(_a, _b)] = len(LINKS)
            LINKS.append((_a, _b))


def lid(a: Cell, b: Cell) -> int:
    return LINK_ID[(a, b) if a < b else (b, a)]


def _crossings() -> List[Tuple[int, ...]]:
    out = []
    for (a, b) in LINKS:
        (r1, c1), (r2, c2) = rc(a), rc(b)
        found = []
        for x in {a, b}:
            xr, xc = rc(x)
            for dr in range(-3, 4):
                for dc in range(-3, 4):
                    if 0 <= xr + dr < N and 0 <= xc + dc < N:
                        u = cell(xr + dr, xc + dc)
                        for v in KN[u]:
                            if u < v and len({u, v, a, b}) == 4:
                                (r3, c3), (r4, c4) = rc(u), rc(v)
                                if _proper_intersect_knight(c1, r1, c2, r2, c3, r3, c4, r4):
                                    found.append(LINK_ID[(u, v)])
        out.append(tuple(sorted(set(found))))
    return out


CROSS: List[Tuple[int, ...]] = _crossings()


def chebyshev(a: Cell, b: Cell) -> int:
    (r1, c1), (r2, c2) = rc(a), rc(b)
    return max(abs(r1 - r2), abs(c1 - c2))


def goal_bits(x: Cell, colour: int) -> int:
    r, c = divmod(x, N)
    v = r if colour == RED else c
    return 1 if v == 0 else 2 if v == N - 1 else 0


GB = {col: [goal_bits(x, col) for x in range(N * N)] for col in (RED, BLACK)}
#: NL[x] = ((j, crossing link ids), ...) for every knight neighbour j of x
NL = [tuple((j, CROSS[lid(x, j)], lid(x, j)) for j in KN[x]) for x in range(N * N)]


def legal_for(peg: bytearray, x: Cell, colour: int) -> bool:
    if peg[x]:
        return False
    r, c = divmod(x, N)
    if (r == 0 or r == N - 1) and (c == 0 or c == N - 1):
        return False
    if colour == RED:
        return c != 0 and c != N - 1
    return r != 0 and r != N - 1


def goal_cells(colour: int) -> List[Cell]:
    if colour == RED:
        return [cell(r, c) for r in (0, N - 1) for c in range(1, N - 1)]
    return [cell(r, c) for c in (0, N - 1) for r in range(1, N - 1)]


GOAL_CELLS = {RED: goal_cells(RED), BLACK: goal_cells(BLACK)}
#: GOAL_LINE[colour][1|2]: every cell of that colour's goal line 1 (row/col 0) or 2 (row/col 23)
GOAL_LINE = {RED: {1: [cell(0, c) for c in range(N)], 2: [cell(N - 1, c) for c in range(N)]},
             BLACK: {1: [cell(r, 0) for r in range(N)], 2: [cell(r, N - 1) for r in range(N)]}}


class Board:
    """Mutable position with undo. `to_move` is RED or BLACK; `ply` counts placed pegs."""

    __slots__ = ("peg", "bridges", "adj", "to_move", "ply", "pegs_of", "_stack", "_tick", "_ver", "_cc")

    def __init__(self) -> None:
        self.peg = bytearray(N * N)
        self.bridges: Set[int] = set()
        self.adj: List[List[Cell]] = [[] for _ in range(N * N)]
        self.to_move = RED
        self.ply = 0
        self.pegs_of: Dict[int, Set[Cell]] = {RED: set(), BLACK: set()}
        self._stack: List[Tuple[Cell, Tuple[int, ...], int, int]] = []
        # components cache: a colour's components change only when that colour places or removes a peg
        self._tick = 0
        self._ver = {RED: 0, BLACK: 0}
        self._cc: Dict[int, Dict[int, Tuple]] = {RED: {}, BLACK: {}}

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_moves(cls, moves: Sequence[Sequence[int]]) -> "Board":
        b = cls()
        for m in moves:
            x = cell(int(m[0]), int(m[1]))
            if not legal_for(b.peg, x, b.to_move):
                raise ValueError(f"illegal move {list(m)} at ply {b.ply}")
            b.place(x)
        return b

    def copy(self) -> "Board":
        b = Board()
        b.peg = bytearray(self.peg)
        b.bridges = set(self.bridges)
        b.adj = [list(a) for a in self.adj]
        b.to_move, b.ply = self.to_move, self.ply
        b.pegs_of = {RED: set(self.pegs_of[RED]), BLACK: set(self.pegs_of[BLACK])}
        return b

    # ---------------------------------------------------------------- moves
    def links_if_placed(self, x: Cell, colour: int) -> List[Cell]:
        peg, br = self.peg, self.bridges
        out = []
        for j, cr, _ in NL[x]:
            if peg[j] == colour:
                for k in cr:
                    if k in br:
                        break
                else:
                    out.append(j)
        return out

    def place(self, x: Cell) -> None:
        colour = self.to_move
        links = self.links_if_placed(x, colour)
        self.peg[x] = colour
        self.pegs_of[colour].add(x)
        ids = []
        for j in links:
            k = lid(x, j)
            self.bridges.add(k)
            ids.append(k)
            self.adj[x].append(j)
            self.adj[j].append(x)
        self._stack.append((x, tuple(ids), colour, self._ver[colour]))
        self._tick += 1
        self._ver[colour] = self._tick
        self.to_move = other(colour)
        self.ply += 1

    def undo(self) -> None:
        x, ids, colour, prev_ver = self._stack.pop()
        for k in ids:
            self.bridges.discard(k)
            a, b = LINKS[k]
            j = b if a == x else a
            self.adj[j].remove(x)
        self.adj[x] = []
        self.peg[x] = 0
        self.pegs_of[colour].discard(x)
        self._ver[colour] = prev_ver          # the exact earlier state of this colour: its cache entry is valid
        self.to_move = colour
        self.ply -= 1

    def legal(self, x: Cell, colour: Optional[int] = None) -> bool:
        return legal_for(self.peg, x, self.to_move if colour is None else colour)

    def legal_moves(self, colour: Optional[int] = None) -> List[Cell]:
        col = self.to_move if colour is None else colour
        return [x for x in range(N * N) if legal_for(self.peg, x, col)]

    def has_legal(self, colour: int) -> bool:
        if self.ply < 500:            # a colour has >= 528 placeable cells; fewer than 528 are occupied
            return True
        return any(legal_for(self.peg, x, colour) for x in range(N * N))

    # ---------------------------------------------------------------- connectivity
    def components(self, colour: int) -> Tuple[Dict[Cell, int], List[int], List[List[Cell]]]:
        """(cell -> component id, goal flags per id, members per id). Cached per colour version: callers must not
        mutate the result."""
        cache, v = self._cc[colour], self._ver[colour]
        res = cache.get(v)
        if res is None:
            if len(cache) > 512:
                cache.clear()
            res = cache[v] = self._components(colour)
        return res

    def _components(self, colour: int) -> Tuple[Dict[Cell, int], List[int], List[List[Cell]]]:
        comp: Dict[Cell, int] = {}
        gb = GB[colour]
        flags: List[int] = []
        members: List[List[Cell]] = []
        adj = self.adj
        for p in sorted(self.pegs_of[colour]):
            if p in comp:
                continue
            cid = len(flags)
            f = 0
            stack, mem = [p], []
            comp[p] = cid
            while stack:
                q = stack.pop()
                mem.append(q)
                f |= gb[q]
                for s in adj[q]:
                    if s not in comp:
                        comp[s] = cid
                        stack.append(s)
            flags.append(f)
            members.append(mem)
        return comp, flags, members

    def has_won(self, colour: int) -> bool:
        return 3 in self.components(colour)[1]

    def winner(self) -> Optional[int]:
        if self.has_won(RED):
            return RED
        if self.has_won(BLACK):
            return BLACK
        return None

    def wins_with(self, b: Cell, colour: int, comp: Dict[Cell, int], flags: List[int]) -> bool:
        """Would `colour` placing at b complete a connection? (`comp`/`flags` of `colour`, current.)"""
        if not legal_for(self.peg, b, colour):
            return False
        f = GB[colour][b]
        for j in self.links_if_placed(b, colour):
            f |= flags[comp[j]]
        return f == 3

    def goal_reach(self, colour: int, comp: Dict[Cell, int], flags: List[int],
                   members: List[List[Cell]]) -> Tuple[Set[Cell], Set[Cell]]:
        """(R1, R2): the cells that could give a placed `colour` peg goal 1 / goal 2 contact -- the goal line itself
        and every cell knight-adjacent to a peg of a component touching that goal. A necessary condition only."""
        r1: Set[Cell] = set(GOAL_LINE[colour][1])
        r2: Set[Cell] = set(GOAL_LINE[colour][2])
        for cid, f in enumerate(flags):
            if f:
                for p in members[cid]:
                    if f & 1:
                        r1.update(KN[p])
                    if f & 2:
                        r2.update(KN[p])
        return r1, r2

    def immediate_wins(self, colour: int, through: Optional[Cell] = None) -> List[Cell]:
        """`colour`'s immediate winning moves, sorted (legality for `colour`, whoever is to move).

        Exact. A winning move b's component is b plus the components it links to, so b must reach both goals:
        b lies in R1 and in R2 (`goal_reach`). With `through` (a `colour` peg just placed, and no `colour` win before
        it), b must also link to `through`'s component: Lemma 1's proof shows any new win contains it. Every
        candidate is then tested exactly.
        """
        comp, flags, members = self.components(colour)
        r1, r2 = self.goal_reach(colour, comp, flags, members)
        cand = r1 & r2
        if through is not None:
            near: Set[Cell] = set()
            for p in members[comp[through]]:
                near.update(KN[p])
            cand &= near
        peg = self.peg
        return sorted(b for b in cand if not peg[b] and self.wins_with(b, colour, comp, flags))

    def wins_overlay(self, b: Cell, colour: int, comp: Dict[Cell, int], flags: List[int], ca: Set[Cell],
                     fa: int) -> bool:
        """`wins_with` after `colour` placed a, using the components from before a: a's component C_a (`ca`, goal
        flags `fa`) replaces the components a joined; every other component is unchanged by a."""
        if not legal_for(self.peg, b, colour):
            return False
        f = GB[colour][b]
        for j in self.links_if_placed(b, colour):
            f |= fa if j in ca else flags[comp[j]]
        return f == 3

    def threat_candidates(self, a: Cell, colour: int, comp: Dict[Cell, int], flags: List[int],
                          members: List[List[Cell]], r1: Set[Cell], r2: Set[Cell],
                          r12: Optional[Set[Cell]] = None,
                          near_cache: Optional[Dict[int, Set[Cell]]] = None) -> Tuple[Set[Cell], Set[Cell], int]:
        """Before placing `colour` at a (no `colour` win now): a superset of the cells b that would win after a.

        After a, a's component C_a is a plus the components a links to. A new win b must link to C_a (Lemma 1's
        proof) and lie in R1 and R2 computed before a (the other components are unchanged by a, and C_a's own goal
        contact is covered by b's link to it). Empty means a creates no threat. Returns (candidates, C_a, C_a's
        goal flags). `near_cache` (per position) holds each component's knight-neighbour cells."""
        fa = GB[colour][a]
        ca = {a}
        near = set(KN[a])
        for j in self.links_if_placed(a, colour):
            cid = comp[j]
            fa |= flags[cid]
            ca.update(members[cid])
            if near_cache is None:
                for p in members[cid]:
                    near.update(KN[p])
            else:
                nc = near_cache.get(cid)
                if nc is None:
                    nc = near_cache[cid] = {x for p in members[cid] for x in KN[p]}
                near |= nc
        need = 3 & ~fa                    # never 0: fa == 3 would be a win by a itself, excluded by the caller
        ok = r1 if need == 1 else r2 if need == 2 else (r12 if r12 is not None else (r1 & r2))
        peg = self.peg
        return {b for b in near & ok if not peg[b] and b != a}, ca, fa

    def lemma1(self, colour: int) -> List[Cell]:
        """Lemma 1's set: N(P) union (G intersect N(N(P))), legal and empty for `colour`. Sorted."""
        peg = self.peg
        n1: Set[Cell] = set()
        for p in self.pegs_of[colour]:
            n1.update(KN[p])
        out = {x for x in n1 if legal_for(peg, x, colour)}
        for g in GOAL_CELLS[colour]:
            if g not in out and legal_for(peg, g, colour) and any(y in n1 for y in KN[g]):
                out.add(g)
        return sorted(out)

    # ---------------------------------------------------------------- export
    def key(self) -> Tuple[bytes, frozenset]:
        return bytes(self.peg), frozenset(self.bridges)

    def pegs_rc(self) -> List[List]:
        return [[r, c, NAME[self.peg[cell(r, c)]]] for r in range(N) for c in range(N) if self.peg[cell(r, c)]]

    def links_rc(self) -> List[List[int]]:
        return sorted([*rc(a), *rc(b)] for a, b in (LINKS[k] for k in self.bridges))

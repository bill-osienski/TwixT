"""Hard policy whole-board context (card docs/superpowers/2026-11-30-hard-policy-context-card.md, revision 2, §3):
the model-free flip-pair constructor and the F1 pilot driver.

    PYTHONPATH=. python -B -m scripts.GPU.alphazero.hpc_pairs pilot --workers 16      # gate HPC_PILOT_AUTHORIZED

A FLIP PAIR (P1, P2; a, b), Hard (the defender Y) to move in both (card §3.1):
  1. P2 differs from P1 only by where one defender peg q stands (record index kept: same ply, side, phase);
  2. both edit cells are at Chebyshev distance >= 14 from a and from b;
  3. the 30-plane encoded input is identical within +/-13 of a and of b, identity and mirror orientation;
  4. in P1, a survives (A) and b loses (L, with a certificate) at the source's class horizon; in P2 the reverse.

The construction (card §3.2, with the build decisions of revision 2 §3.2.1):
  sources   fresh heuristic games (the diagnostic's player, unchanged) in namespace NS; per game the first admitted L2
            and the first admitted L3 fixture (diagnostic admission: status OK, 1 <= |A| <= 8), ply 21..560;
  (a, b)    one per source: the first pair, in the frozen order, of refuted replies whose certificates reach far
            (>= 14 from both) in different far regions, with a far defender peg to move;
  edits     q (the first 3 far defender pegs in record order) moved to a breaker cell of a's line (P1) or of b's line
            (P2); breakers = the far certificate cells and their knight neighbours, empty in the source, first 4;
  filters   legality -> distance -> window identity -> no defender immediate win -> the four verdicts (cheapest
            first) -> the independent JS verifier (tests/hdd/hpc_verify.mjs).

A game gives at most one pair (the first verified, L2 source before L3). Pairs are deduplicated by position key and by
template (the symmetry-canonical hash of the encoded windows around a and b) in game order over the completed game
prefix. Pilot pairs are never evaluated (card §3.5). Model-free: no network, teacher or Hard is loaded.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import hdd_generate as G
from . import hdd_solver as SV
from .hdd_board import BLACK, COLOUR, KN, MAX_PLIES, N, NAME, RED, Board, Cell, cell, chebyshev, legal_for, other, rc

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD = "docs/superpowers/2026-11-30-hard-policy-context-card.md"
NS = "hard-policy-context/20261130/pilot"
OUT_REL = "docs/superpowers/evidence/hard-policy-context-pilot"
GATE_REL = "scripts/GPU/alphazero/hpc_pilot_authorization.py"
VERIFIER = "tests/hdd/hpc_verify.mjs"

# ── card §3 (frozen) ──
FAR = 14                    # edit cells and far certificate cells: Chebyshev >= FAR from a and from b
WINDOW = 13                 # the encoder's receptive field: windows of +/- WINDOW
MAX_PEGS = 3                # far defender pegs q per source, record order
MAX_BREAKERS = 4            # breaker cells per reply line
REGION_SEP = 4              # "different far regions": no far cell of a's line within Chebyshev 4 of one of b's
BAND = (21, 560)            # the diagnostic's selection bands (ply 21..560)
PILOT_S = 3600              # F1: at most 1 h wall (card §3.6)
PILOT_MIN_PAIRS = 8         # fewer verified pairs: STOP_INFEASIBLE
JS_CORE_S = 300             # per pair: replay, product-encoder windows, certificate replay
JS_A_S = 120                # per A verdict: the JS re-derivation (a TIMEOUT is flagged, not a rejection)
DRAIN_S = 600               # after the deadline: wait for in-flight games (all discarded) before terminating
CLASSES = ("L2", "L3")
COLOURS = ("red", "black")

#: rejection steps, in filter order (card §3.2 item 4); every constructed candidate stops at exactly one
CANDIDATE_STEPS = ("legality", "distance", "window", "own_win", "a_cert_still_holds_P1", "b_cert_still_holds_P2",
                   "b_not_L_P1", "a_not_L_P2", "a_not_A_P1", "b_not_A_P2", "solver_cap",
                   "js_core_timeout", "js_replay", "js_window", "js_distance", "js_own_win", "js_cert", "js_A_contradicted",
                   "accepted", "not_tried_game_done")
SOURCE_STEPS = ("no_fixture", "band", "excluded", "no_far_lines", "no_pair_far_from_both",
                "no_pair_in_separate_regions", "no_pair_with_breakers", "no_far_peg", "candidates_built")


class Deadline(Exception):
    pass


class Refused(Exception):
    pass


# ---------------------------------------------------------------------- games (the diagnostic's player, new seeds)

def game_seed(colour: str, i: int, ns: str = NS) -> int:
    return int(hashlib.sha256(f"{ns}/{colour}/game {i}".encode()).hexdigest()[:16], 16)


def game_of(g: int) -> Tuple[str, int]:
    """Global game index g -> (defender colour stream, index in that stream): red, black, red, ..."""
    return COLOURS[g % 2], g // 2


def play(colour: str, i: int, ns: str = NS) -> List[List[int]]:
    """`hdd_generate.play` with this card's seed (same player, epsilon, temperature and ply cap)."""
    rng = random.Random(game_seed(colour, i, ns))
    b = Board()
    history: List[Tuple[str, int, int]] = []
    moves: List[List[int]] = []
    while b.ply < G.GAME_PLY_CAP and b.winner() is None and b.has_legal(b.to_move):
        x = G.choose(b, history, rng)
        history.append((NAME[b.to_move], *rc(x)))
        moves.append(list(rc(x)))
        b.place(x)
    return moves


def scan_sources(moves: Sequence, Y: int, deadline: float = math.inf) -> Dict[str, Dict[str, Any]]:
    """The first admitted L2 and L3 fixture with Y to move (`hdd_generate.process_game`'s scan, L1 not taken)."""
    b = Board()
    taken: Dict[str, Dict[str, Any]] = {}
    for ply in range(len(moves) + 1):
        if ply > 0:
            b.place(cell(*moves[ply - 1]))
        if b.to_move != Y or ply > SV.MAX_PLY or len(taken) == len(CLASSES):
            continue
        if time.monotonic() > deadline:
            raise Deadline()
        cls, info = SV.root_class(b, want=tuple(c for c in CLASSES if c not in taken))
        if cls not in CLASSES or cls in taken:
            continue
        part = SV.partition(b, cls, killers=info.get("killers"))
        if part["status"] == "OK" and 1 <= len(part["A"]) <= SV.MAX_A:
            taken[cls] = {"ply": ply, "A": list(part["A"]), "L": part["L"]}
    return taken


# ---------------------------------------------------------------------- certificates

def cert_cells(cert: Any) -> List[Cell]:
    """The attacker cells of a certificate (move and win cells), depth first, replies in cell order, once each."""
    out: List[Cell] = []
    seen_nodes, seen_cells = set(), set()

    def visit(node):
        if id(node) in seen_nodes:
            return
        seen_nodes.add(id(node))
        c = node["win"] if "win" in node else node["move"]
        if c not in seen_cells:
            seen_cells.add(c)
            out.append(c)
        if "move" in node:
            for r in sorted(node["replies"]):
                visit(node["replies"][r])

    visit(cert)
    return out


def cert_holds(b: Board, node: Any, X: int) -> bool:
    """Does the certificate prove an X win from b (X to move)? The solver's own semantics (`hdd_solver` docstring):
    terminal -> no; a win node needs that immediate win; a move node needs a legal threat with no defender immediate
    win, and a branch proving each defender saving reply (`Solver.saving`, exact)."""
    if b.winner() is not None or b.ply >= MAX_PLIES or not b.has_legal(X):
        return False
    if "win" in node:
        return node["win"] in b.immediate_wins(X)
    a = node["move"]
    if b.to_move != X or not b.legal(a, X):
        return False
    b.place(a)
    try:
        T = b.immediate_wins(X)
        if not T or b.immediate_wins(other(X)):
            return False
        for r in SV.Solver(b, X).saving(T):
            sub = node["replies"].get(r)
            if sub is None:
                return False
            b.place(r)
            try:
                if not cert_holds(b, sub, X):
                    return False
            finally:
                b.undo()
        return True
    finally:
        b.undo()


class DeadlineSolver(SV.Solver):
    """`hdd_solver.Solver` unchanged, plus a wall deadline checked every 256 nodes."""

    def __init__(self, board: Board, attacker: int, deadline: float) -> None:
        super().__init__(board, attacker)
        self.deadline = deadline

    def att_win(self, k: int):
        if self.nodes % 256 == 0 and time.monotonic() > self.deadline:
            raise Deadline()
        return super().att_win(k)


def refuted(b: Board, reply: Cell, k: int, deadline: float) -> Tuple[bool, Any]:
    """Defender Y = b.to_move plays `reply`: (lost within k, certificate). CapHit and Deadline propagate."""
    Y = b.to_move
    b.place(reply)
    try:
        if b.has_won(Y):
            return False, None
        return DeadlineSolver(b, other(Y), deadline).search(k)
    finally:
        b.undo()


def cert_holds_after(b: Board, reply: Cell, cert: Any) -> bool:
    Y = b.to_move
    b.place(reply)
    try:
        return not b.has_won(Y) and cert_holds(b, cert, other(Y))
    finally:
        b.undo()


# ---------------------------------------------------------------------- the encoder windows

def tensor(moves: Sequence) -> np.ndarray:
    """The Python encoder (30, 24, 24); parity with the product's toTensorHWC was verified in the diagnostic's C4.
    The product's JS encoder re-checks every pair that reaches the JS verifier."""
    from .game.twixt_state import TwixtState
    return TwixtState.from_moves([tuple(m) for m in moves]).to_tensor()


def mirror_moves(moves: Sequence) -> List[List[int]]:
    return [[int(r), N - 1 - int(c)] for r, c in moves]


def windows_equal(t1: np.ndarray, t2: np.ndarray, cells: Iterable[Tuple[int, int]], w: int = WINDOW) -> bool:
    for r, c in cells:
        r0, r1, c0, c1 = max(0, r - w), min(N, r + w + 1), max(0, c - w), min(N, c + w + 1)
        if not np.array_equal(t1[:, r0:r1, c0:c1], t2[:, r0:r1, c0:c1]):
            return False
    return True


#: the four goal-preserving symmetries (hdd_build.SYMS)
SYMS = ((lambda r, c: (r, c)), (lambda r, c: (r, N - 1 - c)), (lambda r, c: (N - 1 - r, c)),
        (lambda r, c: (N - 1 - r, N - 1 - c)))


def template_key(moves: Sequence, a: Cell, b: Cell) -> str:
    """The least, over the four symmetries, sha256 of the encoded cells within +/-13 of a or b (cell order, all
    30 channels), with a and b as an unordered pair: what a local arm sees of the pair."""
    best = None
    for f in SYMS:
        t = tensor([list(f(*m)) for m in moves])
        ab = sorted([f(*rc(a)), f(*rc(b))])
        cells = sorted({(r, c) for (r0, c0) in ab for r in range(max(0, r0 - WINDOW), min(N, r0 + WINDOW + 1))
                        for c in range(max(0, c0 - WINDOW), min(N, c0 + WINDOW + 1))})
        h = hashlib.sha256(json.dumps(ab).encode())
        for r, c in cells:
            h.update(bytes([r, c]))
            h.update(np.ascontiguousarray(t[:, r, c], dtype="<f4").tobytes())
        d = h.hexdigest()
        best = d if best is None or d < best else best
    return best


# ---------------------------------------------------------------------- the candidates of one source

def far_cells(cells: Sequence[Cell], a: Cell, b: Cell) -> List[Cell]:
    return [c for c in cells if chebyshev(c, a) >= FAR and chebyshev(c, b) >= FAR]


def breakers(far: Sequence[Cell], S: Board) -> List[Cell]:
    """The far cells and their knight neighbours, in order, empty in the source; the first MAX_BREAKERS."""
    out: List[Cell] = []
    for c in far:
        for y in (c, *KN[c]):
            if y not in out and not S.peg[y]:
                out.append(y)
                if len(out) == MAX_BREAKERS:
                    return out
    return out


def choose_ab(S: Board, A: Sequence[Cell], L: Dict[Cell, Any], record: Sequence[Cell]
              ) -> Tuple[Optional[Dict[str, Any]], str]:
    """The source's single (a, b) (revision 2 §3.2.1). Replies: refuted, with a certificate cell >= FAR from the reply
    itself; ranked by distance to the nearest A move, then cell. The first pair (i < j) whose lines both reach >= FAR
    from a and b, in different far regions, with breakers on both lines and a far defender peg."""
    cells = {r: cert_cells(c) for r, c in L.items()}
    reach = sorted((r for r in L if any(chebyshev(x, r) >= FAR for x in cells[r])),
                   key=lambda r: (min(chebyshev(r, z) for z in A), r))
    Y = S.to_move
    pegs_Y = [(i, x) for i, x in enumerate(record) if (i % 2 == 0) == (Y == RED)]
    if len(reach) < 2:
        return None, "no_far_lines"
    stage = 0                           # the furthest test any pair passed (for the rejection count)
    for i, a in enumerate(reach):
        for b in reach[i + 1:]:
            fa, fb = far_cells(cells[a], a, b), far_cells(cells[b], a, b)
            if not fa or not fb:
                continue
            stage = max(stage, 1)
            if any(chebyshev(x, y) <= REGION_SEP for x in fa for y in fb):
                continue
            stage = max(stage, 2)
            ba, bb = breakers(fa, S), breakers(fb, S)
            if not ba or not bb or set(ba) & set(bb):
                continue
            stage = max(stage, 3)
            q = [(i_, x) for i_, x in pegs_Y if chebyshev(x, a) >= FAR and chebyshev(x, b) >= FAR][:MAX_PEGS]
            if not q:
                continue
            return {"a": a, "b": b, "far_a": fa, "far_b": fb, "breakers_a": ba, "breakers_b": bb, "pegs": q,
                    "reach_replies": len(reach)}, ""
    return None, ("no_pair_far_from_both", "no_pair_in_separate_regions", "no_pair_with_breakers", "no_far_peg")[stage]


class Position:
    """One edited position (q at record index `idx` moved to x), with its lazily computed checks."""

    def __init__(self, record: Sequence[Cell], idx: int, x: Cell) -> None:
        self.moves = [list(rc(y)) for y in record[:idx]] + [list(rc(x))] + [list(rc(y)) for y in record[idx + 1:]]
        self.x = x
        self._board = None
        self._legal = None
        self._t = None
        self.cache: Dict[str, Any] = {}

    def legal(self) -> bool:
        if self._legal is None:
            try:
                self._board = Board.from_moves(self.moves)
                self._legal = True
            except ValueError:
                self._legal = False
        return self._legal

    @property
    def board(self) -> Board:
        return self._board

    def tensors(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._t is None:
            self._t = (tensor(self.moves), tensor(mirror_moves(self.moves)))
        return self._t


def mirror_cell(x: Cell) -> Tuple[int, int]:
    r, c = rc(x)
    return r, N - 1 - c


def construct(src_moves: Sequence, src: Dict[str, Any], cls: str, deadline: float,
              js: Callable[[Dict[str, Any]], Dict[str, Any]], counts: Dict[str, int],
              timing: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """All candidates of one source, in order; the first that passes every filter (or None). `counts` gets one
    entry per constructed candidate (its stopping step) and the source-level step."""
    t0 = time.monotonic()
    record = [cell(*m) for m in src_moves[:src["ply"]]]
    S = Board.from_moves(src_moves[:src["ply"]])
    k = SV.HORIZON[cls]
    ab, why = choose_ab(S, src["A"], src["L"], record)
    if ab is None:
        counts[why] = counts.get(why, 0) + 1
        timing["construct_s"] += time.monotonic() - t0
        return None
    counts["candidates_built"] = counts.get("candidates_built", 0) + 1
    a, b = ab["a"], ab["b"]
    cert_a, cert_b = src["L"][a], src["L"][b]
    cands = [(i, x0, x1, x2) for i, x0 in ab["pegs"] for x1 in ab["breakers_a"] for x2 in ab["breakers_b"]]
    P1s: Dict[Tuple[int, Cell], Position] = {}
    P2s: Dict[Tuple[int, Cell], Position] = {}
    win_cells = [rc(a), rc(b)]
    mir_cells = [mirror_cell(a), mirror_cell(b)]
    found = None
    for n, (i, x0, x1, x2) in enumerate(cands):
        if found is not None:
            counts["not_tried_game_done"] = counts.get("not_tried_game_done", 0) + 1
            continue
        P1 = P1s.setdefault((i, x1), Position(record, i, x1))
        P2 = P2s.setdefault((i, x2), Position(record, i, x2))
        step = _filters(P1, P2, a, b, x1, x2, k, cert_a, cert_b, win_cells, mir_cells, deadline)
        if step is None:
            timing["construct_s"] += time.monotonic() - t0
            t1 = time.monotonic()
            pair = {"class": cls, "source_ply": src["ply"], "source_moves": [list(m) for m in src_moves[:src["ply"]]],
                    "a": list(rc(a)), "b": list(rc(b)), "q_index": i, "x0": list(rc(x0)), "x1": list(rc(x1)),
                    "x2": list(rc(x2)), "P1": P1.moves, "P2": P2.moves, "candidate_index": n,
                    "far_a": [list(rc(x)) for x in ab["far_a"]], "far_b": [list(rc(x)) for x in ab["far_b"]],
                    "cert_b_P1": _table(b, P1.cache["b_cert"]), "cert_a_P2": _table(a, P2.cache["a_cert"]),
                    "cert_source": {"b_P1": P1.cache["b_cert_from"], "a_P2": P2.cache["a_cert_from"]}}
            res = js(pair)
            timing["js_s"] += time.monotonic() - t1
            t0 = time.monotonic()
            step = res["step"]
            pair["js"] = res
            if step == "accepted":
                pair["template"] = template_key(P1.moves, a, b)
                found = pair
        counts[step] = counts.get(step, 0) + 1
    timing["construct_s"] += time.monotonic() - t0
    return found


def _table(reply: Cell, cert: Any) -> Dict[str, Any]:
    roots, nodes = SV.cert_table({reply: cert})
    return {"root": roots[f"{rc(reply)[0]},{rc(reply)[1]}"], "nodes": nodes}


def _filters(P1: Position, P2: Position, a: Cell, b: Cell, x1: Cell, x2: Cell, k: int, cert_a, cert_b,
             cells, mcells, deadline: float) -> Optional[str]:
    if not P1.legal() or not P2.legal():
        return "legality"
    if min(chebyshev(x, y) for x in (x1, x2) for y in (a, b)) < FAR:
        return "distance"
    (t1, m1), (t2, m2) = P1.tensors(), P2.tensors()
    if not windows_equal(t1, t2, cells) or not windows_equal(m1, m2, mcells):
        return "window"
    for P in (P1, P2):
        if "own_win" not in P.cache:
            P.cache["own_win"] = bool(P.board.immediate_wins(P.board.to_move))
        if P.cache["own_win"]:
            return "own_win"
    if "a_cert_holds" not in P1.cache:
        P1.cache["a_cert_holds"] = cert_holds_after(P1.board, a, cert_a)
    if P1.cache["a_cert_holds"]:
        return "a_cert_still_holds_P1"
    if "b_cert_holds" not in P2.cache:
        P2.cache["b_cert_holds"] = cert_holds_after(P2.board, b, cert_b)
    if P2.cache["b_cert_holds"]:
        return "b_cert_still_holds_P2"
    try:
        for P, r, cert, key, step in ((P1, b, cert_b, "b", "b_not_L_P1"), (P2, a, cert_a, "a", "a_not_L_P2")):
            if f"{key}_L" not in P.cache:
                if cert_holds_after(P.board, r, cert):
                    P.cache[f"{key}_L"], P.cache[f"{key}_cert"], P.cache[f"{key}_cert_from"] = True, cert, "source"
                else:
                    lost, c = refuted(P.board, r, k, deadline)
                    P.cache[f"{key}_L"], P.cache[f"{key}_cert"], P.cache[f"{key}_cert_from"] = lost, c, "solver"
            if not P.cache[f"{key}_L"]:
                return step
        for P, r, key, step in ((P1, a, "a", "a_not_A_P1"), (P2, b, "b", "b_not_A_P2")):
            if f"{key}_A" not in P.cache:
                P.cache[f"{key}_A"] = not refuted(P.board, r, k, deadline)[0]
            if not P.cache[f"{key}_A"]:
                return step
    except SV.CapHit:
        return "solver_cap"
    return None


# ---------------------------------------------------------------------- the JS verifier (independent, product rules)

def js_verify(pair: Dict[str, Any], deadline: float, node: str = "node") -> Dict[str, Any]:
    """tests/hdd/hpc_verify.mjs: `core` (replay, product-encoder windows both orientations, distance, own win, both
    certificates replayed) then `acheck` for a in P1 and b in P2 (capped; TIMEOUT flagged, L a contradiction)."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="hpc-js-") as d:
        f = pathlib.Path(d) / "pair.json"
        f.write_text(json.dumps(pair))
        core = _run_js([node, str(ROOT / VERIFIER), "core", str(f)], min(JS_CORE_S, deadline - time.monotonic()))
        if core is None:
            if time.monotonic() >= deadline:
                raise Deadline()
            return {"step": "js_core_timeout", "core": "TIMEOUT", "seconds": round(time.monotonic() - t0, 3)}
        out: Dict[str, Any] = {"core": core}
        for name, step in (("replay_ok", "js_replay"), ("windows_ok", "js_window"), ("distance_ok", "js_distance"),
                           ("own_win_free", "js_own_win"), ("certs_ok", "js_cert")):
            if not core.get(name):
                out.update(step=step, seconds=round(time.monotonic() - t0, 3))
                return out
        A = {}
        for who, moves, reply in (("a_P1", pair["P1"], pair["a"]), ("b_P2", pair["P2"], pair["b"])):
            g = pathlib.Path(d) / f"{who}.json"
            g.write_text(json.dumps({"moves": moves, "reply": reply, "class": pair["class"]}))
            remain = deadline - time.monotonic()
            r = _run_js([node, str(ROOT / VERIFIER), "acheck", str(g)], min(JS_A_S, remain))
            if r is None and remain <= JS_A_S and time.monotonic() >= deadline:
                raise Deadline()
            A[who] = "TIMEOUT" if r is None else r["verdict"]
        out["A"] = A
        out["step"] = "js_A_contradicted" if "L" in A.values() else "accepted"
        out["A_confirmed"] = all(v == "A" for v in A.values())
        out["seconds"] = round(time.monotonic() - t0, 3)
        return out


def _run_js(cmd: List[str], timeout: float) -> Optional[Dict[str, Any]]:
    if timeout <= 0:
        return None
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return {"error": p.stderr[-2000:]}
    return json.loads(p.stdout)


# ---------------------------------------------------------------------- one game

def run_game(g: int, deadline: float, excluded: frozenset = frozenset(),
             js: Optional[Callable[[Dict[str, Any], float], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Play game g, take its sources, construct; the first verified pair (if any). Truncated at the deadline."""
    from .hdd_build import position_key
    colour, i = game_of(g)
    js = js or js_verify
    timing = {"play_s": 0.0, "scan_s": 0.0, "construct_s": 0.0, "js_s": 0.0}
    counts: Dict[str, int] = {}
    out: Dict[str, Any] = {"game": g, "colour": colour, "index": i, "truncated": False, "pair": None,
                           "counts": counts, "timing": timing, "sources": {}}
    try:
        t = time.monotonic()
        moves = play(colour, i)
        timing["play_s"] = time.monotonic() - t
        out["plies"] = len(moves)
        if time.monotonic() > deadline:
            raise Deadline()
        t = time.monotonic()
        srcs = scan_sources(moves, COLOUR[colour], deadline)
        timing["scan_s"] = time.monotonic() - t
        for cls in CLASSES:
            src = srcs.get(cls)
            if src is None:
                counts["no_fixture"] = counts.get("no_fixture", 0) + 1
                out["sources"][cls] = None
                continue
            out["sources"][cls] = {"ply": src["ply"], "A": len(src["A"]), "L": len(src["L"])}
            if not BAND[0] <= src["ply"] <= BAND[1]:
                counts["band"] = counts.get("band", 0) + 1
                continue
            if position_key(Board.from_moves(moves[:src["ply"]])) in excluded:
                counts["excluded"] = counts.get("excluded", 0) + 1
                continue
            if out["pair"] is not None:
                continue
            pair = construct(moves, src, cls, deadline, lambda p: js(p, deadline), counts, timing)
            if pair is not None:
                pair.update(game=g, colour=colour, index=i, id=f"{colour}/game {i}/{cls}/flip")
                pair["keys"] = {"S": position_key(Board.from_moves(pair["source_moves"])),
                                "P1": position_key(Board.from_moves(pair["P1"])),
                                "P2": position_key(Board.from_moves(pair["P2"]))}
                out["pair"] = pair
    except Deadline:
        out["truncated"] = True
    out["finished"] = time.monotonic()
    out["late"] = out["finished"] > deadline
    for k_ in timing:
        timing[k_] = round(timing[k_], 3)
    return out


# ---------------------------------------------------------------------- the pilot

def exclusion_keys(root: pathlib.Path = ROOT) -> Tuple[frozenset, Dict[str, int]]:
    """Every diagnostic fixture and pair position and every one-move-loss control and test case, by key."""
    from .hdd_build import position_key
    keys, counts = set(), {}
    ev = root / "docs/superpowers/evidence"
    d = json.loads((ev / "hard-defence-diag-build/fixtures.json").read_text())
    recs = [x["moves"] for x in d["items"]] + [p[k]["moves"] for p in d["pairs"] for k in ("P", "P2")]
    counts["hard-defence-diag-build"] = len(recs)
    for name in ("controls", "testcases"):
        items = json.loads((ev / f"hard-oneloss-build/{name}.json").read_text())["items"]
        recs += [x["moves"] for x in items]
        counts[f"hard-oneloss-build/{name}"] = len(items)
    for m in recs:
        keys.add(position_key(Board.from_moves(m)))
    return frozenset(keys), counts


def select(results: Sequence[Dict[str, Any]], excluded: frozenset) -> Dict[str, Any]:
    """The completed prefix (games 0..p-1 all finished in time) and its pairs, deduplicated in game order."""
    by = {r["game"]: r for r in results}
    p = 0
    while p in by and not by[p]["truncated"] and not by[p]["late"]:
        p += 1
    seen_keys, seen_templates = set(excluded), set()
    pairs, dropped = [], {"duplicate_key": 0, "duplicate_template": 0}
    for g in range(p):
        pr = by[g]["pair"]
        if pr is None:
            continue
        ks = [pr["keys"]["P1"], pr["keys"]["P2"]]
        if any(k in seen_keys for k in ks):
            dropped["duplicate_key"] += 1
            continue
        if pr["template"] in seen_templates:
            dropped["duplicate_template"] += 1
            continue
        seen_keys.update(ks)
        seen_templates.add(pr["template"])
        pairs.append(pr)
    return {"prefix_games": p, "pairs": pairs, "dropped": dropped,
            "beyond_prefix_completed": sum(1 for g, r in by.items() if g >= p and not r["truncated"] and not r["late"])}


def gate_open(root: pathlib.Path = ROOT) -> bool:
    text = (root / GATE_REL).read_text()
    return re.search(r"^HPC_PILOT_AUTHORIZED = True$", text, re.M) is not None


def drive(workers: int, wall_s: float, game_fn: Callable[..., Dict[str, Any]], excluded: frozenset,
          drain_s: float = DRAIN_S) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Games in index order on `workers` processes, at most `workers` in flight, none started after the deadline.
    After the deadline, in-flight games are waited for up to drain_s (they are discarded: late or truncated)."""
    from multiprocessing import get_context
    ctx = get_context("spawn")
    start = time.monotonic()
    deadline = start + wall_s
    results: List[Dict[str, Any]] = []
    pool = ctx.Pool(workers)
    inflight: Dict[int, Any] = {}
    nxt = 0
    terminated = False
    try:
        while True:
            now = time.monotonic()
            while now < deadline and len(inflight) < workers:
                inflight[nxt] = pool.apply_async(game_fn, (nxt, deadline, excluded))
                nxt += 1
            for g in [g for g, h in inflight.items() if h.ready()]:
                results.append(inflight.pop(g).get())
            if not inflight and now >= deadline:
                break
            if now >= deadline + drain_s:
                terminated = True
                break
            time.sleep(0.05)
    finally:
        if terminated:
            pool.terminate()
        else:
            pool.close()
        pool.join()
    for g in inflight:
        results.append({"game": g, "truncated": True, "late": True, "pair": None, "counts": {}, "timing": {},
                        "terminated": True})
    return results, {"started_games": nxt, "wall_s": round(time.monotonic() - start, 1),
                     "terminated_in_flight": sorted(inflight) if terminated else []}


def summarise(results: Sequence[Dict[str, Any]], sel: Dict[str, Any]) -> Dict[str, Any]:
    pre = [r for r in results if r["game"] < sel["prefix_games"]]
    counts: Dict[str, int] = {}
    timing = {"play_s": 0.0, "scan_s": 0.0, "construct_s": 0.0, "js_s": 0.0}
    for r in pre:
        for k, v in r["counts"].items():
            counts[k] = counts.get(k, 0) + v
        for k, v in r["timing"].items():
            timing[k] += v
    sources = {cls: sum(1 for r in pre if r.get("sources", {}).get(cls)) for cls in CLASSES}
    js_times = [p["js"]["seconds"] for p in sel["pairs"]]
    return {"games": len(pre), "sources_found": sources, "counts": counts,
            "candidate_steps": {s: counts.get(s, 0) for s in CANDIDATE_STEPS},
            "source_steps": {s: counts.get(s, 0) for s in SOURCE_STEPS},
            "timing_s": {k: round(v, 1) for k, v in timing.items()},
            "accepted_js_seconds": js_times,
            "A_confirmed_in_js": sum(1 for p in sel["pairs"] if p["js"].get("A_confirmed")),
            "A_timeouts": sum(1 for p in sel["pairs"] for v in p["js"]["A"].values() if v == "TIMEOUT")}


def run_pilot(workers: int, root: pathlib.Path = ROOT, wall_s: float = PILOT_S,
              game_fn: Callable[..., Dict[str, Any]] = run_game) -> int:
    if not gate_open(root):
        raise Refused("HPC_PILOT_AUTHORIZED is closed")
    out = root / OUT_REL
    if (out / "record.json").exists() or (out / "pairs.json").exists():
        raise Refused(f"{OUT_REL} already holds a pilot (one-shot)")
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    card_sha = hashlib.sha256((root / CARD).read_bytes()).hexdigest()
    excluded, ex_counts = exclusion_keys(root)
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results, run = drive(workers, wall_s, game_fn, excluded)
    sel = select(results, excluded)
    summ = summarise(results, sel)
    n = len(sel["pairs"])
    verdict = "F1_PASS" if n >= PILOT_MIN_PAIRS else "STOP_INFEASIBLE"
    rec = {"schema": "hard-policy-context-pilot/1", "card": CARD, "card_sha256": card_sha, "code_head": head,
           "namespace": NS, "started_utc": started, "workers": workers, "wall_cap_s": wall_s, "run": run,
           "parameters": {"far": FAR, "window": WINDOW, "max_pegs": MAX_PEGS, "max_breakers": MAX_BREAKERS,
                          "region_sep": REGION_SEP, "band": list(BAND), "horizons": SV.HORIZON,
                          "node_cap": SV.NODE_CAP, "js_core_s": JS_CORE_S, "js_A_s": JS_A_S,
                          "min_pairs": PILOT_MIN_PAIRS},
           "exclusions": {"keys": len(excluded), "sources": ex_counts},
           "prefix_games": sel["prefix_games"], "beyond_prefix_completed": sel["beyond_prefix_completed"],
           "dropped": sel["dropped"], "summary": summ, "verified_pairs": n, "verdict": verdict,
           "pairs_by_colour": {c: sum(1 for p in sel["pairs"] if p["colour"] == c) for c in COLOURS},
           "pairs_by_class": {c: sum(1 for p in sel["pairs"] if p["class"] == c) for c in CLASSES},
           "note": "PILOT ONLY: these pairs are never evaluated (card §3.5); the generation uses fresh seeds."}
    pj = json.dumps({"card": CARD, "pairs": sel["pairs"]}, sort_keys=True).encode()
    with open(out / "pairs.json", "xb") as f:
        f.write(pj)
    gl = b"".join(json.dumps({k: v for k, v in r.items() if k != "pair"} | {"pair_id": (r.get("pair") or {}).get("id")},
                             sort_keys=True).encode() + b"\n" for r in sorted(results, key=lambda r: r["game"]))
    with open(out / "games.jsonl.gz", "xb") as f:
        f.write(gzip.compress(gl, mtime=0))
    rec["pairs_sha256"] = hashlib.sha256(pj).hexdigest()
    rec["games_sha256"] = hashlib.sha256(gl).hexdigest()
    with open(out / "record.json", "x") as f:
        f.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": verdict, "verified_pairs": n, "prefix_games": sel["prefix_games"]}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="hpc_pairs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--workers", type=int, default=16)
    args = ap.parse_args(argv)
    try:
        return run_pilot(args.workers)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())

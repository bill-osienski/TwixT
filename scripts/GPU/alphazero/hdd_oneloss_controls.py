"""Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §3):
the FRESH CONTROLS, generated and frozen model-free before any model load.

Games are played by the Hard defence diagnostic's heuristic player, unchanged (`hdd_generate.choose`: with
probability 0.25 a uniform legal move, otherwise softmax(score / 50) over `scripts/GPU/ai/heuristics.py`
`evaluate_move`), to a win, no legal move or ply 400. Only the namespace is new: game i of colour stream Y is seeded
by the first 16 hex digits of sha256("hard-one-move-loss/20261130/<Y>/game <i>").

In each game, every position with Y (Hard) to move, 23 <= ply <= 560, not terminal, is labelled exactly:
  W  Y has an immediate win (whether or not the opponent X also has one; `mutual` records it);
  Q  neither side has an immediate win;
  T  X has an immediate win, Y has none, and Y has a saving move (the exact saving set D, hdd_solver.Solver.saving);
  U  X has an immediate win, Y has none, and no move saves.
Positions equivalent (four goal-preserving symmetries, hdd_build.position_key) to any diagnostic fixture or pair
position (hard-defence-diag-build/fixtures.json, which holds every D2-trace position) are excluded. One position per
class per game, drawn by random.Random(sha256("<NS>/<Y>/game <i>/pick/<class>")[:16]) among that game's admitted
positions of the class, while the class's quota for Y is open. Quotas per colour: Q 24, T 32, W 12, U 12 (card:
48 / 64 / 24 / 24). Games run in index order per colour until every quota is filled or MAX_GAMES; a shortfall is
recorded, never substituted.

    PYTHONPATH=. .venv/bin/python -B -m scripts.GPU.alphazero.hdd_oneloss_controls generate
    PYTHONPATH=. .venv/bin/python -B -m scripts.GPU.alphazero.hdd_oneloss_controls check

`generate` writes, create-only, docs/superpowers/evidence/hard-oneloss-build/controls.json, testcases.json (build-test
inputs for REPLACED_WIN only, `mutual_cases`) and controls_record.json. `check` re-derives both in memory and compares
bytes. No network, teacher, Hard or benchmark game is read.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from . import hdd_generate as G
from .hdd_board import BLACK, COLOUR, NAME, RED, Board, cell, other, rc
from .hdd_build import position_key
from .hdd_solver import Solver

ROOT = pathlib.Path(__file__).resolve().parents[3]
NS = "hard-one-move-loss/20261130"
OUT_REL = "docs/superpowers/evidence/hard-oneloss-build"
FIXTURES_REL = "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json"
FIXTURES_SHA256 = "c54ace24d63acb562f696c1cbd0033c1ff0968ee4e76caf93ba336dce544fb29"
MIN_PLY = 23
MAX_PLY = 560
QUOTA = {"Q": 24, "T": 32, "W": 12, "U": 12}
CLASSES = ("Q", "T", "W", "U")
MAX_GAMES = 4000


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def play(colour: str, i: int) -> List[List[int]]:
    """hdd_generate.play with the new namespace: the same player, cap and stopping rule."""
    rng = random.Random(_seed(f"{NS}/{colour}/game {i}"))
    b = Board()
    history: List[Tuple[str, int, int]] = []
    moves: List[List[int]] = []
    while b.ply < G.GAME_PLY_CAP and b.winner() is None and b.has_legal(b.to_move):
        x = G.choose(b, history, rng)
        history.append((NAME[b.to_move], *rc(x)))
        moves.append(list(rc(x)))
        b.place(x)
    return moves


def label(b: Board) -> Optional[Dict[str, Any]]:
    """The class of a position with Hard (b.to_move) to move, or None if not admissible."""
    Y = b.to_move
    X = other(Y)
    if b.winner() is not None or not b.has_legal(Y) or not (MIN_PLY <= b.ply <= MAX_PLY):
        return None
    wy = b.immediate_wins(Y)
    wx = b.immediate_wins(X)
    out = {"wins_hard": sorted(list(rc(x)) for x in wy), "wins_opp": sorted(list(rc(x)) for x in wx)}
    if wy:
        return {"class": "W", "mutual": bool(wx), **out}
    if not wx:
        return {"class": "Q", **out}
    D = Solver(b, X).saving(wx)
    return {"class": "T" if D else "U", "saving": sorted(list(rc(x)) for x in D), **out}


def exclusion_keys() -> set:
    """Every diagnostic fixture and pair position (the D2-trace positions are fixtures)."""
    raw = (ROOT / FIXTURES_REL).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXTURES_SHA256:
        raise SystemExit(f"{FIXTURES_REL} is not the pinned fixtures file")
    f = json.loads(raw)
    keys = set()
    for it in f["items"]:
        keys.add(position_key(Board.from_moves(it["moves"])))
    for p in f["pairs"]:
        for part in ("P", "P2"):
            keys.add(position_key(Board.from_moves(p[part]["moves"])))
    return keys


def game_candidates(colour: str, i: int, excluded: set) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int], List[List[int]]]:
    moves = play(colour, i)
    Y = COLOUR[colour]
    b = Board()
    cands: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CLASSES}
    dropped = {"excluded": 0}
    for ply in range(len(moves) + 1):
        if ply > 0:
            b.place(cell(*moves[ply - 1]))
        if b.to_move != Y:
            continue
        lab = label(b)
        if lab is None:
            continue
        k = position_key(b)
        if k in excluded:
            dropped["excluded"] += 1
            continue
        cands[lab["class"]].append({"ply": ply, "key": k, **lab})
    return cands, dropped, moves


def generate_items() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.monotonic()
    excluded = exclusion_keys()
    items: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {}
    seen_keys: set = set()
    for colour in ("red", "black"):
        need = dict(QUOTA)
        games = 0
        excl = 0
        dup = 0
        i = 0
        while any(need.values()) and i < MAX_GAMES:
            cands, dropped, moves = game_candidates(colour, i, excluded)
            excl += dropped["excluded"]
            for cls in CLASSES:
                if not need[cls] or not cands[cls]:
                    continue
                pool = [c for c in cands[cls] if c["key"] not in seen_keys]
                dup += len(cands[cls]) - len(pool)
                if not pool:
                    continue
                pick = random.Random(_seed(f"{NS}/{colour}/game {i}/pick/{cls}")).choice(pool)
                seen_keys.add(pick["key"])
                items.append({"id": f"{colour}/game {i}/{cls}", "colour": colour, "class": cls, "game": i,
                              "ply": pick["ply"], "moves": moves[:pick["ply"]], "key": pick["key"],
                              **{k: v for k, v in pick.items() if k not in ("ply", "key", "class")}})
                need[cls] -= 1
            games += 1
            i += 1
        stats[colour] = {"games": games, "shortfall": {c: n for c, n in need.items() if n}, "excluded_positions": excl,
                         "duplicate_positions": dup}
    counts = {cls: {col: sum(1 for x in items if x["class"] == cls and x["colour"] == col) for col in ("red", "black")}
              for cls in CLASSES}
    doc = {"card": "docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md (revision 0, §3)", "namespace": NS,
           "quota_per_colour": QUOTA, "min_ply": MIN_PLY, "max_ply": MAX_PLY, "counts": counts, "items": items}
    meta = {"stats": stats, "exclusion_keys": len(excluded), "seconds": round(time.monotonic() - t0, 1)}
    return doc, meta


MUTUAL_PER_COLOUR = 3


def mutual_cases() -> Dict[str, Any]:
    """BUILD-TEST INPUTS ONLY (not controls): the first MUTUAL_PER_COLOUR positions, per colour stream in game order,
    where Hard (to move) has an immediate win and so does the opponent: the only positions where the rule's
    REPLACED_WIN step is reachable (a move cannot create an opponent win, so a W control without an opponent threat
    never reaches it). One per game, the first such ply. No exclusion is applied; they never enter a measurement."""
    out = []
    for colour in ("red", "black"):
        i = 0
        n = 0
        while n < MUTUAL_PER_COLOUR and i < MAX_GAMES:
            cands, _, moves = game_candidates(colour, i, set())
            mutual = [x for x in cands["W"] if x["mutual"]]
            if mutual:
                x = mutual[0]
                out.append({"id": f"{colour}/game {i}/mutual", "colour": colour, "game": i, "ply": x["ply"],
                            "moves": moves[:x["ply"]], "wins_hard": x["wins_hard"], "wins_opp": x["wins_opp"]})
                n += 1
            i += 1
    return {"purpose": "build-test inputs for REPLACED_WIN; not controls", "namespace": NS, "items": out}


def _dump(o: Any) -> bytes:
    return (json.dumps(o, indent=1, sort_keys=True) + "\n").encode()


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv not in (["generate"], ["check"]):
        print(__doc__.strip().splitlines()[-4], file=sys.stderr)
        return 2
    doc, meta = generate_items()
    body = _dump(doc)
    out = ROOT / OUT_REL
    tc = _dump(mutual_cases())
    if argv == ["check"]:
        same = (out / "controls.json").read_bytes() == body
        same_tc = (out / "testcases.json").read_bytes() == tc
        print("controls.json re-derives byte-equal" if same else "controls.json DIFFERS from its re-derivation")
        print("testcases.json re-derives byte-equal" if same_tc else "testcases.json DIFFERS from its re-derivation")
        return 0 if same and same_tc else 1
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "controls.json", "xb") as fh:
        fh.write(body)
    with open(out / "testcases.json", "xb") as fh:
        fh.write(tc)
    code = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in (
        "scripts/GPU/alphazero/hdd_oneloss_controls.py", "scripts/GPU/alphazero/hdd_generate.py",
        "scripts/GPU/alphazero/hdd_board.py", "scripts/GPU/alphazero/hdd_solver.py", "scripts/GPU/alphazero/hdd_build.py",
        "scripts/GPU/ai/heuristics.py")}
    rec = {"schema": "hard-oneloss-controls/1", "namespace": NS, "controls_sha256": hashlib.sha256(body).hexdigest(),
           "testcases_sha256": hashlib.sha256(tc).hexdigest(),
           "fixtures_sha256": FIXTURES_SHA256, "code_sha256": code, "head": _git("rev-parse", "HEAD"),
           "counts": doc["counts"], **meta}
    with open(out / "controls_record.json", "xb") as fh:
        fh.write(_dump(rec))
    print(json.dumps({"counts": doc["counts"], **meta}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

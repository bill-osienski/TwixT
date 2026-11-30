"""Hard context-sensitivity probe (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1):
the model-free item constructor, the feasibility pricing, the freeze, and the scoring orchestration.

    PYTHONPATH=. python -B -m scripts.GPU.alphazero.hcs_probe feasibility                      # gate HCS_FEASIBILITY_AUTHORIZED
    PYTHONPATH=. python -B -m scripts.GPU.alphazero.hcs_probe construct                        # gate HCS_CONSTRUCT_AUTHORIZED
    PYTHONPATH=. python -B -m scripts.GPU.alphazero.hcs_probe score --teacher-python <py> \\
        --clone-root <dir> --model-dir <dir>                                                    # gate HCS_SCORE_AUTHORIZED

AN ITEM (card §2): from a fresh heuristic game (the diagnostic's player, unchanged; one item per game), P0 is the
position after t moves (t drawn in [20, min(120, L - 1)]) with the opponent O to move. Two candidate replies A, B for
the other side D are drawn near the last two pegs. P1 = P0 + x1 and P2 = P0 + x2, where
  distant  x1 != x2, both legal for O, a knight's move from an O peg, Chebyshev >= 14 from A and B, and all 30 encoded
           planes identical within +/-13 of A and B in both orientations (Python, then the product's JS encoder);
  same     x2 = x1 (an unchanged-position control);
  local    x1 != x2 legal for O within Chebyshev 3 of A (a local-change control).
Exactly 200 / 16 / 16 items are frozen, in game-index order, before any model is loaded. Model-free here: no network,
teacher or Hard is loaded by this module; scoring runs them in separate, gated processes (hcs_teacher.py,
tests/hdd/hcs_hard_score.mjs) after every lockstep check has finished.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import hpc_pairs as H
from .hdd_board import COLOUR, KN, N, RED, Board, Cell, cell, chebyshev, legal_for, other, rc
from .hdd_build import position_key

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD = "docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md"
NS = "hard-context-sensitivity/20261130"
GATE_REL = "scripts/GPU/alphazero/hcs_authorization.py"
GATES = {"feasibility": "HCS_FEASIBILITY_AUTHORIZED", "construct": "HCS_CONSTRUCT_AUTHORIZED",
         "score": "HCS_SCORE_AUTHORIZED"}
CHECKER = "tests/hdd/hcs_check.mjs"
HARD_SCORER = "tests/hdd/hcs_hard_score.mjs"
FEAS_REL = "docs/superpowers/evidence/hard-context-sensitivity-feasibility"
FEAS_RUN_REL = "docs/superpowers/evidence/hard-context-sensitivity-feasibility-run"
SAMPLE_REL = "docs/superpowers/evidence/hard-context-sensitivity-sample"
SCORE_REL = "docs/superpowers/evidence/hard-context-sensitivity-score"
HARD_MODEL_ID = "627c8d774df838a8"

# ── card §2-§4 (frozen) ──
FAR = 14
WINDOW = 13
NEAR = 3
PLY_BAND = (20, 120)
AB_DRAWS = 10
X_DRAWS = 20
STREAMS = ("distant", "same", "local")
QUOTA = {"distant": 200, "same": 16, "local": 16}
GAME_CAP = 2000                               # per stream, construction
FEAS_GAMES = {"distant": 40, "same": 10, "local": 10}
FEAS_CAP_S = 600
JS_BATCH_S = 600                              # a JS batch's own timeout when no deadline applies (construction)
FEAS_MIN_YIELD = 0.25                         # distant usable items per game
FEAS_MAX_PROJECTED_S = 1800
CONSTRUCT_CAP_S = 1800                        # card §7 step 4: construction and freeze, cap 30 min
# Kept out of the sample (#262): the development check (entry 99: run_stream on games 0..n-1 of each stream in this
# namespace) and the feasibility pilot (its committed pilot_items.json). Their keys seed the dedup set, so an equal
# position would be dropped as a duplicate and replaced (card §2.3, §2.5); none is expected.
DEV_CHECK_NS = "hcs-devcheck/not-a-sample"
DEV_CHECK_GAMES = {"distant": 6, "same": 3, "local": 3}
# The scoring code and the analyser whose sha256 the construction records before any model is loaded (card §2.5).
SCORING_CODE = ("scripts/GPU/alphazero/hcs_probe.py", "scripts/GPU/alphazero/hcs_teacher.py",
                "scripts/GPU/alphazero/hcs_analyse.py", "scripts/GPU/alphazero/htb_pilot.py",
                "scripts/GPU/alphazero/twixtbot_adapter.py", "tests/hdd/hcs_hard_score.mjs", "tests/hdd/hcs_check.mjs",
                "tests/hdd/hdd_verify.mjs", "tests/hdd/hpc_verify.mjs", "server/mirror_inference.js",
                "server/inference.js")
MAX_DISTANT_LOCKSTEP_DROPS = 4                # more than 2% of 200 dropped at lockstep: VOID
SCORE_TIMEOUTS = {"lockstep": 300, "hard": 300, "teacher": 600}
COLOURS = ("red", "black")

#: per-attempt outcomes, and per-game outcomes (a game yields one item or stops at its furthest step)
ATTEMPT_STEPS = ("no_far_cell", "no_local_cell", "legal", "distance", "window", "ok")
GAME_STEPS = ("no_band", "no_candidates", "no_far_cell", "no_local_cell", "legal", "distance", "window",
              "duplicate", "accepted_py")
_FURTHEST = {"no_far_cell": 0, "no_local_cell": 0, "legal": 1, "distance": 2, "window": 3}


class Refused(Exception):
    pass


# ---------------------------------------------------------------------- seeds and games

def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)


def stream_ns(stream: str, ns: str = NS) -> str:
    return f"{ns}/{stream}"


def game_moves(stream: str, g: int, ns: str = NS) -> List[List[int]]:
    """The diagnostic's heuristic player (hpc_pairs.play, unchanged) under this stream's namespace; colour = D's colour
    alternates red, black by game index."""
    colour, i = H.game_of(g)
    return H.play(colour, i, ns=stream_ns(stream, ns))


def draw_rng(stream: str, g: int, ns: str = NS) -> random.Random:
    colour, i = H.game_of(g)
    return random.Random(_seed(f"{stream_ns(stream, ns)}/{colour}/game {i}/draw"))


def draw_ply(length: int, D: int, rng: random.Random) -> Optional[int]:
    """t in [20, min(120, L - 1)] with O = other(D) to move at ply t (red moves at even plies)."""
    lo, hi = PLY_BAND[0], min(PLY_BAND[1], length - 1)
    O = other(D)
    plies = [t for t in range(lo, hi + 1) if (t % 2 == 0) == (O == RED)]
    return rng.choice(plies) if plies else None


# ---------------------------------------------------------------------- candidate and edit cells (card §2.2-§2.4)

def candidates(b: Board, D: int, near: Sequence[Cell]) -> List[Cell]:
    """Empty cells legal for D within Chebyshev NEAR of a `near` peg and a knight's move from a D peg."""
    return [x for x in range(N * N) if legal_for(b.peg, x, D) and any(chebyshev(x, y) <= NEAR for y in near)
            and any(b.peg[j] == D for j in KN[x])]


def far_cells(b: Board, O: int, A: Cell, B: Cell) -> List[Cell]:
    """Empty cells legal for O, Chebyshev >= FAR from A and B, a knight's move from an O peg."""
    return [x for x in range(N * N) if legal_for(b.peg, x, O) and chebyshev(x, A) >= FAR and chebyshev(x, B) >= FAR
            and any(b.peg[j] == O for j in KN[x])]


def local_cells(b: Board, O: int, A: Cell, B: Cell) -> List[Cell]:
    """Empty cells legal for O within Chebyshev NEAR of A, neither A nor B."""
    return [x for x in range(N * N) if legal_for(b.peg, x, O) and chebyshev(x, A) <= NEAR and x not in (A, B)]


def after(b0: Board, x: Cell) -> Board:
    b = b0.copy()
    b.place(x)
    return b


def legal_after(b0: Board, x: Cell, A: Cell, B: Cell, D: int) -> bool:
    """x legal for the side to move in P0; the result unfinished, D to move with a legal move, A and B legal for D."""
    if not legal_for(b0.peg, x, b0.to_move):
        return False
    b = after(b0, x)
    return (b.winner() is None and b.to_move == D and b.has_legal(D) and legal_for(b.peg, A, D)
            and legal_for(b.peg, B, D))


def windows_ok(m1: Sequence, m2: Sequence, A: Cell, B: Cell) -> bool:
    """All 30 planes equal within +/-WINDOW of A and B: identity orientation, then the mirror (reflected record)."""
    if not H.windows_equal(H.tensor(m1), H.tensor(m2), [rc(A), rc(B)], WINDOW):
        return False
    return H.windows_equal(H.tensor(H.mirror_moves(m1)), H.tensor(H.mirror_moves(m2)),
                           [H.mirror_cell(A), H.mirror_cell(B)], WINDOW)


def check_edit(stream: str, P0: Sequence, b0: Board, x1: Cell, x2: Cell, A: Cell, B: Cell, D: int) -> str:
    """The first failing check ("legal", "distance", "window") or "ok". Local controls take the legality check only."""
    if not (legal_after(b0, x1, A, B, D) and legal_after(b0, x2, A, B, D)):
        return "legal"
    if stream == "local":
        return "ok"
    if any(chebyshev(x, y) < FAR for x in (x1, x2) for y in (A, B)):
        return "distance"
    if not windows_ok([*P0, list(rc(x1))], [*P0, list(rc(x2))], A, B):
        return "window"
    return "ok"


# ---------------------------------------------------------------------- one game -> at most one item

def build_item(stream: str, g: int, ns: str = NS, seen: frozenset = frozenset(),
               moves_fn: Callable[[str, int, str], List[List[int]]] = game_moves
               ) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, int]]:
    """(item or None, the game's outcome in GAME_STEPS, per-attempt counts)."""
    colour, i = H.game_of(g)
    attempts: collections.Counter = collections.Counter()
    moves = moves_fn(stream, g, ns)
    rng = draw_rng(stream, g, ns)
    D = COLOUR[colour]
    O = other(D)
    t = draw_ply(len(moves), D, rng)
    if t is None:
        return None, "no_band", dict(attempts)
    P0 = [list(m) for m in moves[:t]]
    b0 = Board.from_moves(P0)
    if b0.to_move != O:
        raise AssertionError(f"{stream}/{g}: O is not to move at ply {t}")
    C = candidates(b0, D, (cell(*moves[t - 1]), cell(*moves[t - 2])))
    if len(C) < 2:
        return None, "no_candidates", dict(attempts)
    empty = "no_local_cell" if stream == "local" else "no_far_cell"
    furthest = empty
    for _ in range(AB_DRAWS):
        A, B = rng.sample(C, 2)
        X = local_cells(b0, O, A, B) if stream == "local" else far_cells(b0, O, A, B)
        if len(X) < (1 if stream == "same" else 2):
            attempts[empty] += 1
            continue
        for _ in range(X_DRAWS):
            if stream == "same":
                x1 = x2 = rng.choice(X)
            else:
                x1, x2 = rng.sample(X, 2)
            step = check_edit(stream, P0, b0, x1, x2, A, B, D)
            attempts[step] += 1
            if step != "ok":
                if _FURTHEST[step] > _FURTHEST[furthest]:
                    furthest = step
                continue
            P1, P2 = [*P0, list(rc(x1))], [*P0, list(rc(x2))]
            keys = [position_key(Board.from_moves(P1)), position_key(Board.from_moves(P2))]
            if any(k in seen for k in keys):
                return None, "duplicate", dict(attempts)
            item = {"id": f"{stream}/{g:04d}", "stream": stream, "game": g, "colour": colour, "game_index": i,
                    "ply": t, "P0": P0, "A": list(rc(A)), "B": list(rc(B)), "x1": list(rc(x1)), "x2": list(rc(x2)),
                    "P1": P1, "P2": P2, "keys": keys}
            return item, "accepted_py", dict(attempts)
    return None, furthest, dict(attempts)


# ---------------------------------------------------------------------- the product's JS check (card §2.3 item 3)

def js_check(items: Sequence[Mapping[str, Any]], node: str = "node", root: pathlib.Path = ROOT,
             timeout: float = 600) -> Dict[str, Any]:
    """tests/hdd/hcs_check.mjs on a batch: product rules and encoder; {"results": [...], "seconds": wall incl. start}.
    `timeout` is the caller's remaining budget; subprocess.TimeoutExpired propagates (the caller records the cap)."""
    t0 = time.monotonic()
    if not items:
        return {"results": [], "seconds": 0.0}
    with tempfile.TemporaryDirectory(prefix="hcs-js-") as d:
        f = pathlib.Path(d) / "items.json"
        f.write_text(json.dumps({"items": list(items)}))
        p = subprocess.run([node, str(root / CHECKER), str(f)], capture_output=True, text=True, timeout=timeout,
                           cwd=root)
    if p.returncode != 0:
        raise RuntimeError(f"hcs_check.mjs exit {p.returncode}: {p.stderr[-2000:]}")
    out = json.loads(p.stdout)
    if [r["id"] for r in out["results"]] != [it["id"] for it in items]:
        raise RuntimeError("hcs_check.mjs returned results out of order")
    return {"results": out["results"], "seconds": round(time.monotonic() - t0, 3)}


# ---------------------------------------------------------------------- streams

def run_stream(stream: str, games: Optional[int], quota: Optional[int], ns: str, seen: set,
               deadline: float = float("inf"), js: Callable[..., Dict[str, Any]] = js_check,
               build: Callable[..., Tuple] = build_item, game_cap: int = GAME_CAP,
               clock: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    """Feasibility (`games` tried, every Python item JS-checked) or construction (games in index order until exactly
    `quota` items pass the JS check; a JS rejection is dropped, counted and replaced by later games).

    The deadline binds the JS checks too: a batch gets only the remaining budget as its timeout, no batch starts once the
    budget is spent, and a batch that times out or finishes after the deadline sets `cap_reached` (feasibility build
    fix, ledger entry 100)."""
    outcomes: collections.Counter = collections.Counter()
    attempts: collections.Counter = collections.Counter()
    accepted: List[Dict[str, Any]] = []
    js_rejected: List[Dict[str, Any]] = []
    py_s = js_s = 0.0
    g = 0
    cap_reached = False
    js_not_checked = 0
    while True:
        pending: List[Dict[str, Any]] = []
        target = None if quota is None else quota - len(accepted)
        while (g < (games if games is not None else game_cap)) and (target is None or len(pending) < target):
            if clock() > deadline:
                cap_reached = True
                break
            t0 = clock()
            item, outcome, att = build(stream, g, ns, frozenset(seen))
            py_s += clock() - t0
            outcomes[outcome] += 1
            attempts.update(att)
            if item is not None:
                seen.update(item["keys"])
                pending.append(item)
            g += 1
        if pending:
            remaining = deadline - clock()
            if remaining <= 0:
                cap_reached = True
                js_not_checked += len(pending)
                break
            t0 = clock()
            try:
                r = js(pending, timeout=remaining if remaining != float("inf") else JS_BATCH_S)
            except subprocess.TimeoutExpired:
                js_s += clock() - t0
                cap_reached = True
                js_not_checked += len(pending)
                break
            js_s += clock() - t0
            if clock() > deadline:
                cap_reached = True
            for it, res in zip(pending, r["results"]):
                if res.get("ok"):
                    accepted.append({**it, "js": res})
                else:
                    js_rejected.append({"id": it["id"], "js": res})
        done_games = g >= (games if games is not None else game_cap)
        if quota is None or len(accepted) >= quota or done_games or cap_reached:
            break
    return {"stream": stream, "games_tried": g, "outcomes": dict(outcomes), "attempts": dict(attempts),
            "python_items": len(accepted) + len(js_rejected) + js_not_checked, "js_rejected": js_rejected,
            "items": accepted,
            "usable": len(accepted), "python_s": round(py_s, 3), "js_s": round(js_s, 3), "cap_reached": cap_reached,
            "js_not_checked": js_not_checked,
            "quota_met": quota is not None and len(accepted) == quota}


def price(streams: Mapping[str, Mapping[str, Any]], cap_reached: bool) -> Dict[str, Any]:
    """Card §3 (revision 1): yield and projected time BY STREAM from the feasibility pilot, JS checks included;
    projected_s = quota * (stream wall / usable items). A stream with no usable item: projection NOT established."""
    by = {}
    total = 0.0
    established = True
    for s in STREAMS:
        r = streams[s]
        wall = r["python_s"] + r["js_s"]
        usable = r["usable"]
        row = {"games_tried": r["games_tried"], "python_items": r["python_items"], "usable": usable,
               "yield_python": round(r["python_items"] / r["games_tried"], 4) if r["games_tried"] else None,
               "yield_usable": round(usable / r["games_tried"], 4) if r["games_tried"] else None,
               "js_rejected": len(r["js_rejected"]), "python_s": r["python_s"], "js_s": r["js_s"],
               "s_per_game": round(wall / r["games_tried"], 4) if r["games_tried"] else None,
               "quota": QUOTA[s]}
        if usable:
            row["projected_s"] = round(QUOTA[s] * wall / usable, 1)
            row["projected_games"] = int(-(-QUOTA[s] * r["games_tried"] // usable))
            total += row["projected_s"]
        else:
            row["projected_s"] = None
            row["projection"] = "NOT ESTABLISHED: the pilot stream yielded no usable item"
            established = False
        by[s] = row
    reasons = []
    d_yield = by["distant"]["yield_usable"] or 0.0
    if cap_reached:
        reasons.append(f"the {FEAS_CAP_S} s feasibility cap was reached before every pilot game was tried")
    if d_yield < FEAS_MIN_YIELD:
        reasons.append(f"distant usable yield {d_yield} < {FEAS_MIN_YIELD}")
    if established and total > FEAS_MAX_PROJECTED_S:
        reasons.append(f"projected construction {round(total, 1)} s > {FEAS_MAX_PROJECTED_S} s")
    if reasons:
        verdict = "STOP_INFEASIBLE"
    elif not established:
        verdict = "PROJECTION_NOT_ESTABLISHED"
        reasons.append("a stream yielded no usable item, so the full projection cannot be established from the pilot")
    else:
        verdict = "FEASIBLE"
    if not established and verdict == "STOP_INFEASIBLE":
        reasons.append("a stream yielded no usable item, so the full projection cannot be established from the pilot")
    return {"by_stream": by, "projection_established": established,
            "projected_total_s": round(total, 1) if established else None, "verdict": verdict, "reasons": reasons}


# ---------------------------------------------------------------------- gates and records

def gate_open(stage: str, root: pathlib.Path = ROOT) -> bool:
    if stage not in GATES:
        return False
    text = (root / GATE_REL).read_text()
    return re.search(rf"^{GATES[stage]} = True$", text, re.M) is not None


def _committed_git(root: pathlib.Path, rel: str) -> bool:
    r = subprocess.run(["git", "-C", str(root), "ls-files", "--error-unmatch", "--", rel], capture_output=True)
    d = subprocess.run(["git", "-C", str(root), "diff", "--quiet", "HEAD", "--", rel], capture_output=True)
    return r.returncode == 0 and d.returncode == 0


def _head(root: pathlib.Path) -> Optional[str]:
    p = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: pathlib.Path, obj: Any) -> bytes:
    raw = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
    with open(path, "xb") as fh:
        fh.write(raw)
    return raw


def _card(root: pathlib.Path) -> Dict[str, str]:
    return {"card": CARD, "card_sha256": _sha(root / CARD)}


def run_feasibility(root: pathlib.Path = ROOT, ns: str = NS, js: Callable[..., Dict[str, Any]] = js_check,
                    build: Callable[..., Tuple] = build_item, cap_s: float = FEAS_CAP_S,
                    games: Mapping[str, int] = FEAS_GAMES,
                    clock: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    if not gate_open("feasibility", root):
        raise Refused(f"{GATES['feasibility']} is closed")
    out = root / FEAS_REL
    if out.exists():
        raise Refused(f"{FEAS_REL} exists (one-shot)")
    t0 = clock()
    deadline = t0 + cap_s
    fns = f"{ns}/feasibility"
    seen: set = set()
    streams = {s: run_stream(s, games[s], None, fns, seen, deadline, js, build, clock=clock) for s in STREAMS}
    cap = any(r["cap_reached"] for r in streams.values())
    deadline_checked_at = clock()
    if deadline_checked_at > deadline:      # checked again before the verdict: nothing that ends late is FEASIBLE
        cap = True
    priced = price(streams, cap)
    out.mkdir(parents=True)
    items_raw = _write_new(out / "pilot_items.json", {"note": "FEASIBILITY PILOT ONLY: never scored or frozen",
                                                      "items": [it for s in STREAMS for it in streams[s]["items"]]})
    rec = {"schema": "hard-context-sensitivity-feasibility/1", **_card(root), "code_head": _head(root),
           "namespace": fns, "games": dict(games), "cap_s": cap_s, "wall_s": round(clock() - t0, 3),
           "verdict_deadline_check_s": round(deadline_checked_at - t0, 3), "cap_reached": cap,
           "streams": {s: {k: v for k, v in r.items() if k != "items"} for s, r in streams.items()},
           "pilot_items_sha256": hashlib.sha256(items_raw).hexdigest(), **priced}
    _write_new(out / "record.json", rec)
    return rec


def excluded_keys(root: pathlib.Path = ROOT, build: Callable[..., Tuple] = build_item) -> Dict[str, Any]:
    """The state keys of the development-check items (regenerated: model-free and deterministic) and of the committed
    feasibility pilot items. Construction seeds its dedup set with them (#262: never in the sample)."""
    dev: set = set()
    dev_items = 0
    for s in STREAMS:
        for g in range(DEV_CHECK_GAMES[s]):
            item, _, _ = build(s, g, DEV_CHECK_NS, frozenset(dev))
            if item is not None:
                dev.update(item["keys"])
                dev_items += 1
    pilot = json.loads((root / FEAS_REL / "pilot_items.json").read_text())["items"]
    pk = {k for it in pilot for k in it["keys"]}
    return {"keys": dev | pk, "development_items": dev_items, "development_keys": len(dev),
            "pilot_items": len(pilot), "pilot_keys": len(pk)}


def feasibility_clean(root: pathlib.Path, committed: Callable[[pathlib.Path, str], bool]) -> Dict[str, Any]:
    """Card §3: construction only after a committed FEASIBLE record from a cleanly completed feasibility wrapper."""
    for rel in (f"{FEAS_REL}/record.json", f"{FEAS_REL}/pilot_items.json", f"{FEAS_RUN_REL}/outer.json"):
        if not committed(root, rel):
            raise Refused(f"{rel} is not committed")
    rec = json.loads((root / FEAS_REL / "record.json").read_text())
    if rec.get("verdict") != "FEASIBLE" or rec.get("cap_reached") is not False:
        raise Refused("the feasibility verdict is not FEASIBLE")
    if rec.get("pilot_items_sha256") != _sha(root / FEAS_REL / "pilot_items.json"):
        raise Refused("pilot_items.json is not the feasibility record's")
    outer = json.loads((root / FEAS_RUN_REL / "outer.json").read_text())
    want = {"outcome": "COMPLETED", "inner_exit": 0, "outer_exit": 0, "gate_restored": True, "survivors": "",
            "record_by": "script"}
    bad = {k: outer.get(k) for k, v in want.items() if outer.get(k) != v}
    if bad:
        raise Refused(f"the feasibility wrapper did not complete cleanly: {bad}")
    return {"feasibility_record_sha256": _sha(root / FEAS_REL / "record.json"),
            "feasibility_outer_sha256": _sha(root / FEAS_RUN_REL / "outer.json")}


def run_construct(root: pathlib.Path = ROOT, ns: str = NS, js: Callable[..., Dict[str, Any]] = js_check,
                  build: Callable[..., Tuple] = build_item, quota: Mapping[str, int] = QUOTA,
                  committed: Callable[[pathlib.Path, str], bool] = _committed_git, cap_s: float = CONSTRUCT_CAP_S,
                  clock: Callable[[], float] = time.monotonic,
                  exclude: Optional[Callable[[pathlib.Path], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Card §2 and §7 step 4. The 30-minute cap binds the JS checks as in feasibility (each batch's timeout is the
    remaining budget; none starts once it is spent; a batch ending late sets the cap), and the deadline is checked
    again before the freeze: a run that reaches the cap is STOP_CAP and freezes nothing."""
    if not gate_open("construct", root):
        raise Refused(f"{GATES['construct']} is closed")
    feas = feasibility_clean(root, committed)
    missing = [rel for rel in SCORING_CODE if not (root / rel).is_file()]
    if missing:
        raise Refused(f"scoring code missing: {missing}")
    code = {rel: _sha(root / rel) for rel in SCORING_CODE}
    out = root / SAMPLE_REL
    if out.exists():
        raise Refused(f"{SAMPLE_REL} exists (one-shot)")
    t0 = clock()
    deadline = t0 + cap_s
    ex = (exclude or excluded_keys)(root)
    excluded = set(ex["keys"])
    sns = f"{ns}/sample"
    seen: set = set(excluded)
    streams = {s: run_stream(s, None, quota[s], sns, seen, deadline, js, build, clock=clock) for s in STREAMS}
    cap = any(r["cap_reached"] for r in streams.values())
    freeze_check_at = clock()
    if freeze_check_at > deadline:          # checked again before the freeze: nothing that ends late is FROZEN
        cap = True
    ok = all(r["quota_met"] for r in streams.values())
    items = [it for s in STREAMS for it in streams[s]["items"]]
    overlap = sorted({k for it in items for k in it["keys"]} & excluded)
    if overlap:                             # unreachable while the dedup set holds them; a fail-safe
        raise AssertionError(f"frozen keys overlap the excluded items: {overlap[:3]}")
    out.mkdir(parents=True)
    rec = {"schema": "hard-context-sensitivity-sample/1", **_card(root), "code_head": _head(root),
           "namespace": sns, "quota": dict(quota), "cap_s": cap_s, "cap_reached": cap,
           "freeze_deadline_check_s": round(freeze_check_at - t0, 3), **feas,
           "excluded": {k: v for k, v in ex.items() if k != "keys"},
           "excluded_keys_sha256": hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest(),
           "scoring_code_sha256": code,
           "streams": {s: {k: v for k, v in r.items() if k != "items"} for s, r in streams.items()}}
    if cap:
        rec.update(status="STOP_CAP", detail=f"the {cap_s} s construction cap was reached; nothing is frozen")
    elif ok:
        raw = _write_new(out / "items.json", {"note": "FROZEN before any model load (card §2.5)", "items": items})
        rec.update(status="FROZEN", items_sha256=hashlib.sha256(raw).hexdigest(),
                   counts={s: len(streams[s]["items"]) for s in STREAMS})
    else:
        rec.update(status="STOP_QUOTA", detail=f"a stream did not reach its quota within {GAME_CAP} games")
    rec["wall_s"] = round(clock() - t0, 3)
    _write_new(out / "record.json", rec)
    return rec


# ---------------------------------------------------------------------- scoring orchestration (card §2.5, §4, §7)

def evaluation_order(items: Sequence[Mapping[str, Any]], ns: str = NS) -> List[List[str]]:
    """Every (item, position) unit in one seeded order; both networks use it."""
    units = [[it["id"], pos] for it in items for pos in ("P1", "P2")]
    return sorted(units, key=lambda u: hashlib.sha256(f"{ns}/order/{u[0]}/{u[1]}".encode()).hexdigest())


def admit(items: Sequence[Mapping[str, Any]], lockstep: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Card §2.5 (revision 1): ANY control failing lockstep -> VOID; distant drops > 4 (more than 2% of 200) -> VOID;
    otherwise the admitted distant items are those that passed."""
    bad_controls = [it["id"] for it in items if it["stream"] != "distant" and not lockstep[it["id"]]["ok"]]
    dropped = [it["id"] for it in items if it["stream"] == "distant" and not lockstep[it["id"]]["ok"]]
    admitted = [it["id"] for it in items if lockstep[it["id"]]["ok"]]
    void = []
    if bad_controls:
        void.append(f"control(s) failed the teacher lockstep: {bad_controls}")
    if len(dropped) > MAX_DISTANT_LOCKSTEP_DROPS:
        void.append(f"{len(dropped)} distant items failed the teacher lockstep (> {MAX_DISTANT_LOCKSTEP_DROPS})")
    return {"admitted": admitted, "dropped_distant": dropped, "failed_controls": bad_controls, "void": void}


def _sub_json(cmd: List[str], out: pathlib.Path, timeout: float, root: pathlib.Path) -> Any:
    with open(out.with_suffix(".stdout.txt"), "xb") as so, open(out.with_suffix(".stderr.txt"), "xb") as se:
        p = subprocess.run(cmd, cwd=root, stdout=so, stderr=se, timeout=timeout)
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"{cmd[:4]} exit {p.returncode}; see {out.with_suffix('.stderr.txt').name}")
    return json.loads(out.read_text())


class Runners:
    """The three separate processes of the scoring stage; tests substitute fakes."""

    def __init__(self, teacher_python: str, clone_root: str, model_dir: str, node: str = "node",
                 root: pathlib.Path = ROOT):
        self.py, self.clone, self.model_dir, self.node, self.root = teacher_python, clone_root, model_dir, node, root

    def lockstep(self, items_path: pathlib.Path, out: pathlib.Path) -> Any:
        return _sub_json([self.py, "-B", "-m", "scripts.GPU.alphazero.hcs_teacher", "lockstep", "--items",
                          str(items_path), "--clone-root", self.clone, "--out", str(out)], out,
                         SCORE_TIMEOUTS["lockstep"], self.root)

    def hard(self, items_path: pathlib.Path, admitted: pathlib.Path, order: pathlib.Path, out: pathlib.Path) -> Any:
        return _sub_json([self.node, str(self.root / HARD_SCORER), "--items", str(items_path), "--admitted",
                          str(admitted), "--order", str(order), "--model-dir", self.model_dir, "--out", str(out)],
                         out, SCORE_TIMEOUTS["hard"], self.root)

    def teacher(self, items_path: pathlib.Path, admitted: pathlib.Path, order: pathlib.Path, out: pathlib.Path) -> Any:
        return _sub_json([self.py, "-B", "-m", "scripts.GPU.alphazero.hcs_teacher", "score", "--items",
                          str(items_path), "--admitted", str(admitted), "--order", str(order), "--clone-root",
                          self.clone, "--out", str(out)], out, SCORE_TIMEOUTS["teacher"], self.root)


def run_score(runners: Any, root: pathlib.Path = ROOT, ns: str = NS,
              committed: Callable[[pathlib.Path, str], bool] = _committed_git) -> Dict[str, Any]:
    """Lockstep for EVERY item first (no network loaded); admission; then Hard, then the teacher, on the same order;
    then the frozen analyser. A VOID at admission stops before either network is loaded."""
    from . import hcs_analyse as AN
    if not gate_open("score", root):
        raise Refused(f"{GATES['score']} is closed")
    items_path = root / SAMPLE_REL / "items.json"
    for rel in (f"{SAMPLE_REL}/items.json", f"{SAMPLE_REL}/record.json"):
        if not committed(root, rel):
            raise Refused(f"{rel} is not committed")
    srec = json.loads((root / SAMPLE_REL / "record.json").read_text())
    if srec.get("status") != "FROZEN" or srec.get("items_sha256") != _sha(items_path):
        raise Refused("items.json is not the frozen sample")
    items = json.loads(items_path.read_text())["items"]
    counts = collections.Counter(it["stream"] for it in items)
    if dict(counts) != dict(QUOTA):
        raise Refused(f"the frozen sample is not exactly {QUOTA}: {dict(counts)}")
    out = root / SCORE_REL
    if out.exists():
        raise Refused(f"{SCORE_REL} exists (one-shot)")
    out.mkdir(parents=True)
    t0 = time.monotonic()
    steps: List[str] = []
    order = evaluation_order(items, ns)
    order_raw = _write_new(out / "order.json", {"order": order})
    steps.append("lockstep")
    lock = runners.lockstep(items_path, out / "lockstep.json")
    adm = admit(items, lock["items"])
    adm_raw = _write_new(out / "admission.json", adm)
    rec: Dict[str, Any] = {"schema": "hard-context-sensitivity-score/1", **_card(root), "code_head": _head(root),
                           "items_sha256": srec["items_sha256"], "order_sha256": hashlib.sha256(order_raw).hexdigest(),
                           "admission_sha256": hashlib.sha256(adm_raw).hexdigest()}
    if adm["void"]:
        rec.update(verdict="VOID", void=adm["void"], steps=steps, wall_s=round(time.monotonic() - t0, 3),
                   note="stopped at admission: no network was loaded")
        _write_new(out / "record.json", rec)
        return rec
    steps.append("hard")
    hard = runners.hard(items_path, out / "admission.json", out / "order.json", out / "hard_scores.json")
    steps.append("teacher")
    teacher = runners.teacher(items_path, out / "admission.json", out / "order.json", out / "teacher_scores.json")
    steps.append("analyse")
    analysis = AN.analyse(items, lock["items"], hard, teacher)
    rec.update(steps=steps, wall_s=round(time.monotonic() - t0, 3), **analysis)
    _write_new(out / "record.json", rec)
    return rec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("feasibility")
    sub.add_parser("construct")
    s = sub.add_parser("score")
    s.add_argument("--teacher-python", required=True)
    s.add_argument("--clone-root", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--node", default="node")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "feasibility":
            rec = run_feasibility()
            print(json.dumps({"verdict": rec["verdict"], "projected_total_s": rec["projected_total_s"]}))
        elif a.cmd == "construct":
            rec = run_construct()
            print(json.dumps({"status": rec["status"], "items_sha256": rec.get("items_sha256")}))
        else:
            rec = run_score(Runners(a.teacher_python, a.clone_root, a.model_dir, a.node))
            print(json.dumps({"verdict": rec["verdict"]}))
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Hard context-sensitivity probe (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1,
§1, §2.5, §7 step 5): the teacher process, run inside the pinned teacher venv, gated by HCS_SCORE_AUTHORIZED.

    python -B -m scripts.GPU.alphazero.hcs_teacher lockstep --items <f> --clone-root <dir> --out <f>
    python -B -m scripts.GPU.alphazero.hcs_teacher score --items <f> --admitted <f> --order <f> --clone-root <dir> --out <f>

`lockstep` loads twixtbot's runtime modules but NOT the network: every position of every item, as recorded and
reflected, is replayed in lockstep with twixtbot's game through the label path's own replay methods
(htb_pilot.TwixtbotTeacher.new_game / play / divergences; twixtbot_adapter coordinates). `score` then loads the pinned
network (htb_pilot.TwixtbotTeacher, the H-TB label path's wrapper) and takes the RAW move logits `ml` straight from its
`eval_one` call; the value output `pw` is discarded unread. A and B are read at twixtbot_adapter.policy_index(colour,
row, col); in the reflected position at the reflected cells. The mirror-averaged prior (descriptive only) is the label
path's: legal_softmax on the position and on its reflection, averaged.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import htb_pilot as P
from . import twixtbot_adapter as A
from .game.twixt_state import TwixtState

ROOT = pathlib.Path(__file__).resolve().parents[3]
GATE_REL = "scripts/GPU/alphazero/hcs_authorization.py"
ORIENTATIONS = ("identity", "reflected")


class Refused(Exception):
    pass


class Stop(Exception):
    pass


def gate_open(root: pathlib.Path = ROOT) -> bool:
    return re.search(r"^HCS_SCORE_AUTHORIZED = True$", (root / GATE_REL).read_text(), re.M) is not None


class _Runtime:
    """twixtbot's runtime modules WITHOUT the network: the label path's replay methods, unbound, need only `rt`."""

    def __init__(self, rt: Mapping[str, Any]):
        self.rt = rt

    new_game = P.TwixtbotTeacher.new_game
    play = P.TwixtbotTeacher.play
    divergences = P.TwixtbotTeacher.divergences


def _orient(moves: Sequence[Sequence[int]], orientation: str) -> List[Tuple[int, int]]:
    return [P.reflect_rc(m) if orientation == "reflected" else (int(m[0]), int(m[1])) for m in moves]


def replay(teacher: Any, moves: Sequence[Sequence[int]]) -> Tuple[TwixtState, Any, List[str]]:
    """Both engines from the move list (the label path's lockstep replay); divergences at the final position."""
    our, tb = TwixtState(), teacher.new_game()
    try:
        for rc in moves:
            rc = (int(rc[0]), int(rc[1]))
            our = our.apply_move(rc)
            teacher.play(tb, rc)
    except Exception as e:  # an illegal move in either engine
        return our, tb, [f"replay: {type(e).__name__}: {e}"]
    return our, tb, list(teacher.divergences(our, tb))


def lockstep_item(teacher: Any, it: Mapping[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    states = {}
    for pos in ("P1", "P2"):
        for o in ORIENTATIONS:
            s, _, d = replay(teacher, _orient(it[pos], o))
            states[pos, o] = s
            reasons += [f"{pos}/{o}: {x}" for x in d]
            if not d:
                cells = [tuple(it["A"]), tuple(it["B"])]
                if o == "reflected":
                    cells = [P.reflect_rc(c) for c in cells]
                legal = set(s.legal_moves())
                if s.to_move != it["colour"]:
                    reasons.append(f"{pos}/{o}: {s.to_move} to move, expected {it['colour']}")
                if not all(c in legal for c in cells):
                    reasons.append(f"{pos}/{o}: A or B not legal")
        if (pos, "identity") in states and (pos, "reflected") in states and not reasons:
            if not P.reflect_state_matches(states[pos, "identity"], states[pos, "reflected"]):
                reasons.append(f"{pos}: the reflected replay is not R of the position")
    return {"ok": not reasons, "reasons": reasons}


def run_lockstep(items: Sequence[Mapping[str, Any]], teacher: Any) -> Dict[str, Any]:
    t0 = time.monotonic()
    out = {it["id"]: lockstep_item(teacher, it) for it in items}
    return {"schema": "hard-context-sensitivity-lockstep/1", "items": out, "network_loaded": False,
            "seconds": round(time.monotonic() - t0, 3)}


def raw_logits(teacher: Any, tb: Any) -> np.ndarray:
    """The pinned eval_one path, raw: (pw, ml) = ev.eval_one(naf.NetInputs(tb)); pw is discarded unread."""
    pw, ml = teacher.ev.eval_one(teacher.naf.NetInputs(tb))
    del pw
    teacher.calls += 1
    z = np.asarray(ml, dtype=np.float64).reshape(-1)
    if z.size != A.POLICY_N:
        raise Stop(f"{z.size} move logits, expected {A.POLICY_N}")
    if not np.all(np.isfinite(z)):
        raise Stop("non-finite move logits")
    return z


def score_unit(teacher: Any, it: Mapping[str, Any], pos: str) -> Dict[str, Any]:
    colour = it["colour"]
    a, b = tuple(it["A"]), tuple(it["B"])
    ra, rb = P.reflect_rc(a), P.reflect_rc(b)
    got = {}
    for o in ORIENTATIONS:
        s, tb, d = replay(teacher, _orient(it[pos], o))
        if d:
            raise Stop(f"{it['id']} {pos}/{o}: lockstep failed at scoring: {d[:3]}")
        if s.to_move != colour:
            raise Stop(f"{it['id']} {pos}/{o}: {s.to_move} to move, expected {colour}")
        got[o] = (s, raw_logits(teacher, tb))
    (s, z), (rs, zr) = got["identity"], got["reflected"]
    legal, rlegal = list(s.legal_moves()), list(rs.legal_moves())
    p = P.legal_softmax(z, colour, legal)
    rp = P.legal_softmax(zr, colour, rlegal)
    at, rat = {m: i for i, m in enumerate(legal)}, {m: i for i, m in enumerate(rlegal)}
    zl = [z[A.policy_index(colour, *m)] for m in legal]
    best = max(zl)
    top1 = min(m for m, v in zip(legal, zl) if v == best)
    return {"id": it["id"], "pos": pos, "colour": colour,
            "rawA": float(z[A.policy_index(colour, *a)]), "rawB": float(z[A.policy_index(colour, *b)]),
            "refA": float(zr[A.policy_index(colour, *ra)]), "refB": float(zr[A.policy_index(colour, *rb)]),
            "pmA": float(0.5 * (p[at[a]] + rp[rat[ra]])), "pmB": float(0.5 * (p[at[b]] + rp[rat[rb]])),
            "top1": list(top1)}


def run_score(items: Sequence[Mapping[str, Any]], admitted: Sequence[str], order: Sequence[Sequence[str]],
              teacher: Any) -> Dict[str, Any]:
    t0 = time.monotonic()
    by = {it["id"]: it for it in items}
    adm = set(admitted)
    units = [score_unit(teacher, by[i], pos) for i, pos in order if i in adm]
    return {"schema": "hard-context-sensitivity-teacher/1", "units": units, "evaluations": teacher.calls,
            "seconds": round(time.monotonic() - t0, 3)}


def _load_runtime_real(clone_root: str):  # pragma: no cover - needs the teacher venv; never under the build approval
    from . import external_learning as EL
    return EL.load_runtime(clone_root)


def _env_check() -> Dict[str, str]:
    from . import htb_bench_teacher as T
    env = T.runtime_versions()
    bad = T.env_mismatches(env)
    if bad:
        raise Refused(f"the teacher runtime is not the card's: {bad}")
    return env


def main(argv: Optional[Sequence[str]] = None, root: pathlib.Path = ROOT, load_runtime=None, make_teacher=None,
         env_check=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("lockstep", "score"):
        s = sub.add_parser(name)
        s.add_argument("--items", required=True)
        s.add_argument("--clone-root", required=True)
        s.add_argument("--out", required=True)
        if name == "score":
            s.add_argument("--admitted", required=True)
            s.add_argument("--order", required=True)
    a = ap.parse_args(argv)
    try:
        if not gate_open(root):
            raise Refused("HCS_SCORE_AUTHORIZED is closed")
        out = pathlib.Path(a.out)
        if out.exists():
            raise Refused(f"{out} exists (one-shot)")
        env = (env_check or _env_check)()          # before any import of the runtime or the network
        items = json.loads(pathlib.Path(a.items).read_text())["items"]
        rt, identity = (load_runtime or _load_runtime_real)(a.clone_root)
        if a.cmd == "lockstep":
            rec = run_lockstep(items, _Runtime(rt))
        else:
            adm = json.loads(pathlib.Path(a.admitted).read_text())
            if adm.get("void"):
                raise Refused("the admission is VOID")
            order = json.loads(pathlib.Path(a.order).read_text())["order"]
            teacher = (make_teacher or P.TwixtbotTeacher)(rt)    # the network load
            rec = run_score(items, adm["admitted"], order, teacher)
        rec.update(env=env, identity=identity, teacher=P.TEACHER)
        with open(out, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=P._jsonable) + "\n")
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

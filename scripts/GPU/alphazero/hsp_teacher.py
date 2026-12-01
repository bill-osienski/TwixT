"""Hard-teacher same-position divergence study: the teacher process (card revision 1, §3.3, §4; run inside the pinned
teacher venv).

    python -B -m scripts.GPU.alphazero.hsp_teacher serve    --stage <smoke|generate> --clone-root <dir>
    python -B -m scripts.GPU.alphazero.hsp_teacher lockstep --stage <smoke|measure> --positions <f> --clone-root <dir> --out <f>
    python -B -m scripts.GPU.alphazero.hsp_teacher score    --stage <smoke|measure> --positions <f> --lockstep <f> --clone-root <dir> --out <f> [--ids <f>]

`serve` is the Hard-vs-teacher benchmark's teacher, unchanged in behaviour (htb_bench_teacher.BenchTeacher and its
JSON-lines loop: four-lane lockstep, mirror-averaged raw policy, argmax, ties to the lower (row, col), no search),
behind this study's gates. `lockstep` loads twixtbot's runtime modules but NOT the network and replays every frozen
position and every I3 prefix position through the benchmark's four-lane lockstep (BenchTeacher.start). `score` then
loads the pinned network and takes T, the benchmark teacher's move (BenchTeacher.mirror_policy, argmax, the same tie
rule), and the top 16 by mirror-averaged probability; the value it returns is discarded unread. With --ids it scores
only those positions (I2, in a fresh process). Exit: 0 done, 3 STOP, 4 REFUSED.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import hsp_schedule as S

ROOT = S.ROOT
STAGE_GATE = {"smoke": "HSP_SMOKE_AUTHORIZED", "generate": "HSP_GENERATE_AUTHORIZED", "measure": "HSP_MEASURE_AUTHORIZED"}
LOCKSTEP_DROP_MAX = 0.02


class Refused(Exception):
    pass


class Stop(Exception):
    pass


class _Runtime:
    """twixtbot's runtime modules WITHOUT the network: the label path's replay methods only (as entry 102's lockstep)."""

    def __init__(self, rt: Mapping[str, Any]):
        from . import htb_pilot as P
        self.rt = rt
        self._P = P

    def new_game(self):
        return self._P.TwixtbotTeacher.new_game(self)

    def play(self, tb, rc):
        return self._P.TwixtbotTeacher.play(self, tb, rc)

    def evaluate(self, *a, **k):  # the network is not loaded in lockstep
        raise Stop("the network was called during lockstep")


def units(doc: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every position the teacher must replay: the frozen positions and the I3 teacher prefix positions."""
    out = [{"id": p["id"], "moves": p["moves"]} for p in doc["positions"]]
    out += [{"id": r["id"], "moves": r["moves_before"]} for r in doc.get("integrity_replay", []) if r["mover"] == "teacher"]
    return out


def lockstep(doc: Mapping[str, Any], runtime: Any, twixt: Any) -> Dict[str, Any]:
    from . import htb_bench_teacher as T
    t0 = time.monotonic()
    res = {}
    for u in units(doc):
        b = T.BenchTeacher(runtime, twixt)
        try:
            rep = b.start(u["moves"])
            res[u["id"]] = {"ok": True, "canon": rep["canon"]}
        except (T.Stop, Exception) as e:  # any divergence or engine error drops the unit
            res[u["id"]] = {"ok": False, "reason": f"{type(e).__name__}: {e}"[:300]}
    n_pos = len(doc["positions"])
    failed_pos = [p["id"] for p in doc["positions"] if not res[p["id"]]["ok"]]
    failed_i3 = [k for k, v in res.items() if not v["ok"] and k not in {p["id"] for p in doc["positions"]}]
    void = len(failed_pos) > LOCKSTEP_DROP_MAX * n_pos or bool(failed_i3)
    return {"schema": "hard-same-position-lockstep/1", "network_loaded": False, "units": res,
            "dropped": failed_pos, "i3_failed": failed_i3, "void": void, "seconds": round(time.monotonic() - t0, 3)}


def teacher_move(bench: Any) -> Dict[str, Any]:
    legal, prob, value = bench.mirror_policy()
    del value                                            # the teacher's value is not read
    order = sorted(range(len(legal)), key=lambda i: (-prob[i], legal[i][0], legal[i][1]))
    best = order[0]
    return {"T": list(legal[best]), "pT": float(prob[best]),
            "top16": [[list(legal[i]), float(prob[i])] for i in order[:16]], "n_legal": len(legal)}


def score(doc: Mapping[str, Any], lock: Mapping[str, Any], teacher: Any, twixt: Any,
          ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    from . import htb_bench_teacher as T
    if lock.get("void"):
        raise Refused("the lockstep is VOID")
    t0 = time.monotonic()
    want = None if ids is None else set(ids)
    out: Dict[str, Any] = {}
    for u in units(doc):
        if want is not None and u["id"] not in want:
            continue
        if not lock["units"].get(u["id"], {}).get("ok"):
            continue
        b = T.BenchTeacher(teacher, twixt)
        rep = b.start(u["moves"])
        if rep["canon"] != lock["units"][u["id"]]["canon"]:
            raise Stop(f"{u['id']}: the canonical state differs from the lockstep's")
        out[u["id"]] = teacher_move(b)
    return {"schema": "hard-same-position-teacher/1", "scores": out, "seconds": round(time.monotonic() - t0, 3)}


def _env_check() -> Dict[str, str]:
    from . import htb_bench_teacher as T
    env = T.runtime_versions()
    bad = T.env_mismatches(env)
    if bad:
        raise Refused(f"the teacher runtime is not the card's: {bad}")
    return env


def _load_runtime_real(clone_root: str):  # pragma: no cover - needs the teacher venv
    from . import external_learning as EL
    return EL.load_runtime(clone_root)


def _make_teacher_real(rt):  # pragma: no cover - the network load
    from . import htb_pilot as P
    return P.TwixtbotTeacher(rt)


def main(argv: Optional[Sequence[str]] = None, root: pathlib.Path = ROOT, env_check=None, load_runtime=None,
         make_teacher=None, serve_loop=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve")
    sv.add_argument("--stage", required=True, choices=["smoke", "generate"])
    sv.add_argument("--clone-root", required=True)
    for name in ("lockstep", "score"):
        s = sub.add_parser(name)
        s.add_argument("--stage", required=True, choices=["smoke", "measure"])
        s.add_argument("--positions", required=True)
        s.add_argument("--clone-root", required=True)
        s.add_argument("--out", required=True)
        if name == "score":
            s.add_argument("--lockstep", required=True)
            s.add_argument("--ids")
    a = ap.parse_args(argv)
    try:
        if not S.gate_open(STAGE_GATE[a.stage], root):
            raise Refused(f"{STAGE_GATE[a.stage]} is closed")
        if a.cmd != "serve" and pathlib.Path(a.out).exists():
            raise Refused(f"{a.out} exists (one-shot)")
        if a.cmd == "serve":
            from . import htb_bench_teacher as T
            from . import htb_pilot as P
            try:
                env = (env_check or _env_check)()
            except Refused as e:
                sys.stdout.write(json.dumps({"ok": False, "refused": "runtime", "detail": str(e)}) + "\n")
                sys.stdout.flush()
                raise
            t0 = time.time()
            with contextlib.redirect_stdout(sys.stderr):
                rt, identity = (load_runtime or _load_runtime_real)(a.clone_root)
                teacher = (make_teacher or _make_teacher_real)(rt)
            bench = T.BenchTeacher(teacher, rt["twixt"])
            sys.stdout.write(json.dumps({"ok": True, "ready": True, "env": env, "identity": identity,
                                         "teacher": P.TEACHER, "load_seconds": time.time() - t0},
                                        default=P._jsonable) + "\n")
            sys.stdout.flush()
            return (serve_loop or T.serve)(bench, sys.stdin, sys.stdout)
        env = (env_check or _env_check)()               # before any runtime import
        doc = json.loads(pathlib.Path(a.positions).read_text())
        with contextlib.redirect_stdout(sys.stderr):
            rt, identity = (load_runtime or _load_runtime_real)(a.clone_root)
        if a.cmd == "lockstep":
            rec = lockstep(doc, _Runtime(rt), rt["twixt"])
        else:
            lock = json.loads(pathlib.Path(a.lockstep).read_text())
            ids = json.loads(pathlib.Path(a.ids).read_text()) if a.ids else None
            with contextlib.redirect_stdout(sys.stderr):
                teacher = (make_teacher or _make_teacher_real)(rt)   # the network load, after the lockstep
            rec = score(doc, lock, teacher, rt["twixt"], ids)
        rec.update(env=env, identity=identity)
        with open(a.out, "x", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    except Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())

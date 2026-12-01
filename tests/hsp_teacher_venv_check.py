"""Same-position divergence study: the model-free teacher-venv preflight (card revision 1, §4). Not a pytest module
(run it with the teacher venv's python from the repository root):

    PYTHONPATH=. ~/twixt-cache/htb-teacher/teacher-venv/bin/python -B tests/hsp_teacher_venv_check.py <clone-root>

It runs exactly what `hsp_teacher lockstep` runs after its gate check, on TEST-NAMESPACE positions only
(`hsp-tests/not-a-sample`; never a smoke or study position):
  1. the card's runtime check (htb_bench_teacher.runtime_versions / env_mismatches), before any runtime import;
  2. external_learning.load_runtime(clone) with TwixtbotTeacher.__init__ and the evaluator class replaced by
     tripwires, so the network cannot be constructed;
  3. hsp_teacher.lockstep on 4 positions and 1 teacher prefix unit (all must pass) and on a tampered position (an
     illegal repeated cell; must fail).
Exit 0 only if all of that holds and no tripwire fired. The gate stays closed: `main` is not called.
"""
import json
import sys

from scripts.GPU.alphazero import external_learning as EL
from scripts.GPU.alphazero import hsp_teacher as TE
from scripts.GPU.alphazero import htb_bench_teacher as B
from scripts.GPU.alphazero import htb_onpolicy as OP
from scripts.GPU.alphazero import htb_pilot as P
from scripts.GPU.alphazero.game.twixt_state import TwixtState

NS = "hsp-tests/not-a-sample"


class Tripwire(Exception):
    pass


def position(i: int, ply: int):
    moves = [list(m) for m in OP.opening_at(NS, "test opening", i)]
    s = TwixtState()
    for m in moves:
        s = s.apply_move(tuple(m))
    while s.ply < ply:
        legal = sorted(tuple(m) for m in s.legal_moves())
        m = legal[(s.ply * 5 + i) % len(legal)]
        moves.append(list(m))
        s = s.apply_move(m)
    return moves


def main(clone: str) -> int:
    env = B.runtime_versions()
    bad = B.env_mismatches(env)
    if bad:
        print(json.dumps({"ok": False, "env": env, "mismatch": bad}))
        return 1
    fired = []

    def trip(*a, **k):
        fired.append("TwixtbotTeacher.__init__")
        raise Tripwire("the network constructor was called")
    P.TwixtbotTeacher.__init__ = trip
    rt, identity = EL.load_runtime(clone)
    if getattr(rt.get("nneval"), "NNEvaluater", None) is not None:
        def trip_ev(*a, **k):
            fired.append("NNEvaluater")
            raise Tripwire("the evaluator was constructed")
        rt["nneval"].NNEvaluater = trip_ev
    plies = (9, 20, 33, 47)
    doc = {"positions": [{"id": f"t{i}", "moves": position(i, p)} for i, p in enumerate(plies)],
           "integrity_replay": [{"id": "i3 t", "mover": "teacher", "moves_before": position(7, 15)}]}
    rec = TE.lockstep(doc, TE._Runtime(rt), rt["twixt"])
    good = all(v["ok"] for v in rec["units"].values()) and not rec["void"] and len(rec["units"]) == 5
    bad_moves = position(0, 12)
    bad_moves.append(list(bad_moves[5]))
    trec = TE.lockstep({"positions": [{"id": "bad", "moves": bad_moves}], "integrity_replay": []}, TE._Runtime(rt), rt["twixt"])
    caught = trec["void"] and not trec["units"]["bad"]["ok"]
    ok = good and caught and not fired and rec["network_loaded"] is False
    print(json.dumps({"ok": ok, "env": env, "identity": identity, "units": sorted(rec["units"]),
                      "lockstep_all_ok": good, "tampered_caught": caught, "tripwires_fired": fired,
                      "network_loaded": rec["network_loaded"], "seconds": rec["seconds"]}, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

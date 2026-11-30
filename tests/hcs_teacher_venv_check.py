"""Hard context-sensitivity probe, scoring preflight (ledger entry 102): the frozen teacher lockstep path in the PINNED
TEACHER VENV, model-free. Not a pytest module (run it with the teacher venv's python from the repository root):

    PYTHONPATH=. ~/twixt-cache/htb-teacher/teacher-venv/bin/python -B tests/hcs_teacher_venv_check.py <clone-root>

It runs exactly what `hcs_teacher.main lockstep` runs after its gate check, on test-namespace items only
(`hcs-tests/not-a-sample`; never the frozen sample, the feasibility pilot or the development items):
  1. the card's runtime check (`htb_bench_teacher.runtime_versions` / `env_mismatches`), before any runtime import;
  2. `external_learning.load_runtime(clone)` (G3's verifier: clone commit, clean tree, the three model-file digests;
     twixtbot's modules imported, CPU-only TensorFlow), with `TwixtbotTeacher.__init__` and the evaluator class
     replaced by tripwires, so the network cannot be constructed;
  3. `hcs_teacher.run_lockstep` on 2 items per stream (must all pass) and on two tampered items (must fail).
Exit 0 only if all of that holds and neither tripwire fired. The gate stays closed: `main` is not called.
"""
import json
import sys

from scripts.GPU.alphazero import external_learning as EL
from scripts.GPU.alphazero import hcs_probe as Q
from scripts.GPU.alphazero import hcs_teacher as TE
from scripts.GPU.alphazero import htb_bench_teacher as B
from scripts.GPU.alphazero import htb_pilot as P

NS = "hcs-tests/not-a-sample"


class Tripwire(Exception):
    pass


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
    ev_cls = getattr(rt.get("nneval"), "NNEvaluater", None)
    if ev_cls is not None:
        def trip_ev(*a, **k):
            fired.append("NNEvaluater")
            raise Tripwire("the evaluator was constructed")
        rt["nneval"].NNEvaluater = trip_ev
    items = []
    for s in Q.STREAMS:
        g = 0
        while sum(1 for it in items if it["stream"] == s) < 2 and g < 20:
            it, _, _ = Q.build_item(s, g, NS)
            if it is not None:
                items.append(it)
            g += 1
    rec = TE.run_lockstep(items, TE._Runtime(rt))
    good = all(v["ok"] for v in rec["items"].values()) and len(items) == 6
    tampered = [dict(items[0], id="bad/colour", colour="black" if items[0]["colour"] == "red" else "red"),
                dict(items[1], id="bad/A", A=items[1]["P0"][-1])]
    trec = TE.run_lockstep(tampered, TE._Runtime(rt))
    caught = not any(v["ok"] for v in trec["items"].values())
    ok = good and caught and not fired and rec["network_loaded"] is False
    print(json.dumps({"ok": ok, "env": env, "identity": identity, "items": [it["id"] for it in items],
                      "lockstep_all_ok": good, "tampered_caught": caught, "tripwires_fired": fired,
                      "network_loaded": rec["network_loaded"], "seconds": rec["seconds"]}, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

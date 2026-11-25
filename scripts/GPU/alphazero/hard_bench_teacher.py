"""Hard-vs-teacher benchmark: the gated teacher process (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md,
revision 3, §3).

The teacher is entry 65's, UNCHANGED IN BEHAVIOUR: this module only puts entry 65's serve loop behind THIS card's
gates. It reuses htb_bench_teacher's BenchTeacher (the label path's mirror-averaged raw policy, argmax, ties to the lower
(row, col), no search; the four-lane lockstep with twixtbot's Game and its reflection; the canonical-state digest),
its JSON-lines `serve` loop, and its runtime pins (TEACHER_ENV, checked before the model loads, exit 4 on a
difference). Run only by tests/htb_integration/hard_teacher_bench.mjs, inside the teacher venv:

    python -B -m scripts.GPU.alphazero.hard_bench_teacher serve --stage <smoke|match> --clone-root <dir>

Exit: 0 on close, 3 on a stop, 2 on a malformed request, 4 REFUSED (gate closed, or the runtime is not the card's).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import re
import sys
import time

from . import htb_bench_teacher as T
from . import htb_pilot as P

ROOT = pathlib.Path(__file__).resolve().parents[3]
GATE_REL = "tests/htb_integration/hard_teacher_bench_authorization.mjs"
GATES = {"smoke": "HARD_BENCH_SMOKE_AUTHORIZED", "match": "HARD_BENCH_MATCH_AUTHORIZED"}


def gate_open(stage: str, root: pathlib.Path = ROOT) -> bool:
    if stage not in GATES:
        return False
    text = (root / GATE_REL).read_text(encoding="utf-8")
    return re.search(rf"^export const {GATES[stage]} = true;$", text, re.M) is not None


def main(argv=None, load_teacher=None, runtime_versions=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--stage", required=True, choices=sorted(GATES))
    s.add_argument("--clone-root", required=True)
    a = ap.parse_args(argv)
    if not gate_open(a.stage):
        print(f"REFUSED: {GATES[a.stage]} is closed", file=sys.stderr)
        return 4
    env = (runtime_versions or T.runtime_versions)()
    bad = T.env_mismatches(env)
    if bad:  # before any model load
        sys.stdout.write(json.dumps({"ok": False, "refused": "runtime", "detail": bad, "env": env}) + "\n")
        sys.stdout.flush()
        print(f"REFUSED: the teacher runtime is not the card's: {bad}", file=sys.stderr)
        return 4
    t0 = time.time()
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the protocol only
        teacher, identity = (load_teacher or P._load_teacher_real)(a.clone_root)
    bench = T.BenchTeacher(teacher, teacher.rt["twixt"])
    sys.stdout.write(json.dumps({"ok": True, "ready": True, "env": env, "identity": identity, "teacher": P.TEACHER,
                                 "load_seconds": time.time() - t0}, default=P._jsonable) + "\n")
    sys.stdout.flush()
    return T.serve(bench, sys.stdin, sys.stdout)


if __name__ == "__main__":
    sys.exit(main())

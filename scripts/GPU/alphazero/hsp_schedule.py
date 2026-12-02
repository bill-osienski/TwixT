"""Hard-teacher same-position divergence study: the schedule (model-free).

Card: docs/superpowers/2026-11-30-hard-teacher-same-position-divergence-card.md, revision 2 (§3.2), with the build
clarifications recorded in the ledger (2026-11-30 decision note): accepted positions are balanced by the engine due to
move, so each colour x stage cell has two SUBCELLS (role "hard": Hard to move; role "teacher": the teacher to move).
Revision 2 (the user's amendment 2026-12-01, ledger Post-closure entry 106): the study's quota is 40 per subcell at
plies 6-19, 80 at plies 20-39 and 0 at plies 40-59 (the late band is dropped: its subcells are full from the start and
are never attempted). The smoke's quotas are unchanged (it ran under revision 1). The revision-1 schedule.json stays
committed for the smoke; the study reads schedule_r2.json, whose pools are byte-identical.

  * Openings: the benchmark generator's rule (htb_onpolicy.opening_at: 4-ply, hash over our legal moves in rows and
    columns 4-19) in this study's namespaces. A draw is skipped if its position after ply 3, minimised over the four
    goal-preserving symmetries, equals an excluded position or an earlier accepted opening (study pool first, then the
    smoke pool, one accepted set).
  * Exclusions: the Hard-vs-teacher benchmark card's §5.1 sources (hard_bench_schedule.exclusions(), which already
    re-derives entry 65's openings) and the Hard-vs-teacher benchmark's own smoke and 300 match openings, RE-DERIVED IN
    MEMORY by hard_bench_schedule.build_openings. No benchmark evidence file is read.
  * Subcells, in this fixed order: stage (opening, middle, late) x side to move (red, black) x role (hard, teacher).
    Slot j goes to the next subcell, cyclically after slot j-1's, that is not yet full; a quota-0 subcell is full
    from the start (initial_filled).
  * Target ply of slot j: the band's plies with the subcell's parity (Red to move at even ply), index
    int(sha256(f"{ns}/target/slot {j}")[:12], 16) mod their count.
  * Hard's seeds in generation: sha256(f"{ns}/generate/slot {j}/hard {colour}/ply {ply}") hex 0-11 search, 12-23
    readout. Measurement seed pair s (1, 2) of a position: sha256(f"{ns}/measure/{pos_id}/seed {s}").

    .venv/bin/python -B -m scripts.GPU.alphazero.hsp_schedule build    # writes the evidence, create-only
    .venv/bin/python -B -m scripts.GPU.alphazero.hsp_schedule verify   # re-derives and compares bytes
    .venv/bin/python -B -m scripts.GPU.alphazero.hsp_schedule probe <json>   # cross-language values for the tests
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD_REL = "docs/superpowers/2026-11-30-hard-teacher-same-position-divergence-card.md"
CARD_REVISION = 2
CARD_SHA256 = "883da3ce3029a8875b0f34cb75719440632adbaee14e05e5af77db241a93c5fc"
CARD_SHA256_R1 = "4143d1dd6e136a2261f638bf4dd4129c3f0556d6bd0e834b72a2997f6c013a07"
GATE_REL = "scripts/GPU/alphazero/hsp_authorization.py"
GATES = ("HSP_SMOKE_AUTHORIZED", "HSP_GENERATE_AUTHORIZED", "HSP_MEASURE_AUTHORIZED", "HSP_ADJUDICATE_AUTHORIZED")
OUT_REL = "docs/superpowers/evidence/hard-same-position-schedule"
SCHEDULE_FILE = "schedule_r2.json"        # revision 2; schedule.json (revision 1) stays for the smoke
SCHEDULE_FILE_R1 = "schedule.json"

NS_STUDY = "hard-same-position/20261130"
NS_SMOKE = "hard-same-position/20261130/smoke"
STAGES = {"opening": (6, 19), "middle": (20, 39), "late": (40, 59)}
COLOURS = ("red", "black")
ROLES = ("hard", "teacher")
SUBCELLS: Tuple[Tuple[str, str, str], ...] = tuple((st, co, ro) for st in STAGES for co in COLOURS for ro in ROLES)
QUOTA = {"study": {"opening": 40, "middle": 80, "late": 0}, "smoke": {"opening": 2, "middle": 4, "late": 4}}
QUOTA_R1 = {"study": {"opening": 40, "middle": 40, "late": 40}, "smoke": {"opening": 2, "middle": 4, "late": 4}}
POOL = {"study": 4000, "smoke": 400}
SMOKE_MAX_ATTEMPTS = 120
LAST = 23
TRANSFORMS = (
    lambda r, c: (r, c),
    lambda r, c: (r, LAST - c),
    lambda r, c: (LAST - r, c),
    lambda r, c: (LAST - r, LAST - c),
)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def gate_open(name: str, root: pathlib.Path = ROOT) -> bool:
    if name not in GATES:
        return False
    return re.search(rf"^{name} = True$", (root / GATE_REL).read_text(encoding="utf-8"), re.M) is not None


def ns_of(kind: str) -> str:
    return {"study": NS_STUDY, "smoke": NS_SMOKE}[kind]


def subcell_name(sc: Sequence[str]) -> str:
    return f"{sc[0]}/{sc[1]}/{sc[2]}"


def other(colour: str) -> str:
    return "black" if colour == "red" else "red"


def hard_colour(sc: Sequence[str]) -> str:
    """Hard plays the side to move in a 'hard' subcell, the other side in a 'teacher' subcell."""
    return sc[1] if sc[2] == "hard" else other(sc[1])


def quota(kind: str, sc: Sequence[str]) -> int:
    return QUOTA[kind][sc[0]]


def retained_stages(kind: str) -> Tuple[str, ...]:
    """The stages with a positive quota, in STAGES order (study revision 2: opening, middle)."""
    return tuple(st for st in STAGES if QUOTA[kind][st] > 0)


def omitted_stages(kind: str) -> Tuple[str, ...]:
    """The stages intentionally not sampled (quota 0; study revision 2: late)."""
    return tuple(st for st in STAGES if QUOTA[kind][st] == 0)


def initial_filled(kind: str) -> Dict[int, bool]:
    """Quota-0 subcells are full before the first slot, so the round-robin never visits them."""
    return {i: True for i, sc in enumerate(SUBCELLS) if quota(kind, sc) == 0}


def target_ply(ns: str, slot: int, sc: Sequence[str]) -> int:
    lo, hi = STAGES[sc[0]]
    parity = 0 if sc[1] == "red" else 1
    plies = [p for p in range(lo, hi + 1) if p % 2 == parity]
    h = _sha(f"{ns}/target/slot {slot}".encode())
    return plies[int(h[:12], 16) % len(plies)]


def hard_seeds(ns: str, slot: int, colour: str, ply: int) -> Dict[str, int]:
    if colour not in COLOURS:
        raise ValueError(colour)
    h = _sha(f"{ns}/generate/slot {slot}/hard {colour}/ply {ply}".encode())
    return {"search": int(h[:12], 16), "readout": int(h[12:24], 16)}


def measure_seeds(ns: str, pos_id: str, s: int) -> Dict[str, int]:
    h = _sha(f"{ns}/measure/{pos_id}/seed {s}".encode())
    return {"search": int(h[:12], 16), "readout": int(h[12:24], 16)}


def next_subcell(prev: int, filled: Mapping[int, bool]) -> Optional[int]:
    """The index of the next subcell after `prev` (cyclic; prev = -1 before the first slot) that is not full."""
    n = len(SUBCELLS)
    for k in range(1, n + 1):
        i = (prev + k) % n
        if not filled.get(i, False):
            return i
    return None


# ───────────────────────────────────────── position keys (any ply) ─────────────────────────────────────────

def replay(moves: Sequence[Sequence[int]]):
    from .game.twixt_state import TwixtState
    s = TwixtState()
    for m in moves:
        mv = (int(m[0]), int(m[1]))
        if mv not in {(int(r), int(c)) for r, c in s.legal_moves()}:
            raise ValueError(f"illegal move {mv} at ply {s.ply}")
        s = s.apply_move(mv)
    return s


def position_key(moves: Sequence[Sequence[int]]) -> str:
    """hard_bench_schedule.position_key's form at any ply: [to_move, red pegs, black pegs, red bridges, black bridges],
    minimised over the four goal-preserving symmetries."""
    from .htb_bench_teacher import canonical
    cs = canonical(replay(moves))
    keys = []
    for f in TRANSFORMS:
        pegs = {col: sorted([list(f(r, c)) for r, c in cs["pegs"][col]]) for col in COLOURS}
        br = {col: sorted(sorted([list(f(*a)), list(f(*b))]) for a, b in cs["bridges"][col]) for col in COLOURS}
        keys.append(dumps([cs["to_move"], pegs["red"], pegs["black"], br["red"], br["black"]]))
    return min(keys)


def key_digest(moves: Sequence[Sequence[int]]) -> str:
    return _sha(position_key(moves).encode())


# ───────────────────────────────────────────────── the pools ─────────────────────────────────────────────────

def exclusions() -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """digest -> sources. The benchmark card's §5.1 sources plus the benchmark's own openings, re-derived in memory."""
    from . import hard_bench_schedule as B
    excl, summary = B.exclusions()
    bench = B.build_openings(excl)
    out = {d: list(v) for d, v in excl.items()}
    n_bench = 0
    for stage in ("smoke", "match"):
        for o in bench[stage]:
            d = o["key_sha256"]
            if d != B.key_digest(o["moves"]):
                raise SystemExit("STOP: a re-derived benchmark opening's key does not reproduce")
            out.setdefault(d, []).append(f"hard-teacher-bench-{stage} (re-derived)")
            n_bench += 1
    if n_bench != 301:
        raise SystemExit(f"STOP: re-derived {n_bench} benchmark openings, expected 301")
    summary = dict(summary)
    summary["hard-teacher-bench (re-derived)"] = {
        "group": "evaluation", "plies": 4, "openings": n_bench,
        "moves_sha256": _sha(dumps([o["moves"] for s in ("smoke", "match") for o in bench[s]]).encode()),
        "note": "hard_bench_schedule.build_openings in memory: the smoke opening and the 300 match openings"}
    return {d: sorted(set(v)) for d, v in sorted(out.items())}, summary


def build_pools(excl: Mapping[str, Sequence[str]], sizes: Mapping[str, int] = POOL) -> Dict[str, Any]:
    from . import htb_onpolicy as OP
    accepted: Dict[str, str] = {}
    pools: Dict[str, List[Dict[str, Any]]] = {}
    skips = {"excluded": 0, "equivalent": 0}
    for kind in ("study", "smoke"):
        pools[kind] = []
        i = 0
        while len(pools[kind]) < sizes[kind]:
            moves = [list(m) for m in OP.opening_at(ns_of(kind), f"{kind} opening", i)]
            d = key_digest(moves)
            if d in excl:
                skips["excluded"] += 1
            elif d in accepted:
                skips["equivalent"] += 1
            else:
                accepted[d] = f"{kind} {len(pools[kind])}"
                pools[kind].append({"index": i, "moves": moves, "key_sha256": d})
            i += 1
    return {"pools": pools, "skip_counts": skips}


def build() -> Tuple[bytes, bytes]:
    if _sha((ROOT / CARD_REL).read_bytes()) != CARD_SHA256:
        raise SystemExit(f"STOP: {CARD_REL} is not revision {CARD_REVISION} ({CARD_SHA256[:8]}...)")
    excl, summary = exclusions()
    p = build_pools(excl)
    keys_txt = "".join(f"{d}\n" for d in excl).encode()
    sched = {
        "kind": "hard-same-position-schedule/1", "revision": CARD_REVISION,
        "card": CARD_REL, "card_sha256": CARD_SHA256,
        "namespaces": {"study": NS_STUDY, "smoke": NS_SMOKE},
        "stages": STAGES, "subcells": [subcell_name(s) for s in SUBCELLS], "quota": QUOTA,
        "omitted_stages": {k: list(omitted_stages(k)) for k in ("study", "smoke")},
        "smoke_max_attempts": SMOKE_MAX_ATTEMPTS,
        "exclusions": {"sources": summary, "distinct_positions": len(excl), "keys_sha256": _sha(keys_txt)},
        "pools": p["pools"], "skip_counts": p["skip_counts"],
    }
    return (json.dumps(sched, indent=1) + "\n").encode(), keys_txt


def load_schedule(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    return json.loads((root / OUT_REL / SCHEDULE_FILE).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("verify")
    pr = sub.add_parser("probe")
    pr.add_argument("json")
    a = ap.parse_args(argv)
    if a.cmd == "probe":   # cross-language values for tests/hdd/test_hsp.mjs
        q = json.loads(a.json)
        out = {"target": [target_ply(ns_of(k), j, SUBCELLS[i]) for k, j, i in q["target"]],
               "seeds": [hard_seeds(ns_of(k), j, c, p) for k, j, c, p in q["seeds"]],
               "measure": [measure_seeds(ns_of(k), pid, s) for k, pid, s in q["measure"]],
               "keys": [position_key(m) for m in q["keys"]],
               "next": [next_subcell(prev, {int(x): True for x in filled}) for prev, filled in q["next"]],
               "initial": {k: sorted(initial_filled(k)) for k in ("study", "smoke")}}
        print(json.dumps(out))
        return 0
    sched, keys = build()
    out = ROOT / OUT_REL
    if a.cmd == "build":
        out.mkdir(parents=True, exist_ok=True)
        if (out / "exclusion_keys.txt").exists():      # revision 2: the keys are unchanged and must reproduce
            if (out / "exclusion_keys.txt").read_bytes() != keys:
                raise SystemExit("STOP: exclusion_keys.txt does not reproduce")
        else:
            with open(out / "exclusion_keys.txt", "xb") as f:
                f.write(keys)
        with open(out / SCHEDULE_FILE, "xb") as f:
            f.write(sched)
        print(f"{SCHEDULE_FILE} {_sha(sched)}\nexclusion_keys.txt {_sha(keys)}")
        return 0
    same = (out / SCHEDULE_FILE).read_bytes() == sched and (out / "exclusion_keys.txt").read_bytes() == keys
    print("REPRODUCED" if same else "DIFFERS")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())

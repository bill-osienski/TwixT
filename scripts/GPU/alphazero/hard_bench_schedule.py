"""Hard-vs-teacher benchmark: the opening schedule, its exclusions and the seed schedule (model-free).

Card: docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3 (frozen), §5, §5.1 and §6.2.

  * Openings: opening i, ply k, takes index int(sha256(f"{NS}/{kind} {i}/ply {k}")[:12], 16) mod n over our legal
    moves in rows and columns 4-19, sorted by (row, col) -- entry 65's rule in this card's namespace.
  * Equivalence is BY POSITION after ply 3: the canonical pegs and bridges by colour and the side to move (the
    benchmark's shared canonical state), minimised over the four goal-preserving symmetries (identity, left-right
    c -> 23 - c, top-bottom r -> 23 - r, 180-degree rotation). Transposed move orders give the same position.
  * The smoke opening is generated first (kind "smoke opening"); then the 300 match openings (kind "opening"). A draw
    is skipped if its position is equivalent to any excluded position (§5.1) or to an earlier accepted opening
    (including the smoke opening). Every skip is recorded with its reason.
  * Seeds (common random numbers, §5): sha256(f"{NS}/{stage}/opening {slot}/hard {colour}/ply {ply}"), hex 0-11 the
    search seed and 12-23 the readout seed. The version is NOT an input. `slot` is the schedule slot (match 0-299,
    smoke 0).

Nothing here loads a model, a teacher or a game engine beyond our rules code.

    .venv/bin/python -B -m scripts.GPU.alphazero.hard_bench_schedule build    # writes the evidence, create-only
    .venv/bin/python -B -m scripts.GPU.alphazero.hard_bench_schedule verify   # re-derives and compares bytes
    .venv/bin/python -B -m scripts.GPU.alphazero.hard_bench_schedule keys <moves.json>   # Node cross-check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from . import h3_pilot_rules as H3P
from . import htb_onpolicy as OP
from . import twixtbot_g3_schedule as G3P
from .game.twixt_state import TwixtState
from .htb_bench_teacher import canonical

ROOT = pathlib.Path(__file__).resolve().parents[3]
NS = "hard-teacher-bench/20261124"
CARD_REL = "docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md"
CARD_SHA256 = "2c809eb4cf6ae375a1f0626cf77f8ce0188aff434bb62e71d5669eb98df777f6"
OUT_REL = "docs/superpowers/evidence/hard-teacher-bench-schedule"
LAST = 23
CENTRAL_MIN, CENTRAL_MAX, OPENING_PLIES = 4, 19, 4
N_MATCH, N_SMOKE = 300, 1
MAX_PLY = 572                       # the product's longest game on 24x24 (board full); seeds cover plies 4..571
EV = "docs/superpowers/evidence"

TRANSFORMS = {
    "identity": lambda r, c: (r, c),
    "left-right": lambda r, c: (r, LAST - c),
    "top-bottom": lambda r, c: (LAST - r, c),
    "rotation-180": lambda r, c: (LAST - r, LAST - c),
}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dumps(obj: Any) -> str:
    """Compact JSON, byte-identical to Node's JSON.stringify for these objects."""
    return json.dumps(obj, separators=(",", ":"))


# ───────────────────────────────────────────── positions and their keys ─────────────────────────────────────────────

def replay(moves: Sequence[Sequence[int]]) -> TwixtState:
    s = TwixtState()
    for m in moves:
        mv = (int(m[0]), int(m[1]))
        if mv not in {(int(r), int(c)) for r, c in s.legal_moves()}:
            raise ValueError(f"illegal move {mv} at ply {s.ply} in {list(moves)}")
        s = s.apply_move(mv)
    return s


def position_key(moves: Sequence[Sequence[int]]) -> str:
    """The position after `moves` (4 plies), minimised over the four goal-preserving symmetries.

    The key is compact JSON of [to_move, red pegs, black pegs, red bridges, black bridges], each list sorted, each
    bridge's two ends sorted; the smallest of the four transformed keys (string order) is the position's key."""
    if len(moves) != OPENING_PLIES:
        raise ValueError(f"a key is defined for {OPENING_PLIES}-ply positions, got {len(moves)} plies")
    cs = canonical(replay(moves))
    keys = []
    for f in TRANSFORMS.values():
        pegs = {col: sorted([list(f(r, c)) for r, c in cs["pegs"][col]]) for col in ("red", "black")}
        br = {col: sorted(sorted([list(f(*a)), list(f(*b))]) for a, b in cs["bridges"][col]) for col in ("red", "black")}
        keys.append(dumps([cs["to_move"], pegs["red"], pegs["black"], br["red"], br["black"]]))
    return min(keys)


def key_digest(moves: Sequence[Sequence[int]]) -> str:
    return _sha(position_key(moves).encode())


# ──────────────────────────────────────────────── the exclusion set ────────────────────────────────────────────────

def _json(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _moves_list(entries: Iterable[Any]) -> List[List[List[int]]]:
    return [[[int(r), int(c)] for r, c in (e["moves"] if isinstance(e, Mapping) else e)] for e in entries]


def h3_pilot_openings() -> List[List[List[int]]]:
    """The T1j H3 pilot's 20 six-ply openings, re-derived; the build STOPS unless the recorded set digest reproduces."""
    o = H3P.generate_openings(seed=20260913, n=20)
    got = H3P.opening_set_digest(o)
    if got != H3P.OPENING_SET_DIGEST or not got.startswith("4027efe3"):
        raise SystemExit(f"STOP: the H3 pilot's openings re-derive to {got}, not the recorded 4027efe3... (card §5.1)")
    return _moves_list(o)


def exclusion_sources() -> Dict[str, Dict[str, Any]]:
    """Every source of card §5.1: name -> {group, plies, moves (the first 4 plies of each opening), note}."""
    op = _json(f"{EV}/htb-onpolicy-openings/openings.json")
    ext = _json(f"{EV}/htb-onpolicy-openings/gen-extension.json")
    mx = _json(f"{EV}/htb-mix-openings/openings.json")
    e4 = _json(f"{EV}/2026-08-25-t1j-e4-preflight-attempt4/06_endpoint_screen_plan.json")["openings"]
    h3 = _json(f"{EV}/2026-09-17-t1j-h3-study-openings-uniform/01_opening_set.json")
    if h3.get("opening_set_digest", "").startswith("35932b3f") is False:
        raise SystemExit("STOP: the H3 study opening set's recorded digest is not 35932b3f...")
    ext1 = _json(f"{EV}/external-engine-learning-stage1/record.json")["steps"]["openings"]
    four = lambda ms: [m[:OPENING_PLIES] for m in ms]  # noqa: E731
    src = {
        "entry65-benchmark": ("evaluation", 4, OP.bench_openings(), "teacher_bench.mjs openingList, re-derived (200 + 1)"),
        "hop-match": ("evaluation", 4, _moves_list(op["match"] + op["match_smoke"]), "htb-onpolicy-openings match + match_smoke"),
        "hmx-match": ("evaluation", 4, _moves_list(mx["match"] + mx["match_smoke"]), "htb-mix-openings match + match_smoke"),
        "product-stack-pool": ("evaluation", 4, _moves_list(_json("tests/product_match/openings.json")["openings"]), "all 210 ids"),
        "twixtbot-anchor-pilot": ("evaluation", 4, _moves_list(m for _, m in G3P.OPENINGS), "twixtbot_g3_schedule OPENINGS"),
        "htb-g3-first-4-plies": ("evaluation", 4, _moves_list(OP.g3_openings(ROOT)), "G3 match + smoke games, moves[:4]"),
        "t1j-e4-plan": ("evaluation-prefix", 6, four(_moves_list(e4.values())), "E4/L0/H1/H2 openings, first 4 of 6 plies"),
        "t1j-h3-study": ("evaluation-prefix", 6, four(_moves_list(h3["openings"])), "H3 study, first 4 of 6 plies"),
        "t1j-h3-pilot": ("evaluation-prefix", 6, four(h3_pilot_openings()), "H3 pilot re-derived (digest 4027efe3...), first 4 of 6"),
        "hop-generation": ("training", 4, _moves_list(op["gen"] + op["gen_smoke"] + ext["gen_extension"]), "gen + gen_smoke + extension"),
        "external-learning-stage1": ("training", 4, _moves_list(ext1[k] for k in sorted(ext1, key=int)), "seeds 202670000-202670005"),
    }
    return {k: {"group": g, "plies": p, "moves": ms, "note": n} for k, (g, p, ms, n) in src.items()}


EXPECTED_COUNTS = {
    "entry65-benchmark": 201, "hop-match": 274, "hmx-match": 402, "product-stack-pool": 210, "twixtbot-anchor-pilot": 8,
    "htb-g3-first-4-plies": 222, "t1j-e4-plan": 8, "t1j-h3-study": 296, "t1j-h3-pilot": 20, "hop-generation": 6540,
    "external-learning-stage1": 6,
}


def exclusions() -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    """(digest -> sorted source names, per-source summary). Counts must be the card's (§5.1: 1,317 + 324 + 6,546)."""
    src = exclusion_sources()
    by_digest: Dict[str, set] = {}
    summary: Dict[str, Dict[str, Any]] = {}
    for name, s in src.items():
        n = len(s["moves"])
        if n != EXPECTED_COUNTS[name]:
            raise SystemExit(f"STOP: exclusion source {name} has {n} openings, the card's inventory says {EXPECTED_COUNTS[name]}")
        digests = [key_digest(m) for m in s["moves"]]
        for d in digests:
            by_digest.setdefault(d, set()).add(name)
        summary[name] = {"group": s["group"], "plies": s["plies"], "openings": n, "distinct_positions": len(set(digests)),
                         "moves_sha256": _sha(dumps(s["moves"]).encode()), "note": s["note"]}
    return {d: sorted(v) for d, v in sorted(by_digest.items())}, summary


# ───────────────────────────────────────────────── openings and seeds ─────────────────────────────────────────────────

def opening_at(kind: str, index: int) -> List[List[int]]:
    return [list(m) for m in OP.opening_at(NS, kind, index)]


def build_openings(excl: Mapping[str, Sequence[str]]) -> Dict[str, Any]:
    accepted: Dict[str, str] = {}          # digest -> "smoke 0" / "match 12"
    out: Dict[str, List[Dict[str, Any]]] = {"smoke": [], "match": []}
    skipped: List[Dict[str, Any]] = []
    for stage, kind, n in (("smoke", "smoke opening", N_SMOKE), ("match", "opening", N_MATCH)):
        i = 0
        while len(out[stage]) < n:
            moves = opening_at(kind, i)
            d = key_digest(moves)
            if d in excl:
                skipped.append({"kind": kind, "index": i, "reason": "excluded", "sources": list(excl[d])})
            elif d in accepted:
                skipped.append({"kind": kind, "index": i, "reason": "equivalent", "to": accepted[d]})
            else:
                accepted[d] = f"{stage} {len(out[stage])}"
                out[stage].append({"slot": len(out[stage]), "index": i, "moves": moves, "key_sha256": d})
            i += 1
    return {"smoke": out["smoke"], "match": out["match"], "skipped": skipped}


def seeds(stage: str, slot: int, colour: str, ply: int) -> Dict[str, int]:
    """The Hard side's seeds for one move. Independent of the version (card §5, common random numbers)."""
    if colour not in ("red", "black"):
        raise ValueError(colour)
    h = _sha(f"{NS}/{stage}/opening {slot}/hard {colour}/ply {ply}".encode())
    return {"search": int(h[:12], 16), "readout": int(h[12:24], 16)}


def seed_check() -> Dict[str, Any]:
    search, readout, n = set(), set(), 0
    for stage, slots in (("smoke", N_SMOKE), ("match", N_MATCH)):
        for slot in range(slots):
            for colour in ("red", "black"):
                for ply in range(OPENING_PLIES, MAX_PLY):
                    s = seeds(stage, slot, colour, ply)
                    if not (0 <= s["search"] < 2 ** 48 and 0 <= s["readout"] < 2 ** 48):
                        raise SystemExit("STOP: a seed is not below 2^48")
                    search.add(s["search"]); readout.add(s["readout"]); n += 1
    ok = len(search) == n and len(readout) == n
    if not ok:
        raise SystemExit(f"STOP: seeds are not distinct ({len(search)}, {len(readout)} of {n})")
    return {"reachable": n, "distinct_search": len(search), "distinct_readout": len(readout), "below_2_48": True}


def build() -> Tuple[bytes, bytes]:
    card = ROOT / CARD_REL
    if _sha(card.read_bytes()) != CARD_SHA256:
        raise SystemExit(f"STOP: {CARD_REL} is not the frozen revision 3 ({CARD_SHA256[:8]}...)")
    excl, summary = exclusions()
    ops = build_openings(excl)
    keys_txt = "".join(f"{d}\n" for d in excl).encode()
    groups = {}
    for s in summary.values():
        g = groups.setdefault(s["group"], {"openings": 0})
        g["openings"] += s["openings"]
    sched = {
        "kind": "hard-teacher-bench-schedule/1",
        "card": CARD_REL, "card_sha256": CARD_SHA256, "namespace": NS,
        "rule": "ply k of opening i: int(sha256(f'{ns}/{kind} {i}/ply {k}')[:12], 16) mod n over our legal moves in rows "
                "and columns 4-19 sorted by (row, col); equivalence by the position after ply 3 (canonical pegs and "
                "bridges by colour and side to move) minimised over identity, left-right, top-bottom and 180-degree "
                "rotation; smoke opening first; skip a draw equivalent to an excluded or an earlier accepted opening",
        "exclusions": {"sources": summary, "groups": groups, "distinct_positions": len(excl),
                       "keys_file": "exclusion_keys.txt", "keys_sha256": _sha(keys_txt)},
        "smoke": ops["smoke"], "match": ops["match"], "skipped": ops["skipped"],
        "skip_counts": {r: sum(1 for s in ops["skipped"] if s["reason"] == r) for r in ("excluded", "equivalent")},
        "seed_rule": "sha256(f'{ns}/{stage}/opening {slot}/hard {colour}/ply {ply}'): hex 0-11 search, 12-23 readout; "
                     "the version is not an input",
        "seeds": seed_check(),
    }
    return (json.dumps(sched, indent=1) + "\n").encode(), keys_txt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("verify")
    k = sub.add_parser("keys")
    k.add_argument("moves_json")
    a = ap.parse_args(argv)
    if a.cmd == "keys":
        lists = json.loads(pathlib.Path(a.moves_json).read_text(encoding="utf-8"))
        print(json.dumps([position_key(m) for m in lists]))
        return 0
    sched, keys = build()
    out = ROOT / OUT_REL
    if a.cmd == "build":
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "schedule.json", "xb") as f:
            f.write(sched)
        with open(out / "exclusion_keys.txt", "xb") as f:
            f.write(keys)
        print(f"schedule.json {_sha(sched)}\nexclusion_keys.txt {_sha(keys)}")
        return 0
    same = (out / "schedule.json").read_bytes() == sched and (out / "exclusion_keys.txt").read_bytes() == keys
    print("REPRODUCED" if same else "DIFFERS")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())

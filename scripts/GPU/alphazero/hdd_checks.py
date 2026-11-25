"""Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): the
model-free checks C1-C6 on the committed fixtures, plus the reach table. C7 is tests/test_hdd_analyse.py.

    PYTHONPATH=. .venv/bin/python -m scripts.GPU.alphazero.hdd_checks <check> [--workers 16]

checks: c1 (Python replay, both Python engines), c5 (freshness and dedup), c6 (admission re-derived), c2lemma (seeded
25% unpruned depth-1 regression on L2 replies, and the Lemma 1 property test), c2js (independent JS re-derivation,
certificate replay and JS replay; 4 h wall cap), c3 (random-weight receptive field and pair reach), c4 (twin
encoding). Each writes checks/<check>.json under the build's evidence directory, create-only. Any failure is
recorded and the exit code is 1: the build stops there (card §4).

Model-free: C3 uses a randomly initialised network of the shipped class; no trained weights are read.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from typing import Any, Dict, List, Tuple

import numpy as np

from . import hdd_build as HB
from . import hdd_solver as SV
from .game.twixt_state import TwixtState
from .hdd_board import BLACK, NAME, RED, Board, cell, chebyshev, other, rc

ROOT = HB.ROOT
EV = ROOT / HB.OUT_REL
JS_CAP_S = 4 * 3600
LEMMA_SAMPLE = 0.25


# ---------------------------------------------------------------------- loading

def load() -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(fixtures.json, every distinct labelled record with its certificates, pairs)."""
    fx = json.loads((EV / "fixtures.json").read_text())
    with gzip.open(EV / "certificates.json.gz", "rt") as f:
        certs = json.load(f)
    recs: Dict[str, Dict[str, Any]] = {}

    def add(r):
        r = dict(r, **certs[r["id"]])
        if r["id"] in recs:
            a = {k: v for k, v in recs[r["id"]].items() if k not in ("stratum", "matched_to")}
            b = {k: v for k, v in r.items() if k not in ("stratum", "matched_to")}
            if a != b:
                raise SystemExit(f"STOP: two different records share id {r['id']}")
            return
        recs[r["id"]] = r

    for it in fx["items"]:
        add(it)
    for pr in fx["pairs"]:
        add(pr["P"])
        add(pr["P2"])
    return fx, [recs[k] for k in sorted(recs)], fx["pairs"]


def _write(name: str, obj: Dict[str, Any]) -> int:
    d = EV / "checks"
    d.mkdir(exist_ok=True)
    p = d / f"{name}.json"
    if p.exists():
        print(f"REFUSED: {p} exists (create-only)", file=sys.stderr)
        return 2
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: obj[k] for k in ("check", "status", "n", "failures") if k in obj}))
    return 0 if obj["status"] == "PASS" else 1


def _ref_state(moves) -> TwixtState:
    s = TwixtState(active_size=24, to_move="red")
    for m in moves:
        s = s.apply_move(tuple(m))
    return s


def _cells(xs) -> List[int]:
    return sorted(cell(*x) for x in xs)


# ---------------------------------------------------------------------- C1 (Python engines)

def c1(recs, pairs) -> Dict[str, Any]:
    fails = []
    for r in recs:
        b = Board.from_moves(r["moves"])
        s = _ref_state(r["moves"])
        pegs = sorted(map(tuple, r["pegs"]))
        links = sorted(map(tuple, r["links"]))
        ok = (sorted(map(tuple, b.pegs_rc())) == pegs and sorted(map(tuple, b.links_rc())) == links
              and sorted((rr, cc, col) for (rr, cc), col in s.pegs.items()) == pegs
              and sorted((a[0], a[1], c_[0], c_[1]) for a, c_ in s.bridges) == links
              and NAME[b.to_move] == r["to_move"] == s.to_move and b.ply == s.ply == r["ply"] == len(r["moves"]))
        if not ok:
            fails.append(r["id"])
    for pr in pairs:
        e = pr["edit"]
        P, Q = pr["P"]["moves"], pr["P2"]["moves"]
        if not (len(P) == len(Q) and [i for i in range(len(P)) if P[i] != Q[i]] == [e["index"]]
                and P[e["index"]] == e["from"] and Q[e["index"]] == e["to"] and pr["replay"] == "LEGAL"):
            fails.append(pr["id"])
    return {"check": "C1-python", "status": "PASS" if not fails else "FAIL", "n": len(recs) + len(pairs),
            "failures": fails}


# ---------------------------------------------------------------------- C5 (freshness and dedup)

def c5(recs) -> Dict[str, Any]:
    excluded, counts = HB.exclusion_keys()
    keys = {r["id"]: HB.position_key(Board.from_moves(r["moves"])) for r in recs}
    stale = sorted(i for i, k in keys.items() if k in excluded)
    seen: Dict[str, str] = {}
    dup = []
    for i, k in sorted(keys.items()):
        if k in seen:
            dup.append([seen[k], i])
        seen[k] = i
    return {"check": "C5-freshness", "status": "PASS" if not stale and not dup else "FAIL", "n": len(recs),
            "exclusion_sources": counts, "exclusion_keys": len(excluded), "failures": stale + dup}


# ---------------------------------------------------------------------- C6 (admission re-derived)

def _c6_one(r) -> Tuple[str, bool, str]:
    b = Board.from_moves(r["moves"])
    cls, info = SV.root_class(b)
    if cls != r["class"]:
        return r["id"], False, f"class {cls}"
    part = SV.partition(b, cls, killers=info.get("killers"))
    A, L = part["A"], sorted(part["L"])
    ok = (part["status"] == "OK" and 1 <= len(A) <= SV.MAX_A and r["ply"] <= SV.MAX_PLY
          and A == _cells(r["A"]) and L == _cells(r["L"]))
    return r["id"], ok, "" if ok else f"status {part['status']} |A| {len(A)}"


def c6(recs, workers) -> Dict[str, Any]:
    with Pool(workers) as p:
        res = p.map(_c6_one, recs, chunksize=1)
    fails = [[i, why] for i, ok, why in res if not ok]
    return {"check": "C6-admission", "status": "PASS" if not fails else "FAIL", "n": len(recs), "failures": fails}


# ---------------------------------------------------------------------- C2 lemma regression and property

def _unpruned_depth1(b: Board, X: int) -> bool:
    """X (to move) wins within one F12 move, enumerating EVERY legal X move (no Lemma 1), full threat scans."""
    if b.winner() is not None:
        return False
    if b.immediate_wins(X):
        return True
    Y = other(X)
    s = SV.Solver(b, X)
    for a in b.legal_moves(X):
        b.place(a)
        T = b.immediate_wins(X)
        if T and not b.immediate_wins(Y) and not s.saving(T):
            b.undo()
            return True
        b.undo()
    return False


def _lemma_one(r) -> Dict[str, Any]:
    out = {"id": r["id"], "sampled": 0, "disagree": [], "property_moves": 0, "property_fail": []}
    b = Board.from_moves(r["moves"])
    Y = b.to_move
    X = other(Y)
    if r["class"] == "L2":
        rng = random.Random(f"hard-defence-diag/c2-lemma/{r['id']}")
        replies = b.legal_moves(Y)
        sample = sorted(rng.sample(replies, max(1, round(LEMMA_SAMPLE * len(replies)))))
        Lset = set(_cells(r["L"]))
        for rp in sample:
            b.place(rp)
            lost = _unpruned_depth1(b, X)
            b.undo()
            out["sampled"] += 1
            if lost != (rp in Lset):
                out["disagree"].append(list(rc(rp)))
    # property: on the root and on 3 seeded random earlier positions of the record, for both colours as X with no
    # immediate X win, every X move creating an immediate X win is in Lemma 1's set
    prng = random.Random(f"hard-defence-diag/c2-property/{r['id']}")
    plies = [len(r["moves"])] + prng.sample(range(1, len(r["moves"])), min(3, len(r["moves"]) - 1))
    for ply in plies:
        pb = Board.from_moves(r["moves"][:ply])
        if pb.winner() is not None:
            continue
        for X2 in (RED, BLACK):
            if pb.immediate_wins(X2):
                continue
            saved = pb.to_move
            pb.to_move = X2
            lem = set(pb.lemma1(X2))
            for a in pb.legal_moves(X2):
                pb.place(a)
                if pb.immediate_wins(X2):
                    out["property_moves"] += 1
                    if a not in lem:
                        out["property_fail"].append([ply, list(rc(a))])
                pb.undo()
            pb.to_move = saved
    return out


def c2lemma(recs, workers) -> Dict[str, Any]:
    with Pool(workers) as p:
        res = p.map(_lemma_one, recs, chunksize=1)
    fails = [x["id"] for x in res if x["disagree"] or x["property_fail"]]
    return {"check": "C2-lemma-regression-and-property", "status": "PASS" if not fails else "FAIL",
            "n": len(recs), "sampled_L2_replies": sum(x["sampled"] for x in res),
            "property_creating_moves": sum(x["property_moves"] for x in res), "failures": fails,
            "detail": [x for x in res if x["disagree"] or x["property_fail"]]}


# ---------------------------------------------------------------------- C2 JS re-derivation (and C1 JS replay)

def c2js(recs, workers, scratch: pathlib.Path) -> Dict[str, Any]:
    scratch.mkdir(parents=True, exist_ok=True)
    items = scratch / "js_items.json"
    items.write_text(json.dumps({"items": recs}))
    outs = [scratch / f"js_out_{i}.jsonl" for i in range(workers)]
    for o in outs:
        if o.exists():
            o.unlink()
    t0 = time.monotonic()
    procs = [subprocess.Popen(["node", str(ROOT / "tests/hdd/hdd_verify.mjs"), str(items), str(i), str(workers),
                               str(outs[i])], cwd=ROOT) for i in range(workers)]
    capped = False
    for p in procs:
        left = JS_CAP_S - (time.monotonic() - t0)
        try:
            p.wait(timeout=max(left, 1))
        except subprocess.TimeoutExpired:
            capped = True
            break
    if capped:
        for p in procs:
            p.kill()
    elapsed = time.monotonic() - t0
    res = {}
    for o in outs:
        if o.exists():
            for line in o.read_text().splitlines():
                x = json.loads(line)
                res[x["id"]] = x
    missing = sorted(r["id"] for r in recs if r["id"] not in res)
    fails = sorted(i for i, x in res.items() if not (x["replay_ok"] and x["partition_equal"] and x["certs_ok"]))
    rc_ = [p.returncode for p in procs]
    status = "CAPPED" if capped else "PASS" if not fails and not missing and all(v == 0 for v in rc_) else "FAIL"
    return {"check": "C2-js-partition-certificates-and-C1-js-replay", "status": status, "n": len(recs),
            "elapsed_s": round(elapsed, 1), "cap_s": JS_CAP_S, "missing": missing, "failures": fails,
            "exit_codes": rc_, "nodes_js_total": sum(x["nodes_js"] for x in res.values()),
            "seconds_max": max((x["seconds"] for x in res.values()), default=0), "results": sorted(
                res.values(), key=lambda x: x["id"])}


# ---------------------------------------------------------------------- C3 receptive field and reach

def _raw_tensor(moves) -> np.ndarray:
    return _ref_state(moves).to_tensor()                  # (30, 24, 24) float32


def _canon_mlx(chw: np.ndarray, moves: List[Tuple[int, int]]):
    import mlx.core as mx
    from .network import canonicalize_batch
    board = mx.array(np.transpose(chw, (1, 2, 0))[None])  # NHWC
    rows = mx.array([[m[0] for m in moves]], dtype=mx.int32)
    cols = mx.array([[m[1] for m in moves]], dtype=mx.int32)
    mask = mx.ones((1, len(moves)), dtype=mx.float32)
    b, r, c, _ = canonicalize_batch(board, rows, cols, mask, 24)
    return np.array(b[0]), np.array(r[0]), np.array(c[0])


def _mirror_moves(moves):
    return [[r, 23 - c] for r, c in moves]


def _mirror_record(moves):
    return [[r, 23 - c] for r, c in moves]


def _random_net(seed: int):
    import mlx.core as mx
    from .network import BoardEncoder, PolicyHead
    mx.random.seed(seed)
    enc, head = BoardEncoder(in_channels=30, hidden=128, n_blocks=6), PolicyHead(128, 64)
    enc.eval()
    head.eval()
    return enc, head


def _logits(enc, head, canon_hwc: np.ndarray, rows, cols) -> np.ndarray:
    import mlx.core as mx
    f = enc(mx.array(canon_hwc[None]))
    lg = head.forward_padded(f, mx.array(np.asarray(rows)[None], dtype=mx.int32),
                             mx.array(np.asarray(cols)[None], dtype=mx.int32),
                             mx.ones((1, len(rows)), dtype=mx.float32))
    return np.array(lg[0])


def c3(pairs) -> Dict[str, Any]:
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    enc, head = _random_net(20261125)
    rng = np.random.default_rng(20261125)
    base = rng.random((24, 24, 30), dtype=np.float32)
    res = {}
    for d in (13, 14):                    # probe cell (5, 5); perturbations at Chebyshev distance d
        changed = []
        for (dr, dc) in ((d, 0), (0, d), (d, d), (d, 3), (2, d)):
            pert = base.copy()
            pert[5 + dr, 5 + dc, :] += 1.0
            l0 = _logits(enc, head, base, [5], [5])
            l1 = _logits(enc, head, pert, [5], [5])
            changed.append(bool((l0 != l1).any()))
        res[f"distance_{d}_changes_probe"] = changed
    field_ok = not any(res["distance_14_changes_probe"]) and any(res["distance_13_changes_probe"])
    reach = []
    bitfail = []
    for pr in pairs:
        P, Q = pr["P"], pr["P2"]
        cells = [tuple(x) for x in P["A"] + Q["A"]]
        row = {"id": pr["id"]}
        for frame, mv in (("original", lambda m: m), ("mirror", _mirror_record)):
            tp, tq = _raw_tensor(mv(P["moves"])), _raw_tensor(mv(Q["moves"]))
            cl = cells if frame == "original" else [(r, 23 - c) for r, c in cells]
            cp, rr, cc = _canon_mlx(tp, cl)
            cq, _, _ = _canon_mlx(tq, cl)
            diff = np.argwhere((cp != cq).any(axis=2))
            dist = min((max(abs(int(a) - int(x)), abs(int(b) - int(y))) for a, b in diff for x, y in zip(rr, cc)),
                       default=99)
            only_conn = False
            if dist <= 13:
                near = [(int(a), int(b)) for a, b in diff
                        if min(max(abs(int(a) - int(x)), abs(int(b) - int(y))) for x, y in zip(rr, cc)) <= 13]
                only_conn = all(not (cp[a, b, :24] != cq[a, b, :24]).any() for a, b in near)
            row[frame] = {"r": dist, "connectivity_only": only_conn}
            if dist >= 14:
                lp, lq = _logits(enc, head, cp, rr, cc), _logits(enc, head, cq, rr, cc)
                if not np.array_equal(lp, lq):
                    bitfail.append([pr["id"], frame])
        row["agree"] = row["original"]["r"] == row["mirror"]["r"]
        row["reach"] = "BEYOND" if row["original"]["r"] >= 14 else "REACHABLE"
        reach.append(row)
    ok = field_ok and not bitfail and all(x["agree"] for x in reach)
    return {"check": "C3-receptive-field-and-reach", "status": "PASS" if ok else "FAIL", "n": len(pairs),
            "field": res, "beyond_bit_identical_failures": bitfail, "reach": reach,
            "failures": ([] if field_ok else ["field"]) + bitfail + [x["id"] for x in reach if not x["agree"]]}


# ---------------------------------------------------------------------- C4 twin encoding

def twin_state(r) -> TwixtState:
    """Card revision 2 item 1: every peg and link by (r, c) -> (c, 23 - r), colours swapped, Red to move, ply kept."""
    s = _ref_state(r["moves"])
    f = lambda p: (p[1], 23 - p[0])
    sw = {"red": "black", "black": "red"}
    pegs = {f(p): sw[c] for p, c in s.pegs.items()}
    bridges = {tuple(sorted((f(a), f(b)))) for a, b in s.bridges}
    return TwixtState(active_size=24, to_move="red", pegs=pegs, bridges=bridges, ply=s.ply)


def _canon_torch(chw: np.ndarray, black: bool, moves):
    import torch
    from .export_onnx import OnnxAlphaZero
    m = OnnxAlphaZero()
    board = torch.from_numpy(chw[None].copy())
    isb = torch.tensor([black]).view(1, 1, 1, 1)
    out = m._canonicalize_board(board, isb)[0].numpy()               # (C, H, W)
    rows = torch.tensor([x[0] for x in moves], dtype=torch.long)
    cols = torch.tensor([x[1] for x in moves], dtype=torch.long)
    mask = torch.ones(len(moves))
    r2, c2 = m._canonicalize_moves(isb, rows, cols, mask)
    return np.transpose(out, (1, 2, 0)), r2.numpy(), c2.numpy()


def c4(recs, scratch: pathlib.Path) -> Dict[str, Any]:
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    black = [r for r in recs if r["to_move"] == "black"]
    # raw-tensor parity with the product's JS encoder
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / "c4_records.json").write_text(json.dumps({"records": [{"id": r["id"], "moves": r["moves"]}
                                                                     for r in recs]}))
    subprocess.run(["node", str(ROOT / "tests/hdd/hdd_tensor.mjs"), str(scratch / "c4_records.json"),
                    str(scratch / "c4_js.json")], cwd=ROOT, check=True)
    js = json.loads((scratch / "c4_js.json").read_text())
    fails = []
    for r in recs:
        py = hashlib.sha256(_raw_tensor(r["moves"]).astype("<f4").tobytes()).hexdigest()
        if py != js[r["id"]]:
            fails.append([r["id"], "raw tensor Python != JS"])
    for r in black:
        s = _ref_state(r["moves"])
        tw = twin_state(r)
        legal = [list(m) for m in s.legal_moves()]
        mapped = [[c, 23 - rr] for rr, c in legal]
        if sorted(map(list, tw.legal_moves())) != sorted(mapped):
            fails.append([r["id"], "twin legal moves != mapped legal moves"])
        fx, tw_t = s.to_tensor(), tw.to_tensor()
        a_mlx, rows, cols = _canon_mlx(fx, legal)
        b_mlx, _, _ = _canon_mlx(tw_t, mapped)
        if a_mlx.astype("<f4").tobytes() != b_mlx.astype("<f4").tobytes():
            fails.append([r["id"], "MLX canonical inputs differ"])
        if [[int(x), int(y)] for x, y in zip(rows, cols)] != mapped:
            fails.append([r["id"], "MLX move coordinates != (c, 23 - r)"])
        a_t, tr, tc = _canon_torch(fx, True, legal)
        b_t, _, _ = _canon_torch(tw_t, False, mapped)
        if a_t.astype("<f4").tobytes() != b_t.astype("<f4").tobytes():
            fails.append([r["id"], "ONNX-port canonical inputs differ"])
        if a_t.astype("<f4").tobytes() != a_mlx.astype("<f4").tobytes():
            fails.append([r["id"], "MLX and ONNX-port canonicalisers differ"])
        if [[int(x), int(y)] for x, y in zip(tr, tc)] != mapped:
            fails.append([r["id"], "ONNX-port move coordinates != (c, 23 - r)"])
    return {"check": "C4-twin-encoding", "status": "PASS" if not fails else "FAIL", "n": len(recs),
            "black_fixtures": len(black), "failures": fails}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["c1", "c5", "c6", "c2lemma", "c2js", "c3", "c4"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--scratch", default=str(pathlib.Path.home() / "twixt-cache/hard-defence-diag/checks"))
    a = ap.parse_args(argv)
    fx, recs, pairs = load()
    sc = pathlib.Path(a.scratch)
    if a.check == "c1":
        return _write("c1", c1(recs, pairs))
    if a.check == "c5":
        return _write("c5", c5(recs))
    if a.check == "c6":
        return _write("c6", c6(recs, a.workers))
    if a.check == "c2lemma":
        return _write("c2lemma", c2lemma(recs, a.workers))
    if a.check == "c2js":
        return _write("c2js", c2js(recs, a.workers, sc))
    if a.check == "c3":
        return _write("c3", c3(pairs))
    if a.check == "c4":
        return _write("c4", c4(recs, sc))
    return 2


if __name__ == "__main__":
    sys.exit(main())

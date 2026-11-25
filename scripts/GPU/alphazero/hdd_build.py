"""Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): the
model-free generation-and-labelling stage, its selection, and the freshness keys.

    PYTHONPATH=. .venv/bin/python -m scripts.GPU.alphazero.hdd_build generate --workers 16

Writes, create-only, to docs/superpowers/evidence/hard-defence-diag-build/:
  record.json         status, stop reason, timings, prefix length, pool and fill counts, sha256s
  fixtures.json       the selected fixtures and pairs (moves, pegs, links, class, A, L), with their strata
  certificates.json.gz  every selected item's certificate table
and the full per-game pool, gzip JSONL, to the scratch path given by --pool (not committed; its sha256 is
recorded). Wall cap 8 h (card §3.4, revision 2: never raised); 200,000 games at most; no automatic retry.

Model-free: no network, no teacher, no Hard.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from multiprocessing import Pool
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import hdd_generate as G
from . import hdd_solver as SV
from .hdd_board import Board, N

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD = "docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md"
OUT_REL = "docs/superpowers/evidence/hard-defence-diag-build"
WALL_CAP_S = 8 * 3600
MAX_GAMES = 200_000
QUOTA = {"L1": 32, "L2": 32, "L3": 32}
PAIR_QUOTA = 32
FLOOR = 12
BANDS = ((21, 39), (40, 59), (60, 560))

#: the four goal-preserving symmetries (each colour keeps its own goal edges)
SYMS = (lambda r, c: (r, c), lambda r, c: (r, N - 1 - c), lambda r, c: (N - 1 - r, c),
        lambda r, c: (N - 1 - r, N - 1 - c))


# ---------------------------------------------------------------------- freshness keys (card §3.1)

def position_key(board: Board) -> str:
    """sha256 of the least, over the four goal-preserving symmetries, of (pegs with colours, links, side to move)."""
    pegs = board.pegs_rc()
    links = board.links_rc()
    best = None
    for f in SYMS:
        p = sorted([*f(r, c), col] for r, c, col in pegs)
        ls = sorted(sorted([list(f(a, b)), list(f(c, d))]) for a, b, c, d in links)
        cand = json.dumps([p, ls, board.to_move], separators=(",", ":"))
        best = cand if best is None or cand < best else best
    return hashlib.sha256(best.encode()).hexdigest()


def _prefix_keys(moves: Sequence) -> Iterable[str]:
    b = Board()
    yield position_key(b)
    for m in moves:
        b.place(int(m[0]) * N + int(m[1]))
        yield position_key(b)


def exclusion_keys() -> Tuple[set, Dict[str, int]]:
    """Every prefix position of: the Hard-vs-teacher smoke and match games (their `moves` only -- no outcome field
    is read, #232), the H5 tactics corpus and the tactical corpus (their records' `moves`)."""
    keys: set = set()
    counts: Dict[str, int] = {}
    ev = ROOT / "docs/superpowers/evidence"
    for stage in ("hard-teacher-bench-smoke", "hard-teacher-bench-match"):
        n = 0
        for f in sorted((ev / stage / "games").glob("*.json")):
            moves = json.loads(f.read_text())["moves"]
            keys.update(_prefix_keys(moves))
            n += 1
        counts[stage] = n
    for name, rel in (("h5-tactics-corpus", "t1j-h5-incumbent-tactics-corpus-EXPLORATORY/corpus.json"),
                      ("tactical-corpus", "tactical-candidate-corpus/corpus.json")):
        sel = json.loads((ev / rel).read_text())["selected"]
        for s in sel:
            keys.update(_prefix_keys(s["moves"]))
        counts[name] = len(sel)
    return keys, counts


# ---------------------------------------------------------------------- selection (card §3.4, revision 2)

def band(ply: int) -> Optional[int]:
    for i, (lo, hi) in enumerate(BANDS):
        if lo <= ply <= hi:
            return i
    return None


def a_bin(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4-8"


class Selector:
    """Selection over the in-order game prefix. Freshness and dedup are applied as items arrive."""

    def __init__(self, excluded: set) -> None:
        self.excluded = excluded
        self.seen: set = set()
        self.black: Dict[str, List[Dict[str, Any]]] = {c: [] for c in QUOTA}
        self.red_pool: Dict[Tuple, List[Dict[str, Any]]] = {}
        self.black_pairs: List[Dict[str, Any]] = []
        self.red_pairs: List[Dict[str, Any]] = []
        self.opening = {"black": 0, "red": 0}
        self.rejected = {"stale": 0, "duplicate": 0, "band": 0}

    def _fresh(self, *boards: Board) -> bool:
        keys = [position_key(b) for b in boards]
        if any(k in self.excluded for k in keys):
            self.rejected["stale"] += 1
            return False
        if any(k in self.seen for k in keys) or len(set(keys)) < len(keys):
            self.rejected["duplicate"] += 1
            return False
        self.seen.update(keys)
        return True

    def add_game(self, g: Dict[str, Any]) -> None:
        col = g["colour"]
        accepted = set()
        for cls in G.CLASSES:
            f = g["fixtures"].get(cls)
            if f is None:
                continue
            if f.get("opening_band"):
                self.opening[col] += 1
                continue
            if band(f["ply"]) is None:
                self.rejected["band"] += 1
                continue
            if not self._fresh(Board.from_moves(f["moves"])):
                continue
            accepted.add(cls)
            item = dict(f, colour=col, game=g["game"], id=f"{col}/game {g['game']}/{cls}")
            if col == "black":
                if len(self.black[cls]) < QUOTA[cls]:
                    self.black[cls].append(item)
            else:
                self.red_pool.setdefault((cls, band(f["ply"]), a_bin(len(f["A"]))), []).append(item)
        for cls, pr in sorted(g["pairs"].items()):
            pairs = self.black_pairs if col == "black" else self.red_pairs
            if len(pairs) >= PAIR_QUOTA:
                continue
            if cls not in accepted:              # P itself was stale, a duplicate or out of band
                continue
            base = g["fixtures"][cls]
            if not self._fresh(Board.from_moves(pr["moves"])):
                continue
            pairs.append({"id": f"{col}/game {g['game']}/{cls}/pair", "colour": col, "game": g["game"],
                          "P": dict(base, id=f"{col}/game {g['game']}/{cls}"),
                          "P2": dict(pr["fixture"], id=f"{col}/game {g['game']}/{cls}/edited"),
                          "edit": pr["edit"], "edits_labelled": pr["edits_labelled"], "replay": "LEGAL"})

    def red_matched(self) -> Tuple[List[Dict[str, Any]], List[str]]:
        used: Dict[Tuple, int] = {}
        out, short = [], []
        for cls in G.CLASSES:
            for f in self.black[cls]:
                cellk = (cls, band(f["ply"]), a_bin(len(f["A"])))
                pool = self.red_pool.get(cellk, [])
                i = used.get(cellk, 0)
                if i < len(pool):
                    out.append(dict(pool[i], matched_to=f["id"]))
                    used[cellk] = i + 1
                else:
                    short.append(f["id"])
        return out, short

    def complete(self) -> bool:
        if any(len(self.black[c]) < QUOTA[c] for c in QUOTA):
            return False
        if len(self.black_pairs) < PAIR_QUOTA or len(self.red_pairs) < PAIR_QUOTA:
            return False
        return not self.red_matched()[1]

    def strata(self) -> Dict[str, Any]:
        red, short = self.red_matched()
        out: Dict[str, Any] = {}
        for cls in G.CLASSES:
            nb = len(self.black[cls])
            nr = sum(1 for f in red if f["class"] == cls)
            out[f"{cls} ply>=20"] = {"black": nb, "red": nr,
                                     "black_filled": nb >= FLOOR, "red_filled": nr >= FLOOR}
        out["L3 opening band (ply<=19)"] = {"black": self.opening["black"], "red": self.opening["red"],
                                           "black_filled": False, "red_filled": False,
                                           "note": "UNFILLED by construction (card revision 2 item 5)"}
        out["distant pairs (LEGAL)"] = {"black": len(self.black_pairs), "red": len(self.red_pairs),
                                        "black_filled": len(self.black_pairs) >= FLOOR,
                                        "red_filled": len(self.red_pairs) >= FLOOR}
        out["red_match_shortfall"] = len(short)
        return out


# ---------------------------------------------------------------------- the run

def _job(args):
    colour, i, deadline = args
    return G.process_game(colour, i, deadline=deadline)


def _sha_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _strip_certs(f: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in f.items() if k not in ("cert_roots", "cert_nodes")}


def generate(workers: int, pool_path: pathlib.Path, out_rel: str = OUT_REL, wall_cap_s: float = WALL_CAP_S,
             max_games: int = MAX_GAMES, start_index: int = 0) -> int:
    out = ROOT / out_rel
    if out.exists() or pool_path.exists():
        print(f"REFUSED: {out} or {pool_path} exists (create-only)", file=sys.stderr)
        return 2
    t0 = time.monotonic()
    deadline = t0 + wall_cap_s
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    head = _git_head()
    excluded, ex_counts = exclusion_keys()
    sel = Selector(excluded)
    out.mkdir(parents=True)
    pool_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(c, i, deadline) for i in range(start_index, start_index + max_games // 2) for c in ("black", "red")]
    scan_totals: Dict[str, int] = {}
    fixtures_pool = {"black": {c: 0 for c in G.CLASSES}, "red": {c: 0 for c in G.CLASSES}}
    pairs_pool = {"black": 0, "red": 0}
    n_done, stop, gsec = 0, "MAX_GAMES", 0.0
    with gzip.open(pool_path, "wt") as pool_f, Pool(workers) as pool:
        it = pool.imap(_job, tasks, chunksize=1)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop = "WALL_CAP"
                break
            try:
                g = it.next(timeout=min(remaining, 60.0))
            except StopIteration:
                stop = "MAX_GAMES"
                break
            except Exception as e:            # multiprocessing.TimeoutError: re-check the deadline
                if type(e).__name__ == "TimeoutError":
                    continue
                raise
            if g.get("truncated"):               # its pair search met the wall deadline: the prefix ends before it
                stop = "WALL_CAP"
                break
            pool_f.write(json.dumps(g, separators=(",", ":")) + "\n")
            n_done += 1
            gsec += g["seconds"]
            for k, v in g["scan"]["classes"].items():
                scan_totals[k] = scan_totals.get(k, 0) + v
            for c in g["fixtures"]:
                fixtures_pool[g["colour"]][c] += 1
            pairs_pool[g["colour"]] += len(g["pairs"])
            sel.add_game(g)
            if n_done % 200 == 0:
                print(json.dumps({"games": n_done, "elapsed_s": round(time.monotonic() - t0),
                                  "strata": sel.strata()}), flush=True)
            if sel.complete():
                stop = "QUOTAS_MET"
                break
        pool.terminate()
    elapsed = time.monotonic() - t0
    red, short = sel.red_matched()
    items = []
    for cls in G.CLASSES:
        items += [dict(f, stratum=f"{cls} ply>=20") for f in sel.black[cls]]
    items += [dict(f, stratum=f"{f['class']} ply>=20") for f in red]
    certs = {f["id"]: {"cert_roots": f["cert_roots"], "cert_nodes": f["cert_nodes"]} for f in items}
    pairs = sel.black_pairs + sel.red_pairs
    for pr in pairs:
        for m in ("P", "P2"):
            certs[pr[m]["id"]] = {"cert_roots": pr[m]["cert_roots"], "cert_nodes": pr[m]["cert_nodes"]}
    fixtures = {"card": CARD, "items": [_strip_certs(f) for f in items],
                "pairs": [dict(pr, P=_strip_certs(pr["P"]), P2=_strip_certs(pr["P2"])) for pr in pairs]}
    (out / "fixtures.json").write_text(json.dumps(fixtures, indent=1, sort_keys=True) + "\n")
    with gzip.GzipFile(out / "certificates.json.gz", "wb", mtime=0) as gz:
        gz.write((json.dumps(certs, sort_keys=True, separators=(",", ":")) + "\n").encode())
    record = {
        "card": CARD, "card_sha256": _sha_file(ROOT / CARD), "code_head": head, "started_utc": started_utc,
        "status": "COMPLETED", "stop": stop, "elapsed_s": round(elapsed, 1), "wall_cap_s": wall_cap_s,
        "games_in_prefix": n_done, "game_seconds_sum": round(gsec, 1), "workers": workers,
        "exclusions": {"sources": ex_counts, "keys": len(excluded)},
        "scan_classes": scan_totals, "pool_fixtures": fixtures_pool, "pool_pairs": pairs_pool,
        "selection_rejected": sel.rejected, "strata": sel.strata(), "red_match_shortfall_ids": short,
        "fixtures_sha256": _sha_file(out / "fixtures.json"),
        "certificates_sha256": _sha_file(out / "certificates.json.gz"),
        "pool_path": str(pool_path), "pool_sha256": _sha_file(pool_path),
        "parameters": {"namespace": G.NS, "epsilon": G.EPSILON, "temperature": G.TEMPERATURE,
                       "game_ply_cap": G.GAME_PLY_CAP, "node_cap": SV.NODE_CAP, "horizons": SV.HORIZON,
                       "max_A": SV.MAX_A, "max_ply": SV.MAX_PLY, "bands": BANDS, "quota": QUOTA,
                       "pair_quota": PAIR_QUOTA, "floor": FLOOR, "pair_min_dist": G.PAIR_MIN_DIST,
                       "pair_near": G.PAIR_NEAR, "pair_edit_budget": G.PAIR_EDIT_BUDGET},
    }
    (out / "record.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"stop": stop, "games": n_done, "elapsed_s": round(elapsed), "strata": sel.strata()}))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--workers", type=int, default=16)
    g.add_argument("--pool", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        return generate(a.workers, pathlib.Path(a.pool))
    return 2


if __name__ == "__main__":
    sys.exit(main())

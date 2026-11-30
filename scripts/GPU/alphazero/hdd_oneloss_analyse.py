"""Hard one-move-loss check (card docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md, revision 0, §2-§4,
§6): the ANALYSER of the live run.

    PYTHONPATH=. .venv/bin/python -B scripts/GPU/alphazero/hdd_oneloss_analyse.py \\
        docs/superpowers/evidence/hard-oneloss-build docs/superpowers/evidence/hard-oneloss \\
        docs/superpowers/evidence/hard-oneloss-analysis/analysis.json

It refuses unless the run is COMPLETED, its determinism check passed, rows.jsonl matches the record's sha256, the
rows are exactly the 11 regressions and the 160 frozen controls, and every regression reproduced its committed row.

INDEPENDENT RECOMPUTATION. Every row's decision is recomputed here from the row's own search record (its choice,
its round survivors and, where the rule needed them, the root priors the search captured) with the diagnostic's
Python board (hdd_board.Board: exact immediate wins, the product's ply-600 draw), written separately from the
JavaScript check. A row whose recomputed (step, move) differs from the check's is an INDEPENDENT MISMATCH.

Frozen readings (card):
  - regression (§2): a position passes iff the check fired, played the regression table's move with its step, and
    the move is in the fixture's saving set A; the live regression passes iff 11 of 11 do.
  - unwanted change (§3): Q any change; T a change where c is safe; W a change where c wins; U any change.
  - reported: T rows where c loses at once (and the check's changes there), W rows where c is not a win, step counts.
  - time (§4): per row t = the median of its CHECK_REPEATS timing repeats (the first, in-search run is reported
    apart as cold); non-firing median, p95 (nearest rank) and max of t, firing median and max of t, each also as a
    percentage of the row's search seconds; the six REPLACED_R regressions separately. TIME_BAR_MET iff non-firing
    p95 <= 0.020 s and firing max <= 0.500 s.
  - §6: MATCH_PROPOSABLE iff the committed regression (build evidence) and the live regression are both 11 of 11,
    there are no unwanted changes and no independent mismatches, determinism passed and the time bar is met.
    Otherwise NOT_PROPOSABLE, with every reason. No strength claim either way.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.GPU.alphazero.hdd_board import MAX_PLIES, Board, cell, other, rc

N_REGRESSION = 11
CONTROL_COUNTS = {"Q": 48, "T": 64, "W": 24, "U": 24}
NONFIRING_P95_MAX_S = 0.020
FIRING_MAX_S = 0.500
FROM_PLY = 20

#: card §2's table: id -> (c, rule's move, step)
CARD_TABLE = {
    "black/game 34/L1": ("22,8", "18,10", "REPLACED_P"),
    "black/game 95/L1": ("9,23", "15,9", "REPLACED_P"),
    "red/game 123/L1": ("14,22", "14,21", "REPLACED_P"),
    "red/game 137/L1": ("21,21", "19,21", "REPLACED_P"),
    "red/game 33/L1": ("13,9", "17,10", "REPLACED_P"),
    "black/game 71/L1": ("17,23", "7,7", "REPLACED_R"),
    "black/game 75/L1": ("11,10", "13,10", "REPLACED_R"),
    "black/game 93/L1": ("16,18", "15,14", "REPLACED_R"),
    "black/game 101/L1": ("9,7", "7,9", "REPLACED_R"),
    "red/game 26/L1": ("13,10", "12,9", "REPLACED_R"),
    "red/game 99/L1": ("5,15", "11,11", "REPLACED_R"),
}


class Refusal(Exception):
    pass


def _k(m) -> str:
    return m if isinstance(m, str) else f"{m[0]},{m[1]}"


def _cell(k: str) -> int:
    r, c = k.split(",")
    return cell(int(r), int(c))


def _rc_key(x: int) -> str:
    r, c = rc(x)
    return f"{r},{c}"


# ------------------------------------------------------------------------------------- the rule, recomputed here

def loses_in_one(b: Board, m: str) -> bool:
    Y = b.to_move
    b.place(_cell(m))
    try:
        if b.winner() is not None or b.ply >= MAX_PLIES or not b.has_legal(b.to_move):
            return False
        return bool(b.immediate_wins(other(Y)))
    finally:
        b.undo()


def preference_order(rounds: Sequence[Sequence]) -> List[str]:
    out: List[str] = []
    for rd in reversed(rounds):
        for m in rd:
            k = _k(m)
            if k not in out:
                out.append(k)
    return out


def prior_order(keys: Sequence[str], priors: Dict[str, float]) -> List[str]:
    for k in keys:
        if k not in priors:
            raise Refusal(f"no captured prior for {k}")
    return sorted(keys, key=lambda k: (-priors[k], *map(int, k.split(","))))


def rule(b: Board, choice: str, rounds, priors: Optional[Dict[str, float]]) -> Tuple[str, str]:
    """(step, move), card §1, recomputed independently."""
    if b.ply < FROM_PLY:
        return "NOT_HALVING", choice
    own = {_rc_key(x) for x in b.immediate_wins(b.to_move)}
    if choice in own:
        return "WIN_KEPT", choice
    if not loses_in_one(b, choice):
        return "SAFE", choice
    if priors is None:
        raise Refusal("a firing row carries no captured priors")
    p_all = preference_order(rounds)
    P = [k for k in p_all if k != choice]
    legal = [_rc_key(x) for x in b.legal_moves()]
    R = prior_order([k for k in legal if k not in set(p_all)], priors)
    for k in P + R:
        if k in own:
            return "REPLACED_WIN", k
    for k in P:
        if not loses_in_one(b, k):
            return "REPLACED_P", k
    for k in R:
        if not loses_in_one(b, k):
            return "REPLACED_R", k
    return "UNDEFENDABLE", choice


# ------------------------------------------------------------------------------------------------------ helpers

def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def p95(xs: Sequence[float]) -> float:
    s = sorted(xs)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def _stats(ts: Sequence[float], pct: Sequence[float]) -> Dict[str, Any]:
    if not ts:
        return {"n": 0}
    return {"n": len(ts), "median_s": statistics.median(ts), "p95_s": p95(ts), "max_s": max(ts),
            "median_pct_of_search": statistics.median(pct), "max_pct_of_search": max(pct)}


def load(build: pathlib.Path, run: pathlib.Path):
    rec = json.loads((run / "record.json").read_text())
    if rec.get("status") != "COMPLETED":
        raise Refusal(f"the run is {rec.get('status')}, not COMPLETED")
    det = json.loads((run / "determinism.json").read_text())
    if det.get("status") != "PASS":
        raise Refusal("the determinism check did not pass")
    if _sha(run / "rows.jsonl") != rec.get("rows_sha256"):
        raise Refusal("rows.jsonl does not match the record's sha256")
    rows = [json.loads(x) for x in (run / "rows.jsonl").read_text().splitlines() if x.strip()]
    regression = json.loads((build / "regression.json").read_text())
    controls = json.loads((build / "controls.json").read_text())
    want = [x["id"] for x in regression["items"]] + [c["id"] for c in controls["items"]]
    if [r["id"] for r in rows] != want:
        raise Refusal("the rows are not exactly the 11 regressions and the 160 controls, in order")
    if len(regression["items"]) != N_REGRESSION:
        raise Refusal("the regression is not 11 positions")
    for cls, n in CONTROL_COUNTS.items():
        if sum(1 for c in controls["items"] if c["class"] == cls) != n:
            raise Refusal(f"the controls do not hold {n} {cls}")
    if not all(r.get("reproduces") is True for r in rows if r["set"] == "regression"):
        raise Refusal("a regression did not reproduce its committed row")
    return rec, det, rows, regression, controls


def committed_regression(build: pathlib.Path, regression: Dict[str, Any]) -> Dict[str, Any]:
    """The build's model-free regression against the card table, and its committed-decision summary."""
    c = json.loads((build / "committed.json").read_text())
    items = {x["id"]: x for x in regression["items"]}
    ok = set(items) == set(CARD_TABLE) and all(
        (items[i]["c"], items[i]["move"], items[i]["step"]) == CARD_TABLE[i] and items[i]["in_A"] and items[i]["seed_invariant"]
        and items[i]["fired_seeds"] == 8 for i in CARD_TABLE)
    exactly = c["fired_positions"] == N_REGRESSION and c["kept_recorded_move"] == c["kept_total"]
    return {"table_matched": ok, "fired_exactly_the_11": exactly, "decisions": c["decisions"], "steps": c["steps"],
            "pass": ok and exactly}


def analyse(build: pathlib.Path, run: pathlib.Path) -> Dict[str, Any]:
    rec, det, rows, regression, controls = load(build, run)
    ctl = {c["id"]: c for c in controls["items"]}
    reg = {x["id"]: x for x in regression["items"]}
    fixtures = {it["id"]: it for it in json.loads(
        (build.parent / "hard-defence-diag-build" / "fixtures.json").read_text())["items"]}
    mism, unwanted, per = [], [], []
    for r in rows:
        moves = fixtures[r["id"]]["moves"] if r["set"] == "regression" else ctl[r["id"]]["moves"]
        b = Board.from_moves(moves)
        chk = r["check"]
        c = chk["original"]
        if c != _k(r["choice"]):
            mism.append({"id": r["id"], "why": "the check's original is not the search's choice"})
        step, move = rule(b, c, r["rounds"], r.get("priors"))
        if (step, move) != (chk["step"], chk["move"]):
            mism.append({"id": r["id"], "python": [step, move], "check": [chk["step"], chk["move"]]})
        c_wins = _cell(c) in set(b.immediate_wins(b.to_move))
        c_loses = (not c_wins) and loses_in_one(b, c)
        changed = chk["move"] != c
        if changed:
            final_safe = (_cell(chk["move"]) in set(b.immediate_wins(b.to_move))) or not loses_in_one(b, chk["move"])
            if not final_safe:
                mism.append({"id": r["id"], "why": "a changed move is not safe"})
        if r["set"] == "control":
            cls = r["class"]
            bad = (cls in ("Q", "U") and changed) or (cls == "T" and changed and not c_loses) or (cls == "W" and changed and c_wins)
            if bad:
                unwanted.append({"id": r["id"], "class": cls, "c": c, "move": chk["move"], "step": chk["step"]})
        reps = r["check_seconds"][1:]
        t = statistics.median(reps)
        per.append({"id": r["id"], "set": r["set"], "class": r["class"], "step": chk["step"], "fired": changed,
                    "c_wins": c_wins, "c_loses": c_loses, "t_s": t, "cold_s": r["check_seconds"][0],
                    "search_s": r["search_seconds"], "pct": 100.0 * t / r["search_seconds"], "scanned": chk["scanned"]})

    live = []
    for r in rows:
        if r["set"] != "regression":
            continue
        e = reg[r["id"]]
        ok = r["check"]["fired"] and r["check"]["move"] == e["move"] and r["check"]["step"] == e["step"] and r["check"]["move"] in e["A"]
        live.append({"id": r["id"], "c": r["check"]["original"], "move": r["check"]["move"], "step": r["check"]["step"],
                     "table_move": e["move"], "table_step": e["step"], "pass": ok, "scanned": r["check"]["scanned"]})
    live_pass = sum(x["pass"] for x in live)

    def by(cls: str, key: str) -> int:
        return sum(1 for p in per if p["set"] == "control" and p["class"] == cls and p[key])

    steps: Dict[str, Dict[str, int]] = {}
    for p in per:
        k = p["class"] if p["set"] == "control" else "REGRESSION"
        steps.setdefault(k, {})
        steps[k][p["step"]] = steps[k].get(p["step"], 0) + 1
    nf = [p for p in per if not p["fired"]]
    fi = [p for p in per if p["fired"]]
    rr = [p for p in per if p["set"] == "regression" and p["step"] == "REPLACED_R"]
    timing = {
        "per_row": "t = median of the timing repeats",
        "non_firing": _stats([p["t_s"] for p in nf], [p["pct"] for p in nf]),
        "firing": _stats([p["t_s"] for p in fi], [p["pct"] for p in fi]),
        "replaced_r_regressions": [{"id": p["id"], "t_s": p["t_s"], "scanned": p["scanned"], "pct": p["pct"]} for p in rr],
        "search_seconds_median": statistics.median([p["search_s"] for p in per]),
        "cold_first_run_max_s": max(p["cold_s"] for p in per),
        "bar": {"non_firing_p95_max_s": NONFIRING_P95_MAX_S, "firing_max_s": FIRING_MAX_S},
    }
    bar = bool(nf) and bool(fi) and timing["non_firing"]["p95_s"] <= NONFIRING_P95_MAX_S and timing["firing"]["max_s"] <= FIRING_MAX_S
    timing["verdict"] = "TIME_BAR_MET" if bar else "TIME_BAR_MISSED"
    committed = committed_regression(build, regression)
    reasons = []
    if not committed["pass"]:
        reasons.append("the committed (model-free) regression is not 11 of 11 against the card table")
    if live_pass != N_REGRESSION:
        reasons.append(f"the live regression passed {live_pass} of {N_REGRESSION}")
    if unwanted:
        reasons.append(f"{len(unwanted)} unwanted change(s) on the controls")
    if mism:
        reasons.append(f"{len(mism)} independent mismatch(es)")
    if not bar:
        reasons.append("the time bar was missed")
    return {
        "schema": "hard-oneloss-analysis/1",
        "card": "docs/superpowers/2026-11-30-hard-one-move-loss-check-card.md (revision 0)",
        "run": {"head": rec.get("head"), "rows_sha256": rec.get("rows_sha256"), "determinism": det["status"]},
        "regression": {"committed": committed, "live": live, "live_pass": live_pass},
        "controls": {
            "unwanted_changes": unwanted,
            "T_c_loses_at_once": by("T", "c_loses"), "T_changed": by("T", "fired"),
            "W_c_not_a_win": sum(1 for p in per if p["set"] == "control" and p["class"] == "W" and not p["c_wins"]),
            "steps": steps,
        },
        "independent_mismatches": mism,
        "timing": timing,
        "section6": {"verdict": "MATCH_PROPOSABLE" if not reasons else "NOT_PROPOSABLE", "reasons": reasons,
                     "note": "a match still needs its own card and approval; no strength claim"},
        "rows": per,
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print("usage: hdd_oneloss_analyse.py <build_dir> <run_dir> <out.json>", file=sys.stderr)
        return 2
    try:
        out = analyse(pathlib.Path(argv[0]), pathlib.Path(argv[1]))
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    p = pathlib.Path(argv[2])
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x") as fh:
        fh.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": out["section6"]["verdict"], "reasons": out["section6"]["reasons"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

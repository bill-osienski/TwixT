"""Hard defence D2 trace, the §5 ANALYSER (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1).

It reads the committed selection, the fixtures (for each position's acceptable set A) and a COMPLETED run directory
(rows.jsonl, record.json, determinism.json) and writes analysis.json. It refuses unless the run is COMPLETED, the
determinism check passed, every (position, budget, seed) row is present once, every T200 row reproduced its committed
row and every tracer self-check passed.

- §5.1 trace classes at 200, in order: K RANKING (q_d >= q_b); T0 REFUTATION NOT VISITED (V = 0); T1 VISITED, NO
  CERTIFIED WIN (V >= 1, W false); T2 CERTIFIED WIN REACHED, b STILL AHEAD. A position's share is the mean over its
  seeds; a class's rate is the mean over the 44 positions, with a 95% cluster bootstrap (10,000 resamples, seed
  20261129). DOMINANT iff rate >= 0.50 and lower bound >= 0.30 and no other class reaches 0.50; else MIXED.
- §5.2 budget: R_N (mean per-position hit fraction) with its interval and band; controls broken at N.
- §5.3 OFFLINE re-rank of the whole frozen T200 candidate set at E with the budget-N run's recorded weight at the same
  ranking index (the same position and seed), with the shipped tie rule; the open weight ranges where d survives that
  decision; the candidates d passes or falls behind. Never a cause, never what the budget-N run did.
- §5.4 for each recovery (ELIM hit at N) and each broken control (miss at N): earlier survivors, values, weight,
  certificate trace and the chosen defence, side by side, against T200's reference pair (x, y) at ranking index i
  (ELIM: x = d, y = b, i = E; control: x = the chosen acceptable reply, y = the runner-up, i = the final ranking).
  A T200 move that did not reach ranking i at N is ABSENT, and nothing is compared for it. A SUBSTITUTE (a different
  move in the same role at N) is reported in its own block, never as a change in the original move.

    PYTHONPATH=. .venv/bin/python -B scripts/GPU/alphazero/hdd_d2trace_analyse.py \\
        docs/superpowers/evidence/hard-defence-d2trace-build/selection.json \\
        docs/superpowers/evidence/hard-defence-diag-build/fixtures.json \\
        docs/superpowers/evidence/hard-defence-d2trace \\
        docs/superpowers/evidence/hard-defence-d2trace-analysis/analysis.json
"""
import hashlib
import json
import math
import pathlib
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

BUDGETS = (200, 800, 3200)
HIGHER = (800, 3200)
SEEDS = 8
N_ELIM = 44
N_CONTROLS = 12
RESAMPLES = 10_000
BOOT_SEED = 20261129
CLASSES = ("K", "T0", "T1", "T2")
DOMINANT_RATE = 0.50
DOMINANT_LOWER = 0.30
C_VISIT = 50.0
C_SCALE = 1.0


class Refusal(Exception):
    pass


def _k(m) -> str:
    return m if isinstance(m, str) else f"{m[0]},{m[1]}"


def _rc(k: str) -> Tuple[int, int]:
    r, c = k.split(",")
    return int(r), int(c)


# ------------------------------------------------------------------------------------------------------ statistics
def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng([BOOT_SEED, int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)])


def boot_mean(v: Sequence[float], name: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return None, None, None
    idx = _rng(name).integers(0, len(v), (RESAMPLES, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dominance(rates: Dict[str, Tuple[float, float, float]]) -> str:
    at_half = [c for c in CLASSES if rates[c][0] is not None and rates[c][0] >= DOMINANT_RATE]
    if len(at_half) != 1:
        return "MIXED"
    c = at_half[0]
    return c if rates[c][1] >= DOMINANT_LOWER else "MIXED"


def budget_band(r: Tuple[float, float, float]) -> str:
    m, lo, hi = r
    if m >= 0.50 and lo >= 0.30:
        return "BUDGET-SENSITIVE"
    if m <= 0.20 and hi <= 0.35:
        return "BUDGET-INSENSITIVE"
    return "PARTIAL"


# ---------------------------------------------------------------------------------------------- per-row structure
def entered(row: Dict[str, Any]) -> List[List[str]]:
    return [[_k(m) for m in rd] for rd in row["rounds"]]


def hit(row: Dict[str, Any], A: set) -> bool:
    return _k(row["choice"]) in A


def elim_index(row: Dict[str, Any], A: set) -> Optional[int]:
    """The ranking index at which the last acceptable reply was eliminated; None for a hit; -1 for CUT."""
    if hit(row, A):
        return None
    rounds = entered(row)
    have = [i for i, rd in enumerate(rounds) if set(rd) & A]
    return max(have) if have else -1


def stage_label(row: Dict[str, Any], A: set) -> Optional[str]:
    e = elim_index(row, A)
    if e is None:
        return None
    if e == -1:
        return "CUT"
    return "ELIM-final" if e == len(row["rounds"]) - 1 else f"ELIM-{e + 2}"


def ranking(row: Dict[str, Any], i: int) -> Dict[str, Any]:
    r = row["rankings"][i]
    if r["index"] != i:
        raise Refusal(f"{row['id']} seed {row['seed']} at {row['budget']}: ranking {i} is out of order")
    return r


def decisive(row: Dict[str, Any], A: set) -> Tuple[int, Dict[str, Any], Dict[str, Any]]:
    """(E, d, b): d the best-scored acceptable reply eliminated at E; b the lowest-scored kept survivor."""
    e = elim_index(row, A)
    if e is None or e < 0:
        raise Refusal(f"{row['id']} seed {row['seed']} at {row['budget']}: not an ELIM row")
    entries = ranking(row, e)["survivors"]
    acc = [x for x in entries if x["move"] in A]
    kept = [x for x in entries if x["kept"]]
    if not acc or not kept or any(x["kept"] for x in acc):
        raise Refusal(f"{row['id']} seed {row['seed']}: ranking {e} is not a decisive elimination")
    return e, acc[0], kept[-1]


def classify(d: Dict[str, Any], b: Dict[str, Any]) -> str:
    if d["q"] >= b["q"]:
        return "K"
    c = b.get("cert")
    if c is None:
        raise Refusal(f"the beating move {b['move']} has no certificate trace")
    if c["V"] == 0:
        return "T0"
    return "T2" if c["W"] else "T1"


# ------------------------------------------------------------------------------------- §5.3 offline re-rank
def rank_at(entries: Sequence[Dict[str, Any]], w: float) -> List[str]:
    """The shipped rank order of the frozen entries at value weight w (L as recorded; W = w * C_SCALE * (q + 1) / 2)."""
    scored = [(x["L"] + (w * C_SCALE * (x["q"] + 1.0)) / 2.0, x["prior"], x["move"]) for x in entries]
    scored.sort(key=lambda t: (-t[0], -t[1], _rc(t[2])))
    return [t[2] for t in scored]


def keep_count(n: int, final: bool) -> int:
    return 1 if final else math.ceil(n / 2)


def survives(entries, w: float, move: str, final: bool) -> bool:
    return move in rank_at(entries, w)[:keep_count(len(entries), final)]


def weight_ranges(entries, move: str, final: bool) -> Dict[str, Any]:
    """The open weight intervals w >= 0 on which `move` survives the decision (the scores are linear in w)."""
    d = next(x for x in entries if x["move"] == move)
    bps = set()
    for x in entries:
        if x["move"] != move and x["q"] != d["q"]:
            w = 2.0 * (d["L"] - x["L"]) / (C_SCALE * (x["q"] - d["q"]))
            if w > 0:
                bps.add(w)
    pts = sorted(bps)
    edges = [0.0] + pts
    ranges: List[List[Optional[float]]] = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        mid = (lo + hi) / 2.0 if hi is not None else lo + 1.0
        if survives(entries, mid, move, final):
            if ranges and ranges[-1][1] == lo:
                ranges[-1][1] = hi
            else:
                ranges.append([lo, hi])
    return {"keeps_on_open_ranges": ranges, "breakpoints": pts}


def offline(row200: Dict[str, Any], rowN: Dict[str, Any], i: int, move: str) -> Dict[str, Any]:
    """OFFLINE: the T200 candidate set at ranking i, re-ranked at the budget-N run's recorded weight at ranking i."""
    r200 = ranking(row200, i)
    entries = r200["survivors"]
    final = r200["final"]
    w200 = r200["weight"]
    kept200 = [x["move"] for x in entries if x["kept"]]
    if rank_at(entries, w200)[:keep_count(len(entries), final)] != kept200:
        raise Refusal(f"{row200['id']} seed {row200['seed']}: the offline ranking does not reproduce T200 at its own weight")
    wN = ranking(rowN, i)["weight"]
    o200, oN = rank_at(entries, w200), rank_at(entries, wN)
    above200 = set(o200[:o200.index(move)])
    aboveN = set(oN[:oN.index(move)])
    return {
        "label": "OFFLINE: T200 evidence at the budget-N weight; not what the budget-N run did; not a cause",
        "ranking_index": i, "weight_200": w200, "weight_N": wN,
        "keeps": survives(entries, wN, move, final),
        "passes": sorted(above200 - aboveN, key=_rc),
        "falls_behind": sorted(aboveN - above200, key=_rc),
        **weight_ranges(entries, move, final),
    }


# ------------------------------------------------------------------------------------- §5.4 what changed
def _entry(row: Dict[str, Any], i: int, move: str) -> Optional[Dict[str, Any]]:
    if i >= len(row["rankings"]):
        return None
    return next((x for x in ranking(row, i)["survivors"] if x["move"] == move), None)


def _cert(x: Optional[Dict[str, Any]]):
    c = (x or {}).get("cert")
    return None if c is None else {k: c[k] for k in ("V", "D", "cert_depth", "W", "win_sims")}


def presence(row: Dict[str, Any], i: int, move: str) -> Dict[str, Any]:
    rounds = entered(row)
    x = _entry(row, i, move)
    if x is None:
        reached = [j for j, rd in enumerate(rounds) if move in rd]
        return {"status": "ABSENT", "last_ranking_reached": max(reached) if reached else None}
    return {"status": "PRESENT", "q": x["q"], "N": x["N"], "rank": x["rank"], "kept": x["kept"], "cert": _cert(x)}


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def substitutes(rowN: Dict[str, Any], i: int, A: set, x_abs: bool, y_abs: bool, x: str, y: str) -> List[Dict[str, Any]]:
    """SUBSTITUTES at budget N's ranking i, in their own block: a different move in the absent move's role."""
    out = []
    entries = ranking(rowN, i)["survivors"]
    if x_abs:
        s = next((e for e in entries if e["move"] in A and e["move"] != x), None)
        out.append({"role": "x (acceptable)", "replaces": x, "move": s and s["move"], "q": s and s["q"], "N": s and s["N"],
                    "kept": s and s["kept"], "cert": _cert(s)})
    if y_abs:
        kept_na = [e for e in entries if e["kept"] and e["move"] not in A and e["move"] != y]
        cut_na = [e for e in entries if not e["kept"] and e["move"] not in A and e["move"] != y]
        s = kept_na[-1] if kept_na else (cut_na[0] if cut_na else None)
        out.append({"role": "y (competitor)", "replaces": y, "move": s and s["move"], "q": s and s["q"], "N": s and s["N"],
                    "kept": s and s["kept"], "cert": _cert(s)})
    for o in out:
        o["label"] = "SUBSTITUTE: a different move from the T200 pair; never a change in the original move"
    return out


def change_record(row200, rowN, A: set, i: int, x: str, y: str, off: Dict[str, Any]) -> Dict[str, Any]:
    r200, rN = entered(row200), entered(rowN)
    differs = [j for j in range(min(i + 1, len(r200), len(rN))) if set(r200[j]) != set(rN[j])]
    px200, py200 = presence(row200, i, x), presence(row200, i, y)
    pxN, pyN = presence(rowN, i, x), presence(rowN, i, y)
    both = pxN["status"] == "PRESENT" and pyN["status"] == "PRESENT"
    values = ({"compared": True, "q_x_minus_q_y_200": px200["q"] - py200["q"], "q_x_minus_q_y_N": pxN["q"] - pyN["q"],
               "sign_changed": _sign(px200["q"] - py200["q"]) != _sign(pxN["q"] - pyN["q"])}
              if both else {"compared": False, "reason": "x or y ABSENT at budget N's ranking i"})
    if pyN["status"] == "PRESENT" and py200["cert"] is not None and pyN["cert"] is not None:
        cert = {"compared": True, "y_200": py200["cert"], "y_N": pyN["cert"], "changed": py200["cert"] != pyN["cert"]}
    else:
        cert = {"compared": False, "reason": "y ABSENT at budget N's ranking i" if pyN["status"] == "ABSENT" else "y has no certificate"}
    chosen = _k(rowN["choice"])
    return {
        "id": row200["id"], "seed": row200["seed"], "budget": rowN["budget"], "ranking_index": i, "x": x, "y": y,
        "earlier_survivors": {"same_sets_through_i": not differs, "first_ranking_differs": differs[0] if differs else None},
        "x_at_N": pxN, "y_at_N": pyN, "values": values, "weight": {"offline_keeps": off["keeps"]},
        "certificate_trace": cert,
        "chosen_at_N": {"move": chosen, "in_A": chosen in A, "is_x": chosen == x},
        "substitutes": substitutes(rowN, i, A, pxN["status"] == "ABSENT", pyN["status"] == "ABSENT", x, y),
    }


def pattern(rec: Dict[str, Any]) -> str:
    v = rec["values"]
    c = rec["certificate_trace"]
    return "|".join([
        "sets-same" if rec["earlier_survivors"]["same_sets_through_i"] else "sets-differ",
        ("values-sign-changed" if v["sign_changed"] else "values-sign-same") if v["compared"] else "values-not-compared",
        "offline-keeps" if rec["weight"]["offline_keeps"] else "offline-not",
        ("cert-changed" if c["changed"] else "cert-same") if c["compared"] else "cert-not-compared",
        "chose-x" if rec["chosen_at_N"]["is_x"] else "chose-other",
    ])


def _summary(v: Sequence[float]) -> Optional[Dict[str, float]]:
    v = list(v)
    return None if not v else {"n": len(v), "median": statistics.median(v), "min": min(v), "max": max(v)}


# ------------------------------------------------------------------------------------------------------- analysis
def load_run(run_dir: pathlib.Path):
    rec = json.loads((run_dir / "record.json").read_text())
    det = json.loads((run_dir / "determinism.json").read_text())
    if rec.get("status") != "COMPLETED":
        raise Refusal(f"the run is {rec.get('status')}, not COMPLETED")
    if det.get("status") != "PASS":
        raise Refusal("the determinism check did not pass")
    text = (run_dir / "rows.jsonl").read_bytes()
    if hashlib.sha256(text).hexdigest() != rec.get("rows_sha256"):
        raise Refusal("rows.jsonl is not the recorded rows")
    rows = [json.loads(line) for line in text.decode().splitlines() if line.strip()]
    return rec, det, rows


def analyse(selection: Dict[str, Any], fixtures: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    recs = {it["id"]: it for it in fixtures["items"]}
    elim = selection["elim"]
    controls = selection["controls"]
    if len(elim) != N_ELIM or len(controls) != N_CONTROLS:
        raise Refusal("the selection is not 44 + 12")
    A = {x["id"]: {_k(a) for a in recs[x["id"]]["A"]} for x in elim + controls}
    by: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    for r in rows:
        k = (r["id"], r["budget"], r["seed"])
        if k in by:
            raise Refusal(f"duplicate row {k}")
        if not r["selfcheck"]["ok"]:
            raise Refusal(f"a tracer self-check failed at {k}")
        if r["budget"] == 200 and r.get("reproduces") is not True:
            raise Refusal(f"{k} did not reproduce its committed row")
        by[k] = r
    want = {(i, b, s) for i in A for b in BUDGETS for s in range(SEEDS)}
    if set(by) != want:
        raise Refusal(f"coverage: {len(want - set(by))} rows missing, {len(set(by) - want)} unexpected")

    # §5.1 trace classes at 200
    meta = {x["id"]: x for x in elim + controls}
    per_row, shares = [], {c: [] for c in CLASSES}
    for x in elim:
        i = x["id"]
        cls = []
        for s in range(SEEDS):
            row = by[(i, 200, s)]
            e, d, b = decisive(row, A[i])
            c = classify(d, b)
            cls.append(c)
            per_row.append({
                "id": i, "seed": s, "class": c, "stage": stage_label(row, A[i]), "loss_class": x["class"], "colour": x["colour"],
                "E": e, "weight": ranking(row, e)["weight"], "d": d["move"], "b": b["move"],
                "N_d": d["N"], "N_b": b["N"], "q_d": d["q"], "q_b": b["q"],
                "dL": b["L"] - d["L"], "dW": b["W"] - d["W"], "margin": b["S"] - d["S"],
                "b_cert": _cert(b), "b_off_cert_win_sims": (b.get("cert") or {}).get("off_cert_win_sims"),
                "d_attacker_best": d.get("attacker_best"), "d_attacker_win_sims": d.get("attacker_win_sims"),
            })
        for c in CLASSES:
            shares[c].append(cls.count(c) / SEEDS)
    rates = {c: boot_mean(shares[c], f"class/{c}") for c in CLASSES}
    by_group: Dict[str, Dict[str, int]] = {}
    for p in per_row:
        for g in (f"stage/{p['stage']}", f"class/{p['loss_class']}", f"colour/{p['colour']}"):
            by_group.setdefault(g, {c: 0 for c in CLASSES})[p["class"]] += 1
    descriptive = {c: {
        "margin": _summary([p["margin"] for p in per_row if p["class"] == c]),
        "dL": _summary([p["dL"] for p in per_row if p["class"] == c]),
        "dW": _summary([p["dW"] for p in per_row if p["class"] == c]),
        "N_at_E": _summary([p["N_d"] for p in per_row if p["class"] == c]),
        "b_cert_D": _summary([p["b_cert"]["D"] for p in per_row if p["class"] == c and p["b_cert"]]),
        "b_cert_depth": _summary([p["b_cert"]["cert_depth"] for p in per_row if p["class"] == c and p["b_cert"]]),
        "b_win_sims": _summary([p["b_cert"]["win_sims"] for p in per_row if p["class"] == c and p["b_cert"]]),
    } for c in CLASSES}

    # §5.2 budget; §5.3 offline; §5.4 what changed
    budget, offline_rows, changes = {}, [], []
    for n in HIGHER:
        rec_frac = [sum(hit(by[(x["id"], n, s)], A[x["id"]]) for s in range(SEEDS)) / SEEDS for x in elim]
        R = boot_mean(rec_frac, f"recovery/{n}")
        broken = [x["id"] for x in controls if any(not hit(by[(x["id"], n, s)], A[x["id"]]) for s in range(SEEDS))]
        stages = {}
        for x in elim + controls:
            for s in range(SEEDS):
                lab = stage_label(by[(x["id"], n, s)], A[x["id"]]) or "HIT"
                stages.setdefault(f"{'elim' if x in elim else 'control'}/{lab}", 0)
                stages[f"{'elim' if x in elim else 'control'}/{lab}"] += 1
        budget[str(n)] = {"R": R, "band": budget_band(R), "controls_broken": len(broken), "broken_ids": broken,
                          "never_proposed": len(broken) >= 2, "stages": stages}
        for p in per_row:
            row200, rowN = by[(p["id"], 200, p["seed"])], by[(p["id"], n, p["seed"])]
            off = offline(row200, rowN, p["E"], p["d"])
            offline_rows.append({"id": p["id"], "seed": p["seed"], "budget": n, "class": p["class"], **off})
            if hit(rowN, A[p["id"]]):
                rec = change_record(row200, rowN, A[p["id"]], p["E"], p["d"], p["b"], off)
                rec["t200_class"] = p["class"]
                changes.append(rec)
        for x in controls:
            for s in range(SEEDS):
                row200, rowN = by[(x["id"], 200, s)], by[(x["id"], n, s)]
                fi = len(row200["rankings"]) - 1
                entries = ranking(row200, fi)["survivors"]
                cx, cy = entries[0]["move"], entries[1]["move"]
                off = offline(row200, rowN, fi, cx)
                offline_rows.append({"id": x["id"], "seed": s, "budget": n, "class": "CONTROL", **off})
                if not hit(rowN, A[x["id"]]):
                    rec = change_record(row200, rowN, A[x["id"]], fi, cx, cy, off)
                    rec["t200_class"] = "CONTROL"
                    changes.append(rec)
    off_summary = {}
    for n in HIGHER:
        for c in CLASSES + ("CONTROL",):
            rs = [o for o in offline_rows if o["budget"] == n and o["class"] == c]
            off_summary[f"{n}/{c}"] = {"rows": len(rs), "keeps": sum(o["keeps"] for o in rs)}
    patterns: Dict[str, int] = {}
    for rec in changes:
        k = f"{rec['budget']}/{rec['t200_class']}/{pattern(rec)}"
        patterns[k] = patterns.get(k, 0) + 1

    dom = dominance(rates)
    return {
        "schema": "hard-defence-d2trace-analysis/1",
        "card": "docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md (revision 1)",
        "trace_classes_200": {
            "rates": {c: list(rates[c]) for c in CLASSES}, "result": dom,
            "note": "trace findings; no value-head conclusion (card §4.3, §5.1, §6)",
            "by_group": by_group, "descriptive": descriptive, "rows": per_row,
        },
        "budget": budget,
        "offline_reweight": {"label": "OFFLINE (card §5.3): never what a higher budget did, never a cause",
                             "summary": off_summary, "rows": offline_rows},
        "what_changed": {"label": "card §5.4: components side by side; no recovery attributed to one; ABSENT moves "
                                  "are not compared; SUBSTITUTES are reported separately",
                         "patterns": patterns, "records": changes},
        "answers": {"Q-K/Q-T": dom, "Q-B": {n: budget[str(n)]["band"] for n in HIGHER},
                    "colour": "reported, not decided"},
    }


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        print("usage: hdd_d2trace_analyse.py selection.json fixtures.json run_dir out.json", file=sys.stderr)
        return 2
    sel_p, fx_p, run_p, out_p = (pathlib.Path(a) for a in argv)
    if out_p.exists():
        print(f"REFUSED: {out_p} exists", file=sys.stderr)
        return 4
    try:
        _, _, rows = load_run(run_p)
        res = analyse(json.loads(sel_p.read_text()), json.loads(fx_p.read_text()), rows)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "x") as f:
        f.write(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

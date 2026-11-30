"""Hard context-sensitivity probe (card docs/superpowers/2026-11-30-hard-context-sensitivity-probe-card.md, revision 1,
§4-§5): the frozen analyser. Pure: items, lockstep, Hard's and the teacher's unit scores in; validity, counts, bounds,
verdict and descriptive tables out. Committed before any model is loaded; never changed after a score exists.

Per network and position, g = logit(A) - logit(B) (raw, single orientation); per item, delta = g(P2) - g(P1).
  material shift   |delta| >= log 2
  reversal         g(P1), g(P2) of opposite signs with |g(P1)| >= 0.2 and |g(P2)| >= 0.2
VOID (no verdict): a control failed the lockstep, more than 4 distant items dropped there, a missing or non-finite
unit, an unchanged control with |delta| > 1e-6 for either network, fewer than 14 of 16 local controls with Hard's
|delta| > 1e-3, or any admitted distant item with Hard's |delta| > 1e-3.
Verdict on the N admitted distant items (one-sided 95% Clopper-Pearson):
  CONTEXT_SIGNAL   lower(S/N) >= 0.10 and lower(R/N) >= 0.02
  SMALL            upper(S/N) < 0.10
  UNRESOLVED       otherwise
Mirror-averaged readouts and top-1 counts are descriptive only.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SHIFT = math.log(2)
TIE = 0.2
SIGNAL_SHIFT_LOWER = 0.10
SIGNAL_REVERSAL_LOWER = 0.02
SMALL_SHIFT_UPPER = 0.10
HARD_PREMISE_TOL = 1e-3
UNCHANGED_TOL = 1e-6
LOCAL_MOVE_TOL = 1e-3
LOCAL_MIN_MOVED = 14
MAX_DISTANT_DROPS = 4
ALPHA = 0.05
NETWORKS = ("hard", "teacher")


# ---------------------------------------------------------------------- exact binomial, one-sided Clopper-Pearson

def _pmf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0 if k == 0 else 0.0
    if p >= 1:
        return 1.0 if k == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


def _cdf(k: int, n: int, p: float) -> float:
    return sum(_pmf(i, n, p) for i in range(0, min(k, n) + 1)) if k >= 0 else 0.0


def _bisect(pred) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if pred(mid):
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def cp_lower(k: int, n: int, alpha: float = ALPHA) -> float:
    """Smallest p with P(X >= k | p) >= alpha."""
    return 0.0 if k == 0 else _bisect(lambda q: 1.0 - _cdf(k - 1, n, q) >= alpha)


def cp_upper(k: int, n: int, alpha: float = ALPHA) -> float:
    """Largest p with P(X <= k | p) >= alpha."""
    return 1.0 if k == n else _bisect(lambda q: _cdf(k, n, q) < alpha)


def verdict(S: int, R: int, n: int) -> Dict[str, Any]:
    ls, lr, us = cp_lower(S, n), cp_lower(R, n), cp_upper(S, n)
    if ls >= SIGNAL_SHIFT_LOWER and lr >= SIGNAL_REVERSAL_LOWER:
        v = "CONTEXT_SIGNAL"
    elif us < SMALL_SHIFT_UPPER:
        v = "SMALL"
    else:
        v = "UNRESOLVED"
    return {"verdict": v, "N": n, "S": S, "R": R, "lower_S": ls, "upper_S": us, "lower_R": lr}


# ---------------------------------------------------------------------- per item

def gaps(units: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    out = {}
    for u in units:
        k = (u["id"], u["pos"])
        if k in out:
            raise ValueError(f"duplicate unit {k}")
        out[k] = u
    return out


def is_shift(d: float) -> bool:
    return abs(d) >= SHIFT


def is_reversal(g1: float, g2: float) -> bool:
    return g1 * g2 < 0 and abs(g1) >= TIE and abs(g2) >= TIE


def _finite(*xs: Any) -> bool:
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def _quantiles(xs: Sequence[float]) -> Optional[Dict[str, float]]:
    if not xs:
        return None
    s = sorted(xs)
    q = lambda f: s[min(len(s) - 1, int(math.floor(f * (len(s) - 1) + 0.5)))]
    return {"min": s[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75), "q90": q(0.9), "max": s[-1], "n": len(s)}


def _ply_third(t: int) -> str:
    return "20-53" if t < 54 else "54-87" if t < 88 else "88-120"


def analyse(items: Sequence[Mapping[str, Any]], lockstep: Mapping[str, Mapping[str, Any]],
            hard: Mapping[str, Any], teacher: Mapping[str, Any]) -> Dict[str, Any]:
    void: List[str] = []
    by_stream: Dict[str, List[Mapping[str, Any]]] = {"distant": [], "same": [], "local": []}
    for it in items:
        by_stream[it["stream"]].append(it)
    failed_controls = [it["id"] for it in items if it["stream"] != "distant" and not lockstep[it["id"]]["ok"]]
    dropped = [it["id"] for it in by_stream["distant"] if not lockstep[it["id"]]["ok"]]
    if failed_controls:
        void.append(f"control(s) failed the lockstep: {failed_controls}")
    if len(dropped) > MAX_DISTANT_DROPS:
        void.append(f"{len(dropped)} distant items dropped at lockstep (> {MAX_DISTANT_DROPS})")
    U = {net: gaps(src["units"]) for net, src in (("hard", hard), ("teacher", teacher))}
    admitted = [it for it in items if lockstep[it["id"]]["ok"]]
    per: Dict[str, Dict[str, Any]] = {}
    for it in admitted:
        row: Dict[str, Any] = {"stream": it["stream"], "colour": it["colour"], "ply": it["ply"]}
        for net in NETWORKS:
            u1, u2 = U[net].get((it["id"], "P1")), U[net].get((it["id"], "P2"))
            if u1 is None or u2 is None:
                void.append(f"{net}: missing unit for {it['id']}")
                continue
            if not _finite(u1["rawA"], u1["rawB"], u2["rawA"], u2["rawB"]):
                void.append(f"{net}: non-finite logit for {it['id']}")
                continue
            g1, g2 = u1["rawA"] - u1["rawB"], u2["rawA"] - u2["rawB"]
            row[net] = {"g1": g1, "g2": g2, "delta": g2 - g1}
            if _finite(u1["pmA"], u1["pmB"], u2["pmA"], u2["pmB"]) and min(u1["pmA"], u1["pmB"], u2["pmA"],
                                                                            u2["pmB"]) > 0:
                l1, l2 = math.log(u1["pmA"] / u1["pmB"]), math.log(u2["pmA"] / u2["pmB"])
                row[net]["mirror"] = {"lr1": l1, "lr2": l2, "delta": l2 - l1}
            if net == "teacher":
                row[net]["top1"] = [_top_class(u, it) for u in (u1, u2)]
        per[it["id"]] = row
    for net in NETWORKS:
        extra = set(k[0] for k in U[net]) - set(per)
        if extra:
            void.append(f"{net}: units for items that were not admitted: {sorted(extra)[:5]}")
    ok_rows = {i: r for i, r in per.items() if all(n in r for n in NETWORKS)}
    same = [r for r in ok_rows.values() if r["stream"] == "same"]
    local = [r for r in ok_rows.values() if r["stream"] == "local"]
    dist = {i: r for i, r in ok_rows.items() if r["stream"] == "distant"}
    bad_same = [i for i, r in ok_rows.items() if r["stream"] == "same"
                and any(abs(r[n]["delta"]) > UNCHANGED_TOL for n in NETWORKS)]
    if bad_same:
        void.append(f"unchanged control(s) with |delta| > {UNCHANGED_TOL}: {bad_same}")
    moved = sum(abs(r["hard"]["delta"]) > LOCAL_MOVE_TOL for r in local)
    if moved < LOCAL_MIN_MOVED:
        void.append(f"local controls: Hard |delta| > {LOCAL_MOVE_TOL} on {moved} of {len(local)} (< {LOCAL_MIN_MOVED})")
    premise = {i: r["hard"]["delta"] for i, r in dist.items() if abs(r["hard"]["delta"]) > HARD_PREMISE_TOL}
    if premise:
        void.append(f"Hard premise failed on {len(premise)} distant item(s): {sorted(premise)[:10]}")
    validity = {"failed_controls": failed_controls, "dropped_distant": dropped, "unchanged_failures": bad_same,
                "local_moved": moved, "local_n": len(local), "premise_failures": premise,
                "hard_max_abs_delta_distant": max((abs(r["hard"]["delta"]) for r in dist.values()), default=None),
                "same_max_abs_delta": {n: max((abs(r[n]["delta"]) for r in same), default=None) for n in NETWORKS}}
    if void:
        return {"verdict": "VOID", "void": void, "validity": validity}
    counts = {}
    for net in NETWORKS:
        counts[net] = {"S": sum(is_shift(r[net]["delta"]) for r in dist.values()),
                       "R": sum(is_reversal(r[net]["g1"], r[net]["g2"]) for r in dist.values())}
    v = verdict(counts["teacher"]["S"], counts["teacher"]["R"], len(dist))
    return {**v, "validity": validity, "counts": counts, "descriptive": describe(dist, local), "per_item": per}


def _top_class(u: Mapping[str, Any], it: Mapping[str, Any]) -> str:
    t = list(u["top1"])
    return "A" if t == list(it["A"]) else "B" if t == list(it["B"]) else "other"


def describe(dist: Mapping[str, Mapping[str, Any]], local: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Card §5: descriptive only."""
    out: Dict[str, Any] = {}
    for net in NETWORKS:
        d = [abs(r[net]["delta"]) for r in dist.values()]
        groups: Dict[str, List[float]] = {}
        for r in dist.values():
            groups.setdefault(f"colour={r['colour']}", []).append(abs(r[net]["delta"]))
            groups.setdefault(f"ply={_ply_third(r['ply'])}", []).append(abs(r[net]["delta"]))
        mir = [r[net]["mirror"] for r in dist.values() if "mirror" in r[net]]
        out[net] = {
            "abs_delta_distant": _quantiles(d),
            "abs_delta_local": _quantiles([abs(r[net]["delta"]) for r in local]),
            "abs_delta_distant_by_group": {k: _quantiles(v) for k, v in sorted(groups.items())},
            "shifts_by_group": {k: sum(x >= SHIFT for x in v) for k, v in sorted(groups.items())},
            "local_shifts": sum(is_shift(r[net]["delta"]) for r in local),
            "mirror_averaged": {"n": len(mir),
                                "order_flips": sum(is_reversal(m["lr1"], m["lr2"]) for m in mir),
                                "abs_delta_log_ratio": _quantiles([abs(m["delta"]) for m in mir])},
        }
    tops: Dict[str, int] = {"A": 0, "B": 0, "other": 0}
    for r in dist.values():
        for c in r["teacher"]["top1"]:
            tops[c] += 1
    out["teacher_top1_distant_positions"] = tops
    return out

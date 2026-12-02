"""Hard-teacher same-position divergence study: the FROZEN analyser (card revision 2, §5-§7, §9) with the build
clarifications recorded in the ledger (2026-11-30 decision note). Model-free; reads only the committed stage outputs.
Revision 2 (quota amendment 2026-12-01): cells are the study's retained stages (opening, middle) x colour; a position
in an omitted stage (plies 40-59) is refused, never reported; Q2 therefore covers plies 20-39 only.

Definitions (each position: T = the teacher's move; P = argmax of Hard's shipped prior, ties to the lower (row, col);
S = Hard's seed-pair-1 halving choice at ply >= 20):

* Fate of T where S != T at ply >= 20 (§5.2, clarification 2): CUT if T is not among the first ranking's candidates.
  Otherwise, at the LAST ranking T entered (ELIM-r, or FINAL), the recorded candidate set and the recorded values are
  held fixed and the PRIORS ARE EQUALIZED: every candidate's score becomes log(c) + W with W the recorded value term
  (C_VISIT + maxN) * C_SCALE * (q + 1) / 2, so the order is W descending, then the shipped tie-break with equal priors,
  (row, col) ascending. The schedule's kept count is unchanged (1 at FINAL). PRIOR_TERM if T is kept, LOW_Q if not;
  both with T's visits at that ranking. LOW_Q is a search observation, not a value-head finding.
* Opening band (§5.3, clarification 1): per seed pair, T's selection probability p_s(T) is the shipped sampler's
  exact probability (recorded by the driver from sampleByTemperature's own weights). T's class per seed: UNVISITED
  (0 visits), MINOR, LEADER (the unique most-visited move), CO_LEADER (tied most-visited); CO_LEADER is split into
  TIE_T (T is the lowest (row, col) of the tied leaders, so the shipped row/column tie-break would pick it) and
  TIE_OTHER. Each seed contributes d_s = 1 - p_s(T) to its class; the two seeds are averaged. REMOVABLE = LEADER +
  CO_LEADER TIE_T: the disagreement a deterministic most-visited readout with the row/column tie-break would remove.
  READOUT_LED iff the bootstrap lower bound of REMOVABLE / total is >= 0.50.
* Q2 (§6): statuses from the adjudication; K, U and the one-sided Clopper-Pearson rule at 0.02.

Intervals: §5 shares use two-sided 95% (Clopper-Pearson; lower bound = the 2.5% point; Wilson for agreement
descriptives); the bootstrap uses 10,000 resamples of positions, seed 20261130, the 2.5% point. §6.3 uses one-sided
95% as the card states.

    python -B -m scripts.GPU.alphazero.hsp_analyse run --stage-dir <generate> --measure-dir <m> --adjudicate-dir <a> --out <f>
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import hsp_schedule as S

N_BOOT = 10_000
BOOT_SEED = 20261130
MIN_ND = 60
TACTICAL_RATE = 0.02
STAGE_OF = lambda ply: "opening" if ply < 20 else ("middle" if ply < 40 else "late")  # noqa: E731


# ───────────────────────────────────────────── intervals ─────────────────────────────────────────────

def _binom_cdf(x: int, n: int, p: float) -> float:
    if x < 0:
        return 0.0
    if x >= n:
        return 1.0
    return sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(x + 1))


def _bisect(f, lo=0.0, hi=1.0, it=100) -> float:
    for _ in range(it):
        m = (lo + hi) / 2
        if f(m):
            lo = m
        else:
            hi = m
    return lo


def cp_upper(x: int, n: int, alpha: float = 0.05) -> float:
    if n == 0 or x >= n:
        return 1.0
    return _bisect(lambda p: _binom_cdf(x, n, p) > alpha)


def cp_lower(x: int, n: int, alpha: float = 0.05) -> float:
    if x <= 0 or n == 0:
        return 0.0
    return _bisect(lambda p: 1 - _binom_cdf(x - 1, n, p) < alpha)


def cp_two_sided(x: int, n: int) -> Tuple[float, float]:
    return cp_lower(x, n, 0.025), cp_upper(x, n, 0.025)


def wilson(x: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ───────────────────────────────────────────── per-position ─────────────────────────────────────────────

def _k(m: Sequence[int]) -> str:
    return f"{int(m[0])},{int(m[1])}"


def _rc(k: str) -> Tuple[int, int]:
    r, c = k.split(",")
    return int(r), int(c)


def prior_order(m1: Mapping[str, Any]) -> List[str]:
    """Legal moves by shipped prior, descending, ties to the lower (row, col) (halving's candidate order)."""
    pairs = [(_k(m), p) for m, p in zip(m1["legal"], m1["shipped"])]
    return [k for k, _ in sorted(pairs, key=lambda kp: (-kp[1], _rc(kp[0])))]


def fate(T: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    """T's fate in the traced halving search (row = the seed-pair-1 SEARCH row). Assumes S != T."""
    ranks = row["rankings"]
    if T not in {e["move"] for e in ranks[0]["survivors"]}:
        return {"stage": "CUT", "class": "CUT", "m": len(ranks[0]["survivors"])}
    last = max(i for i, r in enumerate(ranks) if T in {e["move"] for e in r["survivors"]})
    r = ranks[last]
    surv = r["survivors"]
    kept_n = 1 if r["final"] else sum(1 for e in surv if e["kept"])
    t_entry = next(e for e in surv if e["move"] == T)
    if t_entry["kept"] and not r["final"]:
        raise ValueError("T kept at its last ranking but absent later")
    order = sorted(surv, key=lambda e: (-e["W"], _rc(e["move"])))   # equal priors: W, then (row, col)
    q_rank = 1 + [e["move"] for e in order].index(T)
    return {"stage": "FINAL" if r["final"] else f"ELIM-{last + 1}", "ranking": last + 1, "final": bool(r["final"]),
            "class": "PRIOR_TERM" if q_rank <= kept_n else "LOW_Q", "q_rank": q_rank, "kept": kept_n,
            "entered": len(surv), "visits": t_entry["N"], "q": t_entry["q"], "prior_rank_at_drop": t_entry["rank"]}


def opening_contrib(T: str, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Per-seed classes and contributions of d_s = 1 - p_s(T), averaged over the seeds (clarification 1)."""
    classes = ("UNVISITED", "MINOR", "LEADER", "CO_LEADER_TIE_T", "CO_LEADER_TIE_OTHER")
    c = {k: 0.0 for k in classes}
    per_seed = []
    qs = []
    for row in rows:
        v = row["visits"]
        nT = v.get(T, 0)
        top = max(v.values())
        leaders = sorted((k for k, n in v.items() if n == top), key=_rc)
        if nT == 0:
            cls = "UNVISITED"
        elif nT < top:
            cls = "MINOR"
        elif len(leaders) == 1:
            cls = "LEADER"
        else:
            cls = "CO_LEADER_TIE_T" if leaders[0] == T else "CO_LEADER_TIE_OTHER"
        p = float(row["readout_p"][T])
        qs.append(p)
        c[cls] += (1.0 - p) / len(rows)
        per_seed.append({"seed": row["seed"], "class": cls, "p_T": p, "visits_T": nT, "leaders": len(leaders)})
    return {"contrib": c, "q_T": sum(qs) / len(qs), "per_seed": per_seed,
            "modal_T": all(s["class"] in ("LEADER", "CO_LEADER_TIE_T") for s in per_seed)}


def verdict(t: str, s: str) -> str:
    """Position verdict from T's and S's statuses (card §6.2)."""
    unref = ("UNREFUTED_F12", "PROVEN_WIN")
    if t in ("CAPPED", "UNVERIFIED", "DISPUTED") or s in ("CAPPED", "UNVERIFIED", "DISPUTED"):
        return "UNKNOWN"
    if s == "REFUTED_F12" and t in unref:
        return "HARD_REFUTED_TEACHER_UNREFUTED_F12"
    if t == "REFUTED_F12" and s in unref:
        return "TEACHER_REFUTED_HARD_UNREFUTED_F12"
    if t == s == "REFUTED_F12":
        return "BOTH_REFUTED_F12"
    return "BOTH_UNREFUTED_F12"


def possible_positive(t: str, s: str) -> bool:
    """An UNKNOWN position that could be a positive: S not confirmed unrefuted, T not confirmed refuted."""
    return s not in ("UNREFUTED_F12", "PROVEN_WIN") and t != "REFUTED_F12"


def tactical_rule(K: int, U: int, N: int, disputed: int) -> Dict[str, Any]:
    if disputed >= 3:
        return {"verdict": "VOID", "reason": f"{disputed} DISPUTED positions"}
    lo, up = cp_lower(K, N), cp_upper(K + U, N)
    v = "TACTICAL_ROUTE" if lo >= TACTICAL_RATE else ("NO_TACTICAL_ROUTE" if up < TACTICAL_RATE else "UNRESOLVED")
    return {"verdict": v, "K": K, "U": U, "N": N, "lower95_K": lo, "upper95_K_plus_U": up}


def share_rule(counts: Mapping[str, int], n: int) -> Dict[str, Any]:
    out = {k: {"n": v, "share": v / n if n else None, "ci95": cp_two_sided(v, n)} for k, v in counts.items()}
    if n < MIN_ND:
        return {"verdict": "UNDERPOWERED", "n_d": n, "classes": out}
    led = {"PRIOR_TERM": "PRIOR_TERM_LED", "LOW_Q": "LOW_Q_LED", "CUT": "CUT_LED"}
    for k, name in led.items():
        if out.get(k, {}).get("ci95", (0, 0))[0] >= 0.50:
            return {"verdict": name, "n_d": n, "classes": out}
    return {"verdict": "MIXED", "n_d": n, "classes": out}


def bootstrap_lower(num: Sequence[float], den: Sequence[float], seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> Optional[float]:
    if not num or sum(den) == 0:
        return None
    rng = random.Random(seed)
    n = len(num)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        vals.append(sum(num[i] for i in idx) / d if d > 0 else 0.0)
    vals.sort()
    return vals[int(0.025 * n_boot)]


# ───────────────────────────────────────────── the analysis ─────────────────────────────────────────────

def load_hard(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        d = out.setdefault(r["id"], {"search": {}})
        if r["kind"] == "M1":
            d["m1"] = r
        else:
            d["search"][r["seed"]] = r
    return out


def analyse(positions: Mapping[str, Any], teacher: Mapping[str, Any], hard: Mapping[str, Mapping[str, Any]],
            adjudication: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    rows = []
    for p in positions["positions"]:
        if p["id"] not in teacher["scores"]:
            continue                                   # dropped at lockstep
        T = _k(teacher["scores"][p["id"]]["T"])
        h = hard[p["id"]]
        order = prior_order(h["m1"])
        rec = {"id": p["id"], "ply": p["ply"], "stage": STAGE_OF(p["ply"]), "colour": p["colour"], "role": p["role"],
               "T": T, "P": order[0], "T_prior_rank": 1 + order.index(T)}
        if rec["stage"] not in S.retained_stages("study"):
            raise ValueError(f"{p['id']}: ply {p['ply']} is in an omitted stage ({rec['stage']})")
        if p["ply"] >= 20:
            s1 = h["search"][1]
            rec["S"] = _k(s1["choice"])
            rec["S2"] = _k(h["search"][2]["choice"])
            rec["fate"] = None if rec["S"] == T else fate(T, s1)
        else:
            oc = opening_contrib(T, [h["search"][1], h["search"][2]])
            rec.update(q_T=oc["q_T"], opening=oc)
        rows.append(rec)

    def cells(f):
        out = {}
        for st in S.retained_stages("study"):
            for co in ("red", "black"):
                sub = [r for r in rows if r["stage"] == st and r["colour"] == co]
                out[f"{st}/{co}"] = f(sub)
        out["pooled"] = f(rows)
        return out

    def agreement(sub):
        n = len(sub)
        aP = sum(r["P"] == r["T"] for r in sub)
        hal = [r for r in sub if "S" in r]
        aS = sum(r["S"] == r["T"] for r in hal)
        op = [r["q_T"] for r in sub if "q_T" in r]
        return {"n": n, "a_P": aP / n if n else None, "a_P_wilson": wilson(aP, n),
                "n_halving": len(hal), "a_S": aS / len(hal) if hal else None, "a_S_wilson": wilson(aS, len(hal)),
                "n_opening": len(op), "mean_q_T": sum(op) / len(op) if op else None}

    dis = [r for r in rows if r.get("fate")]
    counts = {"CUT": 0, "PRIOR_TERM": 0, "LOW_Q": 0}
    for r in dis:
        counts[r["fate"]["class"]] += 1
    fate_rule = share_rule(counts, len(dis))
    visits_low_q = {}
    for r in dis:
        if r["fate"]["class"] == "LOW_Q":
            visits_low_q[str(r["fate"]["visits"])] = visits_low_q.get(str(r["fate"]["visits"]), 0) + 1

    op = [r for r in rows if "opening" in r]
    tot = [sum(r["opening"]["contrib"].values()) for r in op]
    rem = [r["opening"]["contrib"]["LEADER"] + r["opening"]["contrib"]["CO_LEADER_TIE_T"] for r in op]
    contrib_sum = {k: sum(r["opening"]["contrib"][k] for r in op) for k in
                   ("UNVISITED", "MINOR", "LEADER", "CO_LEADER_TIE_T", "CO_LEADER_TIE_OTHER")}
    lb = bootstrap_lower(rem, tot)
    readout = {"n": len(op), "expected_disagreement": sum(tot), "by_class": contrib_sum,
               "removable_share": (sum(rem) / sum(tot)) if sum(tot) else None, "removable_lower95": lb,
               "verdict": "READOUT_LED" if lb is not None and lb >= 0.50 else "NOT_READOUT_LED"}

    q2 = None
    if adjudication is not None:
        st = {(r["id"], r["label"]): r["status"] for r in adjudication["results"]}
        adj_rows = []
        for r in rows:
            if r["ply"] < 20 or r["S"] == r["T"]:
                continue
            t, s = st.get((r["id"], "T"), "UNVERIFIED"), st.get((r["id"], "S"), "UNVERIFIED")
            v = verdict(t, s)
            adj_rows.append({"id": r["id"], "T_status": t, "S_status": s, "verdict": v,
                             "possible_positive": v == "UNKNOWN" and possible_positive(t, s),
                             "fate": r["fate"]["class"], "stage": r["stage"], "colour": r["colour"]})
        N = sum(1 for r in rows if r["ply"] >= 20)
        K = sum(a["verdict"] == "HARD_REFUTED_TEACHER_UNREFUTED_F12" for a in adj_rows)
        U = sum(a["possible_positive"] for a in adj_rows)
        disputed = sum("DISPUTED" in (a["T_status"], a["S_status"]) for a in adj_rows)
        table: Dict[str, int] = {}
        for a in adj_rows:
            table[f"{a['T_status']} x {a['S_status']}"] = table.get(f"{a['T_status']} x {a['S_status']}", 0) + 1
        vcount: Dict[str, int] = {}
        for a in adj_rows:
            vcount[a["verdict"]] = vcount.get(a["verdict"], 0) + 1
        wins = {"T_win_only": 0, "S_win_only": 0, "both_win": 0}
        for a in adj_rows:
            tw, sw = a["T_status"] == "PROVEN_WIN", a["S_status"] == "PROVEN_WIN"
            wins["both_win" if tw and sw else "T_win_only" if tw else "S_win_only" if sw else "none"] = \
                wins.get("both_win" if tw and sw else "T_win_only" if tw else "S_win_only" if sw else "none", 0) + 1
        q2 = {"rule": tactical_rule(K, U, N, disputed), "verdicts": vcount, "status_table": table, "proven_wins": wins,
              "positives_by_fate": {c: sum(1 for a in adj_rows if a["verdict"] == "HARD_REFUTED_TEACHER_UNREFUTED_F12"
                                           and a["fate"] == c) for c in ("CUT", "PRIOR_TERM", "LOW_Q")},
              "wiring_ok": adjudication.get("wiring", {}).get("ok"), "rows": adj_rows}

    return {"schema": "hard-same-position-analysis/1", "positions": len(rows),
            "agreement": cells(agreement),
            "fate": {"rule": fate_rule, "low_q_visits": visits_low_q,
                     "by_cell": cells(lambda sub: {k: sum(1 for r in sub if r.get("fate") and r["fate"]["class"] == k)
                                                   for k in ("CUT", "PRIOR_TERM", "LOW_Q")})},
            "readout": readout, "q2": q2,
            "seed_pair_2_changes": sum(1 for r in rows if "S" in r and r["S"] != r["S2"]),
            "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--positions", required=True)
    r.add_argument("--teacher", required=True)
    r.add_argument("--hard", required=True)
    r.add_argument("--adjudication")
    r.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = analyse(json.loads(pathlib.Path(a.positions).read_text()), json.loads(pathlib.Path(a.teacher).read_text()),
                  load_hard(pathlib.Path(a.hard)),
                  json.loads(pathlib.Path(a.adjudication).read_text()) if a.adjudication else None)
    with open(a.out, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

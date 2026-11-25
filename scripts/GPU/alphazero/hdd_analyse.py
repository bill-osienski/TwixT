"""Hard defence diagnostic (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md, revision 2): the FROZEN
analyser (card §6). Model-free: it reads committed fixtures and measurement rows; it never loads a model.

Measurement rows (one JSON object per line), produced by the measurement stage (separately approved):

  {"kind": "M1", "id": <record id>, "legal": [[r, c], ...],
   "raw": {"original": [logit per legal move], "mirror": [logit per legal move, mapped back to these cells]},
   "shipped": [shipped prior per legal move], "shipped_check": true}
  {"kind": "SEARCH", "arm": "shipped" | "M4", "id": <record id>, "seed": 0..7, "path": "halving" | "puct",
   "rounds": [[[r, c], ...], ...]   (halving: the survivors entering each round, round 1 first),
   "choice": [r, c]                 (the move the selector returned with this seed pair),
   "visits": {"r,c": n, ...}        (puct: root visit counts, summing to 200),
   "q": <float>                     (puct: exact readout probability of a move in A)}

Every rate is the mean over positions of the per-position mean over its 8 seeds. Clusters for the bootstrap are
fixtures; a distant pair is one cluster. 10,000 resamples, seed 20261125, percentile 95% intervals (approximate).
Only filled strata (>= 12 clusters) and LEGAL pairs enter decisions; an empty set of filled strata is UNFILLED
(card revision 2 item 3). M4 is COUNTERFACTUAL and never pooled with the shipped arm.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FLOOR = 12
RESAMPLES = 10_000
BOOT_SEED = 20261125
TOP = 16
CLASSES = ("L1", "L2", "L3")


def _k(m) -> str:
    return f"{int(m[0])},{int(m[1])}"


# ---------------------------------------------------------------------- bootstrap

def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng([BOOT_SEED, int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)])


def boot_mean(v: Sequence[float], name: str) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return None, None, None
    idx = _rng(name).integers(0, len(v), (RESAMPLES, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_diff(a: Sequence[float], b: Sequence[float], name: str):
    """mean(a) - mean(b), clusters resampled within each group independently."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return None, None, None
    r = _rng(name)
    ma = a[r.integers(0, len(a), (RESAMPLES, len(a)))].mean(axis=1)
    mb = b[r.integers(0, len(b), (RESAMPLES, len(b)))].mean(axis=1)
    d = ma - mb
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ---------------------------------------------------------------------- per-position measures

def top_k(legal: Sequence, scores: Sequence[float], k: int = TOP) -> List[str]:
    """The k best by score, ties by (row, col) -- halving's first-round rule."""
    order = sorted(range(len(legal)), key=lambda i: (-scores[i], legal[i][0], legal[i][1]))
    return [_k(legal[i]) for i in order[:k]]


def leader(visits: Dict[str, int]) -> str:
    return min(visits, key=lambda m: (-visits[m], *map(int, m.split(","))))


def search_row_measures(row: Dict[str, Any], A: set) -> Dict[str, Any]:
    """Miss and stage for one (position, seed) row on its own path."""
    hit = _k(row["choice"]) in A
    if row["path"] == "halving":
        rounds = [{_k(m) for m in rd} for rd in row["rounds"]]
        miss = 0.0 if hit else 1.0
        if hit:
            stage = None
        elif not (rounds and rounds[0] & A):
            stage = "CUT"
        else:
            last = max(i for i, rd in enumerate(rounds) if rd & A)
            stage = "ELIM-final" if last == len(rounds) - 1 else f"ELIM-{last + 2}"
        return {"miss": miss, "stage": stage, "hit": hit}
    v = row["visits"]
    lead = leader(v)
    miss = 1.0 - float(row["q"])
    visited = any(v.get(a, 0) > 0 for a in A)
    if lead in A:
        stage = "SAMPLER"
    else:
        stage = "LEADER-VISITED" if visited else "LEADER-UNVISITED"
    return {"miss": miss, "stage": stage, "hit": hit, "visited": visited, "leader_in_A": lead in A}


def m1_measures(m1: Dict[str, Any], A: set) -> Dict[str, Any]:
    legal = m1["legal"]
    out = {}
    for o in ("original", "mirror"):
        out[f"raw_miss_{o}"] = 0.0 if set(top_k(legal, m1["raw"][o])) & A else 1.0
        order = sorted(range(len(legal)), key=lambda i: (-m1["raw"][o][i], legal[i][0], legal[i][1]))
        out[f"raw_rank_{o}"] = 1 + min(j for j, i in enumerate(order) if _k(legal[i]) in A)
    out["raw_miss"] = (out["raw_miss_original"] + out["raw_miss_mirror"]) / 2
    sh = m1["shipped"]
    out["shipped_miss"] = 0.0 if set(top_k(legal, sh)) & A else 1.0
    order = sorted(range(len(legal)), key=lambda i: (-sh[i], legal[i][0], legal[i][1]))
    out["shipped_rank"] = 1 + min(j for j, i in enumerate(order) if _k(legal[i]) in A)
    out["shipped_mass_A"] = float(sum(p for m, p in zip(legal, sh) if _k(m) in A))
    return out


def _best(m1: Dict[str, Any], key: str, cells: set, orient: Optional[str] = None) -> float:
    vals = m1["raw"][orient] if key == "raw" else m1["shipped"]
    xs = [v for m, v in zip(m1["legal"], vals) if _k(m) in cells]
    return max(xs) if xs else -np.inf


# ---------------------------------------------------------------------- the analysis

def analyse(fixtures: Dict[str, Any], rows: Iterable[Dict[str, Any]],
            reach: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """`reach`: pair id -> "REACHABLE" | "BEYOND", from checks/c3.json (C3)."""
    recs = {it["id"]: it for it in fixtures["items"]}
    for pr in fixtures["pairs"]:
        recs.setdefault(pr["P"]["id"], pr["P"])
        recs.setdefault(pr["P2"]["id"], pr["P2"])
    A = {i: {_k(a) for a in r["A"]} for i, r in recs.items()}
    m1: Dict[str, Dict] = {}
    search: Dict[Tuple[str, str], Dict[int, Dict]] = {}
    for row in rows:
        if row["kind"] == "M1":
            m1[row["id"]] = row
        else:
            search.setdefault((row["arm"], row["id"]), {})[row["seed"]] = row

    def pos(arm: str, i: str) -> Optional[Dict[str, Any]]:
        rs = search.get((arm, i))
        if not rs:
            return None
        ms = [search_row_measures(rs[s], A[i]) for s in sorted(rs)]
        stages: Dict[str, float] = {}
        for m in ms:
            if m["stage"] and m["miss"] > 0:
                stages[m["stage"]] = stages.get(m["stage"], 0.0) + m["miss"] / len(ms)
        out = {"miss": float(np.mean([m["miss"] for m in ms])), "stages": stages,
               "hits": {s: search_row_measures(rs[s], A[i])["hit"] for s in rs}}
        lead_in = [1.0 - float(rs[s]["q"]) for s, m in zip(sorted(rs), ms) if m.get("leader_in_A")]
        out["skip_given_leader_in_A"] = float(np.mean(lead_in)) if lead_in else None
        return out

    # ---- strata (card §3.4): selected fixtures by colour and class
    strata: Dict[str, Dict[str, List[str]]] = {c: {"black": [], "red": []} for c in CLASSES}
    for it in fixtures["items"]:
        strata[it["class"]][it["colour"]].append(it["id"])
    filled = {c: {col: len(strata[c][col]) >= FLOOR for col in ("black", "red")} for c in CLASSES}
    res: Dict[str, Any] = {"strata": {c: {col: len(strata[c][col]) for col in ("black", "red")} for c in CLASSES},
                           "filled": filled, "classes": {}, "rules": {}, "notes": []}

    def stage_share(ids: List[str], arm: str) -> Dict[str, float]:
        tot: Dict[str, float] = {}
        for i in ids:
            p = pos(arm, i)
            if p:
                for k, v in p["stages"].items():
                    tot[k] = tot.get(k, 0.0) + v
        s = sum(tot.values())
        return {k: v / s for k, v in sorted(tot.items())} if s > 0 else {}

    for c in CLASSES:
        entry = {}
        for col in ("black", "red"):
            ids = strata[c][col]
            miss = [pos("shipped", i)["miss"] for i in ids if pos("shipped", i)]
            raw = [m1_measures(m1[i], A[i])["raw_miss"] for i in ids if i in m1]
            m4 = [pos("M4", i)["miss"] for i in ids if pos("M4", i)]
            entry[col] = {"n": len(ids), "miss": boot_mean(miss, f"miss/{c}/{col}"),
                          "raw_miss": boot_mean(raw, f"raw/{c}/{col}"),
                          "stages": stage_share(ids, "shipped"),
                          "m4_counterfactual_miss": boot_mean(m4, f"m4/{c}/{col}"),
                          "m4_counterfactual_stages": stage_share(ids, "M4")}
        if filled[c]["black"] and filled[c]["red"]:
            entry["black_minus_red"] = boot_diff(
                [pos("shipped", i)["miss"] for i in strata[c]["black"] if pos("shipped", i)],
                [pos("shipped", i)["miss"] for i in strata[c]["red"] if pos("shipped", i)], f"diff/{c}")
        res["classes"][c] = entry

    R = res["rules"]
    fb = [c for c in CLASSES if filled[c]["black"]]
    # D0
    if not fb:
        R["D0"] = {"result": "UNFILLED"}
    else:
        ok = all(res["classes"][c]["black"]["miss"][0] is not None and res["classes"][c]["black"]["miss"][0] <= 0.10
                 and res["classes"][c]["black"]["miss"][2] <= 0.20 for c in fb)
        R["D0"] = {"result": "FIRES" if ok else "NO", "classes_covered": fb}
    # D1 (opening band UNFILLED by construction: M4 only, COUNTERFACTUAL)
    m4ids = [i for c in fb for i in strata[c]["black"] if pos("M4", i)]
    if len(m4ids) < FLOOR:
        R["D1"] = {"result": "UNFILLED", "path": "M4 (COUNTERFACTUAL)"}
    else:
        sh = stage_share(m4ids, "M4")
        skip = [pos("M4", i)["skip_given_leader_in_A"] for i in m4ids
                if pos("M4", i)["skip_given_leader_in_A"] is not None]
        sk = boot_mean(skip, "D1/skip")
        fires = sh.get("SAMPLER", 0.0) >= 0.5 and sk[0] is not None and sk[0] >= 0.20 and sk[1] >= 0.10
        R["D1"] = {"result": "FIRES (COUNTERFACTUAL)" if fires else "NO", "path": "M4 (COUNTERFACTUAL)",
                   "sampler_share": sh.get("SAMPLER", 0.0), "skip_given_leader_in_A": sk}
    # D2 (halving) and its PUCT part on M4
    d2 = {}
    for c in fb:
        e = res["classes"][c]["black"]
        elim = sum(v for k, v in e["stages"].items() if k.startswith("ELIM"))
        d2[c] = {"miss": e["miss"][0], "elim_share": elim,
                 "fires": e["miss"][0] is not None and e["miss"][0] >= 0.20 and elim >= 0.5,
                 "drop_out_rounds": {k: v for k, v in e["stages"].items() if k.startswith("ELIM")}}
    R["D2"] = {"result": "UNFILLED" if not fb else "FIRES" if any(x["fires"] for x in d2.values()) else "NO",
               "by_class": d2}
    if len(m4ids) >= FLOOR:
        sh = stage_share(m4ids, "M4")
        lead = sh.get("LEADER-VISITED", 0.0) + sh.get("LEADER-UNVISITED", 0.0)
        R["D2_puct_counterfactual"] = {"result": "FIRES (COUNTERFACTUAL)" if lead >= 0.5 else "NO",
                                       "leader_share": lead, "leader_visited": sh.get("LEADER-VISITED", 0.0),
                                       "leader_unvisited": sh.get("LEADER-UNVISITED", 0.0)}
    else:
        R["D2_puct_counterfactual"] = {"result": "UNFILLED"}
    # D2c
    if not fb:
        R["D2c"] = {"result": "UNFILLED"}
    else:
        sh = stage_share([i for c in fb for i in strata[c]["black"]], "shipped")
        R["D2c"] = {"result": "FIRES" if sh.get("CUT", 0.0) >= 0.5 else "NO", "cut_share": sh.get("CUT", 0.0)}
    # local raw miss (Black L1 + L2, filled)
    local_ids = [i for c in ("L1", "L2") if filled[c]["black"] for i in strata[c]["black"] if i in m1]
    local = [m1_measures(m1[i], A[i])["raw_miss"] for i in local_ids]
    lr = boot_mean(local, "local_raw")
    res["local_raw_miss"] = {"n": len(local), "value": lr}
    local_ok = len(local) >= FLOOR and lr[0] is not None and lr[0] <= 0.15
    # pairs (Black, LEGAL only; SYNTHETIC reported separately)
    legal_pairs = [pr for pr in fixtures["pairs"] if pr["colour"] == "black" and pr.get("replay") == "LEGAL"]
    res["pairs_synthetic_excluded"] = sum(1 for pr in fixtures["pairs"] if pr.get("replay") != "LEGAL")
    reach = reach or {}
    groups = {"REACHABLE": [], "BEYOND": []}
    for pr in legal_pairs:
        rr = reach.get(pr["id"])
        if rr in groups:
            groups[rr].append(pr)
    pair_rows = {}
    for g, prs in groups.items():
        rows_g = []
        for pr in prs:
            p, q = pr["P"]["id"], pr["P2"]["id"]
            if p not in m1 or q not in m1:
                continue
            Ap, Aq = A[p], A[q]
            dist = np.mean([float(_best(m1[p], "raw", Ap, o) > _best(m1[p], "raw", Aq, o)
                                  and _best(m1[q], "raw", Aq, o) > _best(m1[q], "raw", Ap, o))
                            for o in ("original", "mirror")])
            sdist = float(_best(m1[p], "shipped", Ap) > _best(m1[p], "shipped", Aq)
                          and _best(m1[q], "shipped", Aq) > _best(m1[q], "shipped", Ap))
            pp, pq = pos("shipped", p), pos("shipped", q)
            hb = None
            if pp and pq:
                seeds = sorted(set(pp["hits"]) & set(pq["hits"]))       # the same seed pairs on both members
                hb = float(np.mean([pp["hits"][s] and pq["hits"][s] for s in seeds])) if seeds else None
            rawm = (m1_measures(m1[p], Ap)["raw_miss"] + m1_measures(m1[q], Aq)["raw_miss"]) / 2
            rows_g.append({"id": pr["id"], "raw_distinguish": float(dist), "shipped_distinguish": sdist,
                           "hit_both": hb, "raw_miss": rawm})
        pair_rows[g] = rows_g
    res["pairs"] = {g: {"n": len(v), "raw_distinguish": boot_mean([x["raw_distinguish"] for x in v], f"{g}/rd"),
                        "shipped_distinguish": boot_mean([x["shipped_distinguish"] for x in v], f"{g}/sd"),
                        "hit_both": boot_mean([x["hit_both"] for x in v if x["hit_both"] is not None], f"{g}/hb"),
                        "raw_miss": boot_mean([x["raw_miss"] for x in v], f"{g}/rm")}
                    for g, v in pair_rows.items()}
    # D3
    rp = pair_rows["REACHABLE"]
    if len(rp) < FLOOR or len(local) < FLOOR:
        R["D3"] = {"result": "UNFILLED", "reachable_pairs": len(rp)}
    else:
        rd = res["pairs"]["REACHABLE"]["raw_distinguish"][0]
        diff = boot_diff([x["raw_miss"] for x in rp], local, "D3/diff")
        fires = local_ok and rd <= 0.50 and diff[0] >= 0.20 and diff[1] > 0
        R["D3"] = {"result": "FIRES" if fires else "NO", "raw_distinguish": rd, "distant_minus_local": diff}
    # D3b
    bp = [x for x in pair_rows["BEYOND"] if x["hit_both"] is not None]
    if len(bp) < FLOOR or len(local) < FLOOR:
        R["D3b"] = {"result": "UNFILLED", "beyond_pairs": len(bp)}
    else:
        hb = float(np.mean([x["hit_both"] for x in bp]))
        R["D3b"] = {"result": "FIRES" if local_ok and hb <= 0.50 else "NO", "hit_both": hb}
    # D4
    R["D4"] = ({"result": "UNFILLED"} if len(local) < FLOOR else
               {"result": "FIRES" if lr[0] >= 0.25 else "NO", "local_raw_miss": lr})
    # D5 / D5'
    both = [c for c in CLASSES if filled[c]["black"] and filled[c]["red"]]
    if not both:
        R["D5"] = {"result": "UNFILLED"}
        R["D5prime"] = {"result": "UNFILLED"}
    else:
        diffs = {c: res["classes"][c]["black_minus_red"] for c in both}
        R["D5"] = {"result": "FIRES" if any(d[0] >= 0.15 and d[1] > 0 for d in diffs.values()) else "NO",
                   "by_class": diffs}
        R["D5prime"] = {"result": "FIRES" if all(abs(d[0]) <= 0.10 and d[1] >= -0.20 and d[2] <= 0.20
                                                 for d in diffs.values()) else "NO",
                        "classes_covered": both}
    # priority: firing rules whose stage holds the largest share of Black misses (shipped path)
    shares = stage_share([i for c in fb for i in strata[c]["black"]], "shipped") if fb else {}
    stage_of = {"D2c": shares.get("CUT", 0.0),
                "D2": sum(v for k, v in shares.items() if k.startswith("ELIM"))}
    firing = [k for k, v in R.items() if str(v["result"]).startswith("FIRES")]
    res["priority"] = sorted(firing, key=lambda k: -stage_of.get(k, -1.0))
    res["questions"] = {
        "Q1": "UNRESOLVED at this size" if not fb else "see D2 / D2c and stage shares",
        "Q2": "UNRESOLVED at this size" if not both else "see D5 / D5'",
        "Q3": "UNRESOLVED at this size" if (R["D3"]["result"] == "UNFILLED" and R["D3b"]["result"] == "UNFILLED")
        else "see D3 / D3b",
        "Q4": "UNRESOLVED at this size" if R["D1"]["result"] == "UNFILLED"
        else "COUNTERFACTUAL only (M4): see D1"}
    return res


def main(argv=None) -> int:
    import argparse
    import pathlib
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures")
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--reach", help="checks/c3.json")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    if out.exists():
        print(f"REFUSED: {out} exists", flush=True)
        return 2
    fx = json.loads(pathlib.Path(a.fixtures).read_text())
    rows = [json.loads(l) for l in pathlib.Path(a.rows).read_text().splitlines() if l.strip()]
    reach = None
    if a.reach:
        reach = {x["id"]: x["reach"] for x in json.loads(pathlib.Path(a.reach).read_text())["reach"]}
    out.write_text(json.dumps(analyse(fx, rows, reach), indent=1, sort_keys=True, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

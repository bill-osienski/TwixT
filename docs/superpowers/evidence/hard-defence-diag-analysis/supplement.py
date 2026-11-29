"""Hard defence diagnostic, stage 4: DESCRIPTIVE SUPPLEMENT to the frozen analysis (card revision 4, §6).

It decides nothing: no §6 rule reads it, and the frozen analyser (scripts/GPU/alphazero/hdd_analyse.py, sha256
21cf14bd...) is unchanged and is the only source of rule results. It reports what §6 says is shown beside every stage
but the frozen analyser does not output: the raw-logit ranks (each orientation) and shipped-prior ranks of the best
acceptable reply at each shipped-arm miss, plus how consistent each position's outcome is across its 8 seed pairs.
Every per-row and per-position quantity comes from the frozen analyser's own functions (search_row_measures,
m1_measures, leader), so the definitions are the analyser's.

    PYTHONPATH=. .venv/bin/python -B docs/superpowers/evidence/hard-defence-diag-analysis/supplement.py \
        docs/superpowers/evidence/hard-defence-diag-build/fixtures.json \
        docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl \
        docs/superpowers/evidence/hard-defence-diag-analysis/supplement.json
"""
import json
import pathlib
import statistics
import sys

from scripts.GPU.alphazero import hdd_analyse as AN


def main(fx_path, rows_path, out_path):
    out = pathlib.Path(out_path)
    if out.exists():
        print(f"REFUSED: {out} exists")
        return 2
    fx = json.loads(pathlib.Path(fx_path).read_text())
    recs = {it["id"]: it for it in fx["items"]}
    A = {i: {AN._k(a) for a in r["A"]} for i, r in recs.items()}
    m1, search = {}, {}
    for line in pathlib.Path(rows_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["kind"] == "M1":
            m1[r["id"]] = r
        else:
            search.setdefault((r["arm"], r["id"]), {})[r["seed"]] = r

    res = {"note": "DESCRIPTIVE ONLY; decides nothing; the frozen analysis is the only rule source",
           "strata": {}}
    for c in AN.CLASSES:
        for col in ("black", "red"):
            ids = [it["id"] for it in fx["items"] if it["class"] == c and it["colour"] == col]
            consistency = {"all_hit": 0, "all_miss": 0, "mixed": 0}
            distinct_choices = []
            misses = []
            for i in ids:
                rs = search[("shipped", i)]
                ms = [AN.search_row_measures(rs[s], A[i]) for s in sorted(rs)]
                hits = sum(m["hit"] for m in ms)
                consistency["all_hit" if hits == len(ms) else "all_miss" if hits == 0 else "mixed"] += 1
                distinct_choices.append(len({AN._k(rs[s]["choice"]) for s in rs}))
                mm = AN.m1_measures(m1[i], A[i])
                for s, m in zip(sorted(rs), ms):
                    if m["miss"] > 0:
                        misses.append({"id": i, "seed": s, "stage": m["stage"],
                                       "raw_rank_original": mm["raw_rank_original"],
                                       "raw_rank_mirror": mm["raw_rank_mirror"],
                                       "shipped_rank": mm["shipped_rank"],
                                       "shipped_mass_A": mm["shipped_mass_A"],
                                       "either_raw_top16": min(mm["raw_rank_original"], mm["raw_rank_mirror"]) <= AN.TOP})
            by_stage = {}
            for x in misses:
                b = by_stage.setdefault(x["stage"], {"rows": 0, "positions": set(), "shipped_rank": [],
                                                     "best_raw_rank": [], "shipped_mass_A": [], "either_raw_top16": 0})
                b["rows"] += 1
                b["positions"].add(x["id"])
                b["shipped_rank"].append(x["shipped_rank"])
                b["best_raw_rank"].append(min(x["raw_rank_original"], x["raw_rank_mirror"]))
                b["shipped_mass_A"].append(x["shipped_mass_A"])
                b["either_raw_top16"] += x["either_raw_top16"]
            stages = {}
            for k, b in sorted(by_stage.items()):
                stages[k] = {"rows": b["rows"], "positions": len(b["positions"]),
                             "rows_with_a_defence_in_either_raw_top16": b["either_raw_top16"],
                             "shipped_rank_median": statistics.median(b["shipped_rank"]),
                             "shipped_rank_max": max(b["shipped_rank"]),
                             "best_raw_rank_median": statistics.median(b["best_raw_rank"]),
                             "best_raw_rank_max": max(b["best_raw_rank"]),
                             "shipped_mass_A_median": statistics.median(b["shipped_mass_A"])}
            # the M4 counterfactual leader, from the analyser's own leader() (COUNTERFACTUAL; never pooled)
            m4_leader_in_A = sum(AN.leader(search[("M4", i)][s]["visits"]) in A[i]
                                 for i in ids for s in search[("M4", i)])
            res["strata"][f"{c}/{col}"] = {
                "n": len(ids), "shipped_seed_consistency": consistency,
                "shipped_distinct_choices_per_position": {str(k): distinct_choices.count(k)
                                                          for k in sorted(set(distinct_choices))},
                "shipped_miss_rows": len(misses), "shipped_miss_by_stage": stages,
                "m4_counterfactual_rows_leader_in_A": m4_leader_in_A,
                "m4_counterfactual_rows": sum(len(search[("M4", i)]) for i in ids)}
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))

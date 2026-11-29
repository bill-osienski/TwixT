"""Hard defence D2 trace (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md): the FROZEN position
selection. Model-free: it reads the committed fixtures and the committed measurement rows (entry 90, 5125bb3d) through
the frozen analyser's own functions, loads no model and searches nothing.

- ELIM set: every stratum fixture whose shipped-arm miss was attributed to ELIM-k at the analysis (entry 91), i.e. an
  acceptable reply entered halving's round 1 and the last one was eliminated later. The shipped choice was the same
  under all 8 seed pairs at every position, so the stage is per position; any seed disagreement refuses.
- Controls: 2 hit positions (all 8 seeds hit) per class x colour cell, matched on the best acceptable reply's
  shipped-prior rank: eligible hits are those whose rank lies within the cell's ELIM rank band [min, max], ordered
  by sha256("hard-defence-d2trace/20261129/control/<id>"); if fewer than 2 are eligible, the rest are filled by the
  smallest distance to the band, then the same hash.

    PYTHONPATH=. .venv/bin/python -B docs/superpowers/evidence/hard-defence-d2trace-build/select.py \
        docs/superpowers/evidence/hard-defence-diag-build/fixtures.json \
        docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl \
        docs/superpowers/evidence/hard-defence-d2trace-build/selection.json
"""
import hashlib
import json
import pathlib
import sys

from scripts.GPU.alphazero import hdd_analyse as AN

NS = "hard-defence-d2trace/20261129"
PER_CELL = 2


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main(fx_path, rows_path, out_path):
    out = pathlib.Path(out_path)
    if out.exists():
        print(f"REFUSED: {out} exists")
        return 2
    fx = json.loads(pathlib.Path(fx_path).read_text())
    recs = {it["id"]: it for it in fx["items"]}
    A = {i: {AN._k(a) for a in r["A"]} for i, r in recs.items()}
    m1, shipped = {}, {}
    for line in pathlib.Path(rows_path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["kind"] == "M1":
            m1[r["id"]] = r
        elif r["arm"] == "shipped":
            shipped.setdefault(r["id"], {})[r["seed"]] = r

    info = {}
    for i, it in recs.items():
        rs = shipped[i]
        if sorted(rs) != list(range(8)):
            raise SystemExit(f"REFUSED: {i} has seeds {sorted(rs)}")
        ms = [AN.search_row_measures(rs[s], A[i]) for s in range(8)]
        stages = {m["stage"] for m in ms}
        hits = {m["hit"] for m in ms}
        if len(stages) != 1 or len(hits) != 1:
            raise SystemExit(f"REFUSED: {i} is not seed-invariant")
        info[i] = {"id": i, "class": it["class"], "colour": it["colour"], "stage": ms[0]["stage"],
                   "hit": ms[0]["hit"], "A_size": len(A[i]),
                   "defence_shipped_rank": AN.m1_measures(m1[i], A[i])["shipped_rank"]}

    elim = [info[i] for i in sorted(info) if info[i]["stage"] and info[i]["stage"].startswith("ELIM")]
    controls = []
    for c in AN.CLASSES:
        for col in ("black", "red"):
            cell_elim = [x for x in elim if x["class"] == c and x["colour"] == col]
            lo = min(x["defence_shipped_rank"] for x in cell_elim)
            hi = max(x["defence_shipped_rank"] for x in cell_elim)
            hits = [x for x in info.values() if x["class"] == c and x["colour"] == col and x["hit"]]
            dist = lambda x: max(lo - x["defence_shipped_rank"], 0, x["defence_shipped_rank"] - hi)
            hits.sort(key=lambda x: (dist(x), h(f"{NS}/control/{x['id']}")))
            for x in hits[:PER_CELL]:
                controls.append({**x, "band": [lo, hi], "in_band": dist(x) == 0})
    res = {"schema": "hard-defence-d2trace-selection/1", "namespace": NS,
           "source": {"fixtures": hashlib.sha256(pathlib.Path(fx_path).read_bytes()).hexdigest(),
                      "rows": hashlib.sha256(pathlib.Path(rows_path).read_bytes()).hexdigest()},
           "elim": elim, "controls": controls,
           "counts": {"elim": len(elim), "controls": len(controls),
                      "elim_by_cell": {f"{c}/{col}": sum(1 for x in elim if x["class"] == c and x["colour"] == col)
                                       for c in AN.CLASSES for col in ("black", "red")}}}
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))

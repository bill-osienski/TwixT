"""Hard defence diagnostic (card revision 2, C7): the frozen analyser on synthetic measurement rows. Every rule is
made to fire and not fire; strata below 12 and an empty filled set give UNFILLED; a distant pair is one bootstrap
cluster and uses the same seed pairs on both members; a SYNTHETIC pair is excluded. Model-free.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_analyse.py
"""
from scripts.GPU.alphazero import hdd_analyse as AN

LEGAL = [[r, c] for r in range(5) for c in range(5)]       # 25 moves
DEF = [2, 2]                                                # the acceptable reply
OTHER = [0, 0]


def fx_item(i, cls, col):
    return {"id": f"{col}/{cls}/{i}", "class": cls, "colour": col, "A": [DEF]}


def m1(id_, raw_hit=True):
    raw = [0.0] * 25
    raw[LEGAL.index(DEF)] = 5.0 if raw_hit else -5.0      # top-1 or rank 25
    return {"kind": "M1", "id": id_, "legal": LEGAL, "raw": {"original": raw, "mirror": raw},
            "shipped": [x / 100 for x in raw], "shipped_check": True}


def halving(id_, s, how):
    """how: hit | cut | elim (A in round 1, gone by round 2)."""
    r1 = [DEF] + [m for m in LEGAL if m != DEF][:15] if how != "cut" else [m for m in LEGAL if m != DEF][:16]
    r2 = r1[:8] if how == "hit" else [m for m in r1 if m != DEF][:8]
    return {"kind": "SEARCH", "arm": "shipped", "id": id_, "seed": s, "path": "halving", "rounds": [r1, r2],
            "choice": DEF if how == "hit" else OTHER}


def puct(id_, s, lead_in_A, q, visited=True, arm="M4"):
    v = {"2,2": 120 if lead_in_A else (10 if visited else 0), "0,0": 60 if lead_in_A else 190}
    return {"kind": "SEARCH", "arm": arm, "id": id_, "seed": s, "path": "puct", "visits": v,
            "choice": DEF if q > 0.5 else OTHER, "q": q}


def build(n, cls="L1", col="black", how="hit", raw_hit=True):
    items = [fx_item(i, cls, col) for i in range(n)]
    rows = []
    for it in items:
        rows.append(m1(it["id"], raw_hit))
        rows += [halving(it["id"], s, how) for s in range(8)]
    return items, rows


def run(items, rows, pairs=(), reach=None):
    return AN.analyse({"items": items, "pairs": list(pairs)}, rows, reach)


def test_BELOW_12_IS_UNFILLED_AND_AN_EMPTY_FILLED_SET_NEVER_CLEARS():
    items, rows = build(11)
    r = run(items, rows)
    assert r["filled"]["L1"]["black"] is False
    for k in ("D0", "D1", "D2", "D2c", "D3", "D3b", "D4", "D5", "D5prime"):
        assert r["rules"][k]["result"] == "UNFILLED", k
    assert r["questions"]["Q2"] == "UNRESOLVED at this size"


def test_D0_FIRES_ON_LOW_MISSES_AND_NAMES_ITS_CLASSES_AND_NOT_ON_HIGH():
    items, rows = build(12)
    r = run(items, rows)
    assert r["rules"]["D0"] == {"result": "FIRES", "classes_covered": ["L1"]}
    items, rows = build(12, how="cut")
    assert run(items, rows)["rules"]["D0"]["result"] == "NO"


def test_D2C_CUT_AND_D2_ELIM_WITH_DROP_OUT_ROUND():
    items, rows = build(12, cls="L2", how="cut")
    r = run(items, rows)
    assert r["rules"]["D2c"]["result"] == "FIRES" and r["rules"]["D2"]["result"] == "NO"
    items, rows = build(12, cls="L2", how="elim")
    r = run(items, rows)
    assert r["rules"]["D2"]["result"] == "FIRES" and r["rules"]["D2c"]["result"] == "NO"
    assert set(r["rules"]["D2"]["by_class"]["L2"]["drop_out_rounds"]) == {"ELIM-2"}
    assert r["priority"][0] == "D2"


def test_D1_AND_THE_PUCT_LEADER_SPLIT_ARE_COUNTERFACTUAL_ON_M4():
    items, rows = build(12)
    rows += [puct(it["id"], s, True, 0.6) for it in items for s in range(8)]
    r = run(items, rows)
    assert r["rules"]["D1"]["result"] == "FIRES (COUNTERFACTUAL)" and r["rules"]["D1"]["path"].startswith("M4")
    items, rows = build(12)
    rows += [puct(it["id"], s, False, 0.0, visited=(s % 2 == 0)) for it in items for s in range(8)]
    r = run(items, rows)
    assert r["rules"]["D1"]["result"] == "NO"
    pc = r["rules"]["D2_puct_counterfactual"]
    assert pc["result"] == "FIRES (COUNTERFACTUAL)" and abs(pc["leader_visited"] - 0.5) < 1e-9
    assert abs(pc["leader_unvisited"] - 0.5) < 1e-9
    assert r["classes"]["L1"]["black"]["miss"][0] == 0.0          # the shipped arm is never pooled with M4


def test_D5_DISPARITY_AND_D5PRIME():
    ib, rb = build(12, cls="L2", how="cut")
    ir, rr = build(12, cls="L2", col="red", how="hit")
    r = run(ib + ir, rb + rr)
    assert r["rules"]["D5"]["result"] == "FIRES" and r["rules"]["D5prime"]["result"] == "NO"
    ir, rr = build(12, cls="L2", col="red", how="cut")
    r = run(ib + ir, rb + rr)
    assert r["rules"]["D5"]["result"] == "NO" and r["rules"]["D5prime"]["result"] == "FIRES"
    assert r["rules"]["D5prime"]["classes_covered"] == ["L2"]


def test_D4_BROAD_RAW_MISS():
    items, rows = build(12, raw_hit=False)
    assert run(items, rows)["rules"]["D4"]["result"] == "FIRES"
    items, rows = build(12)
    assert run(items, rows)["rules"]["D4"]["result"] == "NO"


def _pairs(n, reach, hit_p=True, hit_q=True, replay="LEGAL", misalign=False):
    prs, rows, rc = [], [], {}
    for i in range(n):
        P = {"id": f"P{i}", "class": "L2", "colour": "black", "A": [DEF]}
        Q = {"id": f"Q{i}", "class": "L2", "colour": "black", "A": [[4, 4]]}
        pid = f"pair{i}"
        prs.append({"id": pid, "colour": "black", "P": P, "P2": Q, "replay": replay})
        rc[pid] = reach
        raw = [0.0] * 25
        raw[LEGAL.index(DEF)] = 5.0               # identical raw logits on both members: no raw distinguish;
        raw[LEGAL.index([4, 4])] = 4.0            # both defences inside the top 16: no raw miss
        for X in (P, Q):
            rows.append({"kind": "M1", "id": X["id"], "legal": LEGAL, "raw": {"original": raw, "mirror": raw},
                         "shipped": raw, "shipped_check": True})
        for s in range(8):
            rows.append({"kind": "SEARCH", "arm": "shipped", "id": P["id"], "seed": s, "path": "halving",
                         "rounds": [[DEF]], "choice": DEF if hit_p else OTHER})
            sq = (s + 1) % 8 if misalign else s
            rows.append({"kind": "SEARCH", "arm": "shipped", "id": Q["id"], "seed": sq, "path": "halving",
                         "rounds": [[[4, 4]]], "choice": [4, 4] if (hit_q and (not misalign or s % 2 == 0))
                         else OTHER})
    return prs, rows, rc


def test_PAIRS_ARE_ONE_CLUSTER_SYNTHETIC_EXCLUDED_AND_D3_D3B():
    li, lr = build(12, cls="L1")
    prs, prow, rc = _pairs(12, "REACHABLE")
    r = run(li, lr + prow, prs, rc)
    assert r["pairs"]["REACHABLE"]["n"] == 12                    # 12 clusters, not 24 members
    assert r["rules"]["D3"]["result"] == "NO"                     # distant raw miss is 0 here
    assert r["pairs"]["REACHABLE"]["raw_distinguish"][0] == 0.0
    prs, prow, rc = _pairs(12, "BEYOND", hit_q=False)
    r = run(li, lr + prow, prs, rc)
    assert r["rules"]["D3b"]["result"] == "FIRES" and r["rules"]["D3b"]["hit_both"] == 0.0
    prs, prow, rc = _pairs(12, "BEYOND")
    assert run(li, lr + prow, prs, rc)["rules"]["D3b"]["result"] == "NO"
    syn, srow, src = _pairs(12, "BEYOND", replay="SYNTHETIC")
    r = run(li, lr + srow, syn, src)
    assert r["pairs_synthetic_excluded"] == 12 and r["rules"]["D3b"]["result"] == "UNFILLED"


def test_D3_FIRES_WHEN_THE_RAW_NETWORK_MISSES_DISTANT_CASES_BUT_PASSES_LOCAL():
    li, lr = build(12, cls="L1")
    prs, prow, rc = _pairs(12, "REACHABLE")
    for row in prow:                                               # A(P') ranks last on both members
        if row["kind"] == "M1":
            row["raw"] = {o: [5.0 if m == DEF else (-9.0 if m == [4, 4] else 0.0) for m in LEGAL]
                          for o in ("original", "mirror")}
    r = run(li, lr + prow, prs, rc)
    assert r["rules"]["D3"]["result"] == "FIRES", r["rules"]["D3"]


def test_HIT_BOTH_USES_THE_SAME_SEED_PAIRS_ON_BOTH_MEMBERS():
    li, lr = build(12, cls="L1")
    prs, prow, rc = _pairs(12, "BEYOND", misalign=True)
    r = run(li, lr + prow, prs, rc)
    # Q hits only on its seed indices that are odd (shifted rows), P on all: hit-both is the per-seed AND = 0.5
    assert abs(r["pairs"]["BEYOND"]["hit_both"][0] - 0.5) < 1e-9


def test_THE_BOOTSTRAP_IS_DETERMINISTIC():
    assert AN.boot_mean([0, 1, 1, 0, 1], "x") == AN.boot_mean([0, 1, 1, 0, 1], "x")
    m, lo, hi = AN.boot_diff([1, 1, 0], [0, 0, 1], "y")
    assert lo <= m <= hi

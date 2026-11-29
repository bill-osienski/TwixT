"""Hard defence D2 trace, §5 analyser build tests (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md,
revision 1, §5, §8 stage 2). Model-free: constructed rankings, a synthetic full run on the frozen selection, and real
tracer rows made on FAKE inference (node, no model) to check that the analyser's offline ranking reproduces the
JavaScript search's own decisions.

    .venv/bin/python -m pytest -q tests/test_hdd_d2trace_analyse.py
"""
import hashlib
import json
import math
import pathlib
import subprocess

import pytest

from scripts.GPU.alphazero import hdd_d2trace_analyse as AN

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEL = json.loads((ROOT / "docs/superpowers/evidence/hard-defence-d2trace-build/selection.json").read_text())
FIX = json.loads((ROOT / "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json").read_text())
A_OF = {it["id"]: {AN._k(a) for a in it["A"]} for it in FIX["items"]}


def entry(move, prior, q, w, N=3, cert=None):
    L = math.log(max(prior, 1e-12))
    W = (w * 1.0 * (q + 1.0)) / 2.0
    return {"move": move, "prior": prior, "N": N, "q": q, "L": L, "W": W, "S": L + W, "cert": cert,
            "attacker_best": None, "attacker_win_sims": 0}


def ranked(entries, w, final):
    order = AN.rank_at(entries, w)
    keep = AN.keep_count(len(entries), final)
    by = {e["move"]: e for e in entries}
    return [{**by[m], "rank": i + 1, "kept": i < keep} for i, m in enumerate(order)]


# ------------------------------------------------------------------------------------------------ §5.3 offline
def test_OFFLINE_RERANK_CAN_KEEP_d_WITH_q_d_BELOW_q_b_BY_DROPPING_A_HIGH_PRIOR_LOW_q_SURVIVOR():
    w200 = 71.0
    ents = [entry("1,1", math.exp(-2), 0.3, w200), entry("2,2", 0.5, -0.1, w200),
            entry("3,3", 1e-6, 0.0, w200), entry("4,4", math.exp(-3), -0.5, w200)]
    r = ranked(ents, w200, False)
    assert [e["move"] for e in r if e["kept"]] == ["1,1", "2,2"]          # d = 3,3 is eliminated
    row200 = {"id": "x", "seed": 0, "budget": 200, "rankings": [{"index": 0, "weight": w200, "final": False, "survivors": r}]}
    rowN = {"id": "x", "seed": 0, "budget": 3200, "rankings": [{"index": 0, "weight": 400.0, "final": False, "survivors": []}]}
    off = AN.offline(row200, rowN, 0, "3,3")
    assert off["keeps"] is True and off["label"].startswith("OFFLINE")
    assert off["passes"] == ["2,2"] and off["falls_behind"] == []
    q_d = next(e["q"] for e in ents if e["move"] == "3,3")
    assert q_d < next(e["q"] for e in ents if e["move"] == "1,1")       # the pairwise comparison with 1,1 never flips
    bp = 2 * (math.log(1e-6) - math.log(0.5)) / (-0.1 - 0.0)
    assert len(off["keeps_on_open_ranges"]) == 1
    lo, hi = off["keeps_on_open_ranges"][0]
    assert abs(lo - bp) < 1e-9 and hi is None
    assert AN.offline(row200, {**rowN, "rankings": [{"index": 0, "weight": 100.0}]}, 0, "3,3")["keeps"] is False


def test_OFFLINE_REFUSES_IF_IT_CANNOT_REPRODUCE_T200_AT_ITS_OWN_WEIGHT():
    ents = ranked([entry("1,1", 0.5, 0.3, 53), entry("2,2", 0.3, 0.0, 53)], 53, True)
    ents[0]["kept"], ents[1]["kept"] = False, True
    row = {"id": "x", "seed": 0, "budget": 200, "rankings": [{"index": 0, "weight": 53, "final": True, "survivors": ents}]}
    with pytest.raises(AN.Refusal):
        AN.offline(row, row, 0, "1,1")


# ------------------------------------------------------------------------------------------- §5.1 trace classes
@pytest.mark.parametrize("q_d, cert, want", [
    (0.5, None, "K"),
    (0.3, {"V": 9, "W": True}, "K"),                  # a tie in q goes to K
    (0.0, {"V": 0, "W": False}, "T0"),
    (0.0, {"V": 2, "W": False}, "T1"),
    (0.0, {"V": 3, "W": True}, "T2"),
])
def test_CLASSES_IN_ORDER(q_d, cert, want):
    assert AN.classify({"q": q_d}, {"q": 0.3, "move": "1,1", "cert": cert}) == want


def test_A_BEATING_MOVE_WITHOUT_A_CERTIFICATE_TRACE_REFUSES():
    with pytest.raises(AN.Refusal):
        AN.classify({"q": 0.0}, {"q": 0.3, "move": "1,1", "cert": None})


def test_DOMINANCE_AND_BANDS():
    r = {c: (0.1, 0.0, 0.2) for c in AN.CLASSES}
    assert AN.dominance({**r, "T2": (0.6, 0.35, 0.8)}) == "T2"
    assert AN.dominance({**r, "T2": (0.6, 0.25, 0.8)}) == "MIXED"
    assert AN.dominance({**r, "T2": (0.5, 0.35, 0.7), "K": (0.5, 0.35, 0.7)}) == "MIXED"
    assert AN.dominance(r) == "MIXED"
    assert AN.budget_band((0.5, 0.3, 0.7)) == "BUDGET-SENSITIVE"
    assert AN.budget_band((0.2, 0.05, 0.35)) == "BUDGET-INSENSITIVE"
    assert AN.budget_band((0.2, 0.05, 0.36)) == "PARTIAL"


# ------------------------------------------------------------------------------- a synthetic run on the selection
W = {200: (53.0, 99.0), 800: (62.0, 241.0), 3200: (100.0, 800.0)}


def non_a(pid, n=3):
    out = []
    for r in range(1, 23):
        for c in range(1, 23):
            k = f"{r},{c}"
            if k not in A_OF[pid]:
                out.append(k)
                if len(out) == n:
                    return out
    raise AssertionError


CERTS = {"T0": {"V": 0, "D": 0, "cert_depth": 2, "W": False, "win_sims": 0, "off_cert_win_sims": 0},
         "T1": {"V": 2, "D": 1, "cert_depth": 2, "W": False, "win_sims": 0, "off_cert_win_sims": 0},
         "T2": {"V": 3, "D": 2, "cert_depth": 2, "W": True, "win_sims": 2, "off_cert_win_sims": 0},
         "K": {"V": 1, "D": 1, "cert_depth": 3, "W": False, "win_sims": 0, "off_cert_win_sims": 0}}


def make_row(pid, budget, seed, scenario, cls):
    """Four candidates (a in A; n1-n3 not), two rankings (keep 2, then the choice)."""
    a = sorted(A_OF[pid], key=AN._rc)[0]
    n1, n2, n3 = non_a(pid)
    pa, qa, qn = {
        "hit": (0.1, 0.9, (0.4, 0.3, 0.0)),
        "elim0-K": (1e-6, 0.5, (0.4, 0.3, 0.0)),
        "elim0-T": (0.1, 0.0, (0.4, 0.3, -0.5)),
        "elim1": (0.1, 0.35, (0.4, 0.3, 0.0)),
        "hit-n1-out": (0.1, 0.9, (-0.9, 0.3, 0.0)),
        "miss": (0.1, -0.9, (0.4, 0.3, 0.0)),
    }[scenario]
    cert = CERTS[cls]
    w0, w1 = W[budget]
    ents = [entry(a, pa, qa, w0), entry(n1, 0.4, qn[0], w0, cert=cert), entry(n2, 0.3, qn[1], w0, cert=cert),
            entry(n3, 0.2, qn[2], w0, cert=cert)]
    r0 = ranked(ents, w0, False)
    surv = [e["move"] for e in r0 if e["kept"]]
    by = {e["move"]: e for e in ents}
    ents1 = [entry(m, by[m]["prior"], by[m]["q"], w1, N=9, cert=by[m]["cert"]) for m in surv]
    r1 = ranked(ents1, w1, True)
    choice = r1[0]["move"]
    row = {"kind": "TRACE", "role": "x", "id": pid, "budget": budget, "seed": seed, "choice": [int(v) for v in choice.split(",")],
           "visits": {}, "rounds": [[[int(v) for v in m.split(",")] for m in [e["move"] for e in r0]], [[int(v) for v in m.split(",")] for m in surv]],
           "rankings": [{"index": 0, "weight": w0, "final": False, "survivors": r0}, {"index": 1, "weight": w1, "final": True, "survivors": r1}],
           "selfcheck": {"ok": True, "failures": []}, "seconds": 0.1}
    if budget == 200:
        row["reproduces"] = True
    return row


def synthetic(all_k=False):
    rows = []
    for i, x in enumerate(SEL["elim"]):
        cls = "K" if all_k else AN.CLASSES[i % 4]
        base = "elim1" if (i % 8 == 7 and not all_k) else ("elim0-K" if cls == "K" else "elim0-T")
        for b in AN.BUDGETS:
            rec = (b == 800 and i % 2 == 0) or (b == 3200 and i % 4 != 2)
            scen = base if b == 200 or not rec else ("hit-n1-out" if base == "elim1" else "hit")
            for s in range(AN.SEEDS):
                rows.append(make_row(x["id"], b, s, scen, cls))
    for j, x in enumerate(SEL["controls"]):
        for b in AN.BUDGETS:
            scen = "miss" if (b == 3200 and j == 0) else "hit"
            for s in range(AN.SEEDS):
                rows.append(make_row(x["id"], b, s, scen, "T0"))
    return rows


def test_SYNTHETIC_RUN_CLASSES_BUDGET_OFFLINE_AND_WHAT_CHANGED():
    res = AN.analyse(SEL, FIX, synthetic())
    rates = res["trace_classes_200"]["rates"]
    assert [round(rates[c][0], 4) for c in AN.CLASSES] == [0.25, 0.25, 0.25, 0.25]
    assert res["trace_classes_200"]["result"] == "MIXED"
    assert res["budget"]["800"]["R"][0] == 0.5 and res["budget"]["800"]["band"] == AN.budget_band(tuple(res["budget"]["800"]["R"]))
    assert res["budget"]["3200"]["R"][0] == 0.75 and res["budget"]["3200"]["band"] == "BUDGET-SENSITIVE"
    assert res["budget"]["3200"]["controls_broken"] == 1 and res["budget"]["800"]["controls_broken"] == 0
    assert all(o["label"].startswith("OFFLINE") for o in res["offline_reweight"]["rows"])
    recs = res["what_changed"]["records"]
    assert len(recs) == 22 * 8 + 33 * 8 + 8                                # recoveries at 800 and 3,200, one broken control
    absent = [r for r in recs if r["y_at_N"]["status"] == "ABSENT"]
    assert absent, "a T200 competitor that did not reach the ranking is marked ABSENT"
    for r in absent:
        assert r["values"]["compared"] is False and r["certificate_trace"]["compared"] is False
        assert r["substitutes"] and all(s["label"].startswith("SUBSTITUTE") and s["move"] != r["y"] for s in r["substitutes"])
        assert r["earlier_survivors"]["same_sets_through_i"] is False
    present = [r for r in recs if r["y_at_N"]["status"] == "PRESENT" and r["x_at_N"]["status"] == "PRESENT"]
    assert present and all(r["values"]["compared"] and not r["substitutes"] for r in present)
    assert all(p.count("|") == 4 for p in res["what_changed"]["patterns"])


def test_A_SINGLE_DOMINANT_CLASS():
    res = AN.analyse(SEL, FIX, synthetic(all_k=True))
    assert res["trace_classes_200"]["result"] == "K"


@pytest.mark.parametrize("breakage", ["no_repro", "selfcheck", "missing", "duplicate"])
def test_ANALYSE_REFUSES_AN_INCOMPLETE_OR_UNCHECKED_RUN(breakage):
    rows = synthetic()
    if breakage == "no_repro":
        rows[0]["reproduces"] = False
    elif breakage == "selfcheck":
        rows[5]["selfcheck"] = {"ok": False, "failures": ["x"]}
    elif breakage == "missing":
        rows.pop()
    else:
        rows.append(rows[0])
    with pytest.raises(AN.Refusal):
        AN.analyse(SEL, FIX, rows)


def _run_dir(tmp_path, rows, status="COMPLETED", det="PASS"):
    d = tmp_path / "run"
    d.mkdir()
    text = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (d / "rows.jsonl").write_bytes(text)
    (d / "record.json").write_text(json.dumps({"status": status, "rows_sha256": hashlib.sha256(text).hexdigest()}))
    (d / "determinism.json").write_text(json.dumps({"status": det}))
    return d


def test_CLI_WRITES_ONCE_AND_REFUSES_A_VOID_RUN(tmp_path):
    sel = ROOT / "docs/superpowers/evidence/hard-defence-d2trace-build/selection.json"
    fx = ROOT / "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json"
    d = _run_dir(tmp_path, synthetic())
    out = tmp_path / "a" / "analysis.json"
    assert AN.main([str(sel), str(fx), str(d), str(out)]) == 0
    first = out.read_bytes()
    assert AN.main([str(sel), str(fx), str(d), str(out)]) == 4
    out2 = tmp_path / "b" / "analysis.json"
    assert AN.main([str(sel), str(fx), str(d), str(out2)]) == 0 and out2.read_bytes() == first
    t2 = tmp_path / "t2"
    t2.mkdir()
    assert AN.main([str(sel), str(fx), str(_run_dir(t2, synthetic(), status="VOID")), str(tmp_path / "c.json")]) == 4
    t3 = tmp_path / "t3"
    t3.mkdir()
    assert AN.main([str(sel), str(fx), str(_run_dir(t3, synthetic(), det="FAIL")), str(tmp_path / "d.json")]) == 4


# --------------------------------------------------------------- the analyser and the JavaScript search agree
NODE_ROWS = r"""
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import * as D from './tests/hdd/hdd_d2trace.mjs';
import { SaltedFake } from './tests/hdd/hdd_d2trace_fake.mjs';
import { finiteGuard } from './tests/hdd/hdd_measure.mjs';
import { MirrorAveragingInference } from './server/mirror_inference.js';
const rd = (p) => readFileSync(p);
const pos = D.positions(JSON.parse(rd(D.PINS.selection[0])), JSON.parse(rd(D.PINS.fixtures[0])), JSON.parse(gunzipSync(rd(D.PINS.certificates[0]))));
const inf = finiteGuard(new MirrorAveragingInference(new SaltedFake({ salt: 3 })));
for (const p of [pos[1], pos[45]]) for (const b of [200, 800]) console.log(JSON.stringify(await D.traceRow(inf, p, b, 4)));
"""


def test_THE_OFFLINE_RANKING_REPRODUCES_THE_JS_SEARCH_DECISIONS_ON_REAL_TRACER_ROWS():
    r = subprocess.run(["node", "--input-type=module", "-e", NODE_ROWS], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(line) for line in r.stdout.splitlines() if line.strip()]
    assert len(rows) == 4
    for row in rows:
        for rk in row["rankings"]:
            ents = rk["survivors"]
            kept = [e["move"] for e in ents if e["kept"]]
            assert AN.rank_at(ents, rk["weight"])[:AN.keep_count(len(ents), rk["final"])] == kept
            assert [e["move"] for e in ents] == AN.rank_at(ents, rk["weight"])
            for e in ents:
                assert e["S"] == e["L"] + e["W"]
                assert (e["cert"] is None) == (e["move"] in A_OF[row["id"]])
        fi = len(row["rankings"]) - 1
        off = AN.offline(row, row, fi, row["rankings"][fi]["survivors"][0]["move"])
        assert off["keeps"] is True and off["passes"] == [] and off["falls_behind"] == []
        A = A_OF[row["id"]]
        assert AN.stage_label(row, A) in (None, "CUT", "ELIM-2", "ELIM-3", "ELIM-4", "ELIM-final")
        if AN.elim_index(row, A) not in (None, -1):
            e, d, b = AN.decisive(row, A)
            assert d["move"] in A and b["kept"] and not d["kept"] and AN.classify(d, b) in AN.CLASSES
    by = {(r["id"], r["budget"]): r for r in rows}
    for pid in {r["id"] for r in rows}:
        rec = AN.change_record(by[(pid, 200)], by[(pid, 800)], A_OF[pid], 3,
                               by[(pid, 200)]["rankings"][3]["survivors"][0]["move"],
                               by[(pid, 200)]["rankings"][3]["survivors"][1]["move"], {"keeps": True})
        for side in ("x_at_N", "y_at_N"):
            assert rec[side]["status"] in ("PRESENT", "ABSENT")
            if rec[side]["status"] == "ABSENT":
                assert rec["values"]["compared"] is False and rec["substitutes"]

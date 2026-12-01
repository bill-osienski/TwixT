"""Build tests for the same-position divergence study (card revision 1; ledger build clarifications 2026-11-30).

Fake engines only: no model, no teacher network, no gate opened. Every test is isolated: the study's evidence
directories must not appear, and the stage driver cannot launch a real subprocess unless a test supplies a fake.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys

import pytest

from scripts.GPU.alphazero import hsp_adjudicate as ADJ
from scripts.GPU.alphazero import hsp_analyse as AN
from scripts.GPU.alphazero import hsp_run as R
from scripts.GPU.alphazero import hsp_schedule as S
from scripts.GPU.alphazero import hsp_teacher as TE

ROOT = S.ROOT
EV_DIRS = [ROOT / rel for rel in R.RUN_REL.values()]


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    before = {str(d): d.exists() for d in EV_DIRS}

    def no_launch(*a, **k):
        raise AssertionError("a build test tried to launch a stage process")
    monkeypatch.setattr(R, "_call", no_launch)
    yield
    assert {str(d): d.exists() for d in EV_DIRS} == before, "a test created study evidence"


# ───────────────────────────────────────────── gates and schedule ─────────────────────────────────────────────

def test_all_four_gates_are_closed_and_exact():
    text = (ROOT / S.GATE_REL).read_text()
    for g in S.GATES:
        assert f"{g} = False" in text
        assert not S.gate_open(g)
    assert not S.gate_open("NOT_A_GATE")


def test_schedule_reproduces_byte_for_byte():
    sched, keys = S.build()
    out = ROOT / S.OUT_REL
    assert (out / "schedule.json").read_bytes() == sched
    assert (out / "exclusion_keys.txt").read_bytes() == keys


def test_benchmark_openings_are_rederived_as_exclusions_only():
    from scripts.GPU.alphazero import hard_bench_schedule as B
    excl, summary = S.exclusions()
    bench = B.build_openings(B.exclusions()[0])
    for stage in ("smoke", "match"):
        for o in bench[stage]:
            assert any(src.startswith("hard-teacher-bench") for src in excl[o["key_sha256"]])
    assert summary["hard-teacher-bench (re-derived)"]["openings"] == 301
    sched = S.load_schedule()
    for kind in ("study", "smoke"):
        assert all(e["key_sha256"] not in excl for e in sched["pools"][kind])
    src = (ROOT / "scripts/GPU/alphazero/hsp_schedule.py").read_text()
    assert "hard-teacher-bench-schedule" not in src and "hard-teacher-bench-match" not in src, "no benchmark evidence read"


def test_subcells_targets_seeds_and_round_robin():
    assert len(S.SUBCELLS) == 12 and S.subcell_name(S.SUBCELLS[0]) == "opening/red/hard"
    for i, sc in enumerate(S.SUBCELLS):
        lo, hi = S.STAGES[sc[0]]
        for j in range(30):
            t = S.target_ply(S.NS_STUDY, j, sc)
            assert lo <= t <= hi and t % 2 == (0 if sc[1] == "red" else 1)
        assert S.hard_colour(sc) == (sc[1] if sc[2] == "hard" else S.other(sc[1]))
    assert S.next_subcell(-1, {}) == 0
    assert S.next_subcell(3, {4: True, 5: True}) == 6
    assert S.next_subcell(11, {}) == 0
    assert S.next_subcell(0, {i: True for i in range(12)}) is None
    seeds = {S.hard_seeds(S.NS_STUDY, j, c, p)["search"] for j in range(20) for c in S.COLOURS for p in range(4, 60)}
    assert len(seeds) == 20 * 2 * 56
    assert sum(S.QUOTA["study"][sc[0]] for sc in S.SUBCELLS) == 480
    assert sum(S.QUOTA["smoke"][sc[0]] for sc in S.SUBCELLS) == 40


# ───────────────────────────────────────────── the freeze ─────────────────────────────────────────────

def _fake_generation(tmp: pathlib.Path, n_slots: int = 8, terminal=(), tamper=None) -> pathlib.Path:
    sched = S.load_schedule()
    pool = sched["pools"]["smoke"]
    prev, filled, counts, slots = -1, {}, [0] * 12, []
    for j in range(n_slots):
        idx = S.next_subcell(prev, filled)
        sc = S.SUBCELLS[idx]
        t = S.target_ply(S.NS_SMOKE, j, sc)
        rec = {"slot": j, "subcell": S.subcell_name(sc), "opening_index": pool[j]["index"],
               "hard_colour": S.hard_colour(sc), "target_ply": t, "seconds": 1.0 + j}
        if j in terminal:
            rec["status"] = "TERMINAL"
        else:
            moves = [list(m) for m in pool[j]["moves"]]
            st = S.replay(moves)
            while st.ply < t:
                legal = sorted(tuple(m) for m in st.legal_moves())
                m = legal[(st.ply * 7 + j) % len(legal)]
                moves.append(list(m))
                st = st.apply_move(m)
            rec.update(status="POSITION", moves=moves, key_sha256=S.key_digest(moves))
            counts[idx] += 1
            if counts[idx] >= S.quota("smoke", sc):
                filled[idx] = True
        slots.append(rec)
        prev = idx
    if tamper:
        tamper(slots)
    d = tmp / "gen"
    d.mkdir()
    (d / "slots.jsonl").write_text("".join(json.dumps(s) + "\n" for s in slots))
    (d / "record.json").write_text(json.dumps({"status": "STOP_ATTEMPTS", "startup_seconds": 5.0}))
    return d


def test_freeze_accepts_a_schedule_consistent_generation_and_lists_integrity_items(tmp_path):
    d = _fake_generation(tmp_path, 8, terminal=(2,))
    doc = R.freeze("smoke", d)
    assert len(doc["positions"]) == 7
    assert all(p["ply"] == len(p["moves"]) for p in doc["positions"])
    assert len(doc["integrity"]["i1"]) == 5 and len(doc["integrity"]["i2"]) == 5
    movers = [r["mover"] for r in doc["integrity_replay"]]
    assert movers.count("hard") == 5 and movers.count("teacher") == 5
    for r in doc["integrity_replay"]:
        p = next(x for x in doc["positions"] if x["slot"] == r["slot"])
        assert r["moves_before"] == p["moves"][:r["ply"]] and r["recorded"] == p["moves"][r["ply"]]
        assert r["ply"] >= 4 and ("seeds" in r) == (r["mover"] == "hard")
    assert set(doc["code_sha256"]) == set(R.CODE)


@pytest.mark.parametrize("name,tamper", [
    ("wrong subcell", lambda s: s[3].update(subcell="late/red/hard")),
    ("wrong target", lambda s: s[4].update(target_ply=s[4]["target_ply"] + 2)),
    ("wrong target on a TERMINAL slot", lambda s: s[2].update(target_ply=s[2]["target_ply"] + 2)),
    ("wrong Hard colour", lambda s: s[3].update(hard_colour=S.other(s[3]["hard_colour"]))),
    ("moves past the target", lambda s: s[1].update(moves=s[1]["moves"] + [[0, 5]])),
    ("moves kept for TERMINAL", lambda s: s[2].update(moves=[[1, 1]])),
    ("repeated key", lambda s: s[5].update(moves=s[0]["moves"], key_sha256=s[0]["key_sha256"])),
    ("opening changed", lambda s: s[0]["moves"].__setitem__(0, [5, 5])),
])
def test_freeze_voids_on_any_inconsistency(tmp_path, name, tamper):
    d = _fake_generation(tmp_path, 8, terminal=(2,), tamper=tamper)
    with pytest.raises((R.Void, ValueError)):
        R.freeze("smoke", d)


# ───────────────────────────────────────────── the analyser ─────────────────────────────────────────────

def _ranking(entries, keep, final=False, weight=53.0, index=0):
    """entries: (move, prior, q, N). Ranked exactly as the shipped rank(): score, then prior, then (row, col)."""
    surv = []
    for m, p, q, n in entries:
        W = weight * (q + 1) / 2
        surv.append({"move": m, "prior": p, "N": n, "q": q, "L": math.log(p), "W": W, "S": math.log(p) + W})
    order = sorted(surv, key=lambda e: (-e["S"], -e["prior"], AN._rc(e["move"])))
    for i, e in enumerate(order):
        e["rank"] = i + 1
        e["kept"] = i < keep
    return {"index": index, "final": final, "survivors": order}


def test_fate_equal_prior_rerank_prior_term_low_q_ties_cut_and_final():
    # T = 5,5: highest q, tiny prior -> dropped by the real ranking, kept with equal priors: PRIOR_TERM.
    r1 = _ranking([("1,1", 0.4, 0.0, 3), ("2,2", 0.3, 0.05, 3), ("3,3", 0.2, -0.1, 3), ("5,5", 0.001, 0.2, 3)], keep=2)
    assert not next(e for e in r1["survivors"] if e["move"] == "5,5")["kept"]
    row = {"rankings": [r1, _ranking([("1,1", 0.4, 0.0, 9), ("2,2", 0.3, 0.05, 9)], 1, final=True, index=1)]}
    f = AN.fate("5,5", row)
    assert f["class"] == "PRIOR_TERM" and f["stage"] == "ELIM-1" and f["visits"] == 3 and f["q_rank"] == 1
    # T = 3,3: lowest q -> LOW_Q.
    assert AN.fate("3,3", row)["class"] == "LOW_Q"
    # Ties in W: the shipped tie-break with equal priors is (row, col) ascending.
    r2 = _ranking([("1,1", 0.5, 0.1, 3), ("4,4", 0.3, 0.1, 3), ("2,2", 0.01, 0.1, 3), ("6,6", 0.1, -0.5, 3)], keep=2)
    row2 = {"rankings": [r2, _ranking([("1,1", 0.5, 0.1, 9), ("4,4", 0.3, 0.1, 9)], 1, final=True, index=1)]}
    assert AN.fate("2,2", row2)["class"] == "PRIOR_TERM"            # (2,2) precedes (4,4) at equal W
    r3 = _ranking([("1,1", 0.5, 0.1, 3), ("4,4", 0.3, 0.1, 3), ("8,8", 0.01, 0.1, 3), ("6,6", 0.1, -0.5, 3)], keep=2)
    row3 = {"rankings": [r3, _ranking([("1,1", 0.5, 0.1, 9), ("4,4", 0.3, 0.1, 9)], 1, final=True, index=1)]}
    assert AN.fate("8,8", row3)["class"] == "LOW_Q"                 # (8,8) follows both at equal W
    # FINAL: T has the better q, the prior term decided.
    fin = _ranking([("1,1", 0.6, 0.0, 49), ("7,7", 0.01, 0.1, 49)], 1, final=True, index=1)
    row4 = {"rankings": [_ranking([("1,1", 0.6, 0.0, 3), ("7,7", 0.01, 0.1, 3)], 2), fin]}
    f4 = AN.fate("7,7", row4)
    assert f4["stage"] == "FINAL" and f4["class"] == "PRIOR_TERM" and f4["visits"] == 49
    assert AN.fate("9,9", row4)["class"] == "CUT"


def _orow(seed, visits, p):
    return {"seed": seed, "visits": visits, "readout_p": p}


def test_opening_classes_per_seed_with_co_leaders_and_the_row_col_tie_break():
    v1 = {"3,3": 80, "2,2": 80, "5,5": 40}
    p1 = {"3,3": 0.4, "2,2": 0.4, "5,5": 0.2, "9,9": 0.0}
    v2 = {"3,3": 90, "5,5": 110}
    p2 = {"3,3": 0.45, "5,5": 0.55, "2,2": 0.0}
    oc = AN.opening_contrib("2,2", [_orow(1, v1, p1), _orow(2, v2, p2)])
    assert [s["class"] for s in oc["per_seed"]] == ["CO_LEADER_TIE_T", "UNVISITED"]
    assert math.isclose(oc["contrib"]["CO_LEADER_TIE_T"], 0.3) and math.isclose(oc["contrib"]["UNVISITED"], 0.5)
    assert math.isclose(oc["q_T"], 0.2)
    oc3 = AN.opening_contrib("3,3", [_orow(1, v1, p1), _orow(2, v2, p2)])
    assert [s["class"] for s in oc3["per_seed"]] == ["CO_LEADER_TIE_OTHER", "MINOR"]
    oc5 = AN.opening_contrib("5,5", [_orow(1, v1, p1), _orow(2, v2, p2)])
    assert [s["class"] for s in oc5["per_seed"]] == ["MINOR", "LEADER"]
    assert math.isclose(oc5["contrib"]["LEADER"], 0.225)


def test_tactical_verdicts_and_the_rule_with_unknowns():
    assert AN.verdict("UNREFUTED_F12", "REFUTED_F12") == "HARD_REFUTED_TEACHER_UNREFUTED_F12"
    assert AN.verdict("PROVEN_WIN", "REFUTED_F12") == "HARD_REFUTED_TEACHER_UNREFUTED_F12"
    assert AN.verdict("REFUTED_F12", "UNREFUTED_F12") == "TEACHER_REFUTED_HARD_UNREFUTED_F12"
    assert AN.verdict("REFUTED_F12", "REFUTED_F12") == "BOTH_REFUTED_F12"
    assert AN.verdict("UNREFUTED_F12", "UNREFUTED_F12") == "BOTH_UNREFUTED_F12"
    assert AN.verdict("CAPPED", "REFUTED_F12") == "UNKNOWN"
    assert AN.possible_positive("CAPPED", "REFUTED_F12") and AN.possible_positive("UNREFUTED_F12", "UNVERIFIED")
    assert not AN.possible_positive("REFUTED_F12", "UNVERIFIED") and not AN.possible_positive("UNVERIFIED", "UNREFUTED_F12")
    assert AN.tactical_rule(12, 0, 320, 0)["verdict"] == "TACTICAL_ROUTE"
    assert AN.tactical_rule(11, 0, 320, 0)["verdict"] == "UNRESOLVED"
    assert AN.tactical_rule(1, 1, 320, 0)["verdict"] == "NO_TACTICAL_ROUTE"
    assert AN.tactical_rule(1, 2, 320, 0)["verdict"] == "UNRESOLVED", "unknowns that could move the bound"
    assert AN.tactical_rule(0, 0, 320, 3)["verdict"] == "VOID"
    assert round(AN.cp_upper(0, 320), 4) == 0.0093 and round(AN.cp_upper(2, 320), 4) == 0.0195


def test_share_rule_underpowered_led_and_mixed():
    assert AN.share_rule({"CUT": 5, "PRIOR_TERM": 10, "LOW_Q": 40}, 55)["verdict"] == "UNDERPOWERED"
    assert AN.share_rule({"CUT": 5, "PRIOR_TERM": 15, "LOW_Q": 140}, 160)["verdict"] == "LOW_Q_LED"
    assert AN.share_rule({"CUT": 5, "PRIOR_TERM": 120, "LOW_Q": 35}, 160)["verdict"] == "PRIOR_TERM_LED"
    assert AN.share_rule({"CUT": 30, "PRIOR_TERM": 50, "LOW_Q": 80}, 160)["verdict"] == "MIXED"


def test_analyse_end_to_end_on_synthetic_rows():
    r1 = _ranking([("1,1", 0.4, 0.0, 3), ("2,2", 0.3, 0.05, 3), ("3,3", 0.2, -0.1, 3), ("5,5", 0.001, 0.2, 3)], keep=2)
    fin = _ranking([("1,1", 0.4, 0.0, 9), ("2,2", 0.3, 0.05, 9)], 1, final=True, index=1)
    legal = [[1, 1], [2, 2], [3, 3], [5, 5]]
    m1 = {"kind": "M1", "id": "", "legal": legal, "shipped": [0.4, 0.3, 0.2, 0.001]}
    hard, positions, scores, adj = {}, [], {}, []
    for i in range(3):
        pid = f"pos {i:04d}"
        positions.append({"id": pid, "ply": 30, "colour": "red", "role": "hard"})
        choice = [1, 1] if fin["survivors"][0]["move"] == "1,1" else [2, 2]
        hard[pid] = {"m1": {**m1, "id": pid}, "search": {s: {"rankings": [r1, fin], "choice": choice, "seed": s} for s in (1, 2)}}
        scores[pid] = {"T": [5, 5]}
        adj += [{"id": pid, "label": "T", "status": "UNREFUTED_F12"}, {"id": pid, "label": "S", "status": "REFUTED_F12" if i == 0 else "UNVERIFIED"}]
    res = AN.analyse({"positions": positions}, {"scores": scores}, hard, {"results": adj, "wiring": {"ok": True}})
    assert res["fate"]["rule"]["verdict"] == "UNDERPOWERED"
    assert res["fate"]["rule"]["classes"]["PRIOR_TERM"]["n"] == 3
    q = res["q2"]["rule"]
    assert (q["K"], q["U"], q["N"]) == (1, 2, 3)


# ───────────────────────────────────────────── adjudication ─────────────────────────────────────────────

def test_impl_status_and_combine():
    assert ADJ.impl_status({"refuted": True}, None) == ("REFUTED_F12", "NOT")
    assert ADJ.impl_status({"refuted": False}, {"applicable": False}) == ("UNREFUTED_F12", "NA")
    assert ADJ.impl_status({"refuted": False}, {"win": True}) == ("PROVEN_WIN", "PROVEN")
    assert ADJ.impl_status({"refuted": False}, {"timeout": True}) == ("UNREFUTED_F12", "UNKNOWN")
    assert ADJ.impl_status({"capped": True}, None)[0] == "CAPPED"
    assert ADJ.impl_status({"timeout": True}, None)[0] == "UNVERIFIED"
    assert ADJ.impl_status({"mover_won": True}, None)[0] == "PROVEN_WIN"
    assert ADJ.combine(("REFUTED_F12", "NOT"), ("REFUTED_F12", "NOT"))["status"] == "REFUTED_F12"
    assert ADJ.combine(("REFUTED_F12", "NOT"), ("UNREFUTED_F12", "NA"))["status"] == "DISPUTED"
    assert ADJ.combine(("CAPPED", "UNKNOWN"), ("REFUTED_F12", "NOT"))["status"] == "CAPPED"
    assert ADJ.combine(("UNREFUTED_F12", "NA"), ("UNVERIFIED", "UNKNOWN"))["status"] == "UNVERIFIED"
    assert ADJ.combine(("UNREFUTED_F12", "UNKNOWN"), ("PROVEN_WIN", "PROVEN")) == {"status": "UNREFUTED_F12", "win": "UNKNOWN"}
    assert ADJ.combine(("UNREFUTED_F12", "NOT"), ("PROVEN_WIN", "PROVEN"))["status"] == "DISPUTED"


def test_run_queue_caps_errors_and_the_deadline(tmp_path):
    code = {"ok": "import json; print(json.dumps({'refuted': True}))", "slow": "import time; time.sleep(5)",
            "bad": "import sys; sys.exit(1)"}
    jobs = [{"c": "ok"}, {"c": "slow"}, {"c": "bad"}]
    out = ADJ.run_queue(jobs, lambda j: [sys.executable, "-c", code[j["c"]]], workers=3, cap_s=1.0, root=tmp_path)
    assert out[0]["refuted"] is True and out[1].get("timeout") and "error" in out[2]
    t = [0.0]
    out2 = ADJ.run_queue([{"c": "ok"}] * 3, lambda j: [sys.executable, "-c", code[j["c"]]], workers=1, deadline=0.0,
                         clock=lambda: t[0], root=tmp_path)
    assert all(o.get("not_started") for o in out2)


def test_refutation_checks_first_and_win_checks_only_for_unrefuted_moves():
    calls = []

    def fake_run(jobs, cmd, **kw):
        calls.append([(j["id"], j["label"], j["impl"], j["kind"]) for j in jobs])
        return [{"refuted": j["label"] == "S"} if j["kind"] == "refute" else {"applicable": False} for j in jobs]
    items = [{"id": "p0", "label": "T", "moves": [], "move": [1, 1]}, {"id": "p0", "label": "S", "moves": [], "move": [2, 2]}]
    res = ADJ.adjudicate_moves(items, run=fake_run)
    assert all(k == "refute" for *_, k in calls[0]) and len(calls[0]) == 4
    assert calls[1] == [("p0", "T", "py", "win"), ("p0", "T", "js", "win")]
    assert [r["status"] for r in res["results"]] == ["UNREFUTED_F12", "REFUTED_F12"]


def test_python_check_reproduces_two_committed_L3_labels():
    fx = {it["id"]: it for it in json.loads((ROOT / ADJ.FIXTURES[0]).read_text())["items"]}
    it = fx["black/game 6/L3"]
    assert ADJ.check_move({"moves": it["moves"], "move": [9, 10], "kind": "refute"})["refuted"] is False
    assert ADJ.check_move({"moves": it["moves"], "move": [1, 0], "kind": "refute"})["refuted"] is True


def test_wiring_controls_are_12_L3_fixtures_with_one_A_and_one_deep_L_reply():
    c = ADJ.wiring_controls()
    assert len(c) == 24 and len({x["id"] for x in c}) == 12
    assert all(x["id"].endswith("/L3") for x in c)
    assert sum(x["id"].startswith("black/") for x in c) == 12 and sum(x["id"].startswith("red/") for x in c) == 12
    assert {x["expect"] for x in c if x["label"] == "control A"} == {"UNREFUTED_F12"}


# ───────────────────────────────────────────── pricing and the stage driver ─────────────────────────────────────────────

def test_price_adjudication_classes():
    tasks = [{"id": "p0", "label": "T", "impl": i, "kind": "refute", "seconds": 2.0, "outcome": "done"} for i in ("py", "js")]
    ok = R.price_adjudication(tasks, ["UNREFUTED_F12"], 100.0)
    assert ok["class"] == "ADJ_OK" and ok["per_move_mean_s"] == 4.0
    assert R.price_adjudication(tasks, ["UNVERIFIED"], 100.0)["class"] == "ADJ_WEAK"
    slow = [{**t, "outcome": "timeout"} for t in tasks]
    assert R.price_adjudication(slow, ["UNVERIFIED"], 100.0)["class"] == "ADJ_TOO_COSTLY"


def test_price_generation_by_role_and_unestablished_yield():
    slots = []
    for st, t in (("opening", 12), ("middle", 30), ("late", 50)):
        for co in S.COLOURS:
            for ro in S.ROLES:
                slots.append({"subcell": f"{st}/{co}/{ro}", "status": "POSITION", "target_ply": t, "seconds": 0.64 * (t - 4)})
                slots.append({"subcell": f"{st}/{co}/{ro}", "status": "TERMINAL", "target_ply": t, "seconds": 10.0})
    g = R.price_generation(slots, 30.0)
    assert set(g["by_role"]) == {"hard", "teacher"} and g["projection_s"] > 0
    assert math.isclose(g["per_ply_s"], 0.64)
    late = [s for s in slots if not (s["subcell"].startswith("late/") and s["subcell"].endswith("/teacher") and s["status"] == "POSITION")]
    g2 = R.price_generation(late, 30.0)
    assert g2["projection_s"] is None and g2["launch_ok"] is False


# ── fix 1 (user's smoke approval 2026-12-01): missing data is UNESTABLISHED, never LAUNCH_OK or ADJ_OK ──

def _gen_slots():
    slots = []
    for st, t in (("opening", 12), ("middle", 30), ("late", 50)):
        for co in S.COLOURS:
            for ro in S.ROLES:
                slots.append({"subcell": f"{st}/{co}/{ro}", "status": "POSITION", "target_ply": t, "seconds": 0.01 * (t - 4)})
    return slots


def test_price_generation_cheap_and_complete_is_launch_ok():
    g = R.price_generation(_gen_slots(), 30.0)
    assert g["established"] and g["unestablished"] == [] and g["launch_ok"] is True
    assert all(v is not None for v in g["by_role"].values())


@pytest.mark.parametrize("drop, reason", [
    (lambda s: s["subcell"].startswith("middle/") and s["subcell"].endswith("/hard"), "middle/hard: no attempt"),
    (lambda s: s["subcell"].startswith("opening/") and s["subcell"].endswith("/teacher") and s["status"] == "POSITION", None),
])
def test_price_generation_missing_group_is_unestablished_even_when_cheap(drop, reason):
    slots = _gen_slots()
    if reason is None:     # attempts but no usable position: replace the group's positions with TERMINAL slots
        slots = [({**s, "status": "TERMINAL", "seconds": 1.0} if drop(s) else s) for s in slots]
        reason = "opening/teacher: no usable position"
    else:
        slots = [s for s in slots if not drop(s)]
    g = R.price_generation(slots, 30.0)
    assert reason in g["unestablished"]
    assert g["projection_s"] is None and g["launch_ok"] is False and g["established"] is False
    role = reason.split(":")[0].split("/")[1]
    assert g["by_role"][role] is None and g["groups"][reason.split(":")[0]]["projected_s"] is None
    other = "teacher" if role == "hard" else "hard"
    assert g["by_role"][other] is not None


def test_price_generation_no_positions_at_all_is_unestablished():
    slots = [{**s, "status": "TERMINAL", "seconds": 1.0} for s in _gen_slots()]
    g = R.price_generation(slots, 30.0)
    assert g["per_ply_s"] is None and "per-ply time: no usable position" in g["unestablished"]
    assert g["projection_s"] is None and g["launch_ok"] is False
    assert R.price_generation([], 30.0)["launch_ok"] is False


def test_price_measurement_missing_mode_or_teacher_is_unestablished():
    both = [{"ply": 30, "seconds": 1.0}, {"ply": 10, "seconds": 0.5}]
    ok = R.price_measurement(both, 4.0, 2, 60.0)
    assert ok["established"] and ok["projection_s"] > 0 and ok["launch_ok"] is True
    for rows, n, reason in ((both[1:], 2, "halving"), (both[:1], 2, "PUCT"), ([], 0, "teacher")):
        m = R.price_measurement(rows, 4.0, n, 60.0)
        assert any(u.startswith(reason) for u in m["unestablished"]), m["unestablished"]
        assert m["projection_s"] is None and m["launch_ok"] is False


def _task(i, lab, impl, kind, s, outcome="done"):
    return {"id": i, "label": lab, "impl": impl, "kind": kind, "seconds": s, "outcome": outcome}


def test_price_adjudication_no_study_move_reached_is_unestablished():
    ctrl = [_task("black/game 6/L3", "control A", i, "refute", 1.0) for i in ("py", "js")]
    tes = [_task("p0", "T=S", i, "refute", 1.0) for i in ("py", "js")]
    cut = [_task("p1", lab, i, "refute", 0.0, "deadline") for lab in ("T", "S") for i in ("py", "js")]
    half = [_task("p2", "T", "py", "refute", 1.0), _task("p2", "T", "js", "refute", 3.0, "deadline")]
    for tasks in ([], ctrl, tes, ctrl + tes, cut, tes + cut, half):
        a = R.price_adjudication(tasks, [], 100.0)
        assert a["class"] == R.ADJ_UNESTABLISHED and a["projection_s"] is None and a["established"] is False
        assert a["unestablished"] == ["no study move (T or S) reached adjudication"]
    good = [_task("p3", "S", i, "refute", 2.0) for i in ("py", "js")]
    a = R.price_adjudication(tes + cut + good, [], 100.0)
    assert a["class"] == "ADJ_OK" and a["moves_reached"] == {"T": 0, "S": 1, "T=S": 1}
    assert a["per_move_mean_s"] == 3.0       # (T=S 2.0 + S 4.0) / 2: the deadline-cut moves are not priced


def test_price_adjudication_charges_one_shared_allowance_per_implementation():
    tasks = [_task("p0", "T", "py", "refute", 1.0), _task("p0", "T", "py", "win", 2.0),
             _task("p0", "T", "js", "refute", 300.0), _task("p0", "T", "js", "win", 600.0, "timeout")]
    a = R.price_adjudication(tasks, ["UNREFUTED_F12"], 0.0)
    assert a["per_move_mean_s"] == 3.0 + ADJ.PER_MOVE_CAP_S          # js charged 900 in all, not 300 + 900
    assert a["completion_by_impl"]["py"]["finished"] == 1 and a["completion_by_impl"]["js"]["allowance"] == 1
    assert set(a["completion_by_impl"]["js"]) == {"finished", "node_cap", "allowance", "deadline", "error"}


def test_unestablished_pricing_refuses_generation_and_study_adjudication(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "common_preconditions", lambda *a, **k: None)
    monkeypatch.setattr(R, "committed_unchanged", lambda *a, **k: [])
    monkeypatch.setattr(R, "_frozen", lambda root: (None, {"positions": []}))
    smoke = tmp_path / R.RUN_REL["smoke"]
    smoke.mkdir(parents=True)
    pricing = {"proceed": {"generation_launch_ok": True, "measurement_launch_ok": True,
                           "adjudication_class": R.ADJ_UNESTABLISHED},
               "adjudication": {"class": R.ADJ_UNESTABLISHED, "projection_s": None, "per_move_mean_s": None,
                                "wiring_seconds": 100.0}}
    (smoke / "pricing.json").write_text(json.dumps(pricing))
    a = type("A", (), {"q1_only": False, "node": "node"})()
    with pytest.raises(R.Refused, match="ADJ_UNESTABLISHED"):
        R.run_generate(a, root=tmp_path)
    m = tmp_path / R.RUN_REL["measure"]
    (m / "hard").mkdir(parents=True)
    (m / "record.json").write_text(json.dumps({"status": "COMPLETED"}))
    (m / "teacher.json").write_text(json.dumps({"scores": {}}))
    (m / "hard" / "hard.jsonl").write_text("")
    with pytest.raises(R.Refused, match="needs an established ADJ_OK"):
        R.run_adjudicate(a, root=tmp_path)
    pricing["adjudication"].update({"class": "ADJ_WEAK", "projection_s": 900.0, "per_move_mean_s": 10.0})
    (smoke / "pricing.json").write_text(json.dumps(pricing))
    with pytest.raises(R.Refused, match="ADJ_WEAK"):
        R.run_adjudicate(a, root=tmp_path)
    assert not (tmp_path / R.RUN_REL["generate"]).exists() and not (tmp_path / R.RUN_REL["adjudicate"]).exists()


# ── fix 2 (user's smoke approval 2026-12-01): one 900 s allowance per implementation per move ──

def test_win_check_gets_only_the_allowance_the_refutation_left():
    seen = []

    def fake_run(jobs, cmd, **kw):
        seen.append(jobs)
        if jobs and jobs[0]["kind"] == "refute":
            return [{"refuted": False, "seconds": 100.0 if j["impl"] == "js" else 2.0} for j in jobs]
        return [{"timeout": True, "seconds": j["cap_s"]} for j in jobs]
    items = [{"id": "p0", "label": "T", "moves": [], "move": [1, 1]}]
    res = ADJ.adjudicate_moves(items, run=fake_run, cap_s=900)
    caps = {j["impl"]: j["cap_s"] for j in seen[1]}
    assert caps == {"py": 898.0, "js": 800.0}
    assert all("cap_s" not in j for j in seen[0])
    r = res["results"][0]
    assert (r["status"], r["win"], r["py"], r["js"]) == ("UNREFUTED_F12", "UNKNOWN", "UNREFUTED_F12", "UNREFUTED_F12")
    assert [t["outcome"] for t in res["tasks"]] == ["done", "done", "timeout", "timeout"]


def test_run_queue_per_job_cap_spent_cap_and_deadline_marks(tmp_path):
    code = {"ok": "import json; print(json.dumps({'refuted': False}))", "slow": "import time; time.sleep(5)"}
    cmd = lambda j: [sys.executable, "-c", code[j["c"]]]  # noqa: E731
    out = ADJ.run_queue([{"c": "slow", "cap_s": 0.5}, {"c": "ok", "cap_s": 0.0}, {"c": "ok"}], cmd, workers=3,
                        cap_s=60.0, root=tmp_path)
    assert out[0].get("timeout") and not out[0].get("deadline") and out[0]["seconds"] < 3
    assert out[1] == {"timeout": True, "not_started": True, "seconds": 0.0}
    assert out[2]["refuted"] is False
    t = [0.0]
    out2 = ADJ.run_queue([{"c": "ok"}], cmd, deadline=0.0, clock=lambda: t[0], root=tmp_path)
    assert out2[0].get("deadline") and out2[0].get("not_started")


def test_shared_allowance_end_to_end_preserves_the_refutation_result(tmp_path):
    """Real processes: the refutation finishes in ~0.6 s of a 1.5 s allowance; the win check would take 5 s and is
    killed at the ~0.9 s left. The completed refutation result stands; the implementation's total stays near 1.5 s."""
    code = {"refute": "import json, time; time.sleep(0.6); print(json.dumps({'refuted': False}))",
            "win": "import time; time.sleep(5)"}

    def run(jobs, make_cmd, **kw):
        return ADJ.run_queue(jobs, lambda j: [sys.executable, "-c", code[j["kind"]]], root=tmp_path, **kw)
    items = [{"id": "p0", "label": "S", "moves": [], "move": [3, 3]}]
    res = ADJ.adjudicate_moves(items, run=run, cap_s=1.5)
    r = res["results"][0]
    assert (r["status"], r["win"]) == ("UNREFUTED_F12", "UNKNOWN")
    for impl in ("py", "js"):
        ts = [t for t in res["tasks"] if t["impl"] == impl]
        assert [t["outcome"] for t in ts] == ["done", "timeout"]
        assert sum(t["seconds"] for t in ts) < 1.5 + 0.5


@pytest.mark.parametrize("stage", ["smoke", "generate", "measure", "adjudicate"])
def test_every_stage_refuses_with_its_gate_closed_and_writes_nothing(stage, capsys):
    argv = [stage, "--teacher-python", "x", "--clone-root", "y"]
    assert R.main(argv) == 4
    assert "REFUSED" in capsys.readouterr().err


def test_generate_requires_ADJ_OK_or_the_q1_only_flag():
    src = (ROOT / "scripts/GPU/alphazero/hsp_run.py").read_text()
    assert 'pr["adjudication_class"] != "ADJ_OK" and not a.q1_only' in src


# ───────────────────────────────────────────── the teacher process ─────────────────────────────────────────────

@pytest.mark.parametrize("argv", [
    ["serve", "--stage", "smoke", "--clone-root", "x"],
    ["serve", "--stage", "generate", "--clone-root", "x"],
    ["lockstep", "--stage", "measure", "--positions", "p", "--clone-root", "x", "--out", "OUT"],
    ["score", "--stage", "smoke", "--positions", "p", "--lockstep", "l", "--clone-root", "x", "--out", "OUT"],
])
def test_teacher_refuses_with_gates_closed(argv, tmp_path):
    argv = [str(tmp_path / "o.json") if a == "OUT" else a for a in argv]
    loaded = []
    assert TE.main(argv, load_runtime=lambda c: loaded.append(c)) == 4
    assert not loaded and not (tmp_path / "o.json").exists()


class _FakeBench:
    def __init__(self, legal, prob):
        self.legal, self.prob = legal, prob

    def mirror_policy(self):
        return self.legal, self.prob, 0.123


def test_teacher_move_is_the_argmax_with_the_row_col_tie_rule_and_drops_the_value():
    out = TE.teacher_move(_FakeBench([(5, 5), (2, 9), (2, 3)], [0.2, 0.4, 0.4]))
    assert out["T"] == [2, 3] and "value" not in json.dumps(out) and len(out["top16"]) == 3


def test_teacher_lockstep_voids_above_two_percent_or_on_any_I3_failure(monkeypatch):
    from scripts.GPU.alphazero import htb_bench_teacher as T

    class FB:
        def __init__(self, teacher, twixt):
            pass

        def start(self, moves):
            if moves and moves[0] == [0, 0]:
                raise T.Stop("lockstep", "diverged")
            return {"canon": "c"}
    monkeypatch.setattr(T, "BenchTeacher", FB)
    doc = {"positions": [{"id": f"p{i}", "moves": [[1, 1]]} for i in range(100)], "integrity_replay": []}
    assert TE.lockstep(doc, None, None)["void"] is False
    doc["positions"][0]["moves"] = [[0, 0]]
    doc["positions"][1]["moves"] = [[0, 0]]
    r = TE.lockstep(doc, None, None)
    assert r["void"] is False and r["dropped"] == ["p0", "p1"]
    doc["positions"][2]["moves"] = [[0, 0]]
    assert TE.lockstep(doc, None, None)["void"] is True
    doc2 = {"positions": [{"id": "p", "moves": [[1, 1]]}],
            "integrity_replay": [{"id": "i3", "mover": "teacher", "moves_before": [[0, 0]]}]}
    assert TE.lockstep(doc2, None, None)["void"] is True


def test_teacher_score_skips_dropped_units_and_stops_on_a_canonical_change(monkeypatch):
    from scripts.GPU.alphazero import htb_bench_teacher as T

    class FB(_FakeBench):
        def __init__(self, teacher, twixt):
            super().__init__([(1, 1), (2, 2)], [0.7, 0.3])

        def start(self, moves):
            return {"canon": "c"}
    monkeypatch.setattr(T, "BenchTeacher", FB)
    doc = {"positions": [{"id": "a", "moves": []}, {"id": "b", "moves": []}], "integrity_replay": []}
    lock = {"void": False, "units": {"a": {"ok": True, "canon": "c"}, "b": {"ok": False}}}
    out = TE.score(doc, lock, None, None)
    assert list(out["scores"]) == ["a"] and out["scores"]["a"]["T"] == [1, 1]
    assert list(TE.score(doc, lock, None, None, ids=["b"])["scores"]) == []
    lock["units"]["a"]["canon"] = "other"
    with pytest.raises(TE.Stop):
        TE.score(doc, lock, None, None)
    with pytest.raises(TE.Refused):
        TE.score(doc, {"void": True, "units": {}}, None, None)


# ───────────────────────────────────────────── wrappers ─────────────────────────────────────────────

WRAP = {st: ROOT / f"docs/superpowers/evidence/hard-same-position-{st}-run/01_wrapper.sh" for st in ("smoke", "generate", "measure", "adjudicate")}
LIB = ROOT / "docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"
CAPS = {"smoke": (10790, 10800), "generate": (28790, 28800), "measure": (3590, 3600), "adjudicate": (14390, 14400)}


@pytest.mark.parametrize("stage", list(WRAP))
def test_wrapper_pins_gate_caps_and_stage(stage):
    text = WRAP[stage].read_text()
    assert f"GATE={R.GATE[stage]}" in text
    term, kill = CAPS[stage]
    assert f"TERM_S={term}" in text and f"KILL_S={kill}" in text
    assert f"STAGE={stage}" in text and f"RUN_REL={R.RUN_REL[stage]}" in text
    assert 'source "$W/docs/superpowers/evidence/hard-same-position-build/wrapper_lib.sh"' in text


def test_wrapper_library_checks_and_never_stops_the_product():
    lib = LIB.read_text()
    for needle in ("HEAD is not the one-line opening", "the tree is not clean", "idle_gate wait", "background_compute check",
                   "onnxruntime-node resolves outside this tree", "the teacher clone is not at", "UnrealEditor",
                   S.CARD_SHA256, "4143d1dd", "PREV_PIN", "TESTS_REL=$BUILD_REL/build_tests_r2.txt",
                   "WIRING_REL=$BUILD_REL/wiring_r2.json"):
        assert needle in lib, needle
    assert R.BUILD_TESTS_REL.endswith("/build_tests_r2.txt") and R.WIRING_REL.endswith("/wiring_r2.json")
    assert not re.search(r"\b(pkill|killall|lsof)\b", lib)
    for line in lib.splitlines():
        if "server/index" in line:
            assert "pgrep" in line


def test_later_wrappers_refuse_until_their_previous_stage_is_pinned():
    for st in ("generate", "measure", "adjudicate"):
        assert re.search(r"^PREV_PIN=PENDING$", WRAP[st].read_text(), re.M), st
    assert re.search(r"^PREV_PIN=NONE$", WRAP["smoke"].read_text(), re.M)
    assert 'PENDING) refuse' in LIB.read_text()

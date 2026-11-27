"""Hard defence diagnostic, C2-JS continuation (scheduling only): the shared queue on uneven stub jobs, the cap, the
stop on a disagreement or a crash, the launch order and the two-run coverage check. Stub jobs only; no fixture is
verified here and nothing is written to the evidence directory.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_c2js_continue.py
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

from scripts.GPU.alphazero import hdd_c2js_continue as Q
from scripts.GPU.alphazero import hdd_checks as C

STUB = r"""
import json, sys, time, os
item = json.load(open(sys.argv[1]))["items"][0]
time.sleep(item["sleep"])
if item.get("crash"):
    sys.exit(3)
good = not item.get("bad")
res = {"id": item["id"], "replay_ok": True, "partition_equal": good, "certs_ok": True, "nodes_js": 1,
       "seconds": item["sleep"], "pid": os.getpid()}
open(sys.argv[4], "a").write(json.dumps(res) + "\n")
"""


def stub_cmd(item_f, out_f):
    return [sys.executable, "-c", STUB, str(item_f), "0", "1", str(out_f)]


def _jobs(spec):
    jobs = [{"id": f"j{i}", "class": "L3", "interrupted": False} for i in range(len(spec))]
    items = {f"j{i}": dict(s, id=f"j{i}") for i, s in enumerate(spec)}
    return jobs, items


def _max_concurrency(log):
    ev = sorted([(r["start_s"], 1) for r in log] + [(r["end_s"], -1) for r in log], key=lambda e: (e[0], e[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def test_UNEVEN_JOBS_EACH_RUN_ONCE_IN_ORDER_AND_SHORT_JOBS_DO_NOT_WAIT_FOR_A_LONG_ONE(tmp_path):
    spec = [{"sleep": 3.0}] + [{"sleep": s} for s in (0.1, 0.4, 0.2, 0.1, 0.3, 0.1, 0.5, 0.2, 0.1, 0.3, 0.2)]
    jobs, items = _jobs(spec)
    r = Q.run_queue(jobs, stub_cmd, items, workers=3, cap_s=60, scratch=tmp_path, poll_s=0.02)
    assert r["status"] == "PASS" and r["missing"] == [] and r["failures"] == [] and r["killed"] == []
    assert sorted(x["id"] for x in r["results"]) == sorted(items) and len(r["results"]) == len(items)
    assert sorted(x["id"] for x in r["log"]) == sorted(items)                      # each job launched exactly once
    starts = [x["id"] for x in sorted(r["log"], key=lambda x: x["seq"])]
    assert starts == [j["id"] for j in jobs]                                       # launch order = queue order
    long_end = next(x["end_s"] for x in r["log"] if x["id"] == "j0")
    assert all(x["end_s"] < long_end for x in r["log"] if x["id"] != "j0")         # the other slots kept working
    assert _max_concurrency(r["log"]) <= 3
    assert r["elapsed_s"] < 3.0 + 1.5                                              # not the sum of the shards' work


def test_THE_CAP_KILLS_RUNNING_JOBS_AND_STARTS_NOTHING_NEW(tmp_path):
    jobs, items = _jobs([{"sleep": 30.0}, {"sleep": 30.0}, {"sleep": 0.1}])
    r = Q.run_queue(jobs, stub_cmd, items, workers=2, cap_s=1.0, scratch=tmp_path, poll_s=0.02)
    assert r["status"] == "CAPPED" and r["elapsed_s"] < 3.0
    assert r["killed"] == ["j0", "j1"] and r["never_started"] == ["j2"]
    assert r["missing"] == ["j0", "j1", "j2"] and r["results"] == []
    out = subprocess.run(["pgrep", "-f", "time.sleep\\(item"], capture_output=True, text=True).stdout.split()
    assert not out                                                                 # no stub left running


def test_A_DISAGREEMENT_STOPS_THE_RUN_WITHOUT_RETRY(tmp_path):
    jobs, items = _jobs([{"sleep": 30.0}, {"sleep": 0.2, "bad": True}, {"sleep": 0.1}, {"sleep": 0.1}])
    r = Q.run_queue(jobs, stub_cmd, items, workers=2, cap_s=60, scratch=tmp_path, poll_s=0.02)
    assert r["status"] == "FAIL" and r["stop_detail"] == {"disagreement": "j1"} and r["failures"] == ["j1"]
    assert r["killed"] == ["j0"] and "j3" in r["never_started"] and r["elapsed_s"] < 5
    assert [x["id"] for x in r["log"]].count("j1") == 1


def test_A_VERIFIER_CRASH_STOPS_THE_RUN(tmp_path):
    jobs, items = _jobs([{"sleep": 0.1, "crash": True}, {"sleep": 0.1}, {"sleep": 0.1}])
    r = Q.run_queue(jobs, stub_cmd, items, workers=1, cap_s=60, scratch=tmp_path, poll_s=0.02)
    assert r["status"] == "FAIL" and r["stop_detail"]["exit_code"] == 3 and r["never_started"] == ["j1", "j2"]


def test_QUEUE_ORDER_PUTS_INTERRUPTED_L3_FIRST_THEN_L3_L2_L1():
    ids = [f"r{i:02d}" for i in range(12)]
    cls = dict(zip(ids, ["L1", "L3", "L2", "L1", "L3", "L3", "L2", "L1", "L2", "L3", "L1", "L3"]))
    # 4 shards: shard s took s, s+4, s+8. Shards 1 and 2 were killed; shard 1's first undone item is r05 (L3),
    # shard 2's is r02 (L2) -> must be refused; so make r02 done.
    done = ["r00", "r04", "r08", "r01", "r02", "r03", "r07"]
    first = {"exit_codes": [0, None, None, 0], "results": [{"id": i} for i in done],
             "missing": [i for i in ids if i not in done]}
    # shard 1: r01 done -> r05 interrupted; shard 2: r02 done -> r06 (L2) interrupted -> refused
    with pytest.raises(SystemExit):
        Q.queue_order(first, ids, cls)
    cls2 = dict(cls, r06="L3")
    order = Q.queue_order(first, ids, cls2)
    assert [j["id"] for j in order] == ["r05", "r06", "r09", "r11", "r10"]
    assert [j["interrupted"] for j in order] == [True, True, False, False, False]


def test_COMBINE_REQUIRES_EVERY_ID_EXACTLY_ONCE_AND_NO_DISAGREEMENT():
    def res(i, good=True):
        return {"id": i, "replay_ok": True, "partition_equal": good, "certs_ok": True, "nodes_js": 1}
    ids = ["a", "b", "c"]
    first = {"results": [res("a"), res("b")]}
    assert Q.combine(first, {"results": [res("c")]}, ids)["status"] == "PASS"
    assert Q.combine(first, {"results": [res("c"), res("b")]}, ids)["verified_more_than_once"] == ["b"]
    assert Q.combine(first, {"results": []}, ids)["unverified"] == ["c"]
    assert Q.combine(first, {"results": [res("c", False)]}, ids)["failures"] == ["c"]
    assert Q.combine(first, {"results": [res("c"), res("z")]}, ids)["status"] == "FAIL"


def test_THE_REAL_QUEUE_IS_THE_56_COMMITTED_MISSING_IDS_INTERRUPTED_L3_FIRST():
    assert hashlib.sha256(Q.FIRST_RECORD.read_bytes()).hexdigest() == Q.FIRST_RECORD_SHA256
    first = json.loads(Q.FIRST_RECORD.read_text())
    _, recs, _ = C.load()
    ids = [r["id"] for r in recs]
    cls = {r["id"]: r["class"] for r in recs}
    order = Q.queue_order(first, ids, cls)
    assert sorted(j["id"] for j in order) == sorted(first["missing"]) and len(order) == 56
    inter = [j["id"] for j in order if j["interrupted"]]
    assert sorted(inter) == sorted(["black/game 85/L3", "black/game 244/L3", "black/game 28/L3", "black/game 462/L3",
                                    "black/game 465/L3", "red/game 140/L3", "red/game 570/L3", "red/game 798/L3"])
    assert len(inter) == sum(c is None for c in first["exit_codes"]) == 8      # shard 15 finished before the cap
    assert [j["id"] for j in order[:len(inter)]] == sorted(inter)
    rank = [Q.CLASS_ORDER[j["class"]] for j in order[len(inter):]]
    assert rank == sorted(rank)                                                    # then L3, L2, L1
    assert [j["class"] for j in order].count("L3") == 21


def test_THE_VERIFIER_IS_UNCHANGED_SINCE_THE_FIRST_RUN():
    blob = subprocess.run(["git", "show", "3e7d4fcb:tests/hdd/hdd_verify.mjs"], cwd=C.ROOT, capture_output=True,
                          check=True).stdout
    # Card revision 3 (2026-11-27) appended one export line for the checkpointing driver; nothing else changed.
    from scripts.GPU.alphazero import hdd_c2js_finish as FIN
    assert Q.VERIFIER.read_bytes() == blob + FIN.EXPORT_SUFFIX


def test_THE_REAL_COMMAND_PATH_ON_TWO_ALREADY_VERIFIED_L1_RECORDS(tmp_path):
    """The launch command, run through the queue on two fast L1 records of the first run (into tmp_path, not the
    evidence): the unchanged verifier gives the same result as in the committed record."""
    first = json.loads(Q.FIRST_RECORD.read_text())
    _, recs, _ = C.load()
    items = {r["id"]: r for r in recs}
    old = {x["id"]: x for x in first["results"]}
    pick = sorted(i for i, x in old.items() if x["class_js"] == "L1")[:2]
    jobs = [{"id": i, "class": "L1", "interrupted": False} for i in pick]
    r = Q.run_queue(jobs, Q.node_cmd, items, workers=2, cap_s=120, scratch=tmp_path, poll_s=0.05)
    assert r["status"] == "PASS"
    for x in r["results"]:
        a = {k: v for k, v in x.items() if k != "seconds"}
        b = {k: v for k, v in old[x["id"]].items() if k != "seconds"}
        assert a == b

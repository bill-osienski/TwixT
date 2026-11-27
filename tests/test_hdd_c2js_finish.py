"""Hard defence diagnostic, C2-JS completion (card revision 3): checkpointed verification of the six remaining L3
records. Interrupting and resuming gives the same full reply partition and certificate verdict as an uninterrupted
run (real records already verified by the committed runs, into temp dirs); the stop rules (disagreement, crash,
stall, memory) on stub or tampered jobs; the inputs and the queue. Nothing is written to the evidence directory.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_c2js_finish.py
"""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from scripts.GPU.alphazero import hdd_c2js_finish as F
from scripts.GPU.alphazero import hdd_checks as C

ROOT = C.ROOT
DRV = str(F.DRIVER)
SAME = ("id", "replay_ok", "class_js", "A_js", "partition_equal", "certs_bad", "certs_ok")


@pytest.fixture(scope="module")
def recs():
    _, rs, _ = C.load()
    return {r["id"]: r for r in rs}


@pytest.fixture(scope="module")
def committed():
    return {x["id"]: x for x in F.prior_results()}


def _item(tmp, rec):
    f = tmp / "item.json"
    f.write_text(json.dumps({"items": [rec]}))
    return f


def _node(*args, check=True):
    return subprocess.run(["node", DRV, *map(str, args)], cwd=ROOT, check=check, capture_output=True, text=True)


def _finish(item_f, ck, tmp):
    out = tmp / "out.jsonl"
    if out.exists():
        out.unlink()
    _node("finish", item_f, ck, out)
    return json.loads(out.read_text())


def _lines(ck):
    return sum(len(F.read_lines(f)) for f in ck.glob("replies.*.jsonl"))


def test_THE_VERIFIER_IS_ITS_3E7D4FCB_BYTES_PLUS_ONE_EXPORT_LINE():
    assert F.verifier_unchanged()


def test_THE_INPUTS_ARE_AS_COMMITTED_AND_THE_SIX_ARE_EXACTLY_THE_UNVERIFIED(recs, committed):
    assert F.check_inputs() == []
    assert set(F.SIX) == set(recs) - set(committed) and len(committed) == 188
    assert all(recs[i]["class"] == "L3" for i in F.SIX)


@pytest.mark.parametrize("rid", ["red/game 17/L2", "black/game 6/L3"])
def test_UNINTERRUPTED_SINGLE_WORKER_REPRODUCES_THE_COMMITTED_RESULT_NODES_INCLUDED(tmp_path, recs, committed, rid):
    """One worker, no interruption: the same Search over the replies in partition()'s order, so even the node
    count equals the committed verifyItem result."""
    item_f, ck = _item(tmp_path, recs[rid]), tmp_path / "ck"
    _node("meta", item_f, ck)
    _node("work", item_f, ck, 0)
    got = _finish(item_f, ck, tmp_path)
    want = committed[rid]
    assert {k: got[k] for k in SAME} == {k: want[k] for k in SAME}
    assert got["nodes_js"] == want["nodes_js"] and F.ok(got)


@pytest.mark.parametrize("rid", ["red/game 17/L2", "black/game 6/L3"])
def test_SIGKILL_MID_RUN_THEN_RESUME_GIVES_THE_SAME_PARTITION_AND_CERTIFICATE_VERDICT(tmp_path, recs, committed, rid):
    """Three workers share the replies; all are SIGKILLed mid-run (a reply in progress is lost), a torn line is
    appended, stale claims are released, and new workers resume. The partition and certificate verdict equal the
    committed uninterrupted result."""
    item_f, ck = _item(tmp_path, recs[rid]), tmp_path / "ck"
    _node("meta", item_f, ck)
    ps = [subprocess.Popen(["node", DRV, "work", str(item_f), str(ck), str(w)], cwd=ROOT, start_new_session=True)
          for w in range(3)]
    t0 = time.time()
    while _lines(ck) < 40 and time.time() - t0 < 300:
        time.sleep(0.2)
    for p in ps:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    n_before = _lines(ck)
    assert ps[0].returncode == -signal.SIGKILL and 40 <= n_before
    with open(ck / "replies.0.jsonl", "a") as f:
        f.write('{"id": "torn')                                           # a write cut by the kill
    claims = len(list((ck / "claims").iterdir()))
    rel = json.loads(_node("release", item_f, ck).stdout)
    assert rel["released"] == claims - n_before                           # in-progress replies are re-claimable
    for w in (3, 4):                                                      # resume with fresh worker numbers
        _node("work", item_f, ck, w)
    got = _finish(item_f, ck, tmp_path)
    assert {k: got[k] for k in SAME} == {k: committed[rid][k] for k in SAME} and F.ok(got)
    lines = [x for f in ck.glob("replies.*.jsonl") for x in F.read_lines(f)]
    assert len(lines) == len({x["i"] for x in lines})                     # every reply decided exactly once


def test_REPEATED_STOP_AND_RESUME_AND_HEAP_RESETS_GIVE_THE_SAME_RESULT(tmp_path, recs, committed):
    rid = "red/game 17/L2"
    item_f, ck = _item(tmp_path, recs[rid]), tmp_path / "ck"
    _node("meta", item_f, ck)
    w = 0
    while _node("finish", item_f, ck, tmp_path / "o.jsonl", check=False).returncode != 0:
        _node("work", item_f, ck, w, "--stop-after", 60, "--reset-heap-mb", 0)   # a fresh Search before every reply
        w += 1
        assert w < 50
    got = json.loads((tmp_path / "o.jsonl").read_text().splitlines()[-1])
    assert w >= 5 and {k: got[k] for k in SAME} == {k: committed[rid][k] for k in SAME}


def test_FINISH_REFUSES_AN_INCOMPLETE_RECORD_AND_DISAGREEING_DUPLICATES(tmp_path, recs):
    rid = "black/game 1/L1" if "black/game 1/L1" in recs else sorted(i for i in recs if i.endswith("/L1"))[0]
    item_f, ck = _item(tmp_path, recs[rid]), tmp_path / "ck"
    _node("meta", item_f, ck)
    _node("work", item_f, ck, 0, "--stop-after", 5)
    r = _node("finish", item_f, ck, tmp_path / "o.jsonl", check=False)
    assert r.returncode == 4 and json.loads(r.stderr)["replies_missing"] > 0
    x = F.read_lines(ck / "replies.0.jsonl")[0]
    with open(ck / "replies.9.jsonl", "w") as f:
        f.write(json.dumps(dict(x, lost=not x["lost"])) + "\n")
    r = _node("finish", item_f, ck, tmp_path / "o.jsonl", check=False)
    assert r.returncode != 0 and "disagreeing checkpoint lines" in r.stderr


def test_A_CHECKPOINT_FROM_ANOTHER_VERIFIER_IS_REFUSED(tmp_path, recs):
    rid = sorted(i for i in recs if i.endswith("/L1"))[0]
    item_f, ck = _item(tmp_path, recs[rid]), tmp_path / "ck"
    _node("work", item_f, ck, 0, "--stop-after", 2)
    x = F.read_lines(ck / "replies.0.jsonl")[0]
    with open(ck / "replies.0.jsonl", "a") as f:
        f.write(json.dumps(dict(x, i=999, verifier_sha="0" * 64)) + "\n")
    r = _node("work", item_f, ck, 1, check=False)
    assert r.returncode != 0 and "line for" in r.stderr


# ---------------------------------------------------------------------- the orchestrator's stop rules

def _stub_cmd(behaviour):
    """A stub job per behaviour: 'ok' exits 0 at once, 'crash' exits 3, 'sleep' sleeps (no CPU)."""
    def cmd(job, item_f, ckpt):
        b = behaviour(job)
        code = {"ok": "pass", "crash": "import sys; sys.exit(3)", "sleep": "import time; time.sleep(60)",
                "spin": "import time\nt=time.time()\nwhile time.time()-t<3: pass"}[b]
        return [sys.executable, "-c", code]
    return cmd


def _items(recs, n=2):
    ids = sorted(i for i in recs if i.endswith("/L1"))[:n]
    return {i: recs[i] for i in ids}


def test_QUEUE_RUNS_EVERY_JOB_ONCE_ROUND_ROBIN(tmp_path, recs):
    items = _items(recs)
    jobs = F.make_jobs(list(items), 3)
    q = F.run_queue(jobs, items, tmp_path, cmd_for=_stub_cmd(lambda j: "ok"), slots=2, poll_s=0.02,
                    release=False)
    assert q["status"] == "DONE" and len(q["log"]) == len(jobs) == 2 + 6
    started = [(x["id"], x["job"], x.get("worker")) for x in sorted(q["log"], key=lambda x: x["seq"])]
    assert started == [(j["id"], j["job"], j.get("worker")) for j in jobs]
    assert [j["job"] for j in jobs[:2]] == ["meta", "meta"] and [j["worker"] for j in jobs[2:4]] == [0, 0]
    assert (tmp_path / "status.json").exists() and (tmp_path / "status.jsonl").exists()


def test_A_CRASH_STOPS_EVERYTHING_WITHOUT_RETRY(tmp_path, recs):
    items = _items(recs)
    jobs = F.make_jobs(list(items), 3)
    q = F.run_queue(jobs, items, tmp_path, cmd_for=_stub_cmd(lambda j: "crash" if j.get("worker") == 0 else "sleep"),
                    slots=4, poll_s=0.02, release=False)
    assert q["status"] == "CRASH" and q["stop_detail"]["exit_code"] == 3
    assert q["never_started"] and q["killed"]
    assert sum(1 for x in q["log"] if x.get("worker") == 0 and x["id"] == q["stop_detail"]["id"]) == 1


def test_A_JOB_WHOSE_CPU_TIME_STOPS_ADVANCING_IS_A_STALL(tmp_path, recs):
    items = _items(recs, 1)
    jobs = F.make_jobs(list(items), 1)
    q = F.run_queue(jobs, items, tmp_path, cmd_for=_stub_cmd(lambda j: "ok" if j["job"] == "meta" else "sleep"),
                    slots=2, poll_s=0.05, stall_s=1.0, release=False)
    assert q["status"] == "STALL" and q["stop_detail"]["job"] == "work" and q["elapsed_s"] < 10


def test_A_BUSY_JOB_IS_NOT_A_STALL(tmp_path, recs):
    items = _items(recs, 1)
    jobs = F.make_jobs(list(items), 1)
    q = F.run_queue(jobs, items, tmp_path, cmd_for=_stub_cmd(lambda j: "ok" if j["job"] == "meta" else "spin"),
                    slots=2, poll_s=0.05, stall_s=1.0, release=False)
    assert q["status"] == "DONE"


def test_LOW_FREE_MEMORY_STOPS_THE_RUN(tmp_path, recs):
    items = _items(recs, 1)
    q = F.run_queue(F.make_jobs(list(items), 1), items, tmp_path, cmd_for=_stub_cmd(lambda j: "sleep"), slots=2,
                    poll_s=0.02, mem_of=lambda: 5, release=False)
    assert q["status"] == "MEMORY" and q["stop_detail"] == {"free_mem_pct": 5} and len(q["killed"]) == 2


def test_A_DISAGREEMENT_IN_A_CHECKPOINT_STOPS_THE_RUN(tmp_path, recs):
    """A real L1 record with one stored L reply relabelled A: the first checkpoint for it stops the run."""
    rid = sorted(i for i in recs if i.endswith("/L1"))[0]
    rec = json.loads(json.dumps(recs[rid]))
    moved = rec["L"].pop(0)
    rec["A"].append(moved)
    q = F.run_queue(F.make_jobs([rid], 1), {rid: rec}, tmp_path, slots=2, poll_s=0.05)
    assert q["status"] == "DISAGREEMENT" and q["stop_detail"]["reply"] == moved
    assert q["stop_detail"]["lost_js"] is True and q["stop_detail"]["stored"] == "A"


def test_THE_REAL_QUEUE_RUNS_A_VERIFIED_RECORD_TO_THE_COMMITTED_RESULT(tmp_path, recs, committed):
    """The launch path (node with the heap flag, claims, release, finish) on one verified L2 record."""
    rid = "red/game 17/L2"
    items = {rid: recs[rid]}
    q = F.run_queue(F.make_jobs([rid], 3), items, tmp_path, slots=4, poll_s=0.1)
    assert q["status"] == "DONE" and all(x["exit_code"] == 0 for x in q["log"])
    got = F.finish_all(items, q, tmp_path)[0]
    assert {k: got[k] for k in SAME} == {k: committed[rid][k] for k in SAME}


def test_COMBINE_NEEDS_EVERY_ID_EXACTLY_ONCE_AND_NO_DISAGREEMENT():
    def r(i, good=True):
        return {"id": i, "replay_ok": True, "partition_equal": good, "certs_ok": True}
    assert F.combine([r("a"), r("b")], [r("c")], ["a", "b", "c"])["status"] == "PASS"
    assert F.combine([r("a"), r("b")], [r("b")], ["a", "b", "c"])["unverified"] == ["c"]
    assert F.combine([r("a"), r("b")], [r("c"), r("b")], ["a", "b", "c"])["verified_more_than_once"] == ["b"]
    assert F.combine([r("a"), r("b")], [r("c", False)], ["a", "b", "c"])["failures"] == ["c"]
    assert F.combine([r("a"), r("b")], [r("c"), r("z")], ["a", "b", "c"])["status"] == "FAIL"

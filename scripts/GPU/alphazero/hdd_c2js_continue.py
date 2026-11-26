"""Hard defence diagnostic: the one approved continuation of C2-JS (2026-11-26, after Post-closure entry 86).

Scheduling only. The committed C2-JS record (checks/c2js.json at 3e7d4fcb, CAPPED) lists 56 records as missing. This
verifies exactly those 56 with the UNCHANGED verifier tests/hdd/hdd_verify.mjs, one Node process per record, from a
shared queue (a free slot takes the next record as soon as one finishes), under its own fixed 4 h wall cap. Order:
the L3 records interrupted at the first run's cap, then the remaining L3, then L2, then L1 (each group by id).

The fixtures, labels, certificates and the original 138 results are read, never written. Evidence, create-only:
checks/c2js_continuation.json (this run) and checks/c2js_combined.json (both runs together must cover all 194 record
ids exactly once, with no disagreement). A cap, a disagreement or a verifier crash stops the run (running jobs are
killed, nothing new starts) and the evidence is written; there is no retry.

    PYTHONPATH=. .venv/bin/python -m scripts.GPU.alphazero.hdd_c2js_continue [--workers 16]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Sequence

from . import hdd_checks as C

CAP_S = 4 * 3600
POLL_S = 0.25
VERIFIER = C.ROOT / "tests/hdd/hdd_verify.mjs"
FIRST_RECORD = C.EV / "checks/c2js.json"
FIRST_RECORD_SHA256 = "7d83644b82e5531a8463a518deb697563fc507d360f8e505bd1732542018a00d"   # committed at 3e7d4fcb
FIXTURES_SHA256 = "c54ace24d63acb562f696c1cbd0033c1ff0968ee4e76caf93ba336dce544fb29"
CERTIFICATES_SHA256 = "d761c08b534d6a03eec10babc763e205077b9e69dd40f1f15b9750b8377bd1ef"
CLASS_ORDER = {"L3": 1, "L2": 2, "L1": 3}


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def node_cmd(item_f: pathlib.Path, out_f: pathlib.Path) -> List[str]:
    """The unchanged verifier on a one-record items file (shard 0 of 1)."""
    return ["node", str(VERIFIER), str(item_f), "0", "1", str(out_f)]


def ok(x: Dict[str, Any]) -> bool:
    return bool(x.get("replay_ok") and x.get("partition_equal") and x.get("certs_ok"))


# ---------------------------------------------------------------------- the queue order

def queue_order(first: Dict[str, Any], rec_ids: Sequence[str], cls: Dict[str, str]) -> List[Dict[str, Any]]:
    """The 56 missing ids in launch order. rec_ids is the first run's item order (load(): sorted by id); shard s took
    items s, s+16, ...; a shard killed at the cap (exit code None) was working on its first item not in results."""
    missing = list(first["missing"])
    done = {x["id"] for x in first["results"]}
    n = len(first["exit_codes"])
    interrupted = set()
    for s, code in enumerate(first["exit_codes"]):
        if code is None:
            mine = [rec_ids[i] for i in range(s, len(rec_ids), n)]
            cur = [i for i in mine if i not in done]
            if cur:
                interrupted.add(cur[0])
    for i in interrupted:
        if cls[i] != "L3":
            raise SystemExit(f"STOP: interrupted record {i} is {cls[i]}, not L3")

    def key(i):
        return (0 if i in interrupted else CLASS_ORDER[cls[i]], i)

    return [{"id": i, "class": cls[i], "interrupted": i in interrupted} for i in sorted(missing, key=key)]


# ---------------------------------------------------------------------- the shared queue

def run_queue(jobs: Sequence[Dict[str, Any]], cmd_for: Callable[[pathlib.Path, pathlib.Path], List[str]],
              items: Dict[str, Dict[str, Any]], workers: int, cap_s: float, scratch: pathlib.Path,
              poll_s: float = POLL_S) -> Dict[str, Any]:
    """Run one process per job, at most `workers` at once, next job as soon as a slot frees. Stops (kills running
    jobs, starts nothing new) at the wall cap, on a disagreement, or on a non-zero exit."""
    scratch.mkdir(parents=True, exist_ok=True)
    pending = list(jobs)
    running: Dict[str, Any] = {}
    results: Dict[str, Dict[str, Any]] = {}
    log: List[Dict[str, Any]] = []
    stop, stop_detail = None, None
    seq_next = [0]
    t0 = time.monotonic()

    def finish(jid, p, out):
        rec = {"id": jid, "seq": running[jid]["seq"], "start_s": running[jid]["start_s"], "end_s": round(time.monotonic() - t0, 3),
               "exit_code": p.returncode}
        lines = out.read_text().splitlines() if out.exists() else []
        if p.returncode == 0 and len(lines) == 1:
            x = json.loads(lines[0])
            if x.get("id") != jid:
                rec["error"] = f"result id {x.get('id')} != {jid}"
            else:
                results[jid] = x
        else:
            rec["error"] = f"exit {p.returncode}, {len(lines)} result lines"
        log.append(rec)
        return rec

    while pending or running:
        if time.monotonic() - t0 >= cap_s:
            stop = "CAPPED"
            break
        while pending and len(running) < workers and stop is None:
            job = pending.pop(0)
            jid = job["id"]
            safe = jid.replace("/", "_").replace(" ", "_")
            item_f, out_f = scratch / f"item_{safe}.json", scratch / f"out_{safe}.jsonl"
            for f in (item_f, out_f):
                if f.exists():
                    f.unlink()
            item_f.write_text(json.dumps({"items": [items[jid]]}))
            p = subprocess.Popen(cmd_for(item_f, out_f), cwd=C.ROOT, start_new_session=True)
            running[jid] = {"p": p, "out": out_f, "seq": seq_next[0],
                            "start_s": round(time.monotonic() - t0, 3)}
            seq_next[0] += 1
        time.sleep(poll_s)
        for jid in list(running):
            p = running[jid]["p"]
            if p.poll() is not None:
                rec = finish(jid, p, running[jid]["out"])
                del running[jid]
                if "error" in rec:
                    stop, stop_detail = "FAIL", rec
                elif not ok(results[jid]):
                    stop, stop_detail = "FAIL", {"disagreement": jid}
        if stop:
            break
    killed = []
    for jid, r in list(running.items()):
        if r["p"].poll() is not None:              # finished before the stop was seen: record it, do not kill
            rec = finish(jid, r["p"], r["out"])
            if stop == "CAPPED" and ("error" in rec or not ok(results[jid])):
                stop, stop_detail = "FAIL", rec if "error" in rec else {"disagreement": jid}
            continue
        try:
            os.killpg(r["p"].pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        r["p"].wait()
        killed.append(jid)
        log.append({"id": jid, "seq": r["seq"], "start_s": r["start_s"], "end_s": round(time.monotonic() - t0, 3),
                    "exit_code": r["p"].returncode, "killed": True})
    want = [j["id"] for j in jobs]
    missing = [i for i in want if i not in results]
    fails = sorted(i for i, x in results.items() if not ok(x))
    if stop is None:
        stop = "PASS" if not missing and not fails else "FAIL"
    return {"status": stop, "stop_detail": stop_detail, "elapsed_s": round(time.monotonic() - t0, 1),
            "cap_s": cap_s, "workers": workers, "order": want, "missing": missing, "failures": fails,
            "killed": sorted(killed), "never_started": [j["id"] for j in pending], "log": log,
            "results": [results[i] for i in want if i in results]}


# ---------------------------------------------------------------------- coverage of both runs

def combine(first: Dict[str, Any], cont: Dict[str, Any], rec_ids: Sequence[str]) -> Dict[str, Any]:
    """Every record id verified exactly once across the two runs, and every result in agreement."""
    a = [x["id"] for x in first["results"]]
    b = [x["id"] for x in cont["results"]]
    allr = first["results"] + cont["results"]
    want = set(rec_ids)
    count: Dict[str, int] = {}
    for i in a + b:
        count[i] = count.get(i, 0) + 1
    twice = sorted(i for i, k in count.items() if k > 1)
    absent = sorted(want - set(count))
    extra = sorted(set(count) - want)
    fails = sorted({x["id"] for x in allr if not ok(x)})
    status = "PASS" if not (twice or absent or extra or fails) and len(a) + len(b) == len(want) else "FAIL"
    return {"check": "C2-js-combined-coverage", "status": status, "n": len(want), "first_run": len(a),
            "continuation": len(b), "verified_more_than_once": twice, "unverified": absent, "unknown_ids": extra,
            "failures": fails, "nodes_js_total": sum(x["nodes_js"] for x in allr)}


# ---------------------------------------------------------------------- entry

def _write_new(name: str, obj: Dict[str, Any]) -> None:
    p = C.EV / "checks" / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--scratch", default=str(pathlib.Path.home() / "twixt-cache/hard-defence-diag/checks-continuation"))
    a = ap.parse_args(argv)
    outs = [C.EV / "checks/c2js_continuation.json", C.EV / "checks/c2js_combined.json"]
    for p in outs:
        if p.exists():
            print(f"REFUSED: {p} exists (create-only; one continuation only)", file=sys.stderr)
            return 2
    pins = {FIRST_RECORD: FIRST_RECORD_SHA256, C.EV / "fixtures.json": FIXTURES_SHA256,
            C.EV / "certificates.json.gz": CERTIFICATES_SHA256}
    for p, want in pins.items():
        if _sha(p) != want:
            print(f"REFUSED: {p} sha256 differs from the committed record", file=sys.stderr)
            return 2
    first = json.loads(FIRST_RECORD.read_text())
    if first["status"] != "CAPPED" or first["failures"]:
        print("REFUSED: the first record is not a clean CAPPED run", file=sys.stderr)
        return 2
    _, recs, _ = C.load()
    rec_ids = [r["id"] for r in recs]
    items = {r["id"]: r for r in recs}
    done = [x["id"] for x in first["results"]]
    if sorted(done + first["missing"]) != sorted(rec_ids) or len(set(done)) != len(done):
        print("REFUSED: results and missing do not partition the record ids", file=sys.stderr)
        return 2
    jobs = queue_order(first, rec_ids, {r["id"]: r["class"] for r in recs})
    print(json.dumps({"jobs": len(jobs), "interrupted_first": [j["id"] for j in jobs if j["interrupted"]]}),
          flush=True)
    res = run_queue(jobs, node_cmd, items, a.workers, CAP_S, pathlib.Path(a.scratch))
    cont = dict({"check": "C2-js-continuation", "n": len(jobs), "first_record_sha256": FIRST_RECORD_SHA256,
                 "verifier_sha256": _sha(VERIFIER), "jobs": jobs}, **res)
    _write_new("c2js_continuation", cont)
    comb = combine(first, cont, rec_ids)
    comb["continuation_status"] = cont["status"]
    if cont["status"] != "PASS":
        comb["status"] = "FAIL" if cont["status"] == "FAIL" else "INCOMPLETE"
    _write_new("c2js_combined", comb)
    print(json.dumps({"continuation": cont["status"], "missing": len(cont["missing"]), "failures": cont["failures"],
                      "combined": comb["status"], "elapsed_s": cont["elapsed_s"]}), flush=True)
    return 0 if comb["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

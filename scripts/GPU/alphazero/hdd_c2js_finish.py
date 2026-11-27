"""Hard defence diagnostic: C2-JS completion of the six remaining L3 records (card revision 3, 2026-11-27).

The two committed C2-JS runs (checks/c2js.json at 3e7d4fcb, checks/c2js_continuation.json at a324c486) verified
188 of the 194 record ids; checks/c2js_combined.json lists the 6 unverified (all L3). This verifies exactly those 6
with the unchanged verifier (tests/hdd/hdd_verify.mjs, one appended export line) through the checkpointing driver
tests/hdd/hdd_verify_resume.mjs: per record one `meta` job (replay, class) and WORKERS `work` jobs that claim the
record's legal root replies one at a time (a shared queue per record), launched round-robin over the records from a
shared queue of SLOTS Node processes; a worker whose record has no unclaimed reply left exits, freeing its slot. No wall cap (card revision 3
replaces the 4 h cap for these six); the run is resumable from its checkpoints.

Stops (running jobs killed, nothing new started, checkpoints kept, no retry):
  - DISAGREEMENT: a checkpointed reply's verdict differs from the stored label, or its certificate fails;
  - CRASH: a job exits non-zero;
  - STALL: a live job's CPU time does not advance for STALL_S;
  - MEMORY: system free memory below MEM_FLOOR_PCT.
On completion: `finish` per record, then create-only evidence checks/c2js_final.json (this run) and
checks/c2js_combined_final.json (all three runs: every one of the 194 ids exactly once, no disagreement).
Progress and resource use go to <scratch>/status.json (every STATUS_S) and <scratch>/status.jsonl.

    PYTHONPATH=. .venv/bin/python -m scripts.GPU.alphazero.hdd_c2js_finish [--resume]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import hdd_checks as C

VERIFIER = C.ROOT / "tests/hdd/hdd_verify.mjs"
DRIVER = C.ROOT / "tests/hdd/hdd_verify_resume.mjs"
VERIFIER_BASE_COMMIT = "3e7d4fcb"
EXPORT_SUFFIX = (b"\n// C2-JS completion (card revision 3): exported for the checkpointing driver hdd_verify_resume.mjs; "
                 b"no logic changed.\nexport { Search, certOk, HORIZON, OTHER };\n")
PINS = {
    "fixtures.json": "c54ace24d63acb562f696c1cbd0033c1ff0968ee4e76caf93ba336dce544fb29",
    "certificates.json.gz": "d761c08b534d6a03eec10babc763e205077b9e69dd40f1f15b9750b8377bd1ef",
    "checks/c2js.json": "7d83644b82e5531a8463a518deb697563fc507d360f8e505bd1732542018a00d",
    "checks/c2js_continuation.json": "2143f677d1438e20970008a37b49e5ecadfb19f2241a8852f001bf019eee1380",
    "checks/c2js_combined.json": "8719e6feae396298e04cc79f9996474a18613e137c24407f480044bfa0e8ee63",
}
SIX = ("black/game 244/L3", "black/game 28/L3", "black/game 462/L3", "black/game 85/L3", "red/game 570/L3",
       "red/game 77/L3")
WORKERS = 8
SLOTS = 12
HEAP_MB = 4096
RESET_HEAP_MB = 1536
STALL_S = 600
MEM_FLOOR_PCT = 10
STATUS_S = 60
POLL_S = 2.0
OUT_FINAL = "c2js_final"
OUT_COMBINED = "c2js_combined_final"


def _sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ok(x: Dict[str, Any]) -> bool:
    return bool(x.get("replay_ok") and x.get("partition_equal") and x.get("certs_ok"))


def safe(i: str) -> str:
    return i.replace("/", "_").replace(" ", "_")


# ---------------------------------------------------------------------- inputs

def verifier_unchanged() -> bool:
    """hdd_verify.mjs = its bytes at 3e7d4fcb plus exactly the export line."""
    base = subprocess.run(["git", "show", f"{VERIFIER_BASE_COMMIT}:tests/hdd/hdd_verify.mjs"], cwd=C.ROOT,
                          capture_output=True, check=True).stdout
    return VERIFIER.read_bytes() == base + EXPORT_SUFFIX


def check_inputs() -> List[str]:
    """Refusal reasons ([] when the committed inputs are as pinned and the six are exactly the unverified)."""
    why = []
    for rel, want in PINS.items():
        if _sha(C.EV / rel) != want:
            why.append(f"{rel} sha256 differs from the committed record")
    if not verifier_unchanged():
        why.append("hdd_verify.mjs is not its 3e7d4fcb bytes plus the export line")
    if why:
        return why
    comb = json.loads((C.EV / "checks/c2js_combined.json").read_text())
    if tuple(comb["unverified"]) != SIX or comb["failures"] or comb["verified_more_than_once"] or comb["unknown_ids"]:
        why.append("checks/c2js_combined.json does not list exactly the six as unverified, with no failure")
    return why


def prior_results() -> List[Dict[str, Any]]:
    return (json.loads((C.EV / "checks/c2js.json").read_text())["results"]
            + json.loads((C.EV / "checks/c2js_continuation.json").read_text())["results"])


# ---------------------------------------------------------------------- jobs

def node_cmd(mode: str, item_f: pathlib.Path, ckpt: pathlib.Path, *extra: str) -> List[str]:
    return ["node", f"--max-old-space-size={HEAP_MB}", str(DRIVER), mode, str(item_f), str(ckpt), *extra]


def make_jobs(ids: Sequence[str], workers: int, first_worker: int = 0) -> List[Dict[str, Any]]:
    """Meta jobs first, then the workers round-robin over the records. Worker numbers name the checkpoint files;
    a resumed segment uses new numbers, so no file has two writers across segments."""
    jobs = [{"id": i, "job": "meta"} for i in ids]
    for w in range(workers):
        jobs += [{"id": i, "job": "work", "worker": first_worker + w} for i in ids]
    return jobs


def default_cmd(job: Dict[str, Any], item_f: pathlib.Path, ckpt: pathlib.Path) -> List[str]:
    if job["job"] == "meta":
        return node_cmd("meta", item_f, ckpt)
    return node_cmd("work", item_f, ckpt, str(job["worker"]), "--reset-heap-mb", str(RESET_HEAP_MB))


def read_lines(f: pathlib.Path) -> List[Dict[str, Any]]:
    """Complete lines only (a torn last line is ignored), as the driver reads them."""
    if not f.exists():
        return []
    parts = f.read_text().split("\n")[:-1]
    return [json.loads(x) for x in parts]


def reply_lines(ckpt: pathlib.Path) -> List[Dict[str, Any]]:
    out = []
    for f in sorted(ckpt.glob("replies.*.jsonl")):
        out += read_lines(f)
    return out


def check_disagreement(item: Dict[str, Any], lines: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The first checkpointed reply whose verdict differs from the stored label, or whose certificate failed."""
    inL = {f"{r},{c}" for r, c in item["L"]}
    for x in lines:
        k = f"{x['move'][0]},{x['move'][1]}"
        if bool(x["lost"]) != (k in inL):
            return {"id": item["id"], "reply": x["move"], "lost_js": x["lost"], "stored": "L" if k in inL else "A"}
        if x["cert"] is False:
            return {"id": item["id"], "reply": x["move"], "certificate": "FAILED"}
    return None


def cpu_seconds(pid: int) -> Optional[float]:
    out = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    if not out:
        return None
    t = 0.0
    days = 0
    if "-" in out:
        d, out = out.split("-", 1)
        days = int(d)
    for part in out.split(":"):
        t = t * 60 + float(part)
    return days * 86400 + t


def rss_mb(pid: int) -> Optional[float]:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(out) / 1024 if out else None


def free_mem_pct() -> Optional[int]:
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage:\s*(\d+)%", out)
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------- the queue

def run_queue(jobs: Sequence[Dict[str, Any]], items: Dict[str, Dict[str, Any]], scratch: pathlib.Path,
              cmd_for: Callable = default_cmd, slots: int = SLOTS, stall_s: float = STALL_S,
              mem_floor: int = MEM_FLOOR_PCT, status_s: float = STATUS_S, poll_s: float = POLL_S,
              cpu_of: Callable = cpu_seconds, mem_of: Callable = free_mem_pct,
              release: bool = True) -> Dict[str, Any]:
    scratch.mkdir(parents=True, exist_ok=True)
    item_f, ckpt, legal_n = {}, {}, {}
    for i, it in items.items():
        d = scratch / safe(i)
        d.mkdir(exist_ok=True)
        f = d / "item.json"
        body = json.dumps({"items": [it]})
        if f.exists() and f.read_text() != body:
            raise SystemExit(f"STOP: {f} differs from the committed record")
        f.write_text(body)
        item_f[i], ckpt[i] = f, d / "ckpt"
        ckpt[i].mkdir(exist_ok=True)
        if release:                         # no worker runs now: claims without a checkpoint line are stale
            subprocess.run(["node", str(DRIVER), "release", str(f), str(ckpt[i])], cwd=C.ROOT, check=True,
                           capture_output=True)
    pending = list(jobs)
    running: Dict[int, Dict[str, Any]] = {}
    log: List[Dict[str, Any]] = []
    stop, detail = None, None
    t0 = time.monotonic()
    last_status = -1e9
    seq = 0

    def snapshot() -> Dict[str, Any]:
        recs = {}
        for i, it in items.items():
            lines = reply_lines(ckpt[i])
            recs[i] = {"replies_done": len({x["i"] for x in lines}), "meta": bool(read_lines(ckpt[i] / "meta.jsonl")),
                       "reply_seconds_max": max([x["seconds"] for x in lines], default=0.0),
                       "lost": sum(1 for x in lines if x["lost"]), "survive": sum(1 for x in lines if not x["lost"])}
        procs = []
        for pid, r in running.items():
            procs.append({"pid": pid, "id": r["job"]["id"], "job": r["job"]["job"], "worker": r["job"].get("worker"),
                          "elapsed_s": round(time.monotonic() - r["t"], 1), "cpu_s": r["cpu"],
                          "cpu_still_s": round(time.monotonic() - r["cpu_t"], 1), "rss_mb": rss_mb(pid)})
        return {"elapsed_s": round(time.monotonic() - t0, 1), "free_mem_pct": mem_of(), "pending": len(pending),
                "running": len(running), "records": recs, "procs": procs}

    while pending or running:
        while pending and len(running) < slots and stop is None:
            job = pending.pop(0)
            p = subprocess.Popen(cmd_for(job, item_f[job["id"]], ckpt[job["id"]]), cwd=C.ROOT,
                                 start_new_session=True, stderr=subprocess.PIPE)
            running[p.pid] = {"p": p, "job": job, "t": time.monotonic(), "cpu": 0.0, "cpu_t": time.monotonic(),
                              "seq": seq}
            seq += 1
        time.sleep(poll_s)
        now = time.monotonic()
        for pid in list(running):
            r = running[pid]
            rc = r["p"].poll()
            if rc is not None:
                err = r["p"].stderr.read().decode(errors="replace")[-2000:]
                log.append({**r["job"], "seq": r["seq"], "exit_code": rc, "start_s": round(r["t"] - t0, 1),
                            "end_s": round(now - t0, 1), **({"stderr": err} if rc else {})})
                del running[pid]
                if rc != 0 and stop is None:
                    stop, detail = "CRASH", {**r["job"], "exit_code": rc, "stderr": err}
                continue
            c = cpu_of(pid)
            if c is not None and c > r["cpu"]:
                r["cpu"], r["cpu_t"] = c, now
            elif now - r["cpu_t"] >= stall_s and stop is None:
                stop, detail = "STALL", {**r["job"], "pid": pid, "cpu_s": r["cpu"], "still_s": round(now - r["cpu_t"])}
        for i, it in items.items():
            d = check_disagreement(it, reply_lines(ckpt[i]))
            if d and stop is None:
                stop, detail = "DISAGREEMENT", d
        fm = mem_of()
        if fm is not None and fm < mem_floor and stop is None:
            stop, detail = "MEMORY", {"free_mem_pct": fm}
        if now - last_status >= status_s or stop:
            snap = snapshot()
            (scratch / "status.json").write_text(json.dumps(snap, indent=1) + "\n")
            with open(scratch / "status.jsonl", "a") as f:
                f.write(json.dumps({k: snap[k] for k in ("elapsed_s", "free_mem_pct", "pending", "running")}
                                   | {"done": {i: v["replies_done"] for i, v in snap["records"].items()},
                                      "rss_mb_max": max([p["rss_mb"] or 0 for p in snap["procs"]], default=0)})
                        + "\n")
            last_status = now
        if stop:
            break
    killed = []
    for pid, r in list(running.items()):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        r["p"].wait()
        killed.append({**r["job"], "pid": pid})
    return {"status": stop or "DONE", "stop_detail": detail, "elapsed_s": round(time.monotonic() - t0, 1),
            "killed": killed, "never_started": list(pending), "log": log, "item_files": item_f, "ckpt": ckpt}


def finish_all(items: Dict[str, Dict[str, Any]], q: Dict[str, Any], scratch: pathlib.Path) -> List[Dict[str, Any]]:
    out_f = scratch / "results.jsonl"
    if out_f.exists():
        out_f.unlink()
    for i in items:
        subprocess.run(["node", str(DRIVER), "finish", str(q["item_files"][i]), str(q["ckpt"][i]), str(out_f)],
                       cwd=C.ROOT, check=True)
    return [json.loads(x) for x in out_f.read_text().splitlines()]


def combine(prior: Sequence[Dict[str, Any]], final: Sequence[Dict[str, Any]], rec_ids: Sequence[str]) -> Dict[str, Any]:
    allr = list(prior) + list(final)
    count: Dict[str, int] = {}
    for x in allr:
        count[x["id"]] = count.get(x["id"], 0) + 1
    want = set(rec_ids)
    twice = sorted(i for i, k in count.items() if k > 1)
    absent = sorted(want - set(count))
    extra = sorted(set(count) - want)
    fails = sorted({x["id"] for x in allr if not ok(x)})
    status = "PASS" if not (twice or absent or extra or fails) and len(allr) == len(want) else "FAIL"
    return {"check": "C2-js-combined-coverage-final", "status": status, "n": len(want), "first_run": None,
            "continuation": None, "final": len(final), "prior": len(prior), "verified_more_than_once": twice,
            "unverified": absent, "unknown_ids": extra, "failures": fails}


# ---------------------------------------------------------------------- entry

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="continue from the scratch checkpoints")
    ap.add_argument("--scratch", default=str(pathlib.Path.home() / "twixt-cache/hard-defence-diag/c2js-final"))
    a = ap.parse_args(argv)
    scratch = pathlib.Path(a.scratch)
    outs = [C.EV / "checks" / f"{OUT_FINAL}.json", C.EV / "checks" / f"{OUT_COMBINED}.json"]
    for p in outs:
        if p.exists():
            print(f"REFUSED: {p} exists (create-only)", file=sys.stderr)
            return 2
    why = check_inputs()
    if why:
        print("REFUSED: " + "; ".join(why), file=sys.stderr)
        return 2
    if scratch.exists() and not a.resume:
        print(f"REFUSED: {scratch} exists; pass --resume to continue from its checkpoints", file=sys.stderr)
        return 2
    _, recs, _ = C.load()
    by_id = {r["id"]: r for r in recs}
    items = {i: by_id[i] for i in SIX}
    first = 0
    if a.resume:
        used = [int(f.name.split(".")[1]) for i in SIX for f in (scratch / safe(i) / "ckpt").glob("replies.*.jsonl")]
        first = max(used, default=-1) + 1
    jobs = make_jobs(SIX, WORKERS, first)
    print(json.dumps({"records": list(SIX), "jobs": len(jobs), "slots": SLOTS, "resume": a.resume}), flush=True)
    q = run_queue(jobs, items, scratch)
    seg = {k: v for k, v in q.items() if k not in ("item_files", "ckpt")}
    with open(scratch / "segments.jsonl", "a") as f:
        f.write(json.dumps({"resume": a.resume, **{k: seg[k] for k in ("status", "stop_detail", "elapsed_s",
                                                                       "killed")}}, default=str) + "\n")
    if q["status"] != "DONE" or any(x["exit_code"] != 0 for x in q["log"]):
        print(json.dumps({"stopped": q["status"], "detail": q["stop_detail"]}, default=str), flush=True)
        return 1
    final = finish_all(items, q, scratch)
    segments = [json.loads(x) for x in (scratch / "segments.jsonl").read_text().splitlines()]
    replies = {i: reply_lines(q["ckpt"][i]) for i in SIX}
    rec = {"check": "C2-js-final", "n": len(SIX), "ids": list(SIX), "status": "PASS" if all(ok(x) for x in final)
           and sorted(x["id"] for x in final) == sorted(SIX) else "FAIL",
           "failures": sorted(x["id"] for x in final if not ok(x)), "results": final,
           "verifier_sha256": _sha(VERIFIER), "driver_sha256": _sha(DRIVER), "pins": PINS, "workers": WORKERS,
           "slots": SLOTS, "heap_mb": HEAP_MB, "reset_heap_mb": RESET_HEAP_MB, "segments": segments,
           "replies": {i: {"n": len(v), "lost": sum(1 for x in v if x["lost"]),
                           "seconds_total": round(sum(x["seconds"] for x in v), 1),
                           "seconds_max": max(x["seconds"] for x in v),
                           "slowest": sorted(v, key=lambda x: -x["seconds"])[:5]} for i, v in replies.items()},
           "checkpoint_sha256": {i: hashlib.sha256(b"".join(f.read_bytes() for f in
                                                            sorted(q["ckpt"][i].glob("*.jsonl")))).hexdigest()
                                 for i in SIX},
           "log": q["log"]}
    (C.EV / "checks" / f"{OUT_FINAL}.json").write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    rec_ids = [r["id"] for r in recs]
    prior = prior_results()
    comb = combine(prior, final, rec_ids)
    comb["first_run"] = len(json.loads((C.EV / "checks/c2js.json").read_text())["results"])
    comb["continuation"] = len(json.loads((C.EV / "checks/c2js_continuation.json").read_text())["results"])
    (C.EV / "checks" / f"{OUT_COMBINED}.json").write_text(json.dumps(comb, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"final": rec["status"], "combined": comb["status"], "failures": rec["failures"]}), flush=True)
    return 0 if comb["status"] == "PASS" and rec["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

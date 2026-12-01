"""Hard-teacher same-position divergence study: Q2 adjudication (card revision 1, §6; model-free).

Each move m in {T, S} of an adjudicated position is checked by TWO implementations, each in its own process within a
per-move wall allowance (900 s) that the implementation's refutation and win checks of that move SHARE (entry 104): the Python solver (`check`, hdd_solver.Solver, node cap 200,000) and the independent
JavaScript (tests/hdd/hsp_verify_move.mjs). Refutation checks for every move run first, in frozen order; proven-win
checks only for moves an implementation found unrefuted, after all refutation checks. 8 workers on one queue; no task
starts after the stage deadline, and a task still running at the deadline is killed (UNVERIFIED).

Wiring controls (before any study move; ledger build note 2026-11-30): 12 committed defence fixtures of the L3
stratum (the 192 stratum fixtures; the pair records are not used), 6 per colour: those the first C2-JS run verified
fastest (recorded seconds, ties by id). Per fixture, the
lowest (row, col) reply of its surviving set A (it survives F12 exactly: expected UNREFUTED_F12) and the lowest (row,
col) reply of its losing set L after which the attacker has no immediate win (else the lowest of L; expected
REFUTED_F12). L1 and L2 fixtures cannot serve as A controls: their A replies survive only their class horizon.

    python -B -m scripts.GPU.alphazero.hsp_adjudicate check '<task json>'
    python -B -m scripts.GPU.alphazero.hsp_adjudicate wiring --out <f> [--workers 8]      (model-free build record)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
PER_MOVE_CAP_S = 900
WORKERS = 8
F12 = 12
STATUSES = ("PROVEN_WIN", "REFUTED_F12", "UNREFUTED_F12", "CAPPED", "UNVERIFIED", "DISPUTED")
UNKNOWN = ("CAPPED", "UNVERIFIED", "DISPUTED")
BUILD = "docs/superpowers/evidence/hard-defence-diag-build"
FIXTURES = (f"{BUILD}/fixtures.json", "c54ace24d63acb562f696c1cbd0033c1ff0968ee4e76caf93ba336dce544fb29")
C2JS_FIRST = (f"{BUILD}/checks/c2js.json", "7d83644b82e5531a8463a518deb697563fc507d360f8e505bd1732542018a00d")
JS_CHECKER = "tests/hdd/hsp_verify_move.mjs"


def _sha_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ───────────────────────────────────────────── one move, Python ─────────────────────────────────────────────

def check_move(task: Mapping[str, Any]) -> Dict[str, Any]:
    from .hdd_board import Board, cell, other
    from .hdd_solver import CapHit, Solver
    b = Board.from_moves(task["moves"])
    mover = b.to_move
    opp = other(mover)
    x = cell(int(task["move"][0]), int(task["move"][1]))
    if not b.legal(x):
        raise ValueError(f"illegal move {task['move']} at ply {b.ply}")
    b.place(x)
    if b.has_won(mover):
        return {"mover_won": True}
    if task["kind"] == "refute":
        s = Solver(b, opp)
        try:
            ok, _ = s.search(F12)
        except CapHit:
            return {"capped": True, "nodes": s.nodes}
        return {"refuted": bool(ok), "nodes": s.nodes}
    if task["kind"] == "win":
        if b.immediate_wins(opp) or not b.immediate_wins(mover):
            return {"applicable": False}
        s = Solver(b, mover)
        nodes = 0
        for r in b.legal_moves(opp):
            b.place(r)
            try:
                if b.has_won(opp):
                    return {"win": False, "nodes": nodes}
                ok, _ = s.search(F12)
                nodes += s.nodes
            except CapHit:
                return {"capped": True, "nodes": nodes + s.nodes}
            finally:
                b.undo()
            if not ok:
                return {"win": False, "nodes": nodes}
        return {"win": True, "nodes": nodes}
    raise ValueError(f"unknown kind {task['kind']}")


# ───────────────────────────────────────────── statuses ─────────────────────────────────────────────

def impl_status(refute: Optional[Mapping[str, Any]], win: Optional[Mapping[str, Any]]) -> Tuple[str, str]:
    """(status, win_state) for one implementation's results. win_state: PROVEN / NOT / NA / UNKNOWN."""
    if refute is None or refute.get("timeout") or refute.get("error"):
        return "UNVERIFIED", "UNKNOWN"
    if refute.get("mover_won"):
        return "PROVEN_WIN", "PROVEN"
    if refute.get("capped"):
        return "CAPPED", "UNKNOWN"
    if refute.get("refuted"):
        return "REFUTED_F12", "NOT"
    if win is None or win.get("timeout") or win.get("error") or win.get("capped"):
        return "UNREFUTED_F12", "UNKNOWN"
    if win.get("applicable") is False:
        return "UNREFUTED_F12", "NA"
    if win.get("win"):
        return "PROVEN_WIN", "PROVEN"
    return "UNREFUTED_F12", "NOT"


def combine(py: Tuple[str, str], js: Tuple[str, str]) -> Dict[str, str]:
    """One move's status from both implementations (card §6.1). The win table keeps an unfinished win check apart."""
    (ps, pw), (jsx, jw) = py, js
    if "CAPPED" in (ps, jsx):
        return {"status": "CAPPED", "win": "UNKNOWN"}
    if "UNVERIFIED" in (ps, jsx):
        return {"status": "UNVERIFIED", "win": "UNKNOWN"}
    if ps == jsx:
        win = pw if pw == jw else ("UNKNOWN" if "UNKNOWN" in (pw, jw) else "DISPUTED")
        if win == "DISPUTED":
            return {"status": "DISPUTED", "win": "DISPUTED"}
        return {"status": ps, "win": win}
    pair = {ps, jsx}
    if pair == {"UNREFUTED_F12", "PROVEN_WIN"}:
        unk = pw if ps == "UNREFUTED_F12" else jw
        if unk == "UNKNOWN":                      # one finished the win check, the other did not
            return {"status": "UNREFUTED_F12", "win": "UNKNOWN"}
    return {"status": "DISPUTED", "win": "DISPUTED"}


# ───────────────────────────────────────────── the work queue ─────────────────────────────────────────────

def py_cmd(task: Mapping[str, Any]) -> List[str]:
    return [sys.executable, "-B", "-m", "scripts.GPU.alphazero.hsp_adjudicate", "check", json.dumps(task)]


def js_cmd(task: Mapping[str, Any], node: str = "node") -> List[str]:
    return [node, JS_CHECKER, json.dumps(task)]


def run_queue(jobs: Sequence[Dict[str, Any]], make_cmd: Callable[[Dict[str, Any]], List[str]], *,
              workers: int = WORKERS, cap_s: float = PER_MOVE_CAP_S, deadline: Optional[float] = None,
              clock: Callable[[], float] = time.monotonic, root: pathlib.Path = ROOT, poll: float = 0.05) -> List[Dict[str, Any]]:
    """Run each job's command; result = the printed JSON, or {"timeout": true} at the job's cap (its own "cap_s" if
    it carries one, else `cap_s`) or {"timeout": true, "deadline": true} at the stage deadline, or {"error": ...}. A
    job not started before the deadline is {"timeout": true, "not_started": true, "deadline": true}; a job whose cap is
    already spent (cap_s <= 0) is not started: {"timeout": true, "not_started": true}."""
    env = {**os.environ, "PYTHONPATH": "."}
    pending = list(enumerate(jobs))
    running: List[Tuple[int, subprocess.Popen, float, float]] = []
    out: List[Optional[Dict[str, Any]]] = [None] * len(jobs)
    while pending or running:
        while pending and len(running) < workers:
            if deadline is not None and clock() >= deadline:
                for i, _ in pending:
                    out[i] = {"timeout": True, "not_started": True, "deadline": True, "seconds": 0.0}
                pending = []
                break
            i, job = pending.pop(0)
            cap = float(job.get("cap_s", cap_s))
            if cap <= 0:
                out[i] = {"timeout": True, "not_started": True, "seconds": 0.0}
                continue
            p = subprocess.Popen(make_cmd(job), cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            running.append((i, p, clock(), cap))
        still = []
        for i, p, t0, cap in running:
            now = clock()
            if p.poll() is None:
                if now - t0 >= cap:
                    p.kill()
                    p.communicate()
                    out[i] = {"timeout": True, "seconds": now - t0}
                elif deadline is not None and now >= deadline:
                    p.kill()
                    p.communicate()
                    out[i] = {"timeout": True, "deadline": True, "seconds": now - t0}
                else:
                    still.append((i, p, t0, cap))
                continue
            so, se = p.communicate()
            if p.returncode != 0:
                out[i] = {"error": (se or "")[-300:], "seconds": now - t0}
            else:
                try:
                    res = json.loads(so.strip().splitlines()[-1])
                    res["seconds"] = now - t0
                    out[i] = res
                except (ValueError, IndexError):
                    out[i] = {"error": f"unparseable: {so[-200:]}", "seconds": now - t0}
        running = still
        if running:
            time.sleep(poll)
    return [o or {"error": "no result"} for o in out]


def adjudicate_moves(items: Sequence[Mapping[str, Any]], *, run=run_queue, node: str = "node",
                     deadline: Optional[float] = None, workers: int = WORKERS, cap_s: float = PER_MOVE_CAP_S,
                     clock: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    """items: [{"id", "label", "moves", "move"}] in frozen order. Returns per-item statuses and the task log.

    The per-move allowance `cap_s` (900 s) is SHARED by an implementation's two checks of one move (user's smoke
    approval 2026-12-01): the optional win check gets only what the refutation check left (cap_s minus its seconds);
    with nothing left it is not started. A win check that runs out of time leaves the completed refutation result
    standing (impl_status: UNREFUTED_F12 with the win UNKNOWN)."""
    def cmd(job):
        t = {"moves": job["moves"], "move": job["move"], "kind": job["kind"]}
        return py_cmd(t) if job["impl"] == "py" else js_cmd(t, node)

    refute_jobs = [{**it, "impl": impl, "kind": "refute"} for it in items for impl in ("py", "js")]
    ref = run(refute_jobs, cmd, workers=workers, cap_s=cap_s, deadline=deadline, clock=clock)
    by: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for j, r in zip(refute_jobs, ref):
        by[(j["id"], j["label"], j["impl"]), "refute"] = r
    win_jobs = [{**it, "impl": impl, "kind": "win",
                 "cap_s": cap_s - float(by[(it["id"], it["label"], impl), "refute"].get("seconds", 0.0))}
                for it in items for impl in ("py", "js")
                if by[(it["id"], it["label"], impl), "refute"].get("refuted") is False]
    win = run(win_jobs, cmd, workers=workers, cap_s=cap_s, deadline=deadline, clock=clock)
    for j, r in zip(win_jobs, win):
        by[(j["id"], j["label"], j["impl"]), "win"] = r
    results = []
    for it in items:
        st = {impl: impl_status(by[(it["id"], it["label"], impl), "refute"], by.get(((it["id"], it["label"], impl), "win")))
              for impl in ("py", "js")}
        results.append({"id": it["id"], "label": it["label"], "move": it["move"], **combine(st["py"], st["js"]),
                        "py": st["py"][0], "js": st["js"][0]})
    log = [{"id": j["id"], "label": j["label"], "impl": j["impl"], "kind": j["kind"],
            "seconds": round(float(r.get("seconds", 0.0)), 3), "nodes": r.get("nodes"),
            # deadline: cut or never started by the stage deadline; timeout: the move's shared allowance ran out (or
            # was already spent, so the win check never started)
            "outcome": ("deadline" if r.get("deadline") else "timeout" if r.get("timeout")
                        else "error" if r.get("error") else "capped" if r.get("capped") else "done")}
           for j, r in list(zip(refute_jobs, ref)) + list(zip(win_jobs, win))]
    return {"results": results, "tasks": log}


# ───────────────────────────────────────────── wiring controls ─────────────────────────────────────────────

def wiring_controls(root: pathlib.Path = ROOT) -> List[Dict[str, Any]]:
    from .hdd_board import Board, cell, other
    for rel, sha in (FIXTURES, C2JS_FIRST):
        if _sha_file(root / rel) != sha:
            raise SystemExit(f"STOP: {rel} is not the committed file")
    fx = {it["id"]: it for it in json.loads((root / FIXTURES[0]).read_text())["items"]}
    times = [(r["seconds"], r["id"]) for r in json.loads((root / C2JS_FIRST[0]).read_text())["results"]
             if r["id"] in fx and fx[r["id"]]["class"] == "L3" and r.get("partition_equal") and r.get("certs_ok")]
    out = []
    for colour in ("black", "red"):
        chosen = sorted(t for t in times if t[1].startswith(colour + "/"))[:6]
        for _, fid in chosen:
            it = fx[fid]
            a_reply = sorted(map(tuple, it["A"]))[0]
            b = Board.from_moves(it["moves"])
            att = other(b.to_move)
            deep = []
            for r in sorted(map(tuple, it["L"])):
                b.place(cell(*r))
                if not b.immediate_wins(att):
                    deep.append(r)
                b.undo()
                if deep:
                    break
            l_reply = deep[0] if deep else sorted(map(tuple, it["L"]))[0]
            out.append({"id": fid, "label": "control A", "moves": it["moves"], "move": list(a_reply), "expect": "UNREFUTED_F12"})
            out.append({"id": fid, "label": "control L", "moves": it["moves"], "move": list(l_reply), "expect": "REFUTED_F12"})
    if len(out) != 24:
        raise SystemExit(f"STOP: {len(out)} wiring moves, expected 24")
    return out


def wiring(root: pathlib.Path = ROOT, **kw) -> Dict[str, Any]:
    ctrl = wiring_controls(root)
    t0 = time.monotonic()
    res = adjudicate_moves(ctrl, **kw)
    checks = [{"id": c["id"], "label": c["label"], "move": c["move"], "expect": c["expect"], "status": r["status"],
               "py": r["py"], "js": r["js"], "ok": r["status"] == c["expect"]} for c, r in zip(ctrl, res["results"])]
    return {"schema": "hard-same-position-wiring/1", "ok": all(c["ok"] for c in checks), "controls": checks,
            "tasks": res["tasks"], "seconds": round(time.monotonic() - t0, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("task")
    w = sub.add_parser("wiring")
    w.add_argument("--out", required=True)
    w.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args(argv)
    if a.cmd == "check":
        t = time.monotonic()
        out = check_move(json.loads(a.task))
        out["seconds"] = time.monotonic() - t
        print(json.dumps(out))
        return 0
    rec = wiring(workers=a.workers)
    with open(a.out, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, indent=1) + "\n")
    print(json.dumps({"ok": rec["ok"], "seconds": rec["seconds"]}))
    return 0 if rec["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())

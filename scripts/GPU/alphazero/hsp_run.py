"""Hard-teacher same-position divergence study: the stage driver (card revision 2, §3-§4, §6, §9; ledger build
clarifications 2026-11-30; revision-2 quota amendment 2026-12-01, Post-closure entry 106). Each stage runs only
through its wrapper, behind its gate, after the user's approval.

    python -B -m scripts.GPU.alphazero.hsp_run reprice     # model-free, no gate: the committed smoke pricing at the revision-2 quotas

    python -B -m scripts.GPU.alphazero.hsp_run smoke      --teacher-python <py> --clone-root <dir> --node <node>
    python -B -m scripts.GPU.alphazero.hsp_run generate   --teacher-python <py> --clone-root <dir> --node <node> [--q1-only]
    python -B -m scripts.GPU.alphazero.hsp_run measure    --teacher-python <py> --clone-root <dir> --node <node>
    python -B -m scripts.GPU.alphazero.hsp_run adjudicate --node <node>
    python -B -m scripts.GPU.alphazero.hsp_run analyse

SMOKE (one gate, its own namespace, PRICING ONLY): generation of 40 positions (at most 120 attempts), the freeze, the
teacher lockstep (no network) then scoring (+ I2 in a fresh process, I3), Hard's measurement (+ I1, I3), the wiring
controls and adjudication of T and S at every ply >= 20 smoke position; it writes only `record.json` and `pricing.json`
(counts, times, projections, the adjudication class). Intermediate files live in a temporary directory that is removed:
no move, status, fate, agreement or verdict leaves the process.

Exit: 0 COMPLETED (or STOP_* recorded), 3 VOID, 4 REFUSED, 1 crash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from . import hsp_adjudicate as ADJ
from . import hsp_analyse as AN
from . import hsp_schedule as S

ROOT = S.ROOT
EV = "docs/superpowers/evidence"
RUN_REL = {"smoke": f"{EV}/hard-same-position-smoke", "generate": f"{EV}/hard-same-position-generate",
           "measure": f"{EV}/hard-same-position-measure", "adjudicate": f"{EV}/hard-same-position-adjudicate",
           "analyse": f"{EV}/hard-same-position-analysis", "reprice": f"{EV}/hard-same-position-reprice"}
# Build records: tests revision 3 (the quota amendment, ledger entry 106); wiring revision 2 (after the two pricing /
# allowance fixes, entry 104; no adjudication file changed since). Earlier records stay committed and are not read.
BUILD_TESTS_REL = f"{EV}/hard-same-position-build/build_tests_r3.txt"
WIRING_REL = f"{EV}/hard-same-position-build/wiring_r2.json"
GATE = {"smoke": "HSP_SMOKE_AUTHORIZED", "generate": "HSP_GENERATE_AUTHORIZED", "measure": "HSP_MEASURE_AUTHORIZED",
        "adjudicate": "HSP_ADJUDICATE_AUTHORIZED"}
CAP_S = {"smoke": 10800, "generate": 28800, "measure": 3600, "adjudicate": 14400}
LAUNCH_FACTOR = 1.5
GEN_SOFT_S = {"smoke": 3600, "generate": 28200}        # no prefix starts after this (the freeze must precede TERM)
SMOKE_ADJ_CAP_S = 7200
N_INTEGRITY = {"smoke": 5, "study": 10}
#: Study positions per stage (revision 2: 160 / 320 / 0), and per search mode: halving at ply >= 20, PUCT below.
STUDY_N = {st: S.QUOTA["study"][st] * len(S.COLOURS) * len(S.ROLES) for st in S.STAGES}
N_HALVING = sum(n for st, n in STUDY_N.items() if S.STAGES[st][0] >= 20)
N_PUCT = sum(n for st, n in STUDY_N.items() if S.STAGES[st][1] < 20)
#: The quota at which the smoke's committed pricing.json priced generation: price_generation's default per subcell at
#: 6f56d3c6 (40 in every stage, card revision 1). The repricing scales from it.
PRICED_QUOTA_R1 = {"opening": 40, "middle": 40, "late": 40}
#: Every file the stages run, hashed at the freeze and re-checked by every later stage.
CODE = (
    "scripts/GPU/alphazero/hsp_schedule.py", "scripts/GPU/alphazero/hsp_teacher.py",
    "scripts/GPU/alphazero/hsp_adjudicate.py", "scripts/GPU/alphazero/hsp_analyse.py", "scripts/GPU/alphazero/hsp_run.py",
    "tests/hdd/hsp_common.mjs", "tests/hdd/hsp_generate.mjs", "tests/hdd/hsp_measure.mjs", "tests/hdd/hsp_verify_move.mjs",
    "tests/hdd/hdd_measure.mjs", "tests/hdd/hdd_d2trace_tracer.mjs", "tests/hdd/hdd_verify.mjs",
    "scripts/GPU/alphazero/hdd_solver.py", "scripts/GPU/alphazero/hdd_board.py",
    "scripts/GPU/alphazero/htb_bench_teacher.py", "scripts/GPU/alphazero/htb_pilot.py",
    "tests/htb_integration/teacher_bench.mjs", "server/protocol_move.js", "server/root_halving.js",
    "server/protocol_mcts.js", "server/mirror_inference.js", "server/inference.js",
)


class Refused(Exception):
    pass


class Void(Exception):
    def __init__(self, step: str, detail: str):
        super().__init__(f"{step}: {detail}")
        self.step, self.detail = step, detail


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_hashes(root: pathlib.Path = ROOT) -> Dict[str, str]:
    return {rel: _sha((root / rel).read_bytes()) for rel in CODE}


def _git(root: pathlib.Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def committed_unchanged(root: pathlib.Path, rels: Sequence[str]) -> List[str]:
    p = []
    for rel in rels:
        if _git(root, "ls-files", "--error-unmatch", "--", rel).returncode != 0:
            p.append(f"{rel} is not committed")
        elif _git(root, "diff", "--quiet", "HEAD", "--", rel).returncode != 0:
            p.append(f"{rel} differs from HEAD")
    return p


# ───────────────────────────────────────────── the freeze ─────────────────────────────────────────────

def freeze(kind: str, gen_dir: pathlib.Path, root: pathlib.Path = ROOT, sched: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Verify the generation output against the schedule and build positions.json's content (Void on any mismatch)."""
    ns = S.ns_of(kind)
    sched = sched or S.load_schedule(root)
    pool = sched["pools"][kind]
    rec = json.loads((gen_dir / "record.json").read_text())
    if rec.get("status") not in ("COMPLETED", "STOP_CAP", "STOP_ATTEMPTS", "STOP_POOL"):
        raise Void("generate", f"generation status {rec.get('status')}")
    slots = [json.loads(x) for x in (gen_dir / "slots.jsonl").read_text().splitlines() if x.strip()] \
        if (gen_dir / "slots.jsonl").exists() else []
    filled: Dict[int, bool] = dict(S.initial_filled(kind))     # revision 2: quota-0 (late) subcells are never visited
    counts = [0] * len(S.SUBCELLS)
    prev = -1
    seen = set()
    positions = []
    for j, s in enumerate(slots):
        idx = S.next_subcell(prev, filled)
        sc = S.SUBCELLS[idx] if idx is not None else None
        if s["slot"] != j or sc is None or s["subcell"] != S.subcell_name(sc):
            raise Void("freeze", f"slot {j}: not the schedule's subcell")
        if s["target_ply"] != S.target_ply(ns, j, sc) or s["hard_colour"] != S.hard_colour(sc):
            raise Void("freeze", f"slot {j}: target ply or Hard's colour is not the schedule's")
        if s["opening_index"] != pool[j]["index"]:
            raise Void("freeze", f"slot {j}: not the pool's opening")
        if s["status"] == "POSITION":
            mv = s["moves"]
            if mv[:4] != pool[j]["moves"] or len(mv) != s["target_ply"]:
                raise Void("freeze", f"slot {j}: moves do not start with the opening or stop at the target")
            st = S.replay(mv)
            if st.to_move != sc[1] or st.winner() is not None or not st.legal_moves():
                raise Void("freeze", f"slot {j}: the position is not live with {sc[1]} to move")
            k = S.key_digest(mv)
            if k != s["key_sha256"] or k in seen:
                raise Void("freeze", f"slot {j}: key digest differs or repeats")
            seen.add(k)
            counts[idx] += 1
            if counts[idx] >= S.quota(kind, sc):
                filled[idx] = True
            positions.append({"id": f"pos {len(positions):04d}", "slot": j, "subcell": s["subcell"], "stage": sc[0],
                              "colour": sc[1], "role": sc[2], "hard_colour": s["hard_colour"], "ply": len(mv),
                              "moves": mv, "key_sha256": k})
        elif s["status"] not in ("TERMINAL", "DUPLICATE") or "moves" in s:
            raise Void("freeze", f"slot {j}: unexpected status or kept moves")
        prev = idx
    n = N_INTEGRITY[kind]
    by_h = lambda tag, x: _sha(f"{ns}/integrity/{tag}/{x}".encode())  # noqa: E731
    ids = [p["id"] for p in positions]
    i1 = sorted(ids, key=lambda i: by_h("i1", i))[:n]
    i2 = sorted(ids, key=lambda i: by_h("i2", i))[:n]
    cand = []
    for p in positions:
        for k in range(4, p["ply"]):
            colour = "red" if k % 2 == 0 else "black"
            cand.append((by_h("i3", f"{p['slot']}/{k}"), p, k, "hard" if colour == p["hard_colour"] else "teacher", colour))
    cand.sort(key=lambda c: c[0])
    i3 = []
    for mover in ("hard", "teacher"):
        for _, p, k, m, colour in [c for c in cand if c[3] == mover][:n]:
            it = {"id": f"i3 slot {p['slot']} ply {k}", "mover": m, "slot": p["slot"], "ply": k,
                  "moves_before": p["moves"][:k], "recorded": p["moves"][k]}
            if m == "hard":
                it["seeds"] = S.hard_seeds(ns, p["slot"], colour, k)
            i3.append(it)
    by_sub = {S.subcell_name(sc): {"positions": counts[i]} for i, sc in enumerate(S.SUBCELLS)}
    return {"schema": "hard-same-position-positions/1", "kind": kind, "namespace": ns, "positions": positions,
            "integrity": {"i1": i1, "i2": i2}, "integrity_replay": i3, "by_subcell": by_sub,
            "generation_status": rec["status"], "code_sha256": code_hashes(root)}


# ───────────────────────────────────────────── pricing (smoke) ─────────────────────────────────────────────

def _mean(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def price_generation(slots: Sequence[Mapping[str, Any]], startup_s: float, quota_per_subcell: Mapping[str, int] = None) -> Dict[str, Any]:
    """P_gen for the study from the smoke's slots: per-ply time from POSITION slots; per (stage, role) yield at its
    one-sided 95% lower bound (both colours pooled); a failed attempt costs the stage's mean TERMINAL/DUPLICATE time.

    Missing data is never priced (user's smoke approval 2026-12-01): a required (stage, role) group with no attempt or
    no usable position, or no per-ply time at all, leaves that group's projection, its role's projection and the total
    UNESTABLISHED (None), named in `unestablished`, and launch_ok False.

    Revision 2 (2026-12-01): the default quota is the study's (S.QUOTA["study"]). A stage with quota 0 is OMITTED: it
    is listed in `omitted`, has no group, adds no cost and can never be unestablished. The per-ply time stays the one
    pooled over every usable smoke position (the frozen estimator)."""
    q = dict(S.QUOTA["study"] if quota_per_subcell is None else quota_per_subcell)
    pos = [s for s in slots if s["status"] == "POSITION"]
    plies = sum(s["target_ply"] - 4 for s in pos)
    tau = sum(s["seconds"] for s in pos) / plies if plies else None
    out: Dict[str, Any] = {"per_ply_s": tau, "quota_per_subcell": q, "groups": {}, "by_role": {}, "unestablished": [],
                           "omitted": [st for st in S.STAGES if q[st] == 0], "startup_s": startup_s}
    total = startup_s
    if tau is None:
        out["unestablished"].append("per-ply time: no usable position")
    role_ok = {role: tau is not None for role in S.ROLES}
    for role in S.ROLES:
        out["by_role"][role] = 0.0
    for st, (lo, hi) in S.STAGES.items():
        if q[st] == 0:
            continue
        fails = [s["seconds"] for s in slots if s["status"] != "POSITION" and s["subcell"].startswith(st + "/")]
        for role in S.ROLES:
            grp = [s for s in slots if s["subcell"].startswith(st + "/") and s["subcell"].endswith("/" + role)]
            n_pos = sum(1 for s in grp if s["status"] == "POSITION")
            y_lb = AN.cp_lower(n_pos, len(grp)) if grp else 0.0
            cost = 0.0
            for colour in S.COLOURS:
                par = 0 if colour == "red" else 1
                mean_plies = _mean([p - 4 for p in range(lo, hi + 1) if p % 2 == par])
                succ = (tau or 0.0) * mean_plies
                fail = _mean(fails) if fails else succ
                if y_lb <= 0:
                    continue
                cost += q[st] * succ + (q[st] / y_lb - q[st]) * fail
            ok = tau is not None and n_pos > 0 and y_lb > 0
            if not ok:
                role_ok[role] = False
                out["unestablished"].append(f"{st}/{role}: " + ("no attempt" if not grp else "no usable position"
                                                                   if n_pos == 0 else "no per-ply time"))
            out["groups"][f"{st}/{role}"] = {"attempts": len(grp), "positions": n_pos,
                                            "yield": n_pos / len(grp) if grp else None, "yield_lower95": y_lb,
                                            "projected_s": cost if ok else None}
            out["by_role"][role] += cost
            total += cost
    for role in S.ROLES:
        if not role_ok[role]:
            out["by_role"][role] = None
    established = not out["unestablished"]
    out["established"] = established
    out["projection_s"] = total if established else None
    out["launch_ok"] = bool(established and LAUNCH_FACTOR * total <= CAP_S["generate"])
    return out


def price_measurement(per_position: Sequence[Mapping[str, Any]], teacher_s: float, n_smoke: int, startup_s: float) -> Dict[str, Any]:
    """P_meas. A search mode (halving at ply >= 20, PUCT below) with no timed smoke position, or no scored position
    for the teacher, is UNESTABLISHED (None, named in `unestablished`): the projection is None and launch_ok False;
    a missing time is never read as zero (user's smoke approval 2026-12-01)."""
    hal = _mean([p["seconds"] for p in per_position if p["ply"] >= 20])
    puct = _mean([p["seconds"] for p in per_position if p["ply"] < 20])
    t_per = teacher_s / n_smoke if n_smoke > 0 else None
    unest = [name for name, v in (("halving search (ply >= 20): no timed position", hal),
                                  ("PUCT search (ply < 20): no timed position", puct),
                                  ("teacher: no scored position", t_per)) if v is None]
    proj = None if unest else (startup_s + N_HALVING * hal + N_PUCT * puct + (N_HALVING + N_PUCT) * t_per
                               + 10 * hal + 10 * hal / 2 + 20 * t_per)
    return {"halving_s": hal, "puct_s": puct, "teacher_per_position_s": t_per,
            "timed_positions": {"halving": sum(1 for p in per_position if p["ply"] >= 20),
                                "puct": sum(1 for p in per_position if p["ply"] < 20)},
            "unestablished": unest, "established": not unest, "projection_s": proj,
            "launch_ok": bool(proj is not None and LAUNCH_FACTOR * proj <= CAP_S["measure"])}


ADJ_UNESTABLISHED = "ADJ_UNESTABLISHED"
STUDY_LABELS = ("T", "S")          # the moves the study adjudicates (T != S); the smoke's "T=S" moves price only


def price_adjudication(tasks: Sequence[Mapping[str, Any]], statuses: Sequence[str], wiring_s: float, n_moves: int = 640) -> Dict[str, Any]:
    """Per-move cost = the sum over both implementations of that implementation's time on the move. An
    implementation's two checks of a move SHARE one 900 s allowance; if either was stopped by the allowance, by the
    stage deadline or never started, the implementation is charged the whole allowance (its time is not known to be
    less). Worst case 640 moves on 8 workers, plus the wiring controls.

    A move REACHED adjudication when, for both implementations, its refutation check ran to an end of its own (a
    result, the node cap, the allowance or an error), not cut or skipped by the stage deadline. With no study move
    (label T or S) reached, the projection is UNESTABLISHED (None) and the class ADJ_UNESTABLISHED: missing data never
    gives ADJ_OK (user's smoke approval 2026-12-01). Completions are counted per implementation over moves only: no
    count by check kind (win checks run only for unrefuted moves, so their number would be a verdict)."""
    cut = ("timeout", "deadline")
    per_impl: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for t in tasks:
        if t["id"].endswith("/L3"):
            continue                               # wiring controls are priced separately
        per_impl.setdefault((t["id"], t["label"], t["impl"]), []).append(t)
    per: Dict[Tuple[str, str], float] = {}
    reached: Dict[Tuple[str, str], bool] = {}
    completion = {impl: {"finished": 0, "node_cap": 0, "allowance": 0, "deadline": 0, "error": 0} for impl in ("py", "js")}
    for (i, lab, impl), ts in per_impl.items():
        outs = {t["outcome"] for t in ts}
        s = float(ADJ.PER_MOVE_CAP_S) if outs & set(cut) else sum(float(t["seconds"]) for t in ts)
        per[(i, lab)] = per.get((i, lab), 0.0) + s
        ref = [t for t in ts if t["kind"] == "refute"]
        ok = bool(ref) and ref[0]["outcome"] != "deadline"
        reached[(i, lab)] = reached.get((i, lab), True) and ok
        key = ("deadline" if "deadline" in outs else "allowance" if "timeout" in outs
               else "error" if "error" in outs else "node_cap" if "capped" in outs else "finished")
        completion[impl][key] += 1
    for k in per:
        reached.setdefault(k, False)
    n_reached = {lab: sum(1 for (i, l), r in reached.items() if r and l == lab) for lab in ("T", "S", "T=S")}
    study_reached = sum(n_reached[lab] for lab in STUDY_LABELS)
    vals = [per[k] for k, r in reached.items() if r]
    c = _mean(vals)
    unknown = sum(1 for s in statuses if s in ADJ.UNKNOWN)
    unest = [] if study_reached and c is not None else ["no study move (T or S) reached adjudication"]
    proj = None if unest else n_moves * c / ADJ.WORKERS + wiring_s
    if proj is None:
        cls = ADJ_UNESTABLISHED
    else:
        cls = "ADJ_TOO_COSTLY" if LAUNCH_FACTOR * proj > CAP_S["adjudicate"] else ("ADJ_WEAK" if unknown else "ADJ_OK")
    times = sorted(vals)
    return {"moves": len(per), "moves_reached": n_reached, "per_move_mean_s": c, "per_move_max_s": times[-1] if times else None,
            "unknown_moves": unknown, "capped": sum(s == "CAPPED" for s in statuses),
            "unverified": sum(s == "UNVERIFIED" for s in statuses), "disputed": sum(s == "DISPUTED" for s in statuses),
            "worst_case_moves": n_moves, "projection_s": proj, "unestablished": unest, "established": not unest,
            "class": cls, "completion_by_impl": completion,
            "py_task_max_s": max([t["seconds"] for t in tasks if t["impl"] == "py" and not t["id"].endswith("/L3")], default=None),
            "js_task_max_s": max([t["seconds"] for t in tasks if t["impl"] == "js" and not t["id"].endswith("/L3")], default=None)}


# ─────────────────────── repricing (card revision 2): committed smoke pricing at the new quotas ───────────────────────

REPRICE_FILE = "pricing_r2.json"
#: The study counts the smoke's committed measurement and adjudication projections priced (price_measurement and
#: price_adjudication at 6f56d3c6): 320 halving positions, 160 PUCT positions, 640 worst-case moves.
SMOKE_PRICED_COUNTS = {"halving": 320, "puct": 160, "worst_case_moves": 640}
#: Only these fields are carried. Never `moves`, `moves_reached` or `timed_positions`: with each other they give the
#: smoke's T = S count, which card §9.1 keeps inside the process (#270).
CARRIED_MEAS = ("halving_s", "puct_s", "teacher_per_position_s", "projection_s", "launch_ok", "established", "unestablished")
CARRIED_ADJ = ("class", "projection_s", "per_move_mean_s", "per_move_max_s", "unknown_moves", "worst_case_moves",
               "wiring_ok", "wiring_seconds", "established", "unestablished")


def reprice_generation(committed: Mapping[str, Any], quota_new: Mapping[str, int],
                       quota_priced: Mapping[str, int] = PRICED_QUOTA_R1) -> Dict[str, Any]:
    """P_gen at `quota_new` from a COMMITTED price_generation output priced at `quota_priced`, using nothing else.

    Exact under the frozen rule: a group's cost is quota x (success cost + (1 / lower95 yield - 1) x failure cost),
    summed over colours, so it scales by quota_new / quota_priced; the smoke's start-up is the committed total minus
    its groups (or its recorded startup_s). A stage with quota_new 0 is OMITTED: listed, unpriced, and never unestablished, whatever the committed
    record says about it. Every retained (stage, role) group needs a committed attempt, a usable position and a priced
    projection; the per-ply time and the start-up must be established. Otherwise the group (and its role, and the
    total) is UNESTABLISHED and launch_ok is False (the user's rule 2026-12-01, kept by the amendment)."""
    q = {st: int(quota_new[st]) for st in S.STAGES}
    groups = committed.get("groups") or {}
    out: Dict[str, Any] = {"per_ply_s": committed.get("per_ply_s"), "quota_per_subcell": q,
                           "priced_quota_per_subcell": dict(quota_priced),
                           "omitted": [st for st in S.STAGES if q[st] == 0], "groups": {},
                           "by_role": {role: 0.0 for role in S.ROLES}, "unestablished": []}
    if committed.get("per_ply_s") is None:
        out["unestablished"].append("per-ply time: no usable position")
    total_c = committed.get("projection_s")
    startup = committed.get("startup_s")          # recorded since revision 2; the smoke's record predates it
    if startup is None and total_c is not None and all(g.get("projected_s") is not None for g in groups.values()):
        startup = total_c - sum(g["projected_s"] for g in groups.values())
        if startup < -1e-6:
            startup = None
    if startup is None:
        out["unestablished"].append("smoke start-up: not derivable from the committed record")
    out["startup_s"] = startup
    role_ok = {role: True for role in S.ROLES}
    total = startup or 0.0
    for st in S.STAGES:
        if q[st] == 0:
            continue
        for role in S.ROLES:
            name = f"{st}/{role}"
            g = groups.get(name) or {}
            if not g.get("attempts"):
                reason = "no attempt"
            elif not g.get("positions") or not (g.get("yield_lower95") or 0) > 0 or g.get("projected_s") is None:
                reason = "no usable position"
            elif not quota_priced.get(st, 0) > 0:
                reason = "not priced at the smoke"
            else:
                reason = None
            cost = None if reason else g["projected_s"] * q[st] / quota_priced[st]
            if reason:
                role_ok[role] = False
                out["unestablished"].append(f"{name}: {reason}")
            else:
                out["by_role"][role] += cost
                total += cost
            out["groups"][name] = {"attempts": g.get("attempts", 0), "positions": g.get("positions", 0),
                                   "yield": g.get("yield"), "yield_lower95": g.get("yield_lower95"),
                                   "priced_s": g.get("projected_s"), "projected_s": cost}
    for role in S.ROLES:
        if not role_ok[role]:
            out["by_role"][role] = None
    established = not out["unestablished"]
    out["established"] = established
    out["projection_s"] = total if established else None
    out["launch_ok"] = bool(established and LAUNCH_FACTOR * total <= CAP_S["generate"])
    return out


def build_reprice(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """The revision-2 pricing record from the committed smoke pricing.json alone (no model, no gate, no smoke rerun).
    Measurement and the adjudication class carry over only while the study's counts equal the ones they priced."""
    src_rel = f"{RUN_REL['smoke']}/pricing.json"
    text = (root / src_rel).read_bytes()
    pr = json.loads(text)
    gen = reprice_generation(pr["generation"], S.QUOTA["study"])
    counts = {"halving": N_HALVING, "puct": N_PUCT, "worst_case_moves": 2 * N_HALVING}
    same = counts == SMOKE_PRICED_COUNTS and pr["adjudication"].get("worst_case_moves") == counts["worst_case_moves"]
    meas = {k: pr["measurement"].get(k) for k in CARRIED_MEAS}
    adj = {k: pr["adjudication"].get(k) for k in CARRIED_ADJ}
    unest = [f"generation: {u}" for u in gen["unestablished"]]
    if not same:
        unest.append("measurement and adjudication: the study's counts differ from the ones the smoke priced")
    unest += [f"measurement: {u}" for u in meas.get("unestablished") or []]
    unest += [f"adjudication: {u}" for u in adj.get("unestablished") or []]
    return {"schema": "hard-same-position-reprice/1", "written_by": "script", "card": S.CARD_REL,
            "card_revision": S.CARD_REVISION, "card_sha256": S.CARD_SHA256,
            "source": {"pricing": src_rel, "sha256": _sha(text)}, "study_quota_per_subcell": dict(S.QUOTA["study"]),
            "study_counts": {"by_stage": STUDY_N, **counts}, "generation": gen,
            "measurement": {**meas, "carried_from_smoke": True}, "adjudication": {**adj, "carried_from_smoke": True},
            "proceed": {"generation_launch_ok": gen["launch_ok"],
                        "measurement_launch_ok": bool(same and meas.get("launch_ok")),
                        "adjudication_class": adj.get("class") if same else ADJ_UNESTABLISHED,
                        "unestablished": unest}}


def reprice_text(root: pathlib.Path = ROOT) -> str:
    return json.dumps(build_reprice(root), indent=1, sort_keys=True) + "\n"


def run_reprice(a, root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """Model-free; needs no gate. Writes REPRICE_FILE once (create-only), or with --verify re-derives and compares."""
    if _sha((root / S.CARD_REL).read_bytes()) != S.CARD_SHA256:
        raise Refused(f"the card is not revision {S.CARD_REVISION}")
    smoke = [f"{RUN_REL['smoke']}/record.json", f"{RUN_REL['smoke']}/pricing.json"]
    p = committed_unchanged(root, smoke)
    if p:
        raise Refused("; ".join(p))
    if json.loads((root / smoke[0]).read_text()).get("status") != "COMPLETED":
        raise Refused("the smoke is not COMPLETED")
    text = reprice_text(root)
    path = root / RUN_REL["reprice"] / REPRICE_FILE
    if getattr(a, "verify", False):
        same = path.exists() and path.read_text() == text
        return {"status": "REPRODUCED" if same else "DIFFERS"}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as fh:
        fh.write(text)
    return {"status": "WRITTEN", "sha256": _sha(text.encode())}


# ───────────────────────────────────────────── subprocess stages ─────────────────────────────────────────────

def _call(cmd: Sequence[str], root: pathlib.Path, step: str, log: pathlib.Path) -> None:
    import os
    env = {**os.environ, "PYTHONPATH": "."}
    with open(log, "a") as fh:
        fh.write(f"$ {' '.join(cmd[:6])} ...\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=root, env=env, stdout=fh, stderr=fh)
    if r.returncode == 4:
        raise Refused(f"{step} refused (see {log.name})")
    if r.returncode != 0:
        raise Void(step, f"exit {r.returncode}")


def teacher_measure(a, stage_tag: str, positions: pathlib.Path, work: pathlib.Path, root: pathlib.Path, log: pathlib.Path,
                    doc: Mapping[str, Any]) -> Dict[str, Any]:
    base = [a.teacher_python, "-B", "-m", "scripts.GPU.alphazero.hsp_teacher"]
    lock = work / "lockstep.json"
    _call(base + ["lockstep", "--stage", stage_tag, "--positions", str(positions), "--clone-root", a.clone_root,
                  "--out", str(lock)], root, "teacher lockstep", log)
    lk = json.loads(lock.read_text())
    if lk["void"]:
        raise Void("lockstep", f"{len(lk['dropped'])} positions dropped, I3 failures {len(lk['i3_failed'])}")
    t0 = time.monotonic()
    tout = work / "teacher.json"
    _call(base + ["score", "--stage", stage_tag, "--positions", str(positions), "--lockstep", str(lock),
                  "--clone-root", a.clone_root, "--out", str(tout)], root, "teacher score", log)
    t_s = time.monotonic() - t0
    ids = work / "i2_ids.json"
    ids.write_text(json.dumps(doc["integrity"]["i2"]))
    t2 = work / "teacher_i2.json"
    _call(base + ["score", "--stage", stage_tag, "--positions", str(positions), "--lockstep", str(lock),
                  "--clone-root", a.clone_root, "--out", str(t2), "--ids", str(ids)], root, "teacher I2", log)
    sc, sc2 = json.loads(tout.read_text())["scores"], json.loads(t2.read_text())["scores"]
    for i in doc["integrity"]["i2"]:
        if i in sc and sc2.get(i, {}).get("T") != sc[i]["T"]:
            raise Void("I2", f"{i}: the fresh teacher process chose differently")
    for r in doc["integrity_replay"]:
        if r["mover"] == "teacher" and sc.get(r["id"], {}).get("T") != r["recorded"]:
            raise Void("I3", f"{r['id']}: the teacher's move is not the recorded move")
    return {"lockstep": lk, "teacher": json.loads(tout.read_text()), "teacher_seconds": t_s,
            "dropped": lk["dropped"]}


def adjudication_items(doc: Mapping[str, Any], teacher: Mapping[str, Any], hard: Mapping[str, Any], *, smoke: bool) -> List[Dict[str, Any]]:
    items = []
    for p in doc["positions"]:
        if p["ply"] < 20 or p["id"] not in teacher["scores"]:
            continue
        T = teacher["scores"][p["id"]]["T"]
        Sm = hard[p["id"]]["search"][1]["choice"]
        if T == Sm:
            if smoke:
                items.append({"id": p["id"], "label": "T=S", "moves": p["moves"], "move": T})
            continue
        items.append({"id": p["id"], "label": "T", "moves": p["moves"], "move": T})
        items.append({"id": p["id"], "label": "S", "moves": p["moves"], "move": Sm})
    return items


# ───────────────────────────────────────────── the stages ─────────────────────────────────────────────

def common_preconditions(stage: str, root: pathlib.Path, gate=S.gate_open) -> None:
    if not gate(GATE[stage], root):
        raise Refused(f"{GATE[stage]} is closed")
    if _sha((root / S.CARD_REL).read_bytes()) != S.CARD_SHA256:
        raise Refused(f"the card is not revision {S.CARD_REVISION}")
    p = committed_unchanged(root, [BUILD_TESTS_REL, WIRING_REL, *CODE])
    if p:
        raise Refused("; ".join(p[:3]))
    if not json.loads((root / WIRING_REL).read_text()).get("ok"):
        raise Refused("the build's wiring record is not ok")
    if (root / RUN_REL[stage]).exists():
        raise Refused(f"{RUN_REL[stage]} exists (one-shot)")


def run_smoke(a, root: pathlib.Path = ROOT, gate=S.gate_open) -> Dict[str, Any]:
    common_preconditions("smoke", root, gate)
    t0 = time.monotonic()
    out = root / RUN_REL["smoke"]
    work = pathlib.Path(tempfile.mkdtemp(prefix="hsp-smoke-"))
    log = work / "log.txt"
    rec: Dict[str, Any] = {"schema": "hard-same-position-smoke/1", "written_by": "script", "status": "VOID"}
    try:
        gen = work / "gen"
        _call([a.node, "tests/hdd/hsp_generate.mjs", "run", "smoke", "--out", str(gen), "--teacher-python", a.teacher_python,
               "--clone-root", a.clone_root, "--soft-deadline-s", str(GEN_SOFT_S["smoke"])], root, "generate", log)
        g = json.loads((gen / "record.json").read_text())
        doc = freeze("smoke", gen, root)
        positions = work / "positions.json"
        positions.write_text(json.dumps(doc))
        tm = teacher_measure(a, "smoke", positions, work, root, log, doc)
        _call([a.node, "tests/hdd/hsp_measure.mjs", "run", "smoke", "--positions", str(positions), "--out", str(work / "hard")],
              root, "hard measure", log)
        hm = json.loads((work / "hard" / "record.json").read_text())
        hard = AN.load_hard(work / "hard" / "hard.jsonl")
        w0 = time.monotonic()
        adj_deadline = min(w0 + SMOKE_ADJ_CAP_S, t0 + CAP_S["smoke"] - 300)
        wiring = ADJ.wiring(root, node=a.node, deadline=adj_deadline)
        wiring_s = time.monotonic() - w0
        if not wiring["ok"]:
            raise Void("wiring", "a wiring control failed")
        items = adjudication_items(doc, tm["teacher"], hard, smoke=True)
        adj = ADJ.adjudicate_moves(items, node=a.node, deadline=adj_deadline)
        statuses = [r["status"] for r in adj["results"]]
        slots = [json.loads(x) for x in (gen / "slots.jsonl").read_text().splitlines() if x.strip()]
        pricing = {
            "schema": "hard-same-position-pricing/1",
            "generation": {**price_generation(slots, g["startup_seconds"]), "smoke_status": g["status"],
                           "smoke_slots": g["slots"], "smoke_positions": g["positions"], "by_subcell": g["by_subcell"]},
            "measurement": price_measurement(hm["per_position"], tm["teacher_seconds"], len(doc["positions"]), 60.0),
            "adjudication": {**price_adjudication(adj["tasks"], statuses, wiring_s), "wiring_ok": wiring["ok"],
                             "wiring_seconds": wiring_s},
            "integrity": {"i1": len(hm["i1"]), "i3_hard": len(hm["i3"]), "i2_and_i3_teacher": "passed",
                          "lockstep_dropped": len(tm["dropped"])},
        }
        pricing["proceed"] = {"generation_launch_ok": pricing["generation"]["launch_ok"],
                              "measurement_launch_ok": pricing["measurement"]["launch_ok"],
                              "adjudication_class": pricing["adjudication"]["class"],
                              "unestablished": [*(f"generation: {u}" for u in pricing["generation"]["unestablished"]),
                                                *(f"measurement: {u}" for u in pricing["measurement"]["unestablished"]),
                                                *(f"adjudication: {u}" for u in pricing["adjudication"]["unestablished"])]}
        rec.update(status="COMPLETED", seconds=time.monotonic() - t0, proceed=pricing["proceed"])
        out.mkdir(parents=True)
        with open(out / "pricing.json", "x") as fh:
            fh.write(json.dumps(pricing, indent=1, sort_keys=True) + "\n")
    except Void as e:
        rec.update(void={"step": e.step, "detail": e.detail[:300]})
    finally:
        rec["seconds"] = time.monotonic() - t0
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "record.json", "x") as fh:
            fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        shutil.rmtree(work, ignore_errors=True)
    return rec


def run_generate(a, root: pathlib.Path = ROOT, gate=S.gate_open) -> Dict[str, Any]:
    """Card revision 2: launch is judged by the committed repricing record (the smoke's pricing at the revision-2
    quotas), which must reproduce from the committed smoke pricing; the smoke's own generation verdict priced the
    revision-1 quotas and is not read."""
    common_preconditions("generate", root, gate)
    rp_rel = f"{RUN_REL['reprice']}/{REPRICE_FILE}"
    p = committed_unchanged(root, [f"{RUN_REL['smoke']}/record.json", f"{RUN_REL['smoke']}/pricing.json", rp_rel])
    if p:
        raise Refused("; ".join(p))
    if (root / rp_rel).read_text() != reprice_text(root):
        raise Refused(f"{rp_rel} does not reproduce from the committed smoke pricing at the current quotas and card")
    pr = json.loads((root / rp_rel).read_text())["proceed"]
    if not pr["generation_launch_ok"] or not pr["measurement_launch_ok"]:
        raise Refused(f"the repriced projections do not permit the run: {pr}")
    if pr["adjudication_class"] != "ADJ_OK" and not a.q1_only:
        raise Refused(f"adjudication is {pr['adjudication_class']}: generation needs the user's Q1-only approval")
    out = root / RUN_REL["generate"]
    gen = out / "generation"
    log_dir = out
    out.mkdir(parents=True)
    rec: Dict[str, Any] = {"schema": "hard-same-position-freeze/1", "written_by": "script", "q1_only": bool(a.q1_only)}
    try:
        _call([a.node, "tests/hdd/hsp_generate.mjs", "run", "study", "--out", str(gen), "--teacher-python", a.teacher_python,
               "--clone-root", a.clone_root, "--soft-deadline-s", str(GEN_SOFT_S["generate"])], root, "generate", log_dir / "log.txt")
        doc = freeze("study", gen, root)
        text = json.dumps(doc, indent=1) + "\n"
        with open(out / "positions.json", "x") as fh:
            fh.write(text)
        rec.update(status="FROZEN" if doc["generation_status"] == "COMPLETED" else doc["generation_status"],
                   positions=len(doc["positions"]), positions_sha256=_sha(text.encode()), by_subcell=doc["by_subcell"],
                   code_sha256=doc["code_sha256"])
    except Void as e:
        rec.update(status="VOID", void={"step": e.step, "detail": e.detail[:300]})
    with open(out / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def _frozen(root: pathlib.Path) -> Tuple[pathlib.Path, Dict[str, Any]]:
    g = root / RUN_REL["generate"]
    p = committed_unchanged(root, [f"{RUN_REL['generate']}/record.json", f"{RUN_REL['generate']}/positions.json"])
    if p:
        raise Refused("; ".join(p))
    rec = json.loads((g / "record.json").read_text())
    if rec.get("status") not in ("FROZEN", "STOP_CAP", "STOP_POOL"):
        raise Refused(f"the generation record is {rec.get('status')}")
    if _sha((g / "positions.json").read_bytes()) != rec["positions_sha256"]:
        raise Refused("positions.json is not the frozen file")
    if code_hashes(root) != rec["code_sha256"]:
        raise Refused("the code changed since the freeze")
    return g / "positions.json", json.loads((g / "positions.json").read_text())


def run_measure(a, root: pathlib.Path = ROOT, gate=S.gate_open) -> Dict[str, Any]:
    common_preconditions("measure", root, gate)
    positions, doc = _frozen(root)
    out = root / RUN_REL["measure"]
    out.mkdir(parents=True)
    rec: Dict[str, Any] = {"schema": "hard-same-position-measure/1", "written_by": "script"}
    try:
        tm = teacher_measure(a, "measure", positions, out, root, out / "log.txt", doc)
        _call([a.node, "tests/hdd/hsp_measure.mjs", "run", "study", "--positions", str(positions), "--out", str(out / "hard")],
              root, "hard measure", out / "log.txt")
        rec.update(status="COMPLETED", dropped=tm["dropped"], teacher_seconds=tm["teacher_seconds"])
    except Void as e:
        rec.update(status="VOID", void={"step": e.step, "detail": e.detail[:300]})
    with open(out / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def run_adjudicate(a, root: pathlib.Path = ROOT, gate=S.gate_open) -> Dict[str, Any]:
    common_preconditions("adjudicate", root, gate)
    positions, doc = _frozen(root)
    m = root / RUN_REL["measure"]
    p = committed_unchanged(root, [f"{RUN_REL['measure']}/record.json", f"{RUN_REL['measure']}/teacher.json",
                                   f"{RUN_REL['measure']}/hard/hard.jsonl", f"{RUN_REL['smoke']}/pricing.json"])
    if p:
        raise Refused("; ".join(p))
    if json.loads((m / "record.json").read_text()).get("status") != "COMPLETED":
        raise Refused("the measurement is not COMPLETED")
    teacher = json.loads((m / "teacher.json").read_text())
    hard = AN.load_hard(m / "hard" / "hard.jsonl")
    items = adjudication_items(doc, teacher, hard, smoke=False)
    pr = json.loads((root / RUN_REL["smoke"] / "pricing.json").read_text())["adjudication"]
    if pr.get("class") != "ADJ_OK" or pr.get("projection_s") is None or pr.get("per_move_mean_s") is None:
        raise Refused(f"the smoke's adjudication pricing is {pr.get('class')} (study adjudication needs an established ADJ_OK)")
    proj = len(items) * pr["per_move_mean_s"] / ADJ.WORKERS + pr["wiring_seconds"]
    if LAUNCH_FACTOR * proj > CAP_S["adjudicate"]:
        raise Refused(f"1.5 x P_adj = {LAUNCH_FACTOR * proj:.0f} s exceeds {CAP_S['adjudicate']} s ({len(items)} moves)")
    out = root / RUN_REL["adjudicate"]
    out.mkdir(parents=True)
    t0 = time.monotonic()
    deadline = t0 + CAP_S["adjudicate"] - 120
    rec: Dict[str, Any] = {"schema": "hard-same-position-adjudicate/1", "written_by": "script", "moves": len(items),
                           "projection_s": proj}
    wiring = ADJ.wiring(root, node=a.node, deadline=deadline)
    if not wiring["ok"]:
        rec.update(status="VOID", void={"step": "wiring", "detail": "a wiring control failed"})
    else:
        res = ADJ.adjudicate_moves(items, node=a.node, deadline=deadline)
        disputed = sum(1 for r in res["results"] if r["status"] == "DISPUTED")
        with open(out / "adjudication.json", "x") as fh:
            fh.write(json.dumps({**res, "wiring": wiring}, indent=1) + "\n")
        rec.update(status="COMPLETED" if disputed < 3 else "VOID", disputed=disputed,
                   unknown=sum(1 for r in res["results"] if r["status"] in ADJ.UNKNOWN))
    rec["seconds"] = time.monotonic() - t0
    with open(out / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return rec


def run_analyse(a, root: pathlib.Path = ROOT) -> Dict[str, Any]:
    positions, doc = _frozen(root)
    m = root / RUN_REL["measure"]
    adj = root / RUN_REL["adjudicate"] / "adjudication.json"
    out = root / RUN_REL["analyse"]
    if out.exists():
        raise Refused(f"{RUN_REL['analyse']} exists (one-shot)")
    args = lambda o: ["--positions", str(positions), "--teacher", str(m / "teacher.json"),  # noqa: E731
                      "--hard", str(m / "hard" / "hard.jsonl"), "--out", str(o)] + (["--adjudication", str(adj)] if adj.exists() else [])
    out.mkdir(parents=True)
    AN.main(["run", *args(out / "analysis.json")])
    AN.main(["run", *args(out / "analysis_repeat.json")])
    same = (out / "analysis.json").read_bytes() == (out / "analysis_repeat.json").read_bytes()
    (out / "analysis_repeat.json").unlink()
    if not same:
        raise Void("analyse", "the two runs differ")
    return {"status": "COMPLETED"}


def main(argv=None, root: pathlib.Path = ROOT) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "generate", "measure", "adjudicate", "analyse", "reprice"])
    ap.add_argument("--teacher-python")
    ap.add_argument("--clone-root")
    ap.add_argument("--node", default="node")
    ap.add_argument("--q1-only", action="store_true")
    ap.add_argument("--verify", action="store_true", help="reprice only: re-derive and compare with the committed record")
    a = ap.parse_args(argv)
    try:
        if a.stage in ("smoke", "generate", "measure") and not (a.teacher_python and a.clone_root):
            raise Refused("--teacher-python and --clone-root are required")
        fn = {"smoke": run_smoke, "generate": run_generate, "measure": run_measure, "adjudicate": run_adjudicate,
              "analyse": run_analyse, "reprice": run_reprice}[a.stage]
        rec = fn(a, root)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 4
    except Void as e:
        print(f"VOID: {e}", file=sys.stderr)
        return 3
    print(json.dumps({"status": rec.get("status")}))
    if rec.get("status") == "DIFFERS":
        return 1
    return 0 if rec.get("status") not in ("VOID",) else 3


if __name__ == "__main__":
    sys.exit(main())

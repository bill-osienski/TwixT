"""FIXED-SHAPE BATCHING -- does B1600 fit within S400's time when every evaluator call has ONE input shape?
(prepared 2026-10-15; the run needs approval)

Production files are unchanged. The prototype is a LocalGPUEvaluator subclass whose infer pads every call to
14 boards x 528 move slots (zero boards; zero rows/cols with mask 0), calls the production infer once on the
padded arrays, and returns only the real rows and slots. 528 is the most legal moves either side can have on
24x24 (22 x 24); a larger call is an error, not a fallback. 14 is the frozen eval_batch_size.

The run reuses 01_profile.py, 02_sync_compare.py and 04_batch_feasibility.py: the same three fixtures, the pinned
incumbent, the test-only seeds, S400 on the production evaluator and B1600 on search_from_root with the frozen
batch settings (asserted). It goes as follows:
* one network load through eval_runner's factory (the production evaluator, used by S400); the fixed-shape
  evaluator shares that network;
* six warm-up infers, fixed in advance and recorded apart from the searches: one per fixture root on the
  production evaluator, then one per fixture root on the fixed-shape evaluator;
* per fixture: S400 (production evaluator), then B1600 (fixed-shape evaluator). 6 searches, 6,000 simulations.

Checks (any failure is a STOP, with details in the record):
* S400 must EXACTLY match run/record.json, as in 02_sync_compare.py;
* B1600 passes 04's accounting checks AND reproduces the ORIGINAL B1600 from batch-feasibility/record.json
  (SHA-256 pinned): visit-count digest, root value repr and most-visited move;
* every evaluator output is finite.

Criterion, unchanged from 04 and frozen in advance: FEASIBLE if fixed-shape B1600's combined search time is at most
S400's combined search time measured in this run (ratio <= 1.00), else NOT_FEASIBLE. Every timed search call is
kept in the record; nothing is subtracted. One configuration, no fallback, no extra warming.

  --out DIR   DIR must exist (the launch creates it) and hold no record.json; writes DIR/record.json.

Exit 0 COMPLETED (whatever the verdict) / 2 STOP / 3 STOP_ERROR / 4 REFUSED.
"""
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("search_profile_04", HERE / "04_batch_feasibility.py")
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)                      # definitions only; it loads 02 as D.C and 01 as D.P
C, P = D.C, D.P

FEASIBILITY = HERE / "batch-feasibility/record.json"
FEASIBILITY_SHA256 = "0c7784e7bf37483a0365b572a1d810f17bb4aa0a1f9b26f50eb2083ca3a717c7"
PAD_B, PAD_M = 14, 528
REPRODUCE = ("visit_counts_sha256", "root_value", "most_visited")
EXIT = {"COMPLETED": 0, "STOP": 2, "STOP_ERROR": 3, "REFUSED": 4}


def fixed_class(LE):
    import numpy as np

    class FixedShapeEvaluator(LE.LocalGPUEvaluator):
        def infer(self, boards, move_rows, move_cols, move_mask, active_size):
            b, m = boards.shape[0], move_rows.shape[1]
            if b > PAD_B or m > PAD_M:
                raise RuntimeError(f"call of {b} boards x {m} moves exceeds the fixed {PAD_B} x {PAD_M}")
            pb = np.zeros((PAD_B,) + boards.shape[1:], boards.dtype)
            pr = np.zeros((PAD_B, PAD_M), move_rows.dtype)
            pc = np.zeros((PAD_B, PAD_M), move_cols.dtype)
            pm = np.zeros((PAD_B, PAD_M), move_mask.dtype)
            pb[:b], pr[:b, :m], pc[:b, :m], pm[:b, :m] = boards, move_rows, move_cols, move_mask
            priors, values = super().infer(pb, pr, pc, pm, active_size)
            return np.ascontiguousarray(priors[:b, :m]), np.ascontiguousarray(values[:b])

    return FixedShapeEvaluator


def load_feasibility(sd):
    raw = FEASIBILITY.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FEASIBILITY_SHA256:
        raise P.Refused("batch-feasibility/record.json is not the pinned record")
    rec = json.loads(raw)
    if rec["verdict"] != "COMPLETED" or rec["seeds"] != sd or \
            tuple(rec["frozen_batched_settings"][k] for k in ("n_simulations", "eval_batch_size",
                                                                 "pending_virtual_visits", "stall_flush_sims",
                                                                 "closeout_td1_visit_forcing_enabled", "c_puct",
                                                                 "fpu_policy_mass_reduction")) != D.FROZEN_B:
        raise P.Refused("the feasibility record is not a COMPLETED run with these seeds and batch settings")
    return {s["fixture"]: s for s in rec["searches"] if s["arm"] == "B1600"}


def calls_kept(log):
    """Every timed call: [boards, move slots] as the caller passed them, elapsed ms, first-seen (caller's shape)."""
    return [[c["shape"][0], c["shape"][1], c["ns"] / 1e6, c["first_seen"]] for c in log]


def run(rec, states, sd, base, orig):
    t = time.perf_counter()
    from scripts.GPU.alphazero import local_evaluator as LE
    from scripts.GPU.alphazero.eval_runner import _default_evaluator_factory
    rec["phases_s"] = {"imports": time.perf_counter() - t}
    cfg = D.batched_cfg()
    if cfg.eval_batch_size != PAD_B:
        raise P.Refused(f"eval_batch_size {cfg.eval_batch_size} is not the padded batch {PAD_B}")
    t = time.perf_counter()
    ev = _default_evaluator_factory(str(P.CKPT))
    rec["phases_s"]["factory"] = time.perf_counter() - t
    if type(ev) is not LE.LocalGPUEvaluator or ev._use_compile is not True:
        raise P.Refused("the factory did not return the production compile=True evaluator")
    t = time.perf_counter()
    fx = fixed_class(LE)(ev.network, compile=True)
    rec["phases_s"]["fixed_shape_construct"] = time.perf_counter() - t
    calls = {"production": D.Calls(ev), "fixed_shape": D.Calls(fx)}

    rec["warmups"] = []
    for arm, e in (("production", ev), ("fixed_shape", fx)):
        for n in P.FIXTURES:
            seconds = P.warmup(e, states[n])
            log = calls[arm].take(f"warmup {arm} {n}")
            rec["warmups"].append({"evaluator": arm, "fixture": n, "seconds": seconds, "calls": calls_kept(log)})
    rec["searches"] = []
    for n in P.FIXTURES:
        want = base["positions"][n]["baseline"]
        r = C.search(ev, n, "S400", states[n], sd[n], want)
        log = calls["production"].take(f"{n}/S400")
        rec["searches"].append({"fixture": n, "arm": "S400", "evaluator": "production", "simulations": P.SIMS,
                                "matched_baseline": True, **r, **D.describe(log), "calls": calls_kept(log)})
        r = D.batched(fx, cfg, n, states[n], sd[n], want["most_visited"])
        log = calls["fixed_shape"].take(f"{n}/B1600")
        s = {"fixture": n, "arm": "B1600", "evaluator": "fixed_shape", "simulations": D.SIMS_B, **r,
             **D.describe(log), "calls": calls_kept(log)}
        rec["searches"].append(s)
        if s["evaluated_rows"] != 1 + s["counters"]["_unique_leaves_expanded"]:
            raise C.Stop(f"{n}/B1600: evaluated rows are not 1 root + expanded leaf nodes",
                         {"fixture": n, "arm": "B1600", "fields": ["evaluated_rows"],
                          "evaluated_rows": s["evaluated_rows"],
                          "expanded_leaf_nodes": s["counters"]["_unique_leaves_expanded"]})
        bad = [k for k in REPRODUCE if s[k] != orig[n][k]]
        if bad:
            raise C.Stop(f"{n}/B1600: fixed-shape search differs from the original B1600 in {bad}",
                         {"fixture": n, "arm": "B1600", "fields": bad, "computed": {k: s[k] for k in bad},
                          "original": {k: orig[n][k] for k in bad}})
        s["reproduced_original_b1600"] = True

    def total(arm, fixture=None):
        return sum(x["wall_ms"] for x in rec["searches"] if x["arm"] == arm and fixture in (None, x["fixture"]))

    s400, b = total("S400"), total("B1600")
    rec["combined"] = {"timing": "all timed calls kept, nothing subtracted", "s400_ms": s400, "b1600_fixed_ms": b,
                       "ratio": b / s400, "criterion_max_ratio": D.CRITERION,
                       "simulations": sum(x["simulations"] for x in rec["searches"]),
                       "per_fixture_ratio": {n: total("B1600", n) / total("S400", n) for n in P.FIXTURES},
                       "original_b1600_ms_for_reference": {n: orig[n]["wall_ms"] for n in P.FIXTURES}}
    rec["feasibility"] = "FEASIBLE" if b / s400 <= D.CRITERION else "NOT_FEASIBLE"


def main(argv):
    out = pathlib.Path(argv[argv.index("--out") + 1]) if "--out" in argv else None
    if out is None or not out.is_dir() or (out / "record.json").exists():
        print("REFUSED: --out must name an existing directory without record.json", file=sys.stderr)
        return EXIT["REFUSED"]
    rec = {"kind": "search-fixed-shape-batching/1",
           "script": "docs/superpowers/evidence/search-profile/05_fixed_shape.py",
           "fixed_shape": {"boards": PAD_B, "move_slots": PAD_M}, "strength_verdict": None,
           "limitation": "one search per arm per fixture; first_seen refers to the caller's unpadded shape, the "
                         "fixed-shape evaluator always runs 14 x 528; not steady-state gameplay latency"}
    t0 = time.perf_counter()
    try:
        states, sd, sha1 = P.preflight()           # fixtures, test-only seeds and checkpoint hash, before MLX
        base = C.load_baseline()
        if base["seeds"]["values"] != sd:
            raise P.Refused("the baseline seeds are not this run's seeds")
        orig = load_feasibility(sd)
        import mlx.core
        import numpy
        rec.update({"head": P.git("rev-parse", "HEAD"), "dirty_paths": P.git("status", "--porcelain").splitlines(),
                    "checkpoint": {"path": str(P.CKPT), "sha1_verified": sha1},
                    "baseline": {"path": str(C.BASELINE.relative_to(P.ROOT)), "sha256": C.BASELINE_SHA256},
                    "original_b1600": {"path": str(FEASIBILITY.relative_to(P.ROOT)), "sha256": FEASIBILITY_SHA256},
                    "seeds": sd, "loadavg_before": os.getloadavg(),
                    "environment": {"python": sys.version, "platform": platform.platform(),
                                    "executable": sys.executable, "mlx": mlx.core.__version__,
                                    "numpy": numpy.__version__}})
        run(rec, states, sd, base, orig)
        rec["loadavg_after"] = os.getloadavg()
        rec["verdict"], code = "COMPLETED", EXIT["COMPLETED"]
    except P.Refused as e:
        rec["verdict"], rec["error"], code = "REFUSED", str(e), EXIT["REFUSED"]
        print(f"REFUSED: {e}", file=sys.stderr)
    except C.Stop as e:
        rec["verdict"], rec["error"], rec["mismatch"], code = "STOP", str(e), e.details, EXIT["STOP"]
        print(f"STOP: {e}", file=sys.stderr)
    except Exception as e:  # noqa: BLE001 -- the record boundary covers every failure
        rec["verdict"], rec["error"], code = "STOP_ERROR", traceback.format_exc(), EXIT["STOP_ERROR"]
        print(f"STOP_ERROR: {e!r}", file=sys.stderr)
    rec["total_seconds"] = time.perf_counter() - t0
    with open(out / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    if code == 0:
        m = rec["combined"]
        print(f"COMPLETED: {m['simulations']} simulations, S400 matched the baseline 3/3, fixed-shape B1600 "
              f"reproduced the original 3/3; S400 {m['s400_ms']:.0f} ms, B1600 {m['b1600_fixed_ms']:.0f} ms, "
              f"ratio {m['ratio']:.3f} -> {rec['feasibility']}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

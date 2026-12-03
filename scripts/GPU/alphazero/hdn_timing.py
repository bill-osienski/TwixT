"""Hard deeper-network card, revision 1 (docs/superpowers/2026-12-02-hard-deeper-network-card.md), Stage T (§6): timing
through the shipped search path. No training, no teacher, no game between networks.

    python -m scripts.GPU.alphazero.hdn_timing boards     # model-free: the 64 timing boards + 4 warm-up boards
    python -m scripts.GPU.alphazero.hdn_timing schedule   # model-free: the frozen warm-up and interleaving order
    MLX_ENABLE_TF32=0 python -m scripts.GPU.alphazero.hdn_timing run --node <node>   # HDN_TIMING_AUTHORIZED only

`run` (behind its gate, once):
  1. binds the card (revision 1), the committed boards and schedule, and the deployed MLX state (`5dafde11…`, reloaded
     at state digest `adba50fb…`, read-only: nothing is written next to it);
  2. builds the timing networks in memory and saves them create-only under ~/twixt-cache/hard-deeper/timing/:
       G9, G12      deployed blocks 0-5, then added block k = a copy of original block (k - 6) mod 6, conv and BN alike,
                    with that block's BN2 weight (gamma2) and bias (beta2) multiplied by 0.1 (card §6.2: representative
                    nonzero weights);
       G12id        G12 with every added block's gamma2 = beta2 = 0 (the identity start; DESCRIPTIVE ONLY, never sets B);
     and exports G6 (the deployed file itself) and each of them with the unmodified exporter (`export_onnx`, the CLI
     H-OP and H-MX used), changing only the weights path, the output and `--blocks`;
  3. structural checks: G6's graph signature equals the deployed pair's (`627c8d774df838a8`); every timing graph has
     the deployed pair's inputs and outputs;
  4. runs the Node driver (tests/hdd/hdn_timing.mjs), which checks the gate again, the G6 parity against the deployed
     pair on all 64 boards, then the frozen warm-up and the frozen interleaved schedule through `protocolMove`;
  5. analyses the rows (`analyse`, pure) into record.json: T6, B_9, B_12, the depth decision (§6.3), pooled and by
     phase (opening, plies < 20; halving, plies >= 20).
Any failed binding refuses (exit 4, nothing written); any failed check after the record opens is VOID (exit 3); a
completed run (a depth, or STOP_TOO_SLOW) exits 0. No retry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import random
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD_REL = "docs/superpowers/2026-12-02-hard-deeper-network-card.md"
CARD_REVISION = 1
CARD_SHA256 = "8add16d701fe0b05c69d6657a9c945ad5b972366841310affae97f211d4a431a"
GATE_REL = "scripts/GPU/alphazero/hdn_timing_authorization.py"
GATE = "HDN_TIMING_AUTHORIZED"
NS = "hard-deeper/20261202/timing"
BUILD_REL = "docs/superpowers/evidence/hard-deeper-timing-build"
BOARDS_REL = f"{BUILD_REL}/boards.json"
SCHEDULE_REL = f"{BUILD_REL}/schedule.json"
EV_REL = "docs/superpowers/evidence/hard-deeper-timing"
CACHE = pathlib.Path.home() / "twixt-cache" / "hard-deeper" / "timing"
NODE_DRIVER = "tests/hdd/hdn_timing.mjs"

DEPLOYED_MLX = pathlib.Path.home() / "twixt-cache" / "htb-mix" / "challenger.safetensors"
DEPLOYED_MLX_SHA256 = "5dafde1152bf83aff8d3c180396477eae625937619bd549ea04336f26c83d38a"
DEPLOYED_STATE_DIGEST = "adba50fb2e241ec0388fa99998b392c3e0b431b55c10676800a546899aee34b2"
DEPLOYED_ID = "627c8d774df838a8"
DEPLOYED_BLOCKS, DEPLOYED_HIDDEN = 6, 128
DEPLOYED_DIR_REL = f"models/{DEPLOYED_ID}"

# Card §6.2-§6.3, as written.
N_BOARDS = 64
N_OPENING = 32                      # boards 0-31: plies 4-19 (opening path); 32-63: plies 20-80 (halving path)
OPENING_PLIES = (4, 19)
HALVING_PLIES = (20, 80)
N_WARMUP = 4
REPS = 2
LADDER = (200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80)
FLOOR = 120
BASE_SIMS = 200
IDENTITY_BUDGETS = (200, 120)       # G12id, descriptive only (§6.2)
LATENCY_EVALS = 50
WARMUP_EVALS = 20
SCALE = 0.1                         # gamma2 and beta2 of an added block, G9 / G12
GRAPHS = ("H", "G6", "G9", "G12", "G12id")
BLOCKS = {"H": 6, "G6": 6, "G9": 9, "G12": 12, "G12id": 12}
DECIDING = ("G9", "G12")            # only the nonzero deeper graphs set a budget
SEARCH_CELLS: Tuple[Tuple[str, int], ...] = (
    (("H", BASE_SIMS), ("G6", BASE_SIMS)) + tuple(("G9", b) for b in LADDER) + tuple(("G12", b) for b in LADDER)
    + tuple(("G12id", b) for b in IDENTITY_BUDGETS))

EXIT = {"COMPLETED": 0, "CRASHED": 1, "USAGE": 2, "VOID": 3, "REFUSED": 4}


class Refused(Exception):
    pass


class Void(Exception):
    def __init__(self, step: str, detail: str):
        super().__init__(f"{step}: {detail}")
        self.step, self.detail = step, detail


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: pathlib.Path) -> str:
    return sha256_bytes(pathlib.Path(p).read_bytes())


def _h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16)


def gate_open(root: pathlib.Path = ROOT) -> bool:
    """Open only if the gate line reads exactly `HDN_TIMING_AUTHORIZED = True` (read as text, never imported)."""
    text = (pathlib.Path(root) / GATE_REL).read_text()
    return f"{GATE} = True" in text.splitlines()


# ───────────────────────────────────────────── the boards (model-free) ─────────────────────────────────────────────

def heuristic_game(seed_text: str) -> List[List[int]]:
    """One game by `hdd_generate`'s heuristic player (imported read-only), seeded from `seed_text`."""
    from . import hdd_generate as G
    from .hdd_board import NAME, Board, rc

    rng = random.Random(_h(seed_text))
    b = Board()
    history: List[Tuple[str, int, int]] = []
    moves: List[List[int]] = []
    while b.ply < G.GAME_PLY_CAP and b.winner() is None and b.has_legal(b.to_move):
        x = G.choose(b, history, rng)
        history.append((NAME[b.to_move], *rc(x)))
        moves.append(list(rc(x)))
        b.place(x)
    return moves


def target_ply(kind: str, index: int) -> int:
    lo, hi = OPENING_PLIES if (kind == "board" and index < N_OPENING) else HALVING_PLIES
    if kind == "warmup":
        lo, hi = (OPENING_PLIES if index % 2 == 0 else HALVING_PLIES)
    return lo + _h(f"{NS}/{kind} {index}/ply") % (hi - lo + 1)


def build_boards(game: Callable[[str], List[List[int]]] = heuristic_game) -> Dict[str, Any]:
    """Card §6.2: one board per game, at a hash-drawn ply; a game that ends at or before its target ply is skipped
    (recorded) and the next game index is drawn. Boards 0-31 at plies 4-19, 32-63 at plies 20-80; four warm-up boards
    from a separate namespace (alternating phases), never timed."""
    out: Dict[str, Any] = {"schema": "hard-deeper-timing-boards/1", "namespace": NS, "card_sha256": CARD_SHA256,
                           "boards": [], "warmup": [], "skipped": []}
    for kind, count in (("board", N_BOARDS), ("warmup", N_WARMUP)):
        g = 0
        for i in range(count):
            t = target_ply(kind, i)
            while True:
                moves = game(f"{NS}/{kind}/game {g}")
                if len(moves) > t:
                    break
                out["skipped"].append({"kind": kind, "index": i, "game": g, "length": len(moves), "target": t})
                g += 1
            seeds = _h(f"{NS}/{kind} {i}/seeds")
            entry = {"index": i, "game": g, "ply": t, "phase": "opening" if t < 20 else "halving",
                     "moves": moves[:t], "seeds": {"search": seeds >> 16, "readout": _h(f"{NS}/{kind} {i}/readout") >> 16}}
            out["boards" if kind == "board" else "warmup"].append(entry)
            g += 1
    return out


# ───────────────────────────────────────── the frozen schedule (model-free) ─────────────────────────────────────────

def build_schedule() -> Dict[str, Any]:
    """Card §6.2 and the user's build approval: the warm-up and the interleaving order, frozen before any timing.

    Warm-up: every graph in GRAPHS order, on each warm-up board, one search at 200 and WARMUP_EVALS evaluations.
    Timed: REPS repetitions; in each, the 64 boards in a hash order of that repetition; on each board, its 5 latency
    cells and 28 search cells in a hash order of (repetition, board). Every cell of a board uses that board's seed pair,
    whatever the graph, budget or repetition."""
    warm = [{"graph": g, "board": w} for w in range(N_WARMUP) for g in GRAPHS]
    cells = [("LAT", g, None) for g in GRAPHS] + [("SEARCH", g, b) for g, b in SEARCH_CELLS]
    timed = []
    for r in range(REPS):
        order = sorted(range(N_BOARDS), key=lambda i: hashlib.sha256(f"{NS}/order/rep {r}/board {i}".encode()).hexdigest())
        for i in order:
            cs = sorted(cells, key=lambda c: hashlib.sha256(f"{NS}/order/rep {r}/board {i}/{c[0]} {c[1]} {c[2]}".encode()).hexdigest())
            for kind, g, b in cs:
                timed.append({"rep": r, "board": i, "kind": kind, "graph": g, "budget": b})
    return {"schema": "hard-deeper-timing-schedule/1", "namespace": NS, "card_sha256": CARD_SHA256,
            "graphs": list(GRAPHS), "ladder": list(LADDER), "identity_budgets": list(IDENTITY_BUDGETS),
            "latency_evals": LATENCY_EVALS, "warmup_evals": WARMUP_EVALS, "base_sims": BASE_SIMS, "reps": REPS,
            "warmup": warm, "timed": timed}


# ─────────────────────────────────────── the timing networks (from a param dict) ───────────────────────────────────────

def deepen(params: Mapping[str, Any], n_from: int, n_to: int, mode: str, scale: float = SCALE) -> Dict[str, Any]:
    """Card §6.2. `params` is the flat {name: array} of an n_from-block network. Blocks 0..n_from-1 are copied as they
    are; added block k copies original block (k - n_from) mod n_from, every tensor, then
      mode "nonzero":  its bn2.weight and bn2.bias are multiplied by `scale`;
      mode "identity": its bn2.weight and bn2.bias are set to zero (the block outputs exactly its input).
    Nothing else changes. Works on any array type with `*` (MLX or NumPy)."""
    if mode not in ("nonzero", "identity") or n_to <= n_from:
        raise ValueError(f"deepen: mode {mode!r}, {n_from} -> {n_to}")
    pre = "encoder.blocks."
    present = {int(n[len(pre):].split(".")[0]) for n in params if n.startswith(pre)}
    if present != set(range(n_from)):
        raise ValueError(f"deepen: the parameters hold blocks {sorted(present)}, not 0..{n_from - 1}")
    out = dict(params)
    for k in range(n_from, n_to):
        src = (k - n_from) % n_from
        sp = f"{pre}{src}."
        names = [n for n in params if n.startswith(sp)]
        if not names:
            raise ValueError(f"deepen: no parameters for block {src}")
        for n in names:
            new = f"{pre}{k}." + n[len(sp):]
            if new in params:
                raise ValueError(f"deepen: {new} already exists")
            v = params[n]
            if n.endswith(("bn2.weight", "bn2.bias")):
                v = v * (scale if mode == "nonzero" else 0)
            out[new] = v
    return out


def build_network(params: Mapping[str, Any], n_blocks: int, in_channels: int, hidden: int):
    from .network import create_network
    net = create_network(hidden=hidden, n_blocks=n_blocks, in_channels=in_channels)
    net.load_weights(list(params.items()), strict=True)
    net.eval()
    return net


def export_command(py: pathlib.Path, weights: pathlib.Path, out_dir: pathlib.Path, blocks: int) -> List[str]:
    """`htb_onpolicy_export.export_command`'s invocation (H-OP, H-MX), plus `--blocks` (the exporter's own flag)."""
    return [str(py), "-B", "-m", "scripts.GPU.alphazero.export_onnx", "--weights", str(weights),
            "--output", str(out_dir / "model.onnx"), "--blocks", str(blocks)]


# ─────────────────────────────────────────────────── the analysis ───────────────────────────────────────────────────

def analyse(rows: Sequence[Mapping[str, Any]], boards: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Pure. Card §6.2-§6.3 as written: a cell's time on a board is the mean of its two repetitions (the median of
    two); T6 = the mean over the 64 boards of H at 200; for each DECIDING graph, B_d = the largest ladder budget whose
    mean over the 64 boards is <= T6. d = 12 if B_12 >= 120, else 9 if B_9 >= 120, else STOP_TOO_SLOW. Pooled means
    decide; opening (plies < 20) and halving (plies >= 20) means are reported beside them. G12id and G6 never decide."""
    phase = {b["index"]: b["phase"] for b in boards}
    per: Dict[Tuple[str, Any, str], Dict[int, List[float]]] = {}
    for r in rows:
        k = (r["kind"], r["graph"], r.get("budget"))
        per.setdefault(k, {}).setdefault(r["board"], []).append(float(r["seconds"]))
    table: Dict[str, Dict[str, Any]] = {}
    for (kind, g, b), byb in sorted(per.items(), key=lambda kv: (kv[0][0], kv[0][1], -(kv[0][2] or 0))):
        if len(byb) != N_BOARDS or any(len(v) != REPS for v in byb.values()):
            raise Void("analysis", f"{kind} {g} {b}: not {REPS} repetitions on each of {N_BOARDS} boards")
        mean_b = {i: statistics.median(v) for i, v in byb.items()}
        cell = {"pooled": statistics.fmean(mean_b.values())}
        for ph in ("opening", "halving"):
            xs = [m for i, m in mean_b.items() if phase[i] == ph]
            cell[ph] = statistics.fmean(xs)
        evals = [r.get("evaluations") for r in rows if (r["kind"], r["graph"], r.get("budget")) == (kind, g, b)]
        if kind == "SEARCH":
            cell["evaluations_mean"] = statistics.fmean(evals)
            cell["seconds_per_evaluation"] = cell["pooled"] / cell["evaluations_mean"] if cell["evaluations_mean"] else None
        table[f"{kind} {g} {b}" if b is not None else f"{kind} {g}"] = cell
    t6 = table[f"SEARCH H {BASE_SIMS}"]
    out: Dict[str, Any] = {"T6": t6, "B": {}, "ratio_at_200": {}, "latency_ratio": {}}
    for g in ("G6",) + DECIDING + ("G12id",):
        c = table.get(f"SEARCH {g} {BASE_SIMS}")
        if c:
            out["ratio_at_200"][g] = {ph: c[ph] / t6[ph] for ph in ("pooled", "opening", "halving")}
        lat = table.get(f"LAT {g}")
        if lat:
            out["latency_ratio"][g] = {ph: lat[ph] / table["LAT H"][ph] for ph in ("pooled", "opening", "halving")}
    for g in DECIDING:
        ok = [b for b in LADDER if table[f"SEARCH {g} {b}"]["pooled"] <= t6["pooled"]]
        by_phase = {ph: max([b for b in LADDER if table[f"SEARCH {g} {b}"][ph] <= t6[ph]], default=None)
                    for ph in ("opening", "halving")}
        out["B"][g] = {"pooled": max(ok, default=None), **{f"{ph}_descriptive": v for ph, v in by_phase.items()}}
    b12, b9 = out["B"]["G12"]["pooled"], out["B"]["G9"]["pooled"]
    if b12 is not None and b12 >= FLOOR:
        decision = {"verdict": "DEPTH_12", "d": 12, "B": b12}
    elif b9 is not None and b9 >= FLOOR:
        decision = {"verdict": "DEPTH_9", "d": 9, "B": b9}
    else:
        decision = {"verdict": "STOP_TOO_SLOW", "d": None, "B": None}
    gid = table.get(f"SEARCH G12id {BASE_SIMS}")
    out["identity_check"] = {"descriptive_only": True,
                             "G12id_over_G12_at": {str(b): table[f"SEARCH G12id {b}"]["pooled"] / table[f"SEARCH G12 {b}"]["pooled"]
                                                   for b in IDENTITY_BUDGETS} if gid else None}
    out["decision"] = decision
    out["floor"] = FLOOR
    out["table"] = table
    return out


# ───────────────────────────────────────────────────────── run ─────────────────────────────────────────────────────────

def _bindings(root: pathlib.Path) -> Dict[str, Any]:
    if not gate_open(root):
        raise Refused(f"{GATE} is closed")
    card = root / CARD_REL
    if sha256_file(card) != CARD_SHA256:
        raise Refused(f"{CARD_REL} is not revision {CARD_REVISION}")
    pins = json.loads((root / BUILD_REL / "pins.json").read_text())
    for rel in (BOARDS_REL, SCHEDULE_REL):
        if sha256_file(root / rel) != pins[rel]:
            raise Refused(f"{rel} is not the committed build file")
    boards = json.loads((root / BOARDS_REL).read_text())
    if boards != build_boards_cached(root):
        raise Refused("boards.json does not re-derive")
    if json.loads((root / SCHEDULE_REL).read_text()) != build_schedule():
        raise Refused("schedule.json does not re-derive")
    if (root / EV_REL).exists():
        raise Refused(f"{EV_REL} exists (one-shot)")
    if CACHE.exists():
        raise Refused(f"{CACHE} exists (one-shot)")
    if not DEPLOYED_MLX.is_file() or sha256_file(DEPLOYED_MLX) != DEPLOYED_MLX_SHA256:
        raise Refused(f"{DEPLOYED_MLX} is not the deployed MLX state {DEPLOYED_MLX_SHA256[:8]}")
    return {"boards": boards, "pins": pins}


def build_boards_cached(root: pathlib.Path) -> Dict[str, Any]:
    """Re-derivation of boards.json (model-free; heuristic games, about a minute)."""
    return build_boards()


def run(node: str, root: pathlib.Path = ROOT, runner: Optional[Callable[..., int]] = None) -> int:
    b = _bindings(root)                                          # refuses before anything is written
    ev = root / EV_REL
    ev.mkdir(parents=True)
    rec: Dict[str, Any] = {"schema": "hard-deeper-timing-record/1", "written_by": "script", "status": "RUNNING",
                           "card_sha256": CARD_SHA256, "pins": b["pins"], "started": time.time(),
                           "deployed": {"mlx_sha256": DEPLOYED_MLX_SHA256, "model_id": DEPLOYED_ID}}
    runner = runner or _run_real
    try:
        import mlx.core as mx
        mx.set_default_device(mx.cpu)
        from mlx.utils import tree_flatten
        from . import htb_pilot as P
        from .probe_eval import load_network_for_scoring

        net, in_ch, hidden, nb = load_network_for_scoring(str(DEPLOYED_MLX), verbose=False)
        P._require_eval(net, "the deployed network")
        if (nb, hidden) != (DEPLOYED_BLOCKS, DEPLOYED_HIDDEN) or P._digest(net) != DEPLOYED_STATE_DIGEST:
            raise Void("deployed", f"blocks {nb}, hidden {hidden}, digest {P._digest(net)}")
        params = dict(tree_flatten(net.parameters()))
        CACHE.mkdir(parents=True)
        py = P.main_checkout(root) / ".venv/bin/python"
        graphs: Dict[str, Dict[str, Any]] = {}
        for g, d, mode in (("G9", 9, "nonzero"), ("G12", 12, "nonzero"), ("G12id", 12, "identity")):
            deep = build_network(deepen(params, DEPLOYED_BLOCKS, d, mode), d, in_ch, hidden)
            w = CACHE / g / "weights.safetensors"
            w.parent.mkdir()
            deep.save_weights(str(w))
            graphs[g] = {"blocks": d, "mode": mode, "weights": str(w), "weights_sha256": sha256_file(w)}
        graphs["G6"] = {"blocks": DEPLOYED_BLOCKS, "mode": "deployed", "weights": str(DEPLOYED_MLX), "weights_sha256": DEPLOYED_MLX_SHA256}
        env = {"MLX_ENABLE_TF32": "0", "PYTHONPATH": str(root)}
        for g, info in graphs.items():
            out_dir = CACHE / g / "onnx"
            out_dir.mkdir(parents=True)
            if runner(f"export_{g}", export_command(py, pathlib.Path(info["weights"]), out_dir, info["blocks"]), env, root,
                      ev / f"export_{g}.log") != 0:
                raise Void("export", f"{g}: the exporter failed; see export_{g}.log")
            info["dir"] = str(out_dir)
            info["graph_sha256"] = sha256_file(out_dir / "model.onnx")
            info["data_sha256"] = sha256_file(out_dir / "model.onnx.data")
        if sha256_file(DEPLOYED_MLX) != DEPLOYED_MLX_SHA256:
            raise Void("deployed", "the deployed MLX file changed during the build")
        from . import htb_onpolicy_export as X
        sig_dep = X.graph_signature(root / DEPLOYED_DIR_REL / "model.onnx")
        for g, info in graphs.items():
            sig = X.graph_signature(pathlib.Path(info["dir"]) / "model.onnx")
            info["conv_nodes"] = sig["ops"].count("Conv")
            if (sig["inputs"], sig["outputs"]) != (sig_dep["inputs"], sig_dep["outputs"]):
                raise Void("structure", f"{g}: inputs or outputs differ from the deployed pair's")
            if g == "G6" and sig != sig_dep:
                raise Void("structure", "G6's graph signature differs from the deployed pair's")
        rec["graphs"] = graphs
        gpath = ev / "graphs.json"
        gpath.write_text(json.dumps(graphs, indent=1, sort_keys=True) + "\n")
        rc = runner("node_timing", [node, NODE_DRIVER, "run", "--graphs", str(gpath), "--out", str(ev / "timing")], {},
                    root, ev / "node_timing.log")
        trec = json.loads((ev / "timing" / "record.json").read_text()) if (ev / "timing" / "record.json").exists() else {}
        if rc != 0 or trec.get("status") != "COMPLETED":
            raise Void("timing", f"the Node driver exited {rc}, status {trec.get('status')}: {trec.get('void')}")
        rows = [json.loads(x) for x in (ev / "timing" / "rows.jsonl").read_text().splitlines() if x]
        if sha256_file(ev / "timing" / "rows.jsonl") != trec.get("rows_sha256"):
            raise Void("timing", "rows.jsonl is not the file the driver recorded")
        rec["timing"] = {k: trec[k] for k in ("parity", "warmup_seconds", "total_seconds", "rows_sha256", "node",
                                               "onnxruntime_node", "rows")}
        rec["analysis"] = analyse([r for r in rows if r.get("phase_of_run") == "timed"], b["boards"]["boards"])
        rec["status"] = "COMPLETED"
        rec["verdict"] = rec["analysis"]["decision"]["verdict"]
        code = EXIT["COMPLETED"]
    except Void as e:
        rec["status"], rec["void"] = "VOID", {"step": e.step, "detail": e.detail}
        code = EXIT["VOID"]
    rec["ended"] = time.time()
    with open(ev / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    return code


def _run_real(name: str, argv: Sequence[str], env: Mapping[str, str], cwd: pathlib.Path, log: pathlib.Path) -> int:
    with open(log, "x") as fh:     # pragma: no cover - runs the real tools; never under the build approval
        return subprocess.run(list(argv), cwd=cwd, env={**os.environ, **env}, stdout=fh, stderr=subprocess.STDOUT).returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="hdn_timing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("boards")
    sub.add_parser("schedule")
    r = sub.add_parser("run")
    r.add_argument("--node", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "boards":
        out = ROOT / BOARDS_REL
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as fh:
            fh.write(json.dumps(build_boards(), sort_keys=True) + "\n")
        return 0
    if a.cmd == "schedule":
        with open(ROOT / SCHEDULE_REL, "x") as fh:
            fh.write(json.dumps(build_schedule(), sort_keys=True) + "\n")
        return 0
    try:
        return run(a.node)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT["REFUSED"]


if __name__ == "__main__":
    sys.exit(main())

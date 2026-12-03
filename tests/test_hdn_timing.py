"""Build tests for the deeper-network card's Stage T (card revision 1, §6). Model-free: no real weights are loaded, no
ONNX export runs, no gate is opened. Tiny random MLX networks stand in for the deployed one in the deepening tests.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdn_timing.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

import pytest

from scripts.GPU.alphazero import hdn_timing as T

ROOT = T.ROOT
B = ROOT / T.BUILD_REL


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ─────────────────────────────────────────────── gate, card, pins ───────────────────────────────────────────────

def test_the_gate_is_closed_and_a_closed_gate_refuses_before_anything_is_written():
    assert T.gate_open() is False
    assert (ROOT / T.GATE_REL).read_text().splitlines()[-1] == "HDN_TIMING_AUTHORIZED = False"
    with pytest.raises(T.Refused, match="closed"):
        T.run("node")
    assert not (ROOT / T.EV_REL).exists()
    assert T.main(["run", "--node", "node"]) == T.EXIT["REFUSED"]
    assert not (ROOT / T.EV_REL).exists()


def test_the_card_is_revision_1_and_the_python_and_node_pins_agree():
    assert _sha(ROOT / T.CARD_REL) == T.CARD_SHA256
    js = (ROOT / T.NODE_DRIVER).read_text()
    assert f"CARD_SHA256 = '{T.CARD_SHA256}'" in js
    assert f"GATE = '{T.GATE}'" in js
    assert "LADDER = Object.freeze([" + ", ".join(map(str, T.LADDER)) + "])" in js
    pins = json.loads((B / "pins.json").read_text())
    assert pins == {T.BOARDS_REL: _sha(ROOT / T.BOARDS_REL), T.SCHEDULE_REL: _sha(ROOT / T.SCHEDULE_REL)}


def test_the_card_constants_are_as_written():
    assert T.LADDER == (200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80)
    assert T.FLOOR == 120 and T.BASE_SIMS == 200 and T.REPS == 2 and T.N_BOARDS == 64
    assert T.DECIDING == ("G9", "G12")
    assert T.SCALE == 0.1


# ─────────────────────────────────────────────────── boards ───────────────────────────────────────────────────

def test_the_committed_boards_re_derive_and_follow_the_rule():
    doc = json.loads((ROOT / T.BOARDS_REL).read_text())
    assert doc == T.build_boards()
    assert len(doc["boards"]) == 64 and len(doc["warmup"]) == 4
    for b in doc["boards"]:
        lo, hi = T.OPENING_PLIES if b["index"] < 32 else T.HALVING_PLIES
        assert lo <= b["ply"] <= hi and len(b["moves"]) == b["ply"]
        assert b["phase"] == ("opening" if b["ply"] < 20 else "halving")
        assert 0 <= b["seeds"]["search"] < 2 ** 48 and 0 <= b["seeds"]["readout"] < 2 ** 48
    from scripts.GPU.alphazero.hdd_board import Board
    for b in doc["boards"] + doc["warmup"]:
        bd = Board()
        for r, c in b["moves"]:
            x = r * 24 + c
            assert x in bd.legal_moves()
            bd.place(x)
        assert bd.winner() is None and bd.has_legal(bd.to_move)


def test_a_short_game_is_skipped_and_recorded_not_used():
    calls = []

    def game(seed):
        calls.append(seed)
        return [[0, 0]] * (3 if len(calls) == 1 else 100)
    doc = T.build_boards(game)
    assert doc["skipped"][0]["game"] == 0 and doc["boards"][0]["game"] == 1


# ─────────────────────────────────────────────────── schedule ───────────────────────────────────────────────────

def test_the_committed_schedule_re_derives_and_is_complete_and_frozen():
    s = json.loads((ROOT / T.SCHEDULE_REL).read_text())
    assert s == T.build_schedule()
    assert [(w["graph"], w["board"]) for w in s["warmup"]] == [(g, w) for w in range(4) for g in T.GRAPHS]
    for r in range(2):
        rep = [e for e in s["timed"] if e["rep"] == r]
        assert sorted({e["board"] for e in rep}) == list(range(64))
        for i in range(64):
            cells = sorted((e["kind"], e["graph"], e["budget"] or 0) for e in rep if e["board"] == i)
            want = sorted([("LAT", g, 0) for g in T.GRAPHS] + [("SEARCH", g, b) for g, b in T.SEARCH_CELLS])
            assert cells == want
    # the two repetitions use different board orders (interleaving), fixed by hash
    assert [e["board"] for e in s["timed"][:33 * 64:33]] != [e["board"] for e in s["timed"][33 * 64::33]]


# ───────────────────────────────────────── deepening (tiny random networks) ─────────────────────────────────────────

def _tiny():
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from scripts.GPU.alphazero.network import create_network
    mx.random.seed(7)
    net = create_network(hidden=8, n_blocks=2)
    net.eval()
    params = dict(tree_flatten(net.parameters()))
    # nonzero, non-trivial BN statistics so the copies are checkable
    for k in list(params):
        if k.endswith(("running_mean", "bn2.weight", "bn2.bias")):
            params[k] = mx.random.normal(params[k].shape) * 0.3 + (1.0 if k.endswith("bn2.weight") else 0.0)
    net.load_weights(list(params.items()), strict=True)
    return net, params


def _encode(net, x):
    import mlx.core as mx
    y = net.encoder(x)
    mx.eval(y)
    import numpy as np
    return np.array(y)


def test_the_identity_deepening_reproduces_the_encoder_bitwise():
    import mlx.core as mx
    import numpy as np
    net, params = _tiny()
    deep = T.build_network(T.deepen(params, 2, 3, "identity"), 3, net.encoder.conv1.weight.shape[-1], 8)
    x = mx.random.uniform(shape=(5, 24, 24, net.encoder.conv1.weight.shape[-1]))
    a, b = _encode(net, x), _encode(deep, x)
    assert np.array_equal(a, b)


def test_the_nonzero_deepening_copies_trained_blocks_scales_only_bn2_and_changes_the_outputs():
    import mlx.core as mx
    import numpy as np
    net, params = _tiny()
    d = T.deepen(params, 2, 5, "nonzero")
    for k in (2, 3, 4):
        src = (k - 2) % 2
        for name in [n for n in params if n.startswith(f"encoder.blocks.{src}.")]:
            new = f"encoder.blocks.{k}." + name[len(f"encoder.blocks.{src}."):]
            want = np.array(params[name]) * (0.1 if name.endswith(("bn2.weight", "bn2.bias")) else 1.0)
            assert np.array_equal(np.array(d[new]), want.astype(np.array(params[name]).dtype)), new
    for n in params:
        assert d[n] is params[n]
    deep = T.build_network(d, 5, net.encoder.conv1.weight.shape[-1], 8)
    x = mx.random.uniform(shape=(5, 24, 24, net.encoder.conv1.weight.shape[-1]))
    assert not np.array_equal(_encode(net, x), _encode(deep, x))
    assert all(np.abs(np.array(d[f"encoder.blocks.{k}.bn2.weight"])).max() > 0 for k in (2, 3, 4))


def test_deepen_refuses_bad_arguments():
    _, params = _tiny()
    for args in ((2, 2, "nonzero"), (2, 3, "zero"), (3, 4, "nonzero")):
        with pytest.raises(ValueError):
            T.deepen(params, *args)


def test_the_export_command_is_h_op_s_invocation_plus_blocks():
    cmd = T.export_command(pathlib.Path("/py"), pathlib.Path("/w.safetensors"), pathlib.Path("/out"), 12)
    assert cmd == ["/py", "-B", "-m", "scripts.GPU.alphazero.export_onnx", "--weights", "/w.safetensors", "--output",
                   "/out/model.onnx", "--blocks", "12"]


# ─────────────────────────────────────────────────── analysis ───────────────────────────────────────────────────

def _boards():
    return [{"index": i, "phase": "opening" if i < 32 else "halving"} for i in range(64)]


def _rows(t6=1.0, per_sim=None, lat=None, skip=None):
    """Synthetic timed rows: H and G6 at 200 take t6 s; graph g at budget b takes per_sim[g] * b s."""
    per_sim = per_sim or {"G9": 1.4 / 200, "G12": 1.9 / 200, "G12id": 0.5 / 200}
    rows = []
    for r in range(2):
        for i in range(64):
            for g in T.GRAPHS:
                rows.append({"rep": r, "board": i, "kind": "LAT", "graph": g, "budget": None, "seconds": 0.5, "evaluations": 50})
            for g, b in T.SEARCH_CELLS:
                if skip and (g, b, r, i) == skip:
                    continue
                s = t6 if g in ("H", "G6") else per_sim[g] * b
                rows.append({"rep": r, "board": i, "kind": "SEARCH", "graph": g, "budget": b, "seconds": s * (1.05 if i >= 32 else 0.95),
                             "evaluations": b})
    return rows


def test_analysis_depth_12_when_its_budget_reaches_the_floor():
    a = T.analyse(_rows(per_sim={"G9": 1.2 / 200, "G12": 1.6 / 200, "G12id": 1 / 200}), _boards())
    assert a["B"]["G12"]["pooled"] == 120 and a["decision"] == {"verdict": "DEPTH_12", "d": 12, "B": 120}


def test_analysis_depth_9_when_12_is_too_slow():
    a = T.analyse(_rows(), _boards())                     # G12: 1.9/200 x b <= 1 -> b <= 105 -> 104; G9: b <= 142 -> 136
    assert a["B"]["G12"]["pooled"] == 104 and a["B"]["G9"]["pooled"] == 136
    assert a["decision"] == {"verdict": "DEPTH_9", "d": 9, "B": 136}


def test_analysis_stop_too_slow_when_neither_depth_keeps_120():
    a = T.analyse(_rows(per_sim={"G9": 2.0 / 200, "G12": 3.0 / 200, "G12id": 0.1 / 200}), _boards())
    assert a["decision"]["verdict"] == "STOP_TOO_SLOW"


def test_the_identity_graph_never_sets_the_budget_even_when_it_looks_cheap():
    a = T.analyse(_rows(per_sim={"G9": 2.0 / 200, "G12": 3.0 / 200, "G12id": 0.01 / 200}), _boards())
    assert a["decision"]["verdict"] == "STOP_TOO_SLOW"
    assert a["identity_check"]["descriptive_only"] is True
    assert a["identity_check"]["G12id_over_G12_at"]["200"] < 0.01


def test_analysis_reports_opening_and_halving_beside_the_pooled_result():
    a = T.analyse(_rows(), _boards())
    t6 = a["T6"]
    assert t6["opening"] == pytest.approx(0.95) and t6["halving"] == pytest.approx(1.05) and t6["pooled"] == pytest.approx(1.0)
    assert set(a["B"]["G9"]) == {"pooled", "opening_descriptive", "halving_descriptive"}
    assert a["ratio_at_200"]["G12"]["pooled"] == pytest.approx(1.9)


def test_analysis_is_void_when_a_repetition_is_missing():
    with pytest.raises(T.Void):
        T.analyse(_rows(skip=("G9", 120, 1, 5)), _boards())


# ─────────────────────────────────────────────────── wrapper ───────────────────────────────────────────────────

WRAPPER = ROOT / "docs/superpowers/evidence/hard-deeper-timing-run/01_wrapper.sh"


def test_the_wrapper_pins_this_build_and_its_ceiling():
    w = WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(WRAPPER)]).returncode == 0
    v = dict(re.findall(r"^([A-Z_0-9]+)=(\S+)$", w, re.M))
    assert v["GATE"] == T.GATE and v["PLAN_SHA256"] == T.CARD_SHA256 and v["DRIVER"] == "scripts.GPU.alphazero.hdn_timing"
    assert int(v["TERM_S"]) + int(v["GRACE_S"]) == int(v["KILL_S"]) == 14400
    assert v["RUN_REL"] == T.EV_REL and v["GATE_REL"] == T.GATE_REL
    assert v["DEPLOYED_MLX_SHA256"] == T.DEPLOYED_MLX_SHA256
    assert "MLX_ENABLE_TF32=0" in w and "idle_gate wait" in w and "background_compute check" in w
    files = re.search(r'^BUILD_FILES="(.*)"$', w, re.M).group(1).replace("$BUILD_REL", T.BUILD_REL).split()
    for f in files:
        assert (ROOT / f).is_file(), f


def test_the_wrapper_refuses_outside_a_launch_tree(tmp_path):
    """Run as committed: HEAD is not a one-line gate opening, so it refuses before any check that loads anything."""
    r = subprocess.run(["bash", str(WRAPPER)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "REFUSED" in r.stderr
    assert not (ROOT / T.EV_REL).exists() and not (ROOT / "docs/superpowers/evidence/hard-deeper-timing-run/outer.json").exists()


# ───────────────────────── run() with the gate OPEN, in a temporary tree, with fakes only ─────────────────────────

def _fake_tree(tmp_path, monkeypatch, *, sig_g6_differs=False, export_fails=None, node_status="COMPLETED"):
    """A temporary root holding the card, the gate (OPEN), the build files and the deployed ONNX path; the deployed MLX
    state replaced by a tiny random 6-block network in a temporary file; the exporter and the Node driver replaced by a
    fake runner; the graph signatures faked. Nothing real is loaded, exported or timed."""
    import shutil

    import mlx.core as mx
    from mlx.utils import tree_flatten

    from scripts.GPU.alphazero import htb_onpolicy_export as X
    from scripts.GPU.alphazero import htb_pilot as P
    from scripts.GPU.alphazero import probe_eval
    from scripts.GPU.alphazero.network import create_network

    root = tmp_path / "tree"
    for rel in (T.CARD_REL, T.BOARDS_REL, T.SCHEDULE_REL, f"{T.BUILD_REL}/pins.json"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, root / rel)
    (root / T.GATE_REL).parent.mkdir(parents=True, exist_ok=True)
    (root / T.GATE_REL).write_text((ROOT / T.GATE_REL).read_text().replace("= False", "= True"))
    (root / T.DEPLOYED_DIR_REL).mkdir(parents=True)
    (root / T.DEPLOYED_DIR_REL / "model.onnx").write_bytes(b"deployed")

    mx.random.seed(3)
    tiny = create_network(hidden=8, n_blocks=6)
    tiny.eval()
    mlx_file = tmp_path / "deployed.safetensors"
    tiny.save_weights(str(mlx_file))
    monkeypatch.setattr(T, "DEPLOYED_MLX", mlx_file)
    monkeypatch.setattr(T, "DEPLOYED_MLX_SHA256", _sha(mlx_file))
    monkeypatch.setattr(T, "DEPLOYED_HIDDEN", 8)
    monkeypatch.setattr(T, "DEPLOYED_STATE_DIGEST", P._digest(tiny))
    monkeypatch.setattr(T, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(T, "build_boards_cached", lambda r: json.loads((ROOT / T.BOARDS_REL).read_text()))
    monkeypatch.setattr(P, "main_checkout", lambda r: ROOT)
    def load(path, verbose=False):          # the loader's own auto-detection assumes 128 channels; build the tiny one
        assert path == str(mlx_file)
        net = create_network(hidden=8, n_blocks=6)
        net.load_weights(path)
        net.eval()
        return net, net.encoder.conv1.weight.shape[-1], 8, 6
    monkeypatch.setattr(probe_eval, "load_network_for_scoring", load)

    base = {"ops": ["Conv"] * 14, "inputs": [["board", 1, [1]]], "outputs": [["v", 1, [1]]], "initializers": [], "opset": []}

    def sig(path):
        name = pathlib.Path(path).parts[-3] if "cache" in str(path) else "deployed"
        blocks = {"deployed": 6, "G6": 6, "G9": 9, "G12": 12, "G12id": 12}[name]
        s = dict(base, ops=["Conv"] * (2 + 2 * blocks))
        if name == "G6" and sig_g6_differs:
            s["initializers"] = [["x", 1, [2]]]
        return s
    monkeypatch.setattr(X, "graph_signature", sig)

    calls = []

    def runner(name, argv, env, cwd, log):
        calls.append((name, list(argv), dict(env)))
        pathlib.Path(log).write_text("fake\n")
        if name.startswith("export_"):
            if export_fails == name:
                return 1
            out = pathlib.Path(argv[argv.index("--output") + 1])
            out.write_bytes(name.encode())
            out.with_suffix(".onnx.data").write_bytes(name.encode() + b" data")
            return 0
        out = pathlib.Path(argv[argv.index("--out") + 1])
        out.mkdir()
        boards = json.loads((ROOT / T.BOARDS_REL).read_text())["boards"]
        rows = [dict(r, phase_of_run="timed", ply=boards[r["board"]]["ply"]) for r in _rows()]
        (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        rec = {"status": node_status, "parity": {"ok": True}, "warmup_seconds": 1.0, "total_seconds": 2.0,
               "rows_sha256": _sha(out / "rows.jsonl"), "node": "v0", "onnxruntime_node": "fake", "rows": len(rows),
               "void": None if node_status == "COMPLETED" else {"step": "visits"}}
        (out / "record.json").write_text(json.dumps(rec))
        return 0 if node_status == "COMPLETED" else 3
    return root, runner, calls


def test_run_with_the_gate_open_builds_exports_times_and_decides(tmp_path, monkeypatch):
    root, runner, calls = _fake_tree(tmp_path, monkeypatch)
    assert T.run("node-bin", root=root, runner=runner) == T.EXIT["COMPLETED"]
    rec = json.loads((root / T.EV_REL / "record.json").read_text())
    assert rec["status"] == "COMPLETED" and rec["verdict"] == "DEPTH_9"
    assert rec["analysis"]["decision"] == {"verdict": "DEPTH_9", "d": 9, "B": 136}
    names = [c[0] for c in calls]
    assert names == ["export_G9", "export_G12", "export_G12id", "export_G6", "node_timing"]
    for name, argv, env in calls[:4]:
        assert env["MLX_ENABLE_TF32"] == "0" and argv[argv.index("--blocks") + 1] == str(T.BLOCKS[name[7:]])
    assert calls[3][1][calls[3][1].index("--weights") + 1] == str(T.DEPLOYED_MLX)       # G6 is the deployed file itself
    g = rec["graphs"]
    assert {k: (v["blocks"], v["mode"], v["conv_nodes"]) for k, v in g.items()} == {
        "G6": (6, "deployed", 14), "G9": (9, "nonzero", 20), "G12": (12, "nonzero", 26), "G12id": (12, "identity", 26)}
    assert calls[4][1][:3] == ["node-bin", T.NODE_DRIVER, "run"]


def test_the_saved_timing_networks_are_the_deepened_deployed_state(tmp_path, monkeypatch):
    import mlx.core as mx
    import numpy as np
    root, runner, _ = _fake_tree(tmp_path, monkeypatch)
    T.run("node-bin", root=root, runner=runner)
    w = dict(mx.load(str(T.CACHE / "G12" / "weights.safetensors")))
    wid = dict(mx.load(str(T.CACHE / "G12id" / "weights.safetensors")))
    src = dict(mx.load(str(T.DEPLOYED_MLX)))
    for k in range(6, 12):
        s = (k - 6) % 6
        assert np.allclose(np.array(w[f"encoder.blocks.{k}.bn2.weight"]), 0.1 * np.array(src[f"encoder.blocks.{s}.bn2.weight"]))
        assert np.array_equal(np.array(w[f"encoder.blocks.{k}.conv1.weight"]), np.array(src[f"encoder.blocks.{s}.conv1.weight"]))
        assert not np.any(np.array(wid[f"encoder.blocks.{k}.bn2.weight"])) and not np.any(np.array(wid[f"encoder.blocks.{k}.bn2.bias"]))
    assert len([n for n in w if n.startswith("encoder.blocks.") and n.endswith("conv1.weight")]) == 12


@pytest.mark.parametrize("kw, step", [({"export_fails": "export_G12"}, "export"), ({"sig_g6_differs": True}, "structure"),
                                      ({"node_status": "VOID"}, "timing")])
def test_run_is_void_with_a_record_on_a_failed_step(tmp_path, monkeypatch, kw, step):
    root, runner, _ = _fake_tree(tmp_path, monkeypatch, **kw)
    assert T.run("node-bin", root=root, runner=runner) == T.EXIT["VOID"]
    rec = json.loads((root / T.EV_REL / "record.json").read_text())
    assert rec["status"] == "VOID" and rec["void"]["step"] == step and "verdict" not in rec


def test_run_refuses_and_writes_nothing_when_a_binding_fails(tmp_path, monkeypatch):
    root, runner, calls = _fake_tree(tmp_path, monkeypatch)
    monkeypatch.setattr(T, "DEPLOYED_MLX_SHA256", "0" * 64)
    with pytest.raises(T.Refused, match="deployed MLX"):
        T.run("node-bin", root=root, runner=runner)
    assert not (root / T.EV_REL).exists() and not T.CACHE.exists() and calls == []
    monkeypatch.undo()
    root2, runner2, _ = _fake_tree(tmp_path / "b", monkeypatch)
    T.CACHE.mkdir(parents=True)
    with pytest.raises(T.Refused, match="exists"):
        T.run("node-bin", root=root2, runner=runner2)
    assert not (root2 / T.EV_REL).exists()

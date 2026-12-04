"""Mutation controls for Stage L entry 115 (the dropped-key record and freeze), plus entry 113's 18 still-applicable
mutants (its "key source approved by default" no longer applies). Same method as mutants.py (d07c1426): control
first in the same environment, no -x, every failing test listed. ROOT is this file's repository, not a fixed path
(mutants.py hard-codes the worktree's old location)."""
import hashlib, pathlib, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[4]
PY = "/Users/bill/projects/TwixT_Game/.venv/bin/python"
F = "scripts/GPU/alphazero/hdn_pilot.py"
CMD = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_hdn_pilot.py"]   # no -x: every failing test is listed
M = [
 ("L2 on every parameter (uniform recipe)", 'if k in l2_set)\n', 'if True)\n'),
 ("L2 mask drops a shared tensor", 'l2_set = frozenset(l2_names)', 'l2_set = frozenset(l2_names[1:])'),
 ("L0-D unchecked", '                if moved:\n                    raise Void("L0-D"', '                if False:\n                    raise Void("L0-D"'),
 ("L0-D also excuses the convolutions", 'moved = [k for k in exempt_names if not k.endswith(BN2) and', 'moved = [k for k in exempt_names if not k.endswith(BN2 + ("conv1.weight",)) and'),
 ("added gamma2 not zero at the start", 'pre + "bn2.weight": z, pre + "bn2.bias": z,', 'pre + "bn2.weight": o, pre + "bn2.bias": z,'),
 ("added BN statistics not set", '            bn.running_mean = mx.array(mean.astype(np.float32))', '            bn.running_mean = bn.running_mean'),
 ("split by row, not by game", '        val_rows += sorted(by_game[g], key=lambda r: r[1])', '        val_rows += sorted(by_game[g], key=lambda r: r[1])[:1]'),
 ("validation game order ignored", 'games = sorted(by_game, key=lambda g: _sha(f"{ns}/pilot-game|{g}"))', 'games = sorted(by_game)'),
 ("dropped keys not removed from the pool", 'order = [i for i in mx_order(keys) if keys[i] not in dropped]', 'order = mx_order(keys)'),
 ("bootstrap by row", '    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)', '    stats = np.array([d[np.random.default_rng(int(j)).integers(0, len(d), len(d))].mean() for j in range(idx.shape[0])])'),
 ("lower bound at the 5th percentile", 'np.percentile(stats, BOOT_PCT)', 'np.percentile(stats, 5.0)'),
 ("L1 threshold lowered", 'L1_GAMMA, L3_FRAC, L3_MSE = 0.01, 0.01, 1.05', 'L1_GAMMA, L3_FRAC, L3_MSE = 0.009, 0.01, 1.05'),
 ("L3 ignores the value MSE", 'and b3["lower"] > 0 and mse9 <= L3_MSE * mse6}', 'and b3["lower"] > 0}'),
 ("L3 ignores the lower bound", 'held": b3["mean"] >= L3_FRAC * float(kl6.mean()) and b3["lower"] > 0', 'held": b3["mean"] >= L3_FRAC * float(kl6.mean())'),
 ("L1-F decides", '"LEARNABLE")\n    return', '"LEARNABLE")\n    outcome = outcome if desc["L1-F"]["mean"] > 0 else "NO_FEATURES"\n    return'),
 ("gate ignored", '    return f"{GATE} = True" in', '    return True or f"{GATE} = True" in'),
 ("fit allowed outside an open run", 'if for_fit and not (root / EV_REL / "record.json.open").exists():', 'if False:'),
 ("C9 not checked for L0", '        if not rec["L0"]["held"]:', '        if False:'),
 ("recovery reads every G3 move", 'src["E2"] |= after(json.loads(f.read_text())["moves"][:3])', 'src["E2"] |= after(json.loads(f.read_text())["moves"])'),
 ("recovery replays every prefix", 'if len(e["prefix"]) in (1, 3)]', 'if True]'),
 ("recovery also reads length-2 prefixes", 'if len(e["prefix"]) in (1, 3)]', 'if len(e["prefix"]) in (1, 2, 3)]'),
 ("candidates at every ply", 'cand = {k: p for _, p, k in train if 1 <= p <= 3}', 'cand = {k: p for _, p, k in train}'),
 ("E3 keys filed under E2", 'src["E3"].add(P.state_key(H.replay(pre)[-1]))', 'src["E2"].add(P.state_key(H.replay(pre)[-1]))'),
 ("record skips H-MX's dropped-key hash", 'dropped_sha256=meta["dropped_sha256"], **dict(pool_kw or {}))\n    out = {"kind"', 'dropped_sha256=None, **dict(pool_kw or {}))\n    out = {"kind"'),
 ("record overwrites", 'raise Refused(f"{DROPPED_REL} already exists', 'pass  # Refused(f"{DROPPED_REL} already exists'),
 ("source skips its own hash", 'if P._jsha(sorted(keys)) != rec["dropped_keys_sha256"] or rec["dropped_keys_sha256"] != want:', 'if rec["dropped_keys_sha256"] != want:'),
 ("source skips H-MX's hash", 'if P._jsha(sorted(keys)) != rec["dropped_keys_sha256"] or rec["dropped_keys_sha256"] != want:', 'if P._jsha(sorted(keys)) != rec["dropped_keys_sha256"]:'),
 ("source accepts a miscounted record", 'or rec["n"] != len(keys):', 'or False:'),
 ("freeze rewrites an existing split", 'raise Refused(f"{rel} already exists: the split is frozen once")', 'pass'),
 ("freeze without the key record", '    src = dropped_keys_source(root)\n    meta = read_approved_metadata(root)\n    pool = reconstruct_pool(meta["train"], src["keys"]', '    meta = read_approved_metadata(root)\n    src = {"keys": [], "record": None}\n    pool = reconstruct_pool(meta["train"], src["keys"]'),
]
ENV = {"PYTHONPATH": str(ROOT), "MLX_ENABLE_TF32": "0", "PYTHONDONTWRITEBYTECODE": "1",
       "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin", "HOME": str(pathlib.Path.home())}
base = subprocess.run(CMD, cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
print(f"control (unmutated): exit {base.returncode}; {base.stdout.strip().splitlines()[-1]}", flush=True)
if base.returncode != 0:
    sys.exit("the unmutated suite fails in this environment: every catch would be vacuous")
out = []
for name, a, b in M:
    p = ROOT / F
    orig = p.read_bytes(); h = hashlib.sha256(orig).hexdigest()
    t = orig.decode()
    assert t.count(a) == 1, (name, a)
    try:
        p.write_text(t.replace(a, b))
        r = subprocess.run(CMD, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "MLX_ENABLE_TF32": "0", "PYTHONDONTWRITEBYTECODE": "1",
                           "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin",
                           "HOME": str(pathlib.Path.home())}, capture_output=True, text=True, timeout=600)
        caught = r.returncode != 0
    finally:
        p.write_bytes(orig)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    why = ", ".join(l.split("::")[-1].split(" - ")[0] for l in r.stdout.splitlines() if l.startswith("FAILED")) or "-"
    errs = "ERROR" in r.stdout.split("short test summary")[-1] if "short test summary" in r.stdout else False
    out.append((name, "CAUGHT" if caught else "SURVIVED"))
    print(f"{'CAUGHT ' if caught else 'SURVIVED'}  {name}  <- {why}{'  (collection/import ERROR)' if errs else ''}", flush=True)
print(f"{sum(c == 'CAUGHT' for _, c in out)}/{len(out)} caught")
sys.exit(0 if all(c == "CAUGHT" for _, c in out) else 1)

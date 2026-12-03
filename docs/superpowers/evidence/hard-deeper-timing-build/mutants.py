"""Mutation controls for the Stage T build: each mutant is applied to the working file, the relevant suite runs, and
the file is restored and its sha256 re-checked before the next one. A mutant must make its suite FAIL."""
import hashlib, pathlib, subprocess, sys, json
ROOT = pathlib.Path("/Users/bill/projects/TwixT_Game-hdef")
PY = "/Users/bill/projects/TwixT_Game/.venv/bin/python"
JS, PYF = "tests/hdd/hdn_timing.mjs", "scripts/GPU/alphazero/hdn_timing.py"
NODE_T = ["node", "--test", "tests/hdd/test_hdn_timing.mjs"]
PY_T = [PY, "-m", "pytest", "-q", "-x", "tests/test_hdn_timing.py"]
M = [
 ("visit total unchecked", JS, "  if (total !== budget) throw", "  if (false) throw", NODE_T),
 ("halving schedule unchecked", JS, "      if (v !== (exp.get(k) ?? 0)) throw", "      if (false) throw", NODE_T),
 ("determinism unchecked", JS, "    else if (seen.get(k) !== r.visits_sha256) throw", "    else if (false) throw", NODE_T),
 ("board seeds not used", JS, "inference, seeds: board.seeds });", "inference, seeds: undefined });", NODE_T),
 ("parity always ok", JS, "  out.ok = maxLogit <= PARITY_TOL.maxLogit", "  out.ok = true || maxLogit <= PARITY_TOL.maxLogit", NODE_T),
 ("budget not passed", JS, "policy: { ...policy, nSims: budget }", "policy: { ...policy, nSims: 200 }", NODE_T),
 ("schedule order ignored", JS, "for (const e of sched.timed) timed.push", "for (const e of [...sched.timed].reverse()) timed.push", NODE_T),
 ("floor lowered", PYF, "FLOOR = 120\n", "FLOOR = 112\n", PY_T),
 ("identity block not zeroed", PYF, 'v = v * (scale if mode == "nonzero" else 0)', 'v = v * (scale if mode == "nonzero" else 1)', PY_T),
 ("B = smallest qualifying budget", PYF, '"pooled": max(ok, default=None)', '"pooled": min(ok, default=None)', PY_T),
 ("G6 signature unchecked", PYF, 'if g == "G6" and sig != sig_dep:', 'if False:', PY_T),
 ("copies from block 0 only", PYF, "src = (k - n_from) % n_from", "src = 0", PY_T),
 ("identity graph decides", PYF, '    b12, b9 = out["B"]["G12"]["pooled"], out["B"]["G9"]["pooled"]',
  '    b12, b9 = max(out["B"]["G12"]["pooled"] or 0, max([b for b in LADDER if table.get(f"SEARCH G12id {b}") and table[f"SEARCH G12id {b}"]["pooled"] <= t6["pooled"]], default=0)), out["B"]["G9"]["pooled"]', PY_T),
]
out = []
for name, f, a, b, cmd in M:
    p = ROOT / f
    orig = p.read_bytes(); h = hashlib.sha256(orig).hexdigest()
    t = orig.decode()
    assert t.count(a) == 1, (name, a)
    try:
        p.write_text(t.replace(a, b))
        r = subprocess.run(cmd, cwd=ROOT, env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin"}, capture_output=True, text=True, timeout=600)
        caught = r.returncode != 0
    finally:
        p.write_bytes(orig)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    out.append((name, "CAUGHT" if caught else "SURVIVED"))
    print(f"{'CAUGHT ' if caught else 'SURVIVED'}  {name}", flush=True)
print(f"{sum(c == 'CAUGHT' for _, c in out)}/{len(out)} caught")
sys.exit(0 if all(c == "CAUGHT" for _, c in out) else 1)

"""Hard defence diagnostic measurement wrappers (card docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md,
revision 4, items 21-23).

The committed wrappers are exactly their derivation from the benchmark's reviewed wrappers, their gates are this
card's closed gates, and the REAL wrappers refuse cleanly in a throwaway repository: nothing launched, nothing
written, the gate restored. `pgrep` is shimmed on PATH (it delegates to the real one except for the local-product
pattern), so a "running product" is simulated without touching the real one: it is never a refusal.

    .venv/bin/python -m pytest -q tests/test_hdd_measure_wrappers.py
"""
import hashlib
import os
import re
import shutil
import subprocess

import pytest

from tests import hdd_measure_wrapper_spec as W

ROOT = W.ROOT
GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t"]


@pytest.mark.parametrize("stage", ["smoke", "run"])
def test_THE_COMMITTED_WRAPPERS_ARE_THEIR_DERIVATION(stage):
    assert (ROOT / W.target(stage)).read_text() == W.derive(stage)
    assert os.access(ROOT / W.target(stage), os.X_OK)


def test_THE_GATES_ARE_THIS_CARDS_CLOSED_GATES_AND_THE_PINS_ARE_CURRENT():
    gate = (ROOT / W.GATE_FILE).read_text()
    assert hashlib.sha256((ROOT / W.CARD).read_bytes()).hexdigest() == W.CARD_SHA256
    for stage, (_, _, _, hgate, _, (term, kill)) in W.STAGES.items():
        text = (ROOT / W.target(stage)).read_text()
        assert f"export const {hgate} = false;" in gate
        assert f"\nGATE={hgate}\n" in text and f"\nTERM_S={term}\n" in text and f"\nKILL_S={kill}\n" in text
        assert f"\nSTAGE={stage}\n" in text and f'"$DRIVER" run "$STAGE" --kill-s "$KILL_S"' in text
        assert f"\nANALYSER_SHA256={W.analyser_sha256()}\n" in text and f"\nPLAN_SHA256={W.CARD_SHA256}\n" in text
        assert text.index("THE LOCAL PRODUCT KEEPS RUNNING") < text.index("THE IDLE GATE") < text.index("/usr/bin/perl")
    assert (ROOT / W.target("run")).read_text().count("t.run_cap_s === 14400") == 1


@pytest.mark.parametrize("stage", ["smoke", "run"])
def test_THE_PRODUCT_IS_NEVER_A_REFUSAL_AND_NEVER_STOPPED(stage):
    text = (ROOT / W.target(stage)).read_text()
    for line in text.splitlines():
        if "startServer" in line or "server/index" in line:
            assert "refuse" not in line and "kill" not in line, line
    assert "pkill" not in text and "killall" not in text and "lsof" not in text
    for line in text.splitlines():                                   # every kill targets the run's own process group
        if re.search(r"\bkill\b", line) and "KILL_S" not in line:
            assert "PGID" in line or "$pid" in line, line
    assert '"product_before": "%s", "product_after": "%s"' in text


def _git(cwd, *args):
    subprocess.run(["git", *GIT_ID, *args], cwd=cwd, check=True, capture_output=True)


def _exe(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)


def _run(tmp_path, stage, case):
    w = tmp_path / "w"
    wrapper = w / W.target(stage)
    wrapper.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / W.target(stage), wrapper)
    wrapper.chmod(0o755)
    hgate = W.STAGES[stage][3]
    gate = w / W.GATE_FILE
    gate.parent.mkdir(parents=True)
    gate.write_text("/** gate */\nexport const HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED = false;\n"
                    "export const HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED = false;\n")
    for rel in (W.CARD, W.ANALYSER):
        (w / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, w / rel)
    if case == "bad_card":
        (w / W.CARD).write_text((w / W.CARD).read_text() + " ")
    if case == "bad_analyser":
        (w / W.ANALYSER).write_text((w / W.ANALYSER).read_text() + "\n")
    (w / "server").mkdir()
    (w / "server/inference.js").write_text("// fixture\n")
    (w / "server/test_ort_shutdown.js").write_text("import { test } from 'node:test';\ntest('stand-in', () => {});\n")
    (w / ".gitignore").write_text("node_modules\n.venv\n")
    log = tmp_path / "py_calls.txt"
    _exe(w / ".venv/bin/python", f'#!/bin/sh\necho "$@" >> "{log}"\nexit 1\n')
    pkg = w / "node_modules/onnxruntime-node/package.json"
    pkg.parent.mkdir(parents=True)
    pkg.write_text('{"name": "onnxruntime-node", "version": "%s"}' % ("1.23.1" if case == "old_ort" else "1.23.2"))
    shims = tmp_path / "shims"
    plog = tmp_path / "pgrep_calls.txt"
    _exe(shims / "pgrep", "#!/bin/sh\necho \"$@\" >> \"%s\"\ncase \"$*\" in *startServer*) %s ;; esac\nexec /usr/bin/pgrep \"$@\"\n"
         % (plog, "echo 16291; echo 16299; exit 0" if case == "product_running" else "exit 1"))
    _git(w, "init", "-q")
    _git(w, "add", "-A")
    _git(w, "commit", "-qm", "closed")
    if case == "gate_not_opened":
        (w / "server/inference.js").write_text("// fixture 2\n")
        _git(w, "commit", "-qam", "not a gate opening")
    else:
        gate.write_text(gate.read_text().replace(f"export const {hgate} = false;", f"export const {hgate} = true;"))
        _git(w, "commit", "-qam", "open")
    env = {**os.environ, "PATH": f"{shims}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=120)
    return w, r, log, plog


@pytest.mark.parametrize("stage, case, refusal", [
    ("smoke", "gate_not_opened", r"HEAD does not change only tests/hdd/hard_defence_diag_authorization\.mjs"),
    ("smoke", "bad_card", r"\S+ is not revision 4"),
    ("smoke", "bad_analyser", r"\S+ is not the frozen analyser"),
    ("smoke", "old_ort", r"onnxruntime-node 1\.23\.1, the card pins 1\.23\.2"),
    ("smoke", "ok", r"the machine did not become idle"),
    ("smoke", "product_running", r"the machine did not become idle"),
    ("run", "ok", r"docs/superpowers/evidence/hard-defence-diag-measure-smoke/record\.json is not committed"),
])
def test_THE_REAL_WRAPPERS_REFUSE_CLEANLY_AND_NEVER_LAUNCH(tmp_path, stage, case, refusal):
    """Each miss refuses before the idle gate: the interpreter is never called, nothing is written, the gate is
    restored. With every smoke precondition met, whether or not the product is running, the wrapper reaches the idle
    gate, whose fake interpreter fails, so it refuses there. The run refuses without committed smoke evidence."""
    w, r, log, plog = _run(tmp_path, stage, case)
    assert r.returncode == 1, r.stderr
    assert re.search(f"REFUSED: ({refusal})", r.stderr), r.stderr
    assert "product" not in r.stderr.lower()
    if case in ("ok", "product_running") and stage == "smoke":
        calls = log.read_text()
        assert "scripts.GPU.alphazero.idle_gate wait" in calls
        assert "background_compute" not in calls and "hdd_measure" not in calls
        assert "startServer" in plog.read_text()                      # the product was looked at, not refused
    else:
        assert not log.exists()
    run_dir = w / W.target(stage)
    assert sorted(p.name for p in run_dir.parent.iterdir()) == ["01_wrapper.sh"]
    assert not (w / f"{W.EV}/{W.STAGES[stage][1]}").exists()
    assert f"export const {W.STAGES[stage][3]} = false;" in (w / W.GATE_FILE).read_text()
    assert "GATE NOT RESTORED" not in r.stderr

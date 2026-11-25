"""Hard-vs-teacher benchmark wrappers (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3).

The committed wrappers are exactly their derivation from entry 65's reviewed wrappers, their gates are this card's
closed gates, and the REAL wrappers refuse cleanly in a throwaway repository: nothing launched, nothing written, the
gate restored. `lsof` and `pgrep` are shimmed on PATH (pgrep delegates to the real one except for the local-product
pattern) so the local-product refusal is exercised without touching the real running product.

    .venv/bin/python -m pytest -q tests/test_hard_teacher_bench_wrappers.py
"""
import os
import re
import shutil
import subprocess

import pytest

from tests import hard_teacher_bench_wrapper_spec as W

ROOT = W.ROOT
GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@t"]


@pytest.mark.parametrize("stage", ["smoke", "match"])
def test_THE_COMMITTED_WRAPPERS_ARE_THEIR_DERIVATION(stage):
    assert (ROOT / W.target(stage)).read_text() == W.derive(stage)
    assert os.access(ROOT / W.target(stage), os.X_OK)


def test_THE_GATES_THEY_OPEN_ARE_THIS_CARDS_CLOSED_GATES_AND_THE_PINS_ARE_CURRENT():
    gate = (ROOT / W.GATE_FILE).read_text()
    for stage, (_, _, _, hgate, _, (term, kill)) in W.STAGES.items():
        text = (ROOT / W.target(stage)).read_text()
        assert f"export const {hgate} = false;" in gate
        assert f"\nGATE={hgate}\n" in text and f"\nTERM_S={term}\n" in text and f"\nKILL_S={kill}\n" in text
        assert f"\nANALYSER_SHA256={W.analyser_sha256()}\n" in text
        assert f"\nPLAN_SHA256={W.CARD_SHA256}\n" in text
        # the product check comes before the idle gate and the launch
        assert text.index("THE LOCAL PRODUCT must not be running") < text.index("THE IDLE GATE") < text.index("/usr/bin/perl")
    assert (ROOT / W.target("match")).read_text().count("match_cap_s === 86400") == 1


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
    gate.write_text("/** gate */\nexport const HARD_BENCH_SMOKE_AUTHORIZED = false;\nexport const HARD_BENCH_MATCH_AUTHORIZED = false;\n")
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
    home = tmp_path / "home"
    tenv = "3.13.15 2.21.0 2.4.0" if case == "teacher_env" else "3.13.15 2.21.0 2.5.2"
    _exe(home / "twixt-cache/htb-teacher/teacher-venv/bin/python", f'#!/bin/sh\necho "{tenv}"\n')
    (home / "twixt-cache/htb-teacher/twixtbot-ui").mkdir(parents=True)
    shims = tmp_path / "shims"
    _exe(shims / "lsof", f"#!/bin/sh\nexit {0 if case == 'product_listening' else 1}\n")
    _exe(shims / "pgrep", "#!/bin/sh\ncase \"$*\" in *startServer*) exit %d ;; esac\nexec /usr/bin/pgrep \"$@\"\n"
         % (0 if case == "product_process" else 1))
    _git(w, "init", "-q")
    _git(w, "add", "-A")
    _git(w, "commit", "-qm", "closed")
    if case == "gate_not_opened":
        (w / "server/inference.js").write_text("// fixture 2\n")
        _git(w, "commit", "-qam", "not a gate opening")
    else:
        gate.write_text(gate.read_text().replace(f"export const {hgate} = false;", f"export const {hgate} = true;"))
        _git(w, "commit", "-qam", "open")
    env = {**os.environ, "HOME": str(home), "PATH": f"{shims}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(wrapper)], env=env, capture_output=True, text=True, timeout=120)
    return w, r, log


@pytest.mark.parametrize("stage, case, refusal", [
    ("smoke", "gate_not_opened", r"HEAD does not change only tests/htb_integration/hard_teacher_bench_authorization\.mjs"),
    ("smoke", "bad_card", r"\S+ is not the frozen revision 3"),
    ("smoke", "bad_analyser", r"\S+ is not the frozen analyser"),
    ("smoke", "old_ort", r"onnxruntime-node 1\.23\.1, the card pins 1\.23\.2"),
    ("smoke", "teacher_env", r"teacher runtime '3\.13\.15 2\.21\.0 2\.4\.0'"),
    ("smoke", "product_listening", r"the local product is listening on 3001 or 5500"),
    ("smoke", "product_process", r"a local product process is running"),
    ("smoke", "ok", r"the machine did not become idle"),
    ("match", "ok", r"docs/superpowers/evidence/hard-teacher-bench-smoke/record\.json is not committed"),
])
def test_THE_REAL_WRAPPERS_REFUSE_CLEANLY_AND_NEVER_LAUNCH(tmp_path, stage, case, refusal):
    """Each miss refuses before the idle gate: the interpreter is never called, nothing is written, the gate is
    restored. With every smoke precondition met the wrapper reaches the idle gate, whose fake interpreter fails, so it
    refuses there. The match refuses without committed smoke evidence."""
    w, r, log = _run(tmp_path, stage, case)
    assert r.returncode == 1, r.stderr
    assert re.search(f"REFUSED: ({refusal})", r.stderr), r.stderr
    if (stage, case) == ("smoke", "ok"):
        calls = log.read_text()
        assert "scripts.GPU.alphazero.idle_gate wait" in calls
        assert "background_compute" not in calls and "hard_teacher_bench" not in calls
    else:
        assert not log.exists()
    run_dir = w / W.target(stage)
    assert sorted(p.name for p in run_dir.parent.iterdir()) == ["01_wrapper.sh"]
    assert not (w / f"{W.EV}/{W.STAGES[stage][1]}").exists()
    assert f"export const {W.STAGES[stage][3]} = false;" in (w / W.GATE_FILE).read_text()
    assert "GATE NOT RESTORED" not in r.stderr

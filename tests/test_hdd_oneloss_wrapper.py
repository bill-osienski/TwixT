"""Hard one-move-loss check: the live-run wrapper re-derives byte for byte from its parent (the D2 trace run wrapper)
by tests/hdd_oneloss_wrapper_spec.py, and carries the card's ceiling, gate, driver and admission block.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_oneloss_wrapper.py
"""
import hashlib
import pathlib
import subprocess

from tests import hdd_oneloss_wrapper_spec as W

ROOT = pathlib.Path(__file__).resolve().parents[1]
TEXT = (ROOT / W.TARGET).read_text()


def test_THE_WRAPPER_RE_DERIVES_BYTE_EQUAL():
    assert W.derive() == TEXT


def test_THE_PARENT_IS_THE_COMMITTED_LAUNCHED_D2_RUN_WRAPPER():
    head = subprocess.run(["git", "show", f"HEAD:{W.PARENT}"], cwd=ROOT, capture_output=True).stdout
    assert head == (ROOT / W.PARENT).read_bytes()
    assert hashlib.sha256(head).hexdigest().startswith("96fd0663")


def test_THE_WRAPPER_CARRIES_THE_CARDS_SETTINGS():
    for line in ("TERM_S=1790\n", "KILL_S=1800\n", "GRACE_S=10\n", "GATE=HARD_ONELOSS_RUN_AUTHORIZED\n",
                 "DRIVER=tests/hdd/hdd_oneloss_driver.mjs\n", f"PLAN_SHA256={W.CARD_SHA256}\n",
                 f"ANALYSER_SHA256={W.analyser_sha256()}\n", "RUN_REL=docs/superpowers/evidence/hard-oneloss\n"):
        assert line in TEXT, line
    assert '"$NODE" "$DRIVER" run --kill-s "$KILL_S"' in TEXT
    assert 'pgrep -f -- "${DRIVER} run --kill-s"' in TEXT
    assert "checks/exhaustive.json" in TEXT and "status === \"PASS\"" in TEXT
    for kept in ("idle_gate wait", "background_compute check", "UnrealEditor", "test_ort_shutdown.js", "1.23.2",
                 "SUPERVISOR=", "outer.json", "restore()"):
        assert kept in TEXT, kept
    for stale in W.STALE:
        assert stale not in TEXT.split("set -u\n", 1)[1], stale


def test_THE_WRAPPER_IS_VALID_BASH_AND_EXECUTABLE():
    assert subprocess.run(["bash", "-n", str(ROOT / W.TARGET)]).returncode == 0
    assert (ROOT / W.TARGET).stat().st_mode & 0o111

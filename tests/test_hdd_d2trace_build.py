"""Hard defence D2 trace build (card docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md, revision 1, §8 stage
2): the frozen inputs and the shipped search code are untouched since the card's commit, every pin in the driver is
its file's sha256, and both gates are closed. No model is loaded.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_d2trace_build.py
"""
import hashlib
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tests/hdd/hdd_d2trace.mjs"
CARD_COMMIT = "0636eee3"
FROZEN = ["docs/superpowers/evidence/hard-defence-diag-build/", "docs/superpowers/evidence/hard-defence-diag-measure/",
          "docs/superpowers/evidence/hard-defence-d2trace-build/", "scripts/GPU/alphazero/hdd_analyse.py",
          "docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md",
          "server/root_halving.js", "server/protocol_mcts.js", "server/mcts.js", "server/protocol_move.js"]


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def test_THE_FROZEN_INPUTS_AND_THE_SHIPPED_SEARCH_ARE_UNTOUCHED_SINCE_THE_CARD():
    for rel in FROZEN:
        assert _git("diff", "--quiet", CARD_COMMIT, "--", rel).returncode == 0, rel
        assert _git("diff", "--quiet", "HEAD", "--", rel).returncode == 0, rel


def test_EVERY_PIN_IS_ITS_FILES_HASH():
    text = DRIVER.read_text()
    assert re.search(r"export const CARD_SHA256 = '([0-9a-f]{64})';", text).group(1) == _sha(
        "docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md")
    assert re.search(r"export const ANALYSER_SHA256 = '([0-9a-f]{64})';", text).group(1) == _sha(
        "scripts/GPU/alphazero/hdd_d2trace_analyse.py")
    pins = dict(re.findall(r"\[`\$\{SEL\}/([a-z_.]+)`, '([0-9a-f]{64})'\]", text))
    assert pins == {"selection.json": _sha("docs/superpowers/evidence/hard-defence-d2trace-build/selection.json"),
                    "select.py": _sha("docs/superpowers/evidence/hard-defence-d2trace-build/select.py")}
    rows = re.search(r"hard-defence-diag-measure/rows.jsonl', '([0-9a-f]{64})'", text).group(1)
    assert rows == _sha("docs/superpowers/evidence/hard-defence-diag-measure/rows.jsonl")
    assert "PENDING" not in text


def test_BOTH_GATES_ARE_CLOSED():
    text = (ROOT / "tests/hdd/hard_defence_d2trace_authorization.mjs").read_text()
    assert "export const HARD_DEFENCE_D2TRACE_SMOKE_AUTHORIZED = false;" in text
    assert "export const HARD_DEFENCE_D2TRACE_RUN_AUTHORIZED = false;" in text
    assert "= true" not in text
    old = (ROOT / "tests/hdd/hard_defence_diag_authorization.mjs").read_text()
    assert "= true" not in old

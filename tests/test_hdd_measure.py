"""Hard defence diagnostic, measurement build (card revision 4): the frozen inputs are untouched, the gates closed,
and the driver's rows -- produced on FAKE inference into a temporary directory -- are what the frozen analyser reads.
No model is loaded; no analysis result is reported (the fake rows mean nothing).

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hdd_measure.py
"""
import hashlib
import json
import pathlib
import re
import subprocess

from scripts.GPU.alphazero import hdd_analyse as AN

ROOT = pathlib.Path(__file__).resolve().parents[1]
DRIVER = ROOT / "tests/hdd/hdd_measure.mjs"
BUILD = ROOT / "docs/superpowers/evidence/hard-defence-diag-build"


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _pin(name):
    return re.search(rf"export const {name} = '([0-9a-f]{{64}})';", DRIVER.read_text()).group(1)


def test_THE_FROZEN_INPUTS_ARE_UNTOUCHED_AND_THE_PINS_ARE_THEIR_HASHES():
    assert _git("diff", "--quiet", "3e7d4fcb", "--", "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json",
                "docs/superpowers/evidence/hard-defence-diag-build/certificates.json.gz").returncode == 0
    assert _git("diff", "--quiet", "12bab583", "--", "scripts/GPU/alphazero/hdd_analyse.py").returncode == 0
    assert _git("diff", "--quiet", "f070417b", "--", "docs/superpowers/evidence/hard-defence-diag-build/").returncode == 0
    card = ROOT / "docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md"
    assert hashlib.sha256(card.read_bytes()).hexdigest() == _pin("CARD_SHA256")
    assert hashlib.sha256((ROOT / "scripts/GPU/alphazero/hdd_analyse.py").read_bytes()).hexdigest() == _pin("ANALYSER_SHA256")
    text = (ROOT / "tests/hdd/hard_defence_diag_authorization.mjs").read_text()
    assert "export const HARD_DEFENCE_DIAG_SMOKE_AUTHORIZED = false;" in text
    assert "export const HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED = false;" in text
    # §6 is unchanged by revision 4: everything from "## 1. Why" on is revision 3's text
    old = _git("show", "47a13ed9:docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md").stdout
    assert card.read_text().split("## 1. Why", 1)[1] == old.split("## 1. Why", 1)[1]


FAKE_RUN = r"""
import * as M from './tests/hdd/hdd_measure.mjs';
import { FakeInference, FAKE_MODEL } from './tests/hdd/hdd_measure_fake.mjs';
const P = M.positions(M.loadFixtures());
await M.run('run', { 'kill-s': '14400' }, {
  gate: { HARD_DEFENCE_DIAG_MEASURE_AUTHORIZED: true }, checkSmoke: false, verifyHardPin: async () => FAKE_MODEL,
  loadBase: async () => new FakeInference(), outDir: process.argv[1], limit: 2, determinismIds: [P[1].id],
});
"""


def test_THE_FAKE_RUNS_ROWS_ARE_WHAT_THE_FROZEN_ANALYSER_READS(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run(["node", "--input-type=module", "-e", FAKE_RUN, str(out)], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(l) for l in (out / "rows.jsonl").read_text().splitlines() if l.strip()]
    fx = json.loads((BUILD / "fixtures.json").read_text())
    recs = {it["id"]: it for it in fx["items"]}
    assert {x["id"] for x in rows} == {fx["items"][0]["id"], fx["items"][1]["id"]}
    for x in rows:
        A = {f"{a[0]},{a[1]}" for a in recs[x["id"]]["A"]}
        if x["kind"] == "M1":
            m = AN.m1_measures(x, A)
            assert set(m) >= {"raw_miss", "raw_rank_original", "raw_rank_mirror", "shipped_rank", "shipped_mass_A"}
        else:
            m = AN.search_row_measures(x, A)
            assert m["stage"] in ({None, "CUT", "ELIM-2", "ELIM-3", "ELIM-4", "ELIM-final"} if x["arm"] == "shipped"
                                  else {"SAMPLER", "LEADER-VISITED", "LEADER-UNVISITED"})
    # the analyser over the measured records only (a full run measures every record of every filled stratum)
    measured = {"card": fx["card"], "items": [recs[i] for i in sorted({x["id"] for x in rows})], "pairs": []}
    res = AN.analyse(measured, rows, {})
    assert set(res["rules"]) >= {"D0", "D1", "D2", "D2c", "D3", "D3b", "D4", "D5", "D5prime"}
    assert json.loads((out / "record.json").read_text())["status"] == "COMPLETED"
    assert json.loads((out / "determinism.json").read_text())["status"] == "PASS"

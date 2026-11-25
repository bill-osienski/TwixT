"""Hard-vs-teacher benchmark (card docs/superpowers/2026-11-24-hard-teacher-benchmark-card.md, revision 3): the pinned
opening and seed schedules and the gated teacher process. Model-free: no teacher network, no TensorFlow, no gate opened.

    .venv/bin/python -m pytest -q tests/test_hard_bench_schedule.py
"""
import hashlib
import io
import json
import pathlib

import pytest

from scripts.GPU.alphazero import hard_bench_schedule as S
from scripts.GPU.alphazero import hard_bench_teacher as HT
from scripts.GPU.alphazero import htb_bench_teacher as T
from scripts.GPU.alphazero import h3_pilot_rules as H3P

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCHED = ROOT / S.OUT_REL / "schedule.json"
KEYS = ROOT / S.OUT_REL / "exclusion_keys.txt"


@pytest.fixture(scope="module")
def built():
    return S.build()


def test_THE_COMMITTED_SCHEDULE_RE_DERIVES_BYTE_FOR_BYTE(built):
    sched, keys = built
    assert SCHED.read_bytes() == sched
    assert KEYS.read_bytes() == keys
    assert hashlib.sha256(sched).hexdigest() == "81d0e1ac3678839712b253b1c72b64524d83631346910c0ec2b848c00b5c5c01"
    assert hashlib.sha256(keys).hexdigest() == "8812f5a996384af40a94342bd5a979509b7354dfe4e1b3981ba40b2a9d7dbc35"


def test_THE_FROZEN_COUNTS_AND_EXCLUSIONS():
    s = json.loads(SCHED.read_text())
    assert len(s["smoke"]) == 1 and len(s["match"]) == 300
    assert s["exclusions"]["groups"] == {"evaluation": {"openings": 1317}, "evaluation-prefix": {"openings": 324},
                                         "training": {"openings": 6546}}
    assert {k: v["openings"] for k, v in s["exclusions"]["sources"].items()} == S.EXPECTED_COUNTS
    excluded = set(KEYS.read_text().split())
    scheduled = [o["key_sha256"] for o in s["smoke"] + s["match"]]
    assert len(set(scheduled)) == 301 and not excluded & set(scheduled)      # the smoke opening is filtered too
    for o in s["smoke"] + s["match"]:
        assert all(S.CENTRAL_MIN <= r <= S.CENTRAL_MAX and S.CENTRAL_MIN <= c <= S.CENTRAL_MAX for r, c in o["moves"])


def test_THE_H3_PILOT_DIGEST_IS_VERIFIED_AND_A_WRONG_ONE_STOPS_THE_BUILD(monkeypatch):
    assert len(S.h3_pilot_openings()) == 20
    monkeypatch.setattr(H3P, "OPENING_SET_DIGEST", "0" * 64)
    with pytest.raises(SystemExit, match="4027efe3"):
        S.h3_pilot_openings()


def test_A_SOURCE_WITH_THE_WRONG_COUNT_OR_ANOTHER_CARD_STOPS_THE_BUILD(monkeypatch):
    monkeypatch.setitem(S.EXPECTED_COUNTS, "hmx-match", 401)
    with pytest.raises(SystemExit, match="hmx-match"):
        S.exclusions()
    monkeypatch.setitem(S.EXPECTED_COUNTS, "hmx-match", 402)
    monkeypatch.setattr(S, "CARD_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="frozen revision 3"):
        S.build()


def test_KEYS_ARE_INVARIANT_UNDER_THE_FOUR_SYMMETRIES_AND_MOVE_ORDER_ONLY():
    m = [[9, 11], [6, 7], [6, 9], [9, 7]]
    for f in S.TRANSFORMS.values():
        assert S.position_key([list(f(r, c)) for r, c in m]) == S.position_key(m)
    assert S.position_key([m[2], m[1], m[0], m[3]]) == S.position_key(m)
    assert S.position_key([m[0], m[3], m[2], m[1]]) == S.position_key(m)
    assert S.position_key([m[1], m[0], m[2], m[3]]) != S.position_key(m)
    assert S.position_key([[c, r] for r, c in m]) != S.position_key(m)       # the transpose swaps the goals
    with pytest.raises(ValueError):
        S.position_key(m[:3])


def test_THE_BUILD_SKIPS_EXCLUDED_AND_EQUIVALENT_DRAWS_AND_RECORDS_WHY(monkeypatch):
    # an exclusion set holding the first two real match draws, and a draw that repeats an earlier one
    first, second = S.opening_at("opening", 0), S.opening_at("opening", 1)
    excl = {S.key_digest(first): ["test-a"], S.key_digest(second): ["test-b"]}
    real = S.opening_at
    monkeypatch.setattr(S, "opening_at", lambda kind, i: real(kind, 2) if (kind, i) == ("opening", 3) else real(kind, i))
    monkeypatch.setattr(S, "N_MATCH", 3)
    out = S.build_openings(excl)
    reasons = [(x["index"], x["reason"]) for x in out["skipped"]]
    assert reasons == [(0, "excluded"), (1, "excluded"), (3, "equivalent")]
    assert [o["index"] for o in out["match"]] == [2, 4, 5]


def test_SEEDS_FOLLOW_THE_RULE_ARE_DISTINCT_AND_TAKE_NO_VERSION():
    import inspect
    assert list(inspect.signature(S.seeds).parameters) == ["stage", "slot", "colour", "ply"]
    h = hashlib.sha256(f"{S.NS}/match/opening 0/hard red/ply 4".encode()).hexdigest()
    assert S.seeds("match", 0, "red", 4) == {"search": int(h[:12], 16), "readout": int(h[12:24], 16)}
    assert json.loads(SCHED.read_text())["seeds"] == {"reachable": 341936, "distinct_search": 341936,
                                                      "distinct_readout": 341936, "below_2_48": True}


# ─────────────────────────────────────────── the gated teacher process ───────────────────────────────────────────

def test_THE_TEACHER_REFUSES_WITH_ITS_GATE_CLOSED_BEFORE_ANY_LOAD(capsys):
    assert not HT.gate_open("smoke") and not HT.gate_open("match")
    called = []
    for stage in ("smoke", "match"):
        rc = HT.main(["serve", "--stage", stage, "--clone-root", "/nonexistent"],
                     load_teacher=lambda root: called.append(root), runtime_versions=lambda: called.append("rt"))
        assert rc == 4
    assert called == []
    assert "HARD_BENCH_MATCH_AUTHORIZED is closed" in capsys.readouterr().err


def test_THE_TEACHER_REFUSES_A_WRONG_RUNTIME_BEFORE_ITS_MODEL_LOADS(monkeypatch, capsys):
    monkeypatch.setattr(HT, "gate_open", lambda stage, root=None: True)
    called = []
    rc = HT.main(["serve", "--stage", "smoke", "--clone-root", "/x"], load_teacher=lambda r: called.append(r),
                 runtime_versions=lambda: {"python": "3.13.15", "tensorflow": "2.21.0", "numpy": "2.4.0"})
    assert rc == 4 and called == []
    out = json.loads(capsys.readouterr().out.strip())
    assert out["refused"] == "runtime"


def test_THE_TEACHER_IS_ENTRY_65S_BEHIND_THIS_CARDS_GATE(monkeypatch):
    # with the gate (only in this test) and runtime patched, the serve loop and BenchTeacher are entry 65's objects
    monkeypatch.setattr(HT, "gate_open", lambda stage, root=None: True)
    seen = {}

    class FakeBench:
        def __init__(self, teacher, twixt):
            seen["bench"] = (teacher, twixt)

    monkeypatch.setattr(T, "BenchTeacher", FakeBench)
    monkeypatch.setattr(T, "serve", lambda bench, inp, out: seen.setdefault("serve", bench) and 0)

    class FakeTeacher:
        rt = {"twixt": "TWIXT"}

    rc = HT.main(["serve", "--stage", "smoke", "--clone-root", "/x"], load_teacher=lambda r: (FakeTeacher(), {"id": 1}),
                 runtime_versions=lambda: dict(T.TEACHER_ENV))
    assert rc == 0
    assert isinstance(seen["serve"], FakeBench) and seen["bench"][1] == "TWIXT"
    assert HT.GATE_REL == "tests/htb_integration/hard_teacher_bench_authorization.mjs"
    assert T.GATE_REL != HT.GATE_REL     # entry 65's gates are not this card's and are not used

"""Hard policy whole-board context, F1 tooling (card docs/superpowers/2026-11-30-hard-policy-context-card.md,
revision 2, §3): the flip-pair constructor, the independent JS verifier's agreement with it, the pilot driver's
deadline, prefix and deduplication rules, and the closed gate. Model-free; no pilot game is played here except the
determinism check of one game.

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_hpc_pairs.py
"""
import json
import math
import pathlib
import subprocess
import time

import numpy as np
import pytest

from scripts.GPU.alphazero import hdd_generate as G
from scripts.GPU.alphazero import hdd_solver as SV
from scripts.GPU.alphazero import hpc_pairs as H
from scripts.GPU.alphazero.hdd_board import BLACK, KN, N, RED, Board, cell, chebyshev, legal_for, other, rc

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIX = json.loads((ROOT / "docs/superpowers/evidence/hard-defence-diag-build/fixtures.json").read_text())


def _labelled(cls, i=0):
    it = [x for x in FIX["items"] if x["class"] == cls][i]
    b = Board.from_moves(it["moves"])
    c, info = SV.root_class(b)
    assert c == cls
    part = SV.partition(b, cls, killers=info.get("killers"))
    return it, b, part


# ---------------------------------------------------------------------- games

def test_THE_PILOT_NAMESPACE_IS_NEW_AND_THE_GAME_ORDER_ALTERNATES_COLOURS():
    assert H.NS == "hard-policy-context/20261130/pilot"
    assert H.game_seed("red", 0) != G.game_seed("red", 0)
    assert [H.game_of(g) for g in range(4)] == [("red", 0), ("black", 0), ("red", 1), ("black", 1)]


def test_A_PILOT_GAME_IS_DETERMINISTIC_AND_LEGAL():
    m1, m2 = H.play("black", 3), H.play("black", 3)
    assert m1 == m2 and len(m1) > 20
    Board.from_moves(m1)


# ---------------------------------------------------------------------- certificates

def test_EVERY_SOURCE_CERTIFICATE_HOLDS_AND_A_BORROWED_ONE_DOES_NOT():
    it, S, part = _labelled("L2", 0)
    L, A = part["L"], part["A"]
    assert L and A
    for r, c in list(L.items())[:60]:
        assert H.cert_holds_after(S, r, c), rc(r)
    some = next(iter(L.values()))
    for a in A:                                   # a surviving reply has no proof, whichever certificate is borrowed
        assert not H.cert_holds_after(S, a, some)
    r0, c0 = next(iter(L.items()))
    bad = dict(c0, move=next(x for x in range(N * N) if S.peg[x])) if "move" in c0 else {"win": next(
        x for x in range(N * N) if S.peg[x])}
    assert not H.cert_holds_after(S, r0, bad)     # an occupied cell is never a proof


def test_CERT_CELLS_ARE_DEPTH_FIRST_ONCE_EACH():
    leaf = {"win": 5}
    cert = {"move": 1, "replies": {9: {"move": 2, "replies": {3: leaf}}, 4: leaf}}
    assert H.cert_cells(cert) == [1, 5, 2]


# ---------------------------------------------------------------------- choosing (a, b) and the breakers

def test_CHOOSE_AB_TAKES_THE_FIRST_SEPARATED_PAIR_WITH_BREAKERS_AND_A_FAR_PEG():
    moves = [[5, 8], [12, 12], [6, 9], [13, 14], [7, 4], [10, 20]]    # Red, Black, ...; Red (the defender) to move
    S = Board.from_moves(moves)
    assert S.to_move == RED
    a, b, z = cell(3, 3), cell(3, 5), cell(4, 4)                      # z: the A move
    line_a = {"move": cell(20, 2), "replies": {}}                     # >= 14 from a and b
    line_b = {"move": cell(2, 22), "replies": {}}                     # >= 14 from both, another region
    near = {"move": cell(4, 6), "replies": {}}
    L = {a: line_a, b: line_b, cell(3, 7): near}
    got, why = H.choose_ab(S, [z], L, [cell(*m) for m in moves])
    assert got is None and why == "no_far_peg"                        # Red's pegs are all within 14 of a and b
    moves2 = [[20, 20]] + moves[1:]
    S2 = Board.from_moves(moves2)
    rec2 = [cell(*m) for m in moves2]
    got, why = H.choose_ab(S2, [z], L, rec2)
    assert why == "" and (got["a"], got["b"]) == (a, b)
    assert got["pegs"] == [(0, cell(20, 20))]
    assert got["far_a"] == [cell(20, 2)] and got["far_b"] == [cell(2, 22)]
    assert got["breakers_a"][0] == cell(20, 2) and len(got["breakers_a"]) == H.MAX_BREAKERS
    assert all(not S2.peg[x] for x in got["breakers_a"] + got["breakers_b"])
    same = {a: line_a, b: {"move": cell(20, 4), "replies": {}}}       # one far region: refused
    assert H.choose_ab(S2, [z], same, rec2) == (None, "no_pair_in_separate_regions")
    assert H.choose_ab(S2, [z], {a: near, b: near}, rec2) == (None, "no_far_lines")


# ---------------------------------------------------------------------- windows and templates

def test_WINDOWS_EQUAL_SEES_ONE_CHANNEL_AT_THE_WINDOW_EDGE_AND_NOTHING_BEYOND():
    t = np.zeros((30, N, N), dtype=np.float32)
    u = t.copy()
    u[27, 5 + 13, 5] = 1.0
    assert not H.windows_equal(t, u, [(5, 5)])
    v = t.copy()
    v[27, 5 + 14, 5] = 1.0
    assert H.windows_equal(t, v, [(5, 5)])


def test_THE_TEMPLATE_IS_SYMMETRY_AND_ORDER_INVARIANT():
    it = FIX["items"][0]
    a, b = cell(5, 6), cell(7, 9)
    mv = it["moves"]
    k = H.template_key(mv, a, b)
    assert k == H.template_key(mv, b, a)
    assert k == H.template_key(H.mirror_moves(mv), cell(5, N - 1 - 6), cell(7, N - 1 - 9))
    assert k == H.template_key([[N - 1 - r, c] for r, c in mv], cell(N - 1 - 5, 6), cell(N - 1 - 7, 9))
    assert k != H.template_key(mv, a, cell(7, 10))


# ---------------------------------------------------------------------- Python and the independent JS verifier agree

def _edits(S, record, a, b, n=6):
    """Far defender-peg edits (no flip claimed): (index, x) with x far from a and b, empty and legal."""
    Y = S.to_move
    pegs = [(i, x) for i, x in enumerate(record) if (i % 2 == 0) == (Y == RED)
            and chebyshev(x, a) >= H.FAR and chebyshev(x, b) >= H.FAR]
    out = []
    for i, x0 in pegs[:2]:
        for x in range(N * N):
            if not S.peg[x] and legal_for(S.peg, x, Y) and chebyshev(x, a) >= H.FAR and chebyshev(x, b) >= H.FAR:
                out.append((i, x))
                if len(out) >= n:
                    return out
    return out


def _js(mode, obj, tmp_path, name):
    f = tmp_path / f"{name}.json"
    f.write_text(json.dumps(obj))
    p = subprocess.run(["node", str(ROOT / H.VERIFIER), mode, str(f)], capture_output=True, text=True, cwd=ROOT,
                       timeout=300)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_PYTHON_AND_JS_AGREE_ON_WINDOWS_DISTANCE_AND_CERTIFICATES_ON_EDITED_POSITIONS(tmp_path):
    checked = 0
    for idx in range(6):
        it, S, part = _labelled("L2", idx)
        record = [cell(*m) for m in it["moves"]]
        L = part["L"]
        far = next(((a, b) for a in sorted(L) for b in sorted(L) if a < b and _edits(S, record, a, b, 1)), None)
        if far is None:
            continue
        a, b = far
        eds = _edits(S, record, a, b)
        for j, (i, x1) in enumerate(eds[:-1]):
            i2, x2 = eds[j + 1]
            if i2 != i:
                continue
            P1, P2 = H.Position(record, i, x1), H.Position(record, i, x2)
            if not (P1.legal() and P2.legal()):
                continue
            pair = {"class": "L2", "a": list(rc(a)), "b": list(rc(b)), "P1": P1.moves, "P2": P2.moves,
                    "cert_b_P1": H._table(b, L[b]), "cert_a_P2": H._table(a, L[a])}
            js = _js("core", pair, tmp_path, f"p{idx}_{j}")
            (t1, m1), (t2, m2) = P1.tensors(), P2.tensors()
            assert js["replay_ok"] is True
            assert js["window_identity"] == H.windows_equal(t1, t2, [rc(a), rc(b)])
            assert js["window_mirror"] == H.windows_equal(m1, m2, [H.mirror_cell(a), H.mirror_cell(b)])
            assert js["window_identity"] == js["window_mirror"]
            assert js["distance_ok"] is True
            assert js["cert_b_P1"] == H.cert_holds_after(P1.board, b, L[b])
            assert js["cert_a_P2"] == H.cert_holds_after(P2.board, a, L[a])
            checked += 1
    assert checked >= 6


def test_JS_REFUSES_A_RECORD_PAIR_THAT_DIFFERS_AT_TWO_INDICES_OR_AT_AN_ATTACKER_MOVE(tmp_path):
    it, S, part = _labelled("L2", 0)
    L = part["L"]
    a, b = sorted(L)[:2]
    m = it["moves"]
    free = [list(rc(x)) for x in range(N * N) if not S.peg[x] and legal_for(S.peg, x, S.to_move)
            and legal_for(S.peg, x, other(S.to_move))]
    di = 0 if S.to_move == RED else 1
    two = [list(x) for x in m]
    two[di], two[di + 2] = free[0], free[1]
    att = [list(x) for x in m]
    att[1 - di] = free[2]
    for P2 in (two, att):
        pair = {"class": "L2", "a": list(rc(a)), "b": list(rc(b)), "P1": m, "P2": P2,
                "cert_b_P1": H._table(b, L[b]), "cert_a_P2": H._table(a, L[a])}
        assert _js("core", pair, tmp_path, "bad")["replay_ok"] is False


def test_JS_ACHECK_AGREES_WITH_THE_SOLVER_ON_A_AND_L_REPLIES(tmp_path):
    it, S, part = _labelled("L2", 1)
    a = part["A"][0]
    r = sorted(part["L"])[0]
    assert _js("acheck", {"moves": it["moves"], "reply": list(rc(a)), "class": "L2"}, tmp_path, "a")["verdict"] == "A"
    assert _js("acheck", {"moves": it["moves"], "reply": list(rc(r)), "class": "L2"}, tmp_path, "l")["verdict"] == "L"


# ---------------------------------------------------------------------- construction accounting

def test_CONSTRUCT_STOPS_EVERY_CANDIDATE_AT_EXACTLY_ONE_STEP():
    """On frozen diagnostic sources with a fake JS verifier: the counts add up, whatever the yield."""
    calls = []

    def fake_js(p):
        calls.append(p)
        return {"step": "js_cert", "seconds": 0.0}

    for cls, i in (("L2", 2), ("L2", 3), ("L3", 0)):
        it = [x for x in FIX["items"] if x["class"] == cls][i]
        b = Board.from_moves(it["moves"])
        c, info = SV.root_class(b)
        part = SV.partition(b, c, killers=info.get("killers"))
        src = {"ply": len(it["moves"]), "A": part["A"], "L": part["L"]}
        counts, timing = {}, {"construct_s": 0.0, "js_s": 0.0}
        got = H.construct(it["moves"], src, c, math.inf, fake_js, counts, timing)
        assert got is None
        S = Board.from_moves(it["moves"])
        ab, why = H.choose_ab(S, src["A"], src["L"], [cell(*m) for m in it["moves"]])
        if ab is None:
            assert counts == {why: 1}
        else:
            n = len(ab["pegs"]) * len(ab["breakers_a"]) * len(ab["breakers_b"])
            assert sum(v for k, v in counts.items() if k in H.CANDIDATE_STEPS) == n
            assert counts["candidates_built"] == 1


# ---------------------------------------------------------------------- the driver

def _res(g, pair=None, truncated=False, late=False):
    return {"game": g, "truncated": truncated, "late": late, "pair": pair, "counts": {}, "timing": {}}


def _pair(g, k1, k2, tpl):
    return {"id": f"p{g}", "game": g, "colour": "red", "class": "L3", "keys": {"P1": k1, "P2": k2}, "template": tpl,
            "js": {"A": {"a_P1": "A", "b_P2": "A"}, "A_confirmed": True, "seconds": 1.0}}


def test_SELECT_KEEPS_THE_COMPLETED_PREFIX_AND_DEDUPLICATES_IN_GAME_ORDER():
    res = [_res(0, _pair(0, "k1", "k2", "t1")), _res(1, _pair(1, "k3", "k4", "t1")), _res(2, _pair(2, "k2", "k9", "t2")),
           _res(3, _pair(3, "k5", "k6", "t3")), _res(4, truncated=True), _res(5, _pair(5, "k7", "k8", "t4"))]
    sel = H.select(res, frozenset({"k5"}))
    assert sel["prefix_games"] == 4
    assert [p["id"] for p in sel["pairs"]] == ["p0"]
    assert sel["dropped"] == {"duplicate_key": 2, "duplicate_template": 1}
    assert sel["beyond_prefix_completed"] == 1
    assert H.select([_res(1)], frozenset())["prefix_games"] == 0
    assert H.select([_res(0, late=True)], frozenset())["prefix_games"] == 0


def fake_game(g, deadline, excluded):
    """Module level (spawned workers import it): a game of 0.3 s; game 2 never finishes before the deadline."""
    time.sleep(0.3)
    if g == 2:
        while time.monotonic() < deadline + 0.5:
            time.sleep(0.05)
        return {"game": g, "truncated": True, "late": True, "pair": None, "counts": {}, "timing": {}}
    return {"game": g, "truncated": False, "late": time.monotonic() > deadline, "pair": None,
            "counts": {"no_fixture": 2}, "timing": {"play_s": 0.3}}


def test_DRIVE_STARTS_NOTHING_AFTER_THE_DEADLINE_AND_WAITS_FOR_IN_FLIGHT_GAMES():
    t = time.monotonic()
    res, run = H.drive(3, 4.0, fake_game, frozenset(), drain_s=5)
    assert time.monotonic() - t < 9
    assert {r["game"] for r in res} == set(range(run["started_games"]))
    assert H.select(res, frozenset())["prefix_games"] == 2


def test_THE_GATE_IS_CLOSED_AND_THE_PILOT_REFUSES_WITHOUT_WRITING(tmp_path, monkeypatch):
    assert not H.gate_open()
    text = (ROOT / H.GATE_REL).read_text()
    assert "HPC_PILOT_AUTHORIZED = False\n" in text and "= True" not in text
    with pytest.raises(H.Refused):
        H.run_pilot(2)
    assert not (ROOT / H.OUT_REL).exists()
    assert H.main(["pilot", "--workers", "2"]) == 4


def test_A_FAKE_PILOT_WRITES_ITS_RECORD_ONCE(tmp_path, monkeypatch):
    (tmp_path / pathlib.Path(H.GATE_REL).parent).mkdir(parents=True)
    (tmp_path / H.GATE_REL).write_text("HPC_PILOT_AUTHORIZED = True\n")
    (tmp_path / pathlib.Path(H.CARD).parent).mkdir(parents=True, exist_ok=True)
    (tmp_path / H.CARD).write_text("card\n")
    monkeypatch.setattr(H, "exclusion_keys", lambda root: (frozenset(), {}))
    assert H.run_pilot(2, root=tmp_path, wall_s=3.0, game_fn=fake_game) == 0
    rec = json.loads((tmp_path / H.OUT_REL / "record.json").read_text())
    assert rec["verdict"] == "STOP_INFEASIBLE" and rec["verified_pairs"] == 0
    assert rec["summary"]["counts"]["no_fixture"] == 2 * rec["prefix_games"]
    with pytest.raises(H.Refused):
        H.run_pilot(2, root=tmp_path, wall_s=1.0, game_fn=fake_game)


def _far_setup(S, L, record):
    """Two real refuted replies a, b near each other and two empty far cells in separate regions (no peg within 3),
    with a far defender peg: synthetic far lines for choose_ab, so the candidate path runs on real positions."""
    Y = S.to_move
    pegs = [x for i, x in enumerate(record) if (i % 2 == 0) == (Y == RED)]
    for a in sorted(L):
        for b in sorted(L):
            if not (a < b and chebyshev(a, b) <= 3):
                continue
            far = [x for x in range(N * N) if not S.peg[x] and chebyshev(x, a) >= H.FAR + 2
                   and chebyshev(x, b) >= H.FAR + 2 and all(chebyshev(x, p) > 3 for p in S.pegs_of[RED] | S.pegs_of[BLACK])]
            if not any(chebyshev(p, a) >= H.FAR and chebyshev(p, b) >= H.FAR for p in pegs):
                continue
            for x in far:
                y = next((y for y in far if chebyshev(x, y) > H.REGION_SEP + 4), None)
                if y is not None:
                    return a, b, x, y
    return None


def test_A_FALSE_SURVIVAL_CLAIM_REACHES_THE_JS_VERIFIER_AND_IS_CONTRADICTED(monkeypatch):
    """Real L2 sources, synthetic far lines, and a refuted() that claims the A verdicts falsely: the candidates pass
    the Python filters, reach the real JS verifier with real certificates, and its search contradicts the claim."""
    orig = H.refuted
    seen = {}

    def lying_refuted(board, r, k, deadline):
        if id(board) in seen and seen[id(board)] != r:      # the second reply asked of a position: an A verdict
            return False, None
        seen[id(board)] = r
        return orig(board, r, k, deadline)

    monkeypatch.setattr(H, "refuted", lying_refuted)
    reached = 0
    for idx in range(8):
        it, S, part = _labelled("L2", idx)
        record = [cell(*m) for m in it["moves"]]
        got = _far_setup(S, part["L"], record)
        if got is None:
            continue
        a, b, xa, xb = got
        fake = {a: {"move": xa, "replies": {}}, b: {"move": xb, "replies": {}}}
        src = {"ply": len(it["moves"]), "A": part["A"], "L": fake}
        counts, timing = {}, {"construct_s": 0.0, "js_s": 0.0}
        seen.clear()
        pair = H.construct(it["moves"], src, "L2", math.inf, lambda p: H.js_verify(p, time.monotonic() + 600),
                           counts, timing)
        assert pair is None
        reached += counts.get("js_A_contradicted", 0)
        assert counts.get("accepted", 0) == 0
        if reached:
            break
    assert reached >= 1


WRAPPER = ROOT / "docs/superpowers/evidence/hard-policy-context-pilot-run/01_wrapper.sh"


def test_THE_WRAPPER_PINS_REVISION_2_AND_THE_ONE_HOUR_CAP():
    import hashlib
    text = WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(WRAPPER)]).returncode == 0 and WRAPPER.stat().st_mode & 0o111
    sha = hashlib.sha256((ROOT / H.CARD).read_bytes()).hexdigest()
    for line in (f"PLAN_SHA256={sha}\n", "GATE=HPC_PILOT_AUTHORIZED\n", f"GATE_REL={H.GATE_REL}\n",
                 "TERM_S=4490\n", "KILL_S=4500\n", "GRACE_S=10\n", f"RUN_REL={H.OUT_REL}\n"):
        assert line in text, line
    assert H.PILOT_S + H.DRAIN_S < 4490
    for kept in ("idle_gate wait", "background_compute check", "UnrealEditor", "SUPERVISOR=", "outer.json", "restore()",
                 '-m "$DRIVER" "$STAGE" --workers 16'):
        assert kept in text, kept


def test_THE_WRAPPER_REFUSES_OUTSIDE_A_GATE_OPEN_LAUNCH_TREE_AND_LEAVES_THE_GATE_CLOSED():
    before = (ROOT / H.GATE_REL).read_text()
    p = subprocess.run(["bash", str(WRAPPER)], capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert p.returncode != 0 and "REFUSED" in p.stderr
    assert (ROOT / H.GATE_REL).read_text() == before
    assert not (ROOT / H.OUT_REL).exists()
    assert sorted(x.name for x in WRAPPER.parent.iterdir()) == ["01_wrapper.sh"]

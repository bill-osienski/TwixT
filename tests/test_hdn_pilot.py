"""Deeper-network Stage L (card docs/superpowers/2026-12-03-hard-deeper-stage-l-card.md, revision 0): the model-free
build's tests. Fake data and tiny random networks only: no checkpoint, label, corpus or real split is read, and the
gate stays closed in the repository (the gate-open run uses a temporary tree)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shutil
import subprocess

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from scripts.GPU.alphazero import hdn_pilot as L
from scripts.GPU.alphazero import hdn_timing as T
from scripts.GPU.alphazero import htb_mix as MX
from scripts.GPU.alphazero import htb_onpolicy as H
from scripts.GPU.alphazero import htb_pilot as P
from scripts.GPU.alphazero.network import AlphaZeroNetwork
from tests import test_htb_pilot as TP

ROOT = L.ROOT
WRAPPER = ROOT / "docs/superpowers/evidence/hard-deeper-pilot-run/01_wrapper.sh"
HID = 16


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


# ─────────────────────────────────────────────── gate, card, constants ───────────────────────────────────────────────

def test_the_gate_is_closed_and_every_entry_refuses_writing_nothing(capsys):
    assert L.gate_open() is False
    assert (ROOT / L.GATE_REL).read_text().splitlines()[-1] == "HDN_PILOT_AUTHORIZED = False"
    with pytest.raises(L.Refused, match="closed"):
        L.run()
    for argv in (["run"], ["fit", "--arm", "C6"], ["fit", "--arm", "C9"]):
        assert L.main(argv) == L.EXIT["REFUSED"], argv
    assert not (ROOT / L.EV_REL).exists()


def test_the_real_dropped_key_record_and_split_are_committed_verified_and_not_rewritten():
    """Entries 114-115: the 11 keys are committed with their plies and sources, reproduce H-MX's hash, and the split
    is frozen once from them. Both writers refuse in the repository. (Checks the files exist BEFORE calling either
    writer, so this test can never freeze the real split.)"""
    for rel in (L.DROPPED_REL, L.SPLIT_REL, L.PINS_REL):
        assert (ROOT / rel).exists(), rel
    src = L.dropped_keys_source(ROOT)
    assert len(src["keys"]) == L.TB_DROPPED == 11
    assert src["dropped_sha256"] == "b7e9553b734edaa05a2bf846982f0c40e0f4d354204d49d551349106c3ca9676"
    rec = json.loads((ROOT / L.DROPPED_REL).read_text())
    assert all(1 <= r["ply"] <= 3 and set(r["sources"]) <= {"E1", "E2", "E3"} and r["sources"] for r in rec["keys"])
    assert rec["verified"]["pool"] == L.POOL
    assert json.loads((ROOT / L.PINS_REL).read_text()) == {L.SPLIT_REL: _sha(ROOT / L.SPLIT_REL)}
    sp = json.loads((ROOT / L.SPLIT_REL).read_text())
    assert sp["pool"]["pool"] == L.POOL and sp["pool"]["dropped_keys_sha256"] == src["dropped_sha256"]
    assert sp["dropped_source"]["sha256"] == _sha(ROOT / L.DROPPED_REL)
    assert sp["training"]["n_rows"] == L.N_TRAIN and sp["validation"]["n_rows"] >= L.N_VAL_MIN
    for argv in (["record-dropped-keys"], ["freeze"]):
        assert L.main(argv) == L.EXIT["REFUSED"], argv


def test_the_card_is_revision_0_and_its_numbers_are_as_written():
    assert _sha(ROOT / L.CARD_REL) == L.CARD_SHA256
    assert (L.UPDATES, L.ROWS_PER_BATCH, L.N_TRAIN, L.N_VAL_MIN) == (2_000, 32, 64_000, 8_000)
    assert L.UPDATES * L.ROWS_PER_BATCH == L.N_TRAIN
    assert (L.TB_ROWS, L.TB_DROPPED, L.N_MX, L.POOL) == (240_000, 11, 120_000, 119_989)
    assert L.TB_ROWS - L.TB_DROPPED - L.N_MX == L.POOL
    assert (L.BASE_BLOCKS, L.DEPTH, L.HIDDEN, L.STATS_BATCHES, L.PROBE_ROWS) == (6, 9, 128, 64, 32)
    assert (L.L1_GAMMA, L.L3_FRAC, L.L3_MSE) == (0.01, 0.01, 1.05)
    assert (L.BOOT_N, L.BOOT_TAG, L.BOOT_PCT) == (10_000, "hard-deeper/20261202/pilot-bootstrap", 2.5)
    r = L.RECIPE
    assert (r.epochs, r.rows_per_batch, r.learning_rate, r.value_weight, r.l2_weight, r.clip_norm) == (1, 32, 1e-4, 1.0, 1e-4, 1.0)
    assert MX.RECIPE == P.Recipe() and (r.rows_per_batch, r.learning_rate, r.l2_weight) == (MX.RECIPE.rows_per_batch,
                                                                                           MX.RECIPE.learning_rate,
                                                                                           MX.RECIPE.l2_weight)
    assert P.ADAM_DEFAULTS == {"betas": [0.9, 0.999], "eps": 1e-8, "bias_correction": False}
    assert (L.START_MLX, L.START_SHA256, L.START_DIGEST) == (T.DEPLOYED_MLX, T.DEPLOYED_MLX_SHA256, T.DEPLOYED_STATE_DIGEST)
    assert L.START_SHA256.startswith("5dafde11") and L.MX_TAG == MX.FIT_TAG
    assert L.added_prefixes() == ("encoder.blocks.6.", "encoder.blocks.7.", "encoder.blocks.8.")


# ───────────────────────────────── tiny networks: C6 (1 block) and C9 (1 + 1 added) ─────────────────────────────────

def _copy(net, nb):
    other = AlphaZeroNetwork(hidden=HID, n_blocks=nb)
    other.update(net.parameters())
    mx.eval(other.parameters())
    other.eval()
    return other


def _in_ch(net):
    return net.encoder.conv1.weight.shape[-1]


def _batches(ex, rpb, n):
    def gen():
        for i in range(n):
            recs = []
            for e in ex[i * rpb:(i + 1) * rpb]:
                recs += [e["record"], e["mirror"]]
            yield P._batch(recs)[:4]
    return gen


def _c9(base, ex, rpb=4, n=2):
    net = L.network_from(L.deepen_identity(L.flat(base), 1, 2, HID), 2, _in_ch(base), HID)
    L.set_added_stats(net, _batches(ex, rpb, n), 1, 2)
    return net


@pytest.fixture(scope="module")
def ex():
    return TP._examples()


def test_added_blocks_start_at_the_seeded_identity():
    a, b = L.added_block_params(6, HID), L.added_block_params(6, HID)
    c = L.added_block_params(7, HID)
    s = (1 / (HID * 9)) ** 0.5
    for n in a:
        assert np.array_equal(np.array(a[n]), np.array(b[n])), n
    w = np.array(a["encoder.blocks.6.conv1.weight"])
    assert w.shape == (HID, 3, 3, HID) and np.abs(w).max() <= s and np.abs(w).max() > 0.9 * s
    assert not np.array_equal(w, np.array(a["encoder.blocks.6.conv2.weight"]))
    assert not np.array_equal(w, np.array(c["encoder.blocks.7.conv1.weight"]))
    for part, want in (("conv1.bias", 0), ("conv2.bias", 0), ("bn1.weight", 1), ("bn1.bias", 0), ("bn2.weight", 0),
                       ("bn2.bias", 0)):
        assert np.all(np.array(a[f"encoder.blocks.6.{part}"]) == want), part
    with pytest.raises(ValueError, match="not 0..5"):
        L.deepen_identity(L.flat(TP.tiny_net()), 6, 9, HID)


def test_L0_C9_equals_C6_bitwise_at_the_start_and_the_check_sees_a_difference(ex):
    base = TP.tiny_net()
    c9 = _c9(base, ex)
    got = L.l0_check(base, c9, ex[:20])
    assert got == {"rows": 20, "rows_differing": 0, "held": True}
    p = L.flat(c9)
    p["encoder.blocks.1.bn2.bias"] = p["encoder.blocks.1.bn2.bias"] + 0.5
    bad = L.network_from(p, 2, _in_ch(base), HID)
    assert L.l0_check(base, bad, ex[:20])["held"] is False


def test_the_added_running_statistics_are_the_population_moments_of_the_blocks_input(ex):
    import mlx.nn as nn

    base = TP.tiny_net()
    c9 = _c9(base, ex, rpb=4, n=2)
    blk = c9.encoder.blocks[1]
    c1s, c2s = [], []
    for boards, rows, cols, mask in _batches(ex, 4, 2)():
        x = L.block_input(c9, boards, rows, cols, mask, 1)
        c1 = blk.conv1(x)
        c1s.append(np.array(c1, dtype=np.float64).reshape(-1, HID))
        c2s.append(np.array(blk.conv2(nn.relu(blk.bn1(c1))), dtype=np.float64).reshape(-1, HID))
    for which, arr in (("bn1", np.concatenate(c1s)), ("bn2", np.concatenate(c2s))):
        bn = getattr(blk, which)
        np.testing.assert_allclose(np.array(bn.running_mean), arr.mean(axis=0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(np.array(bn.running_var), arr.var(axis=0), rtol=1e-4, atol=1e-6)


# ─────────────────────────── the L2 rule: C6 is the recipe; C9 passes the first-update check ───────────────────────────

def test_C6_with_the_L2_mask_is_the_existing_recipe_bitwise(ex):
    """The user's build condition: C6 matches the existing recipe with the proposed L2 mask enabled."""
    e16 = ex[:16]
    recipe = P.Recipe(epochs=2, rows_per_batch=4, learning_rate=1e-2)
    ref = TP.tiny_net()
    a, b = TP.twin(ref), TP.twin(ref)
    keys = [e["key"] for e in e16]
    ra = H.fit(a, ref, e16, recipe)
    rb = L.fit_pilot(b, e16, [H.epoch_order(keys, k) for k in range(2)], recipe, exempt=())
    assert P._digest(a) == P._digest(b) == rb["student_digest"]
    assert [x["loss"] for x in ra["log"]] == [x["loss"] for x in rb["log"]]
    c6_names = [k for k, _ in tree_flatten(ref.trainable_parameters())]
    assert rb["l2"]["names"] == len(c6_names) and rb["l2"]["names_sha256"] == P._jsha(c6_names)
    assert rb["l0d"] is None


def test_the_mask_is_not_vacuous_excluding_a_shared_block_changes_the_fit(ex):
    e16, recipe, ref = ex[:16], P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2), TP.tiny_net()
    a, b = TP.twin(ref), TP.twin(ref)
    keys = [e["key"] for e in e16]
    H.fit(a, ref, e16, recipe)
    with pytest.raises(L.Void, match="L0-D"):            # a trained block's convolutions get data gradients at once
        L.fit_pilot(b, e16, [H.epoch_order(keys, 0)], recipe, exempt=("encoder.blocks.0.",))


def test_C9_passes_the_first_update_check_and_its_L2_names_are_C6s(ex):
    """The user's build condition: C9 passes L0-D (card §4.3) with the added block exempt from L2."""
    base = TP.tiny_net()
    c9 = _c9(base, ex)
    e16 = ex[:16]
    before = L.flat(c9)
    rec = L.fit_pilot(c9, e16, [list(range(16))], P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2),
                      exempt=("encoder.blocks.1.",), probe=e16[:4])
    assert rec["l0d"]["held"] is True and rec["l0d"]["moved_other_than_bn2"] == []
    assert rec["l0d"]["bn2_tensors_moved"] >= 1                 # the branch starts to open at update 1
    c6_names = [k for k, _ in tree_flatten(base.trainable_parameters())]
    assert rec["l2"]["names_sha256"] == P._jsha(c6_names) and rec["l2"]["exempt_names"] == 8
    after = L.flat(c9)
    assert not np.array_equal(np.array(before["encoder.blocks.1.conv1.weight"]),
                              np.array(after["encoder.blocks.1.conv1.weight"]))   # later updates: data reaches it
    first = rec["log"][0]
    assert set(first["added"]) == {"1", "shared"} and "branch_norm_over_input" in first["added"]["1"]
    assert first["added"]["1"]["data_grad_norm"]["conv1.weight"] == 0.0          # exactly zero at the identity
    assert 0 < first["clip_scale"] <= 1


def test_the_recipes_uniform_L2_would_fail_the_first_update_check(ex):
    """Why L0-D exists: under htb_onpolicy.fit (L2 on every parameter) one update moves the added convolutions,
    though their data gradient is exactly zero at the identity."""
    base = TP.tiny_net()
    c9 = _c9(base, ex)
    ref, a = _copy(c9, 2), _copy(c9, 2)
    e4 = ex[:4]
    w0 = np.array(L.flat(a)["encoder.blocks.1.conv1.weight"])
    H.fit(a, ref, e4, P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2))
    assert not np.array_equal(w0, np.array(L.flat(a)["encoder.blocks.1.conv1.weight"]))
    b = _copy(c9, 2)
    rec = L.fit_pilot(b, e4, [list(range(4))], P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2),
                      exempt=("encoder.blocks.1.",))
    assert rec["l0d"]["held"] and np.array_equal(w0, np.array(L.flat(b)["encoder.blocks.1.conv1.weight"]))


def test_the_L2_gradient_is_zero_on_every_added_tensor_and_2_lambda_p_on_the_shared_ones(ex):
    import mlx.nn as nn

    c9 = _c9(TP.tiny_net(), ex)
    pre = ("encoder.blocks.1.",)
    names = [k for k, _ in tree_flatten(c9.trainable_parameters())]
    keep = frozenset(k for k in names if not k.startswith(pre))

    def l2(model):
        return 1e-4 * sum(mx.sum(p ** 2) for k, p in tree_flatten(model.trainable_parameters()) if k in keep)
    _, g = nn.value_and_grad(c9, l2)(c9)
    g, p = dict(tree_flatten(g)), dict(tree_flatten(c9.trainable_parameters()))
    for k in names:
        want = np.zeros_like(np.array(p[k])) if k.startswith(pre) else 2e-4 * np.array(p[k])
        np.testing.assert_allclose(np.array(g[k]), want, rtol=1e-6, atol=0), k


@pytest.mark.parametrize("part", L.FEATURE_PARTS)
def test_L0_D_flags_any_single_added_tensor_other_than_gamma2_beta2(part):
    names = [f"encoder.blocks.6.{p}" for p in L.FEATURE_PARTS + L.BN2]
    before = {n: np.zeros(3) for n in names}
    assert L.l0d_moved(before, dict(before), names)["held"]
    opened = {**before, "encoder.blocks.6.bn2.weight": np.ones(3), "encoder.blocks.6.bn2.bias": np.ones(3)}
    assert L.l0d_moved(before, opened, names) == {"held": True, "moved_other_than_bn2": [], "bn2_tensors_moved": 2}
    moved = {**opened, f"encoder.blocks.6.{part}": np.array([0.0, 1e-30, 0.0])}
    got = L.l0d_moved(before, moved, names)
    assert got["held"] is False and got["moved_other_than_bn2"] == [f"encoder.blocks.6.{part}"]


def test_fit_refuses_bad_orders_and_reports_nonfinite_as_void(ex):
    net = TP.tiny_net()
    with pytest.raises(L.Void, match="permutation"):
        L.fit_pilot(net, ex[:8], [[0, 1, 2, 3, 4, 5, 6, 6]], P.Recipe(epochs=1, rows_per_batch=4))
    with pytest.raises(L.Void, match="divide"):
        L.fit_pilot(net, ex[:6], [list(range(6))], P.Recipe(epochs=1, rows_per_batch=4))
    with pytest.raises(L.Void, match="no parameter"):
        L.fit_pilot(net, ex[:8], [list(range(8))], P.Recipe(epochs=1, rows_per_batch=4), exempt=("encoder.blocks.9.",))


# ─────────────────────────────────────── ablations (L2, L1-F, single blocks) ───────────────────────────────────────

def test_ablation_makes_the_added_block_the_identity_and_reset_restores_only_its_features(ex):
    base = TP.tiny_net()
    c9 = _c9(base, ex)
    init = L.flat(c9)
    L.fit_pilot(c9, ex[:16], [list(range(16))], P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2),
                exempt=("encoder.blocks.1.",))
    p9 = L.flat(c9)
    abl = L.network_from(L.ablate(p9, [1]), 2, _in_ch(base), HID)
    six = L.network_from({k: v for k, v in p9.items() if not k.startswith("encoder.blocks.1.")}, 1, _in_ch(base), HID)
    assert L.l0_check(six, abl, ex[16:28])["held"]                  # trained C9 minus its added block, bitwise
    r = L.reset_features(p9, init, [1])
    for k in r:
        if k.startswith("encoder.blocks.1.") and k.split("encoder.blocks.1.")[1] in L.FEATURE_PARTS:
            assert np.array_equal(np.array(r[k]), np.array(init[k])), k
        else:
            assert np.array_equal(np.array(r[k]), np.array(p9[k])), k
    assert not np.array_equal(np.array(p9["encoder.blocks.1.bn2.weight"]), np.array(init["encoder.blocks.1.bn2.weight"]))


# ───────────────────────────────── the pool and the game split, on fake metadata ─────────────────────────────────

def _fake_meta(n_games=60, per=8):
    rows = []
    for g in range(n_games):
        for j in range(per):
            rows.append((f"game{g:03d}", 1 + 3 * j, hashlib.sha256(f"k{g}-{j}".encode()).hexdigest()))
    return rows


def test_the_pool_reconstruction_matches_htb_mix_s_own_selection_on_fake_keys():
    """Fake keys through H-MX's own `mix_selection` (no exclusion builder: the E1 set is the fake dropped keys)."""
    meta = _fake_meta()
    keys = [k for _, _, k in meta]
    dropped = set(keys[i] for i in (3, 77, 150, 151, 402))
    ex = H.Exclusions(e1=set(dropped), e2=set(), e3=set(), e4=set())
    op = [hashlib.sha256(f"op{i}".encode()).hexdigest() for i in range(10)]
    val = [hashlib.sha256(f"v{i}".encode()).hexdigest() for i in range(10)]
    sel = MX.mix_selection({"op_train": op, "op_val": val[:5], "tb_train": keys, "tb_val": val[5:]}, ex,
                           n_op=10, n_tb=200, tb_pool=len(keys) - 5)
    rec = sel["record"]
    got = L.reconstruct_pool(meta, dropped, order_sha256=rec["tb"]["order_sha256"],
                             dropped_sha256=rec["tb_dropped_keys_sha256"], n_rows=480, n_dropped=5, n_mx=200,
                             n_pool=275)
    used = {keys[i] for i in sel["tb_order"]}
    assert len(got["pool"]) == 275 and not (used | dropped) & {k for _, _, k in got["pool"]}
    assert {k for _, _, k in got["pool"]} | used | dropped == set(keys)
    assert [r for r in got["pool"]] == [r for r in meta if r[2] in {k for _, _, k in got["pool"]}]   # selection order
    kw = dict(order_sha256=rec["tb"]["order_sha256"], n_rows=480, n_dropped=5, n_mx=200, n_pool=275)
    wrong = (dropped - {keys[3]}) | {keys[4]}
    with pytest.raises(L.Refused, match="order hash|dropped-key hash"):
        L.reconstruct_pool(meta, wrong, dropped_sha256=rec["tb_dropped_keys_sha256"], **kw)
    with pytest.raises(L.Refused, match="outside"):
        L.reconstruct_pool(meta, (dropped - {keys[3]}) | {"not-a-key"}, **kw)
    with pytest.raises(L.Refused, match="dropped keys"):
        L.reconstruct_pool(meta, set(list(dropped)[:4]), **kw)
    with pytest.raises(L.Refused, match="dropped-key hash"):
        L.reconstruct_pool(meta, dropped, dropped_sha256="0" * 64, **kw)
    with pytest.raises(L.Refused, match="holds"):
        L.reconstruct_pool(meta[:-1], dropped, **kw)


def test_a_dropped_key_ranked_below_h_mx_s_cutoff_is_invisible_to_the_order_hash():
    """Why the approved reads cannot recover the keys (Post-closure entry 113): the order hash fixes only the excluded
    keys ranked inside H-MX's first n_mx + n_dropped; one ranked after the cutoff leaves it unchanged."""
    meta = _fake_meta()
    keys = [k for _, _, k in meta]
    order = L.mx_order(keys)
    inside, outside = keys[order[10]], keys[order[-1]]
    others = {keys[order[i]] for i in (20, 30, 40)}
    def oh(x):
        return P._jsha([keys[i] for i in order if keys[i] not in x][:200])
    assert oh(others | {inside, outside}) == oh(others | {inside, keys[order[-2]]})      # same hash, different sets
    assert oh(others | {inside, outside}) != oh(others | {keys[order[11]], outside})


def test_the_split_is_by_whole_game_and_follows_the_two_hash_orders():
    meta = _fake_meta(n_games=60, per=8)
    sp = L.split(meta, n_val_min=50, n_train=300)
    val, train = [tuple(r) for r in sp["validation"]["rows"]], [tuple(r) for r in sp["training"]["rows"]]
    vg = sp["validation"]["games"]
    assert vg == sorted({r[0] for r in meta}, key=lambda g: L._sha(f"hard-deeper/20261202/pilot-game|{g}"))[:len(vg)]
    assert sp["validation"]["n_rows"] == len(val) >= 50 and len(val) - 8 < 50       # whole games, the last crossing 50
    assert sorted(val) == sorted(r for r in meta if r[0] in set(vg))                 # every row of each chosen game
    assert not set(vg) & {r[0] for r in train} and len(train) == 300
    elig = sorted((r for r in meta if r[0] not in set(vg)), key=lambda r: L._sha(f"hard-deeper/20261202/pilot|{r[2]}"))
    assert train == elig[:300] and sp["training"]["eligible"] == len(elig)
    assert L.split(meta, n_val_min=50, n_train=300) == sp                            # deterministic
    with pytest.raises(L.Refused, match="fewer than"):
        L.split(meta, n_val_min=50, n_train=10_000)
    with pytest.raises(L.Refused, match="only"):
        L.split(meta[:20], n_val_min=50, n_train=1)


# The key recovery (entries 114-115) on a fake tree: real positions planted among fake keys. Each source also holds
# something the recovery must NOT read: a 4th G3 move and a length-4 prefix that are illegal (replaying them STOPs),
# and a length-2 prefix whose position is planted in the training rows but is not H-MX's.
OPEN = [[5, 5], [8, 9], [12, 12], [15, 3]]
G3 = [[3, 4], [20, 20], [10, 11], [99, 99]]
SMOKE = [[4, 6], [19, 17], [9, 14]]
D1, D3, D2 = [[6, 6]], [[6, 6], [7, 18], [11, 2]], [[13, 13], [14, 14]]
PK = dict(n_rows=480, n_dropped=5, n_mx=200, n_pool=275)
SK = dict(n_val_min=50, n_train=150)


def _key(moves):
    return P.state_key(H.replay(moves)[-1])


def _key_tree(tmp_path, monkeypatch, *, mx_extra=()):
    """A fake repository: selection, H-MX record (from htb_mix's own mix_selection), G3 games and Diagnostic O."""
    root = tmp_path / "repo"
    meta = _fake_meta()
    truth = {(0, 1): _key(OPEN[:1]), (8, 3): _key(OPEN[:3]), (16, 2): _key(G3[:2]), (24, 1): _key(D1),
             (32, 3): _key(D3)}
    decoys = {(40, 2): _key(D2), (48, 7): _key(G3[:1] + [[9, 9]])}     # not a dropped key / ply outside 1-3
    for (i, ply), k in {**truth, **decoys}.items():
        meta[i] = (meta[i][0], ply, k)
    raw = json.dumps({"rows": {"train": [{"game_id": g, "ply": p, "key": k} for g, p, k in meta], "val": []}}).encode()
    (root / L.SELECTION_REL).parent.mkdir(parents=True)
    (root / L.SELECTION_REL).write_bytes(raw)
    monkeypatch.setattr(L, "SELECTION_SHA256", hashlib.sha256(raw).hexdigest())
    keys = [k for _, _, k in meta]
    dropped = set(truth.values()) | {keys[i] for i in mx_extra}
    ex = H.Exclusions(e1=dropped, e2=set(), e3=set(), e4=set())
    op = [hashlib.sha256(f"op{i}".encode()).hexdigest() for i in range(10)]
    val = [hashlib.sha256(f"v{i}".encode()).hexdigest() for i in range(10)]
    sel = MX.mix_selection({"op_train": op, "op_val": val[:5], "tb_train": keys, "tb_val": val[5:]}, ex,
                           n_op=10, n_tb=200, tb_pool=len(keys) - len(dropped))
    (root / L.MX_RECORD_REL).parent.mkdir(parents=True)
    (root / L.MX_RECORD_REL).write_text(json.dumps({"selection": sel["record"]}))
    for d, moves in zip(H.G3_GAMES, (G3, SMOKE)):
        (root / d).mkdir(parents=True)
        (root / d / "g0.json").write_text(json.dumps({"moves": moves, "result": "never read"}))
    (root / H.DIAG_O).parent.mkdir(parents=True)
    (root / H.DIAG_O).write_text(json.dumps([{"prefix": x} for x in (D1, D3, D2, [[1, 1], [99, 99], [2, 2], [3, 3]])]))
    monkeypatch.setattr(H, "bench_openings", lambda: [OPEN])
    return root, truth, decoys


def test_record_dropped_keys_recovers_exactly_h_mx_s_keys_and_writes_them_once(tmp_path, monkeypatch):
    root, truth, decoys = _key_tree(tmp_path, monkeypatch)
    out = L.record_dropped_keys(root, pool_kw=PK)
    got = {r["key"]: r for r in out["keys"]}
    assert set(got) == set(truth.values()) and not set(got) & set(decoys.values())
    assert {got[k]["ply"] for k in got} == {1, 2, 3}
    assert got[truth[(0, 1)]]["sources"] == ["E1"] and got[truth[(16, 2)]]["sources"] == ["E2"]
    assert got[truth[(24, 1)]]["sources"] == ["E3"] and got[truth[(8, 3)]]["sources"] == ["E1"]
    assert out["dropped_keys_sha256"] == P._jsha(sorted(truth.values())) == out["verified"]["tb_dropped_keys_sha256"]
    assert out["reads"] == {"E1_openings": 1, "E2_game_files": 2, "E3_prefixes_len_1_or_3": 2, "candidates_plies_1_3": 59}   # 60 at ply 1, one decoy moved to 7
    assert json.loads((root / L.DROPPED_REL).read_text()) == out
    with pytest.raises(L.Refused, match="already exists"):
        L.record_dropped_keys(root, pool_kw=PK)


def test_record_dropped_keys_refuses_and_writes_nothing_unless_h_mx_s_hashes_reproduce(tmp_path, monkeypatch):
    root, _, _ = _key_tree(tmp_path, monkeypatch, mx_extra=(100,))          # H-MX also dropped a key we cannot see
    with pytest.raises(L.Refused, match="dropped keys|dropped-key hash"):
        L.record_dropped_keys(root, pool_kw={**PK, "n_dropped": 6, "n_pool": 274})
    with pytest.raises(L.Refused):
        L.record_dropped_keys(root, pool_kw=PK)
    assert not (root / L.DROPPED_REL).exists()


def test_record_dropped_keys_needs_h_mx_s_dropped_key_hash_not_only_its_order_hash(tmp_path, monkeypatch):
    """The order hash is blind to a dropped key ranked after H-MX's cutoff (entry 113), so the dropped-key hash is
    what makes the 11 exact: with the order hash intact and that hash different, nothing is written."""
    root, _, _ = _key_tree(tmp_path, monkeypatch)
    rec = json.loads((root / L.MX_RECORD_REL).read_text())
    rec["selection"]["tb_dropped_keys_sha256"] = "0" * 64
    (root / L.MX_RECORD_REL).write_text(json.dumps(rec))
    with pytest.raises(L.Refused, match="dropped-key hash"):
        L.record_dropped_keys(root, pool_kw=PK)
    assert not (root / L.DROPPED_REL).exists()


def test_dropped_keys_source_accepts_only_a_record_that_reproduces_h_mx_s_hash(tmp_path, monkeypatch):
    root, truth, _ = _key_tree(tmp_path, monkeypatch)
    with pytest.raises(L.Refused, match="missing"):
        L.dropped_keys_source(root)
    L.record_dropped_keys(root, pool_kw=PK)
    src = L.dropped_keys_source(root)
    assert set(src["keys"]) == set(truth.values()) and src["record"]["sha256"] == _sha(root / L.DROPPED_REL)
    good = (root / L.DROPPED_REL).read_text()
    rec = json.loads(good)
    rec["keys"], rec["n"] = rec["keys"][1:], 4
    rec["dropped_keys_sha256"] = P._jsha(sorted(r["key"] for r in rec["keys"]))
    (root / L.DROPPED_REL).write_text(json.dumps(rec))
    with pytest.raises(L.Refused, match="reproduce"):
        L.dropped_keys_source(root)
    rec = json.loads(good)
    rec["keys"][0]["key"] = "0" * 64
    (root / L.DROPPED_REL).write_text(json.dumps(rec))
    with pytest.raises(L.Refused, match="reproduce"):
        L.dropped_keys_source(root)
    rec = json.loads(good)
    rec["n"] = 4
    (root / L.DROPPED_REL).write_text(json.dumps(rec))
    with pytest.raises(L.Refused, match="not a dropped-key record"):
        L.dropped_keys_source(root)


def test_freeze_refuses_before_reading_or_writing_without_the_key_record(tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(L, "read_approved_metadata", lambda root: reads.append(root))
    with pytest.raises(L.Refused, match="missing"):
        L.freeze(tmp_path)
    assert reads == [] and not any(tmp_path.iterdir())


def test_freeze_writes_the_split_and_its_pin_once_from_the_recorded_keys(tmp_path, monkeypatch):
    root, truth, _ = _key_tree(tmp_path, monkeypatch)
    L.record_dropped_keys(root, pool_kw=PK)
    out = L.freeze(root, pool_kw=PK, split_kw=SK)
    sp = json.loads((root / L.SPLIT_REL).read_text())
    assert sp == json.loads(json.dumps(out)) and json.loads((root / L.PINS_REL).read_text()) == {
        L.SPLIT_REL: _sha(root / L.SPLIT_REL)}
    assert sp["pool"]["pool"] == 275 and sp["dropped_source"]["sha256"] == _sha(root / L.DROPPED_REL)
    pool_keys = {r[2] for r in sp["validation"]["rows"]} | {r[2] for r in sp["training"]["rows"]}
    assert not pool_keys & set(truth.values()) and sp["training"]["n_rows"] == 150
    reads = []
    monkeypatch.setattr(L, "read_approved_metadata", lambda r: reads.append(r))
    for rel in (L.SPLIT_REL, L.PINS_REL):
        with pytest.raises(L.Refused, match="already exists"):
            L.freeze(root, pool_kw=PK, split_kw=SK)
        (root / rel).unlink()
    assert reads == []


# ───────────────────────────────────────────── scores, bootstrap, verdict ─────────────────────────────────────────────

def test_row_scores_average_to_htb_pilot_score(ex):
    net = TP.tiny_net()
    rows, agg = L.score_rows(net, ex[:30]), P.score(net, ex[:30])
    assert rows["kl"].mean() == pytest.approx(agg["kl"], rel=1e-12)
    assert rows["top1"].mean() == pytest.approx(agg["top1"], rel=1e-12)
    assert rows["sq"].mean() == pytest.approx(agg["value_mse"], rel=1e-12)


def test_the_game_bootstrap_resamples_whole_games_with_the_cards_seed():
    idx = L.boot_indices(5, n=7)
    assert np.array_equal(idx, np.random.default_rng(int(hashlib.sha256(b"hard-deeper/20261202/pilot-bootstrap")
                                                        .hexdigest()[:16], 16)).integers(0, 5, size=(7, 5)))
    games = [f"g{i}" for i in range(40)]
    row_game = [g for g in games for _ in range(6)]
    flat_d = np.full(len(row_game), 0.3)
    b = L.game_bootstrap(flat_d, row_game, games, L.boot_indices(40, n=500))
    assert b["mean"] == pytest.approx(0.3) and b["lower"] == pytest.approx(0.3)
    rng = np.random.default_rng(1)
    effect = {g: rng.normal(0.05, 0.2) for g in games}
    d = np.array([effect[g] + rng.normal(0, 0.01) for g in row_game])
    by_game = L.game_bootstrap(d, row_game, games, L.boot_indices(40, n=2000))
    rows_as_games = [f"r{i}" for i in range(len(d))]
    by_row = L.game_bootstrap(d, rows_as_games, rows_as_games, L.boot_indices(len(d), n=2000))
    assert by_game["lower"] < by_row["lower"]                          # correlated rows: a wider interval
    gi = np.array([games.index(g) for g in row_game])
    sums, cnt = np.bincount(gi, weights=d), np.bincount(gi).astype(float)
    i2 = L.boot_indices(40, n=300)
    assert L.game_bootstrap(d, row_game, games, i2)["lower"] == pytest.approx(
        np.percentile(sums[i2].sum(1) / cnt[i2].sum(1), 2.5))


def _scores(n=120, kl6=1.0, kl9=0.97, abl=1.0, reset=0.99, mse6=0.1, mse9=0.1, noise=0.01, seed=0, swing=0.0):
    rng = np.random.default_rng(seed)
    def arm(kl, mse):
        return {"kl": kl + rng.normal(0, noise, n), "top1": rng.integers(0, 2, n).astype(float),
                "sq": np.full(n, mse)}
    c9 = arm(kl9, mse9)
    c9["kl"] = c9["kl"] + swing * np.array([1.0 if (i % 30) % 2 == 0 else -1.0 for i in range(n)])   # +/- by game
    return {"C6": arm(kl6, mse6), "C9": c9, "C9-ablated": arm(abl, mse9), "C9-reset": arm(reset, mse9),
            "C9-ablate-6": arm(abl, mse9), "S": arm(1.1, mse6)}


def _judge(gamma=(0.02, 0.02, 0.02), **kw):
    s = _scores(**kw)
    games = [f"g{i}" for i in range(30)]
    row_game = [games[i % 30] for i in range(120)]
    return L.verdict({str(6 + i): g for i, g in enumerate(gamma)}, s, row_game, games, L.boot_indices(30, n=400))


@pytest.mark.parametrize("kw, outcome", [
    ({}, "LEARNABLE"),
    ({"gamma": (0.02, 0.009, 0.02)}, "NO_OPENING"),
    ({"abl": 0.96}, "NO_CONTRIBUTION"),
    ({"kl9": 0.995}, "NO_DEPTH_GAIN"),                       # a gain of 0.5% < 1% of C6's KL
    ({"mse9": 0.106}, "NO_DEPTH_GAIN"),                      # value MSE 1.06 x C6's
    ({"kl9": 0.98, "swing": 0.5, "abl": 3.0}, "NO_DEPTH_GAIN"),   # mean gain 2%; game-level swing: lower bound <= 0
])
def test_the_verdict_names_the_first_failing_check(kw, outcome):
    v = _judge(**kw)
    assert v["outcome"] == outcome
    assert {"L1", "L2", "L3", "descriptive"} <= set(v)          # every check computed either way


def test_L1_F_and_single_block_ablations_are_descriptive_only():
    a, b = _judge(reset=0.90), _judge(reset=1.2)
    assert a["outcome"] == b["outcome"] == "LEARNABLE"
    assert a["descriptive"]["L1-F"]["mean"] < 0 < b["descriptive"]["L1-F"]["mean"]
    assert "C9-ablate-6" in a["descriptive"]


# ───────────────────────────────────────────── the wrapper ─────────────────────────────────────────────

def test_the_wrapper_pins_this_build_and_its_ceiling():
    w = WRAPPER.read_text()
    assert subprocess.run(["bash", "-n", str(WRAPPER)]).returncode == 0
    v = dict(re.findall(r"^([A-Z_0-9]+)=(\S+)$", w, re.M))
    assert v["GATE"] == L.GATE and v["PLAN_SHA256"] == L.CARD_SHA256 and v["DRIVER"] == "scripts.GPU.alphazero.hdn_pilot"
    assert int(v["TERM_S"]) + int(v["GRACE_S"]) == int(v["KILL_S"]) == 14400
    assert v["RUN_REL"] == L.EV_REL and v["GATE_REL"] == L.GATE_REL and v["START_MLX_SHA256"] == L.START_SHA256
    assert "MLX_ENABLE_TF32=0" in w and "idle_gate wait" in w and "background_compute check" in w
    assert "split.json" in v.get("BUILD_FILES", w) and "onnxruntime" not in w and "--node" not in w


def test_the_wrapper_refuses_outside_a_launch_tree():
    r = subprocess.run(["bash", str(WRAPPER)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "REFUSED" in r.stderr
    assert not (ROOT / L.EV_REL).exists() and not (WRAPPER.parent / "outer.json").exists()


# ───────────────────────── run() with the gate OPEN, in a temporary tree, with fakes only ─────────────────────────

def _labelled(n_games=8, every=3):
    """TP._examples' construction, keeping each row's game id (a fake H-TB pool)."""
    labelled, moves_by_game, meta = [], {}, []
    for i in range(n_games):
        moves = TP.random_game(40 + i, 36)
        gid = f"g{i}"
        moves_by_game[gid] = moves
        rows = [{"ply": k, "key": P.state_key(s)} for k, s in P.positions(moves) if k % every == 1]
        for r in P.label_game(gid, moves, rows, TP.FakeTeacher()):
            labelled.append({"game_id": gid, "ply": r["ply"], "key": r["key"], "value": r["value"],
                             "target576": TP._to576(r)})
            meta.append((gid, int(r["ply"]), r["key"]))
    exs = P.build_examples(labelled, moves_by_game)
    return meta, {e["key"]: e for e in exs}


class _FakeSeams(L.Seams):
    def __init__(self, base, by_key, cache, calls):
        self.base, self.by_key, self.cache, self.calls = base, by_key, cache, calls

    def load_start(self):
        self.calls.append("load_start")
        return _copy(self.base, 1), _in_ch(self.base)

    def examples(self, rows):
        self.calls.append(("examples", len(rows)))
        return [self.by_key[r[2]] for r in rows]


CFG = L.Config(recipe=P.Recipe(epochs=1, rows_per_batch=4, learning_rate=1e-2), updates=6, stats_batches=2,
               probe_rows=4, boot_n=200, base=1, depth=2, hidden=HID)


def _fake_tree(tmp_path, *, frozen=True, gate=True):
    root = tmp_path / "tree"
    (root / L.CARD_REL).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / L.CARD_REL, root / L.CARD_REL)
    (root / L.GATE_REL).parent.mkdir(parents=True)
    text = (ROOT / L.GATE_REL).read_text()
    (root / L.GATE_REL).write_text(text.replace("= False", "= True") if gate else text)
    meta, by_key = _labelled()
    if frozen:
        sp = L.split(meta, n_val_min=12, n_train=CFG.updates * CFG.recipe.rows_per_batch)
        raw = (json.dumps(sp, sort_keys=True) + "\n").encode()
        (root / L.BUILD_REL).mkdir(parents=True)
        (root / L.SPLIT_REL).write_bytes(raw)
        (root / L.PINS_REL).write_text(json.dumps({L.SPLIT_REL: hashlib.sha256(raw).hexdigest()}))
    calls = []
    seams = _FakeSeams(TP.tiny_net(5), by_key, tmp_path / "cache", calls)
    return root, seams, calls


def _spawn(seams):
    def spawn(arm, root):
        L.fit_arm(arm, root, seams, CFG)
        return 0
    return spawn


def test_run_with_the_gate_open_fits_both_arms_and_judges(tmp_path):
    root, seams, calls = _fake_tree(tmp_path)
    assert L.run(root, seams, CFG, spawn=_spawn(seams)) == L.EXIT["COMPLETED"]
    ev = root / L.EV_REL
    rec = json.loads((ev / "record.json").read_text())
    assert rec["status"] == "COMPLETED" and rec["outcome"] in {"LEARNABLE", "NO_OPENING", "NO_CONTRIBUTION",
                                                               "NO_DEPTH_GAIN"}
    assert rec["L0"]["held"] and rec["L0-D"]["held"] and rec["card_sha256"] == L.CARD_SHA256
    assert rec["fits"]["C6"]["start_digest"] == rec["fits"]["C9"]["start_digest"]
    assert rec["fits"]["C6"]["fit"]["l2"]["names_sha256"] == rec["fits"]["C9"]["fit"]["l2"]["names_sha256"]
    assert rec["fits"]["C9"]["fit"]["l2"]["exempt"] == ["encoder.blocks.1."] and rec["fits"]["C6"]["fit"]["l2"]["exempt"] == []
    assert set(rec["scores_mean"]) == {"S", "C6", "C9", "C9-ablated", "C9-reset", "C9-ablate-1"}
    assert rec["verdict"]["L2"]["resamples"] == 200
    for a in ("C6", "C9"):
        f = json.loads((ev / f"fit_{a}.json").read_text())
        assert f["weights_sha256"] == _sha(seams.cache / f"{a}.safetensors") and f["fit"]["updates"] == 6
    assert (seams.cache / "C9-init.safetensors").is_file() and not (ev / "record.json.open").exists()
    sp = json.loads((root / L.SPLIT_REL).read_text())
    assert ("examples", sp["training"]["n_rows"]) in calls and ("examples", sp["validation"]["n_rows"]) in calls
    rows = json.loads((ev / "rows.json").read_text())
    assert rows["row_game"] == [r[0] for r in sp["validation"]["rows"]]


def test_run_is_void_with_a_record_when_a_fit_process_fails(tmp_path):
    root, seams, _ = _fake_tree(tmp_path)
    def spawn(arm, r):
        if arm == "C9":
            return 3
        L.fit_arm(arm, r, seams, CFG)
        return 0
    assert L.run(root, seams, CFG, spawn=spawn) == L.EXIT["VOID"]
    rec = json.loads((root / L.EV_REL / "record.json").read_text())
    assert rec["status"] == "VOID" and rec["void"]["step"] == "fit C9"


@pytest.mark.parametrize("kw, match", [({"frozen": False}, "not frozen"), ({"gate": False}, "closed")])
def test_run_refuses_and_writes_nothing_when_a_binding_fails(tmp_path, kw, match):
    root, seams, calls = _fake_tree(tmp_path, **kw)
    with pytest.raises(L.Refused, match=match):
        L.run(root, seams, CFG, spawn=_spawn(seams))
    assert not (root / L.EV_REL).exists() and calls == [] and not seams.cache.exists()


def test_run_is_void_at_L0_when_C9_does_not_start_as_C6(tmp_path, monkeypatch):
    real = L.added_block_params
    def off(block, hidden, ns=L.NS):
        p = real(block, hidden, ns)
        p[f"encoder.blocks.{block}.bn2.bias"] = p[f"encoder.blocks.{block}.bn2.bias"] + 0.25
        return p
    monkeypatch.setattr(L, "added_block_params", off)
    root, seams, _ = _fake_tree(tmp_path)
    assert L.run(root, seams, CFG, spawn=_spawn(seams)) == L.EXIT["VOID"]
    rec = json.loads((root / L.EV_REL / "record.json").read_text())
    assert rec["void"]["step"] == "L0" and not (root / L.EV_REL / "fit_C9.json").exists()


def test_a_fit_process_refuses_outside_an_open_run(tmp_path):
    root, seams, calls = _fake_tree(tmp_path)
    with pytest.raises(L.Refused, match="inside an open run"):
        L.fit_arm("C9", root, seams, CFG)
    assert calls == []

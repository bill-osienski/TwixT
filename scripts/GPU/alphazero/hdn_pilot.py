"""Deeper-network Stage L (card docs/superpowers/2026-12-03-hard-deeper-stage-l-card.md, revision 0): the matched
six- vs nine-block trial fit. Model-free build; nothing runs on import, and importing it loads no MLX or model.

    python -m scripts.GPU.alphazero.hdn_pilot record-dropped-keys   # once: the 11 E1-E3 keys -> dropped_keys.json
    python -m scripts.GPU.alphazero.hdn_pilot freeze          # once: the pool and the game split -> split.json, pins.json
    MLX_ENABLE_TF32=0 python -m scripts.GPU.alphazero.hdn_pilot run          # HDN_PILOT_AUTHORIZED only
    MLX_ENABLE_TF32=0 python -m scripts.GPU.alphazero.hdn_pilot fit --arm C6|C9   # spawned by `run`; same gate

THE 11 DROPPED KEYS. `freeze` needs the 11 E1-E3 keys H-MX dropped from the H-TB pool. H-MX's record kept only
their hash (`selection.tb_dropped_keys_sha256`), and the build's first reads could not recover them (ledger,
Post-closure entry 113). Under the user's key-source approval (entry 114) `record-dropped-keys` recovers them from
the approved reads only (no `htb_onpolicy.build_exclusions`), verifies them against both H-MX hashes and the
119,989-row pool, and commits them, with each key's ply and source, to
docs/superpowers/evidence/hard-deeper-pilot-build/dropped_keys.json. That file is where to look for them; `freeze`
reads it (entry 115).

The card, as built here:
  arms     C6 = the original checkpoint (deployed Hard's MLX state 5dafde11..., read-only); C9 = the same state plus
           blocks 6-8 at the identity (§2): conv weights MLX-default U(-s, s), s = sqrt(1/(128*9)), seeded by
           sha256("hard-deeper/20261202/init|<block>") (split into conv1, conv2); conv biases 0; BN1 gamma 1 beta 0;
           BN2 gamma = beta = 0; the added running statistics from the first 64 training batches, then frozen.
  rows     the 119,989 unused H-TB rows (§3.1), split by source game (§3.2): validation = whole games in
           "hard-deeper/20261202/pilot-game|<game_id>" order to >= 8,000 rows; training = the first 64,000 rows of
           the other games in "hard-deeper/20261202/pilot|<key>" order, one pass.
  fit      htb_onpolicy.fit's loop (H-MX's recipe: lr 1e-4, Adam defaults with bias correction off, clip 1.0, value
           weight 1.0, 32 rows x 2 orientations), 2,000 updates, with ONE change (§4.2): the 1e-4 L2 term sums over
           the parameters C6 has; the added blocks' parameters carry none. With no blocks added (C6) the loop is
           htb_onpolicy.fit bitwise (tested).
  checks   L0 (VOID): C9 = C6 bitwise before update 1. L0-D (VOID): after update 1 every added parameter except
           bn2.weight / bn2.bias is bitwise unchanged, and the L2 names are C6's. L1 (every added block mean |gamma2|
           >= 0.01), L2 (ablation raises held-out KL, game-bootstrap lower bound > 0), L3 (KL gain >= 1% of C6's,
           lower bound > 0, value MSE <= 1.05 x C6's), each a STOP. L1-F and single-block ablations descriptive.
  bootstrap  10,000 resamples of the validation games (all rows of each drawn game), row-weighted paired means, one
           shared index set seeded by the first 8 bytes of sha256("hard-deeper/20261202/pilot-bootstrap"); the lower
           bound is the 2.5th percentile (numpy's default linear interpolation).
Refusals write nothing (exit 4); a failure after the record opens is VOID (exit 3); a judged run exits 0. No retry.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import hdn_timing as T
from . import htb_pilot as P

ROOT = pathlib.Path(__file__).resolve().parents[3]
CARD_REL = "docs/superpowers/2026-12-03-hard-deeper-stage-l-card.md"
CARD_SHA256 = "98172cefdb2ce6158784d41cb34bf13ed6c078e31f9ec2ae4fe1904c6eb1d83e"
GATE_REL = "scripts/GPU/alphazero/hdn_pilot_authorization.py"
GATE = "HDN_PILOT_AUTHORIZED"
NS = "hard-deeper/20261202"
BUILD_REL = "docs/superpowers/evidence/hard-deeper-pilot-build"
SPLIT_REL = f"{BUILD_REL}/split.json"
PINS_REL = f"{BUILD_REL}/pins.json"
DROPPED_REL = f"{BUILD_REL}/dropped_keys.json"
EV_REL = "docs/superpowers/evidence/hard-deeper-pilot"
CACHE = pathlib.Path.home() / "twixt-cache" / "hard-deeper" / "pilot"

# the start (card §2): deployed Hard's MLX state, exactly Stage T's pins
START_MLX = T.DEPLOYED_MLX
START_SHA256 = T.DEPLOYED_MLX_SHA256
START_DIGEST = T.DEPLOYED_STATE_DIGEST
BASE_BLOCKS, HIDDEN = 6, 128
DEPTH = 9                                       # Stage T: DEPTH_9 at B = 136 (entry 112, #281)

# the rows (card §3)
SELECTION_REL = "docs/superpowers/evidence/htb-label/selection.json"
SELECTION_SHA256 = "161babe33e7cb32371a0d830ece02077e81051f08d66399e1623d3d1fe32ed3d"
MX_RECORD_REL = "docs/superpowers/evidence/htb-mix-fit/record.json"
MX_TAG = "htb-mix-fit/1"                        # htb_mix.FIT_TAG: its H-TB order is "<tag>|tb|<key>"
TB_ROWS, TB_DROPPED, N_MX, POOL = 240_000, 11, 120_000, 119_989
N_VAL_MIN, N_TRAIN = 8_000, 64_000

# the fit and the checks (card §4-§5)
UPDATES, ROWS_PER_BATCH = 2_000, 32
RECIPE = P.Recipe(epochs=1)                     # H-MX's recipe (lr 1e-4, value 1.0, L2 1e-4, clip 1.0, 32 rows), one pass
STATS_BATCHES = 64
LOG_EVERY = P.STEP_LOG_EVERY                    # 25
PROBE_ROWS = 32
L1_GAMMA, L3_FRAC, L3_MSE = 0.01, 0.01, 1.05
BOOT_N, BOOT_TAG, BOOT_PCT = 10_000, f"{NS}/pilot-bootstrap", 2.5
BN2 = ("bn2.weight", "bn2.bias")
FEATURE_PARTS = ("conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "bn1.weight", "bn1.bias")

EXIT = {"COMPLETED": 0, "CRASHED": 1, "USAGE": 2, "VOID": 3, "REFUSED": 4}


class Refused(Exception):
    pass


class Void(Exception):
    def __init__(self, step: str, detail: str):
        super().__init__(f"{step}: {detail}")
        self.step, self.detail = step, detail


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _seed(s: str) -> int:
    return int(_sha(s)[:16], 16)


def gate_open(root: pathlib.Path = ROOT) -> bool:
    """Open only if the gate line reads exactly `HDN_PILOT_AUTHORIZED = True` (read as text, never imported)."""
    return f"{GATE} = True" in (pathlib.Path(root) / GATE_REL).read_text().splitlines()


def added_prefixes(base: int = BASE_BLOCKS, depth: int = DEPTH) -> Tuple[str, ...]:
    return tuple(f"encoder.blocks.{k}." for k in range(base, depth))


# ─────────────────────────────────────── the pool and the game split (§3) ───────────────────────────────────────

def mx_order(keys: Sequence[str]) -> List[int]:
    """H-MX's H-TB order (`htb_mix.mix_selection`): row indices sorted by sha256("htb-mix-fit/1|tb|<key>")."""
    return sorted(range(len(keys)), key=lambda i: _sha(f"{MX_TAG}|tb|{keys[i]}"))


def reconstruct_pool(train: Sequence[Tuple[str, int, str]], dropped: Iterable[str], *, order_sha256: str,
                     dropped_sha256: Optional[str] = None, n_rows: int = TB_ROWS, n_dropped: int = TB_DROPPED,
                     n_mx: int = N_MX, n_pool: int = POOL) -> Dict[str, Any]:
    """Card §3.1, pure. `train` is the H-TB selection's training rows (game_id, ply, key) in selection order; `dropped`
    the E1-E3 keys. H-MX used the first n_mx of the non-dropped rows in its order; the pool is the rest. Refuses unless
    every count is the card's, the dropped keys are training keys, and H-MX's recorded order hash (and, when given, its
    dropped-key hash) reproduce."""
    keys = [k for _, _, k in train]
    if len(train) != n_rows or len(set(keys)) != n_rows:
        raise Refused(f"the H-TB training metadata holds {len(train)} rows / {len(set(keys))} keys, not {n_rows}")
    dropped = set(dropped)
    if len(dropped) != n_dropped or not dropped <= set(keys):
        raise Refused(f"{len(dropped)} dropped keys, {len(dropped - set(keys))} outside the training rows; the card's "
                      f"is {n_dropped}, all inside")
    if dropped_sha256 is not None and P._jsha(sorted(dropped)) != dropped_sha256:
        raise Refused("the dropped keys do not reproduce H-MX's recorded dropped-key hash (tb_dropped_keys_sha256)")
    order = [i for i in mx_order(keys) if keys[i] not in dropped]
    used, rest = order[:n_mx], order[n_mx:]
    if P._jsha([keys[i] for i in used]) != order_sha256:
        raise Refused("H-MX's recorded H-TB order hash does not reproduce from these dropped keys")
    if len(rest) != n_pool:
        raise Refused(f"the pool holds {len(rest)} rows, not {n_pool}")
    pool = [train[i] for i in sorted(rest)]                   # selection order
    return {"pool": pool, "record": {"rows": len(train), "dropped": len(dropped), "mx_used": len(used),
                                     "pool": len(pool), "mx_order_sha256": order_sha256,
                                     "dropped_keys_sha256": P._jsha(sorted(dropped)),
                                     "pool_keys_sha256": P._jsha([k for _, _, k in pool])}}


def split(pool: Sequence[Tuple[str, int, str]], *, n_val_min: int = N_VAL_MIN, n_train: int = N_TRAIN,
          ns: str = NS) -> Dict[str, Any]:
    """Card §3.2, pure. Validation: whole games in sha256("<ns>/pilot-game|<game_id>") order until at least n_val_min
    rows (every pool row of each chosen game; rows listed game by game, then by ply). Training: the pool rows of every
    other game in sha256("<ns>/pilot|<key>") order, the first n_train. No game has a row on both sides."""
    by_game: Dict[str, List[Tuple[str, int, str]]] = {}
    for r in pool:
        by_game.setdefault(r[0], []).append(r)
    games = sorted(by_game, key=lambda g: _sha(f"{ns}/pilot-game|{g}"))
    val_games, val_rows = [], []
    for g in games:
        if len(val_rows) >= n_val_min:
            break
        val_games.append(g)
        val_rows += sorted(by_game[g], key=lambda r: r[1])
    if len(val_rows) < n_val_min:
        raise Refused(f"the pool holds only {len(val_rows)} rows for validation")
    vg = set(val_games)
    eligible = sorted((r for r in pool if r[0] not in vg), key=lambda r: _sha(f"{ns}/pilot|{r[2]}"))
    if len(eligible) < n_train:
        raise Refused(f"{len(eligible)} training-eligible rows, fewer than {n_train}")
    train = eligible[:n_train]
    if vg & {r[0] for r in train}:
        raise Refused("a game has rows on both sides")                       # by construction; asserted anyway
    return {"kind": "hard-deeper-pilot-split/1", "card_sha256": CARD_SHA256, "namespace": ns,
            "validation": {"games": val_games, "rows": [list(r) for r in val_rows], "n_games": len(val_games),
                           "n_rows": len(val_rows)},
            "training": {"rows": [list(r) for r in train], "n_rows": len(train), "eligible": len(eligible),
                         "n_games": len({r[0] for r in train})}}


def recover_dropped_keys(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """Entry 114's recovery, under the user's key-source approval; reads nothing else. Candidates: the H-TB training
    keys at plies 1-3. Sources, keyed after plies 1-3: E1 = the benchmark's openings from their generator (no file);
    E2 = G3's committed games, the field `moves`, its first 3 entries only; E3 = Diagnostic O's `prefix` entries of
    length 1 or 3 (longer prefixes are skipped by length, never replayed). Returns the hits with their ply and
    sources; `record_dropped_keys` verifies them."""
    from . import htb_onpolicy as H

    def after(moves):                       # callers pass at most 3 moves: the read itself is the cut
        states = H.replay(moves)
        return {P.state_key(states[i]) for i in range(1, len(states))}

    train = read_approved_metadata(root)["train"]
    cand = {k: p for _, p, k in train if 1 <= p <= 3}
    src: Dict[str, set] = {"E1": set(), "E2": set(), "E3": set()}
    for moves in H.bench_openings():
        src["E1"] |= after(moves[:3])
    g3 = H._game_files(root, H.G3_GAMES)
    for f in g3:
        src["E2"] |= after(json.loads(f.read_text())["moves"][:3])
    prefixes = [e["prefix"] for e in json.loads((root / H.DIAG_O).read_text()) if len(e["prefix"]) in (1, 3)]
    for pre in prefixes:
        src["E3"].add(P.state_key(H.replay(pre)[-1]))
    hits = sorted(k for k in cand if any(k in v for v in src.values()))
    return {"keys": [{"key": k, "ply": cand[k], "sources": [n for n in ("E1", "E2", "E3") if k in src[n]]}
                     for k in hits],
            "sources": {"E1_openings": len(H.bench_openings()), "E2_game_files": len(g3),
                        "E3_prefixes_len_1_or_3": len(prefixes), "candidates_plies_1_3": len(cand)}}


def record_dropped_keys(root: pathlib.Path = ROOT, *, pool_kw: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    """Recover the keys, accept them only if they reproduce H-MX's dropped-key hash and order hash and leave the
    card's pool (`reconstruct_pool`), then write dropped_keys.json create-only. Refuses before any read if it exists."""
    if (root / DROPPED_REL).exists():
        raise Refused(f"{DROPPED_REL} already exists: the keys are recorded once")
    meta = read_approved_metadata(root)
    got = recover_dropped_keys(root)
    keys = [r["key"] for r in got["keys"]]
    pool = reconstruct_pool(meta["train"], keys, order_sha256=meta["order_sha256"],
                            dropped_sha256=meta["dropped_sha256"], **dict(pool_kw or {}))
    out = {"kind": "hard-deeper-pilot-dropped-keys/1",
           "what": "The H-TB training keys H-MX dropped as E1-E3 (htb_mix.mix_selection). H-MX recorded only their "
                   "hash; recovered and verified under ledger Post-closure entries 114-115. sources: E1 = benchmark "
                   "openings (generator), E2 = G3 games, E3 = Diagnostic O positions; ply = the training row's ply.",
           "keys": got["keys"], "n": len(keys), "dropped_keys_sha256": P._jsha(sorted(keys)),
           "verified": {"mx_record": MX_RECORD_REL, "tb_dropped_keys_sha256": meta["dropped_sha256"],
                        "tb_order_sha256": meta["order_sha256"], "pool": pool["record"]["pool"],
                        "pool_keys_sha256": pool["record"]["pool_keys_sha256"]},
           "reads": got["sources"]}
    (root / BUILD_REL).mkdir(parents=True, exist_ok=True)
    with open(root / DROPPED_REL, "x") as fh:
        fh.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out


def dropped_keys_source(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """The E1-E3 keys to drop: the committed dropped_keys.json, accepted only if its keys hash to its own recorded
    hash and to H-MX's `selection.tb_dropped_keys_sha256`. Refuses if the file is missing."""
    path = root / DROPPED_REL
    if not path.exists():
        raise Refused(f"{DROPPED_REL} is missing: run `record-dropped-keys` first")
    raw = path.read_bytes()
    rec = json.loads(raw)
    keys = [r["key"] for r in rec["keys"]]
    want = json.loads((root / MX_RECORD_REL).read_text())["selection"]["tb_dropped_keys_sha256"]
    if rec.get("kind") != "hard-deeper-pilot-dropped-keys/1" or len(set(keys)) != len(keys) or rec["n"] != len(keys):
        raise Refused(f"{DROPPED_REL} is not a dropped-key record")
    if P._jsha(sorted(keys)) != rec["dropped_keys_sha256"] or rec["dropped_keys_sha256"] != want:
        raise Refused(f"{DROPPED_REL}'s keys do not reproduce H-MX's tb_dropped_keys_sha256")
    return {"keys": keys, "dropped_sha256": want,
            "record": {"file": DROPPED_REL, "sha256": hashlib.sha256(raw).hexdigest(), "n": len(keys)}}


def read_approved_metadata(root: pathlib.Path = ROOT) -> Dict[str, Any]:
    """The approved metadata reads, and nothing else: the selection's TRAINING rows (game_id, ply, key) from the pinned
    file (its validation arm is parsed with the file and never accessed) and H-MX's `selection.tb.order_sha256` and
    `selection.tb_dropped_keys_sha256`."""
    raw = (root / SELECTION_REL).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SELECTION_SHA256:
        raise Refused(f"{SELECTION_REL} is not the pinned selection")
    train = [(r["game_id"], int(r["ply"]), r["key"]) for r in json.loads(raw)["rows"]["train"]]
    sel = json.loads((root / MX_RECORD_REL).read_text())["selection"]
    return {"train": train, "order_sha256": sel["tb"]["order_sha256"], "dropped_sha256": sel["tb_dropped_keys_sha256"]}


def freeze(root: pathlib.Path = ROOT, *, pool_kw: Optional[Mapping[str, int]] = None,
           split_kw: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    """Card §3: the pool, then the split, written create-only with its pin. Refuses before any read if the split or
    its pin exists, or if the dropped-key record is missing or does not verify."""
    for rel in (SPLIT_REL, PINS_REL):
        if (root / rel).exists():
            raise Refused(f"{rel} already exists: the split is frozen once")
    src = dropped_keys_source(root)
    meta = read_approved_metadata(root)
    pool = reconstruct_pool(meta["train"], src["keys"], order_sha256=meta["order_sha256"],
                            dropped_sha256=meta["dropped_sha256"], **dict(pool_kw or {}))
    out = {**split(pool["pool"], **dict(split_kw or {})), "pool": pool["record"], "dropped_source": src["record"]}
    raw = (json.dumps(out, sort_keys=True) + "\n").encode()
    (root / BUILD_REL).mkdir(parents=True, exist_ok=True)
    with open(root / SPLIT_REL, "xb") as fh:
        fh.write(raw)
    with open(root / PINS_REL, "x") as fh:
        fh.write(json.dumps({SPLIT_REL: hashlib.sha256(raw).hexdigest()}, sort_keys=True) + "\n")
    return out


# ─────────────────────────────────────────────── the networks (§2) ───────────────────────────────────────────────

def added_block_params(block: int, hidden: int, ns: str = NS) -> Dict[str, Any]:
    """Card §2: one added block's parameters at the identity. Running statistics are placeholders (mean 0, var 1)
    until `set_added_stats`."""
    import mlx.core as mx

    k1, k2 = mx.random.split(mx.random.key(_seed(f"{ns}/init|{block}")))
    s = math.sqrt(1 / (hidden * 9))
    pre = f"encoder.blocks.{block}."
    z, o = mx.zeros((hidden,)), mx.ones((hidden,))
    return {pre + "conv1.weight": mx.random.uniform(-s, s, (hidden, 3, 3, hidden), key=k1), pre + "conv1.bias": z,
            pre + "bn1.weight": o, pre + "bn1.bias": z, pre + "bn1.running_mean": z, pre + "bn1.running_var": o,
            pre + "conv2.weight": mx.random.uniform(-s, s, (hidden, 3, 3, hidden), key=k2), pre + "conv2.bias": z,
            pre + "bn2.weight": z, pre + "bn2.bias": z, pre + "bn2.running_mean": z, pre + "bn2.running_var": o}


def network_from(params: Mapping[str, Any], n_blocks: int, in_channels: int, hidden: int):
    from .network import create_network
    net = create_network(hidden=hidden, n_blocks=n_blocks, in_channels=in_channels)
    net.load_weights(list(params.items()), strict=True)
    net.eval()
    return net


def flat(net) -> Dict[str, Any]:
    from mlx.utils import tree_flatten
    return dict(tree_flatten(net.parameters()))


def deepen_identity(params: Mapping[str, Any], base: int, depth: int, hidden: int) -> Dict[str, Any]:
    pre = "encoder.blocks."
    present = {int(n[len(pre):].split(".")[0]) for n in params if n.startswith(pre)}
    if present != set(range(base)):
        raise ValueError(f"deepen_identity: the parameters hold blocks {sorted(present)}, not 0..{base - 1}")
    out = dict(params)
    for k in range(base, depth):
        out.update(added_block_params(k, hidden))
    return out


def block_input(net, boards, rows, cols, mask, block: int):
    """The encoder's input to block `block`, through the network's own canonicalization."""
    import mlx.nn as nn
    from .network import canonicalize_batch

    b, _, _, _ = canonicalize_batch(boards, rows, cols, mask, P.BOARD)
    enc = net.encoder
    x = nn.relu(enc.bn1(enc.conv1(b)))
    for blk in enc.blocks[:block]:
        x = blk(x)
    return x


def _channel_moments(acc, x):
    a = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    acc[0] += a.shape[0]
    acc[1] += a.sum(axis=0)
    acc[2] += (a * a).sum(axis=0)


def set_added_stats(net, batches: Callable[[], Iterable[Tuple]], base: int, depth: int) -> Dict[str, Any]:
    """Card §2: each added block's BN1 then BN2 running statistics, the per-channel mean and population variance over
    every (tensor, row, column) of the given batches, computed on that block's input at the identity start (where every
    added block's input is block `base`'s input). Two passes: BN1's statistics are set before BN2's are measured."""
    import mlx.core as mx
    import mlx.nn as nn

    out = {}
    for which in ("bn1", "bn2"):
        accs = {k: [0, 0.0, 0.0] for k in range(base, depth)}
        for boards, rows, cols, mask in batches():
            x = block_input(net, boards, rows, cols, mask, base)
            for k in range(base, depth):
                blk = net.encoder.blocks[k]
                c = blk.conv1(x)
                if which == "bn2":
                    c = blk.conv2(nn.relu(blk.bn1(c)))
                mx.eval(c)
                _channel_moments(accs[k], c)
        for k, (n, s1, s2) in accs.items():
            mean = s1 / n
            var = np.maximum(s2 / n - mean * mean, 0.0)
            bn = getattr(net.encoder.blocks[k], which)
            bn.running_mean = mx.array(mean.astype(np.float32))
            bn.running_var = mx.array(var.astype(np.float32))
            out[f"{k}.{which}"] = {"n": n, "mean_abs_mean": float(np.mean(np.abs(mean))), "mean_var": float(np.mean(var))}
    mx.eval(net.parameters())
    return out


def ablate(params: Mapping[str, Any], blocks: Iterable[int]) -> Dict[str, Any]:
    """BN2 gamma = beta = 0 in each given block; everything else unchanged (card §5.3 L2; single-block ablations)."""
    out = dict(params)
    for k in blocks:
        for part in BN2:
            n = f"encoder.blocks.{k}.{part}"
            out[n] = out[n] * 0
    return out


def reset_features(params: Mapping[str, Any], init: Mapping[str, Any], blocks: Iterable[int]) -> Dict[str, Any]:
    """L1-F (card §4.3): each given block's conv1, conv2, their biases and BN1 back to their initial values; the trained
    gamma2 and beta2 kept."""
    out = dict(params)
    for k in blocks:
        for part in FEATURE_PARTS:
            n = f"encoder.blocks.{k}.{part}"
            out[n] = init[n]
    return out


# ─────────────────────────────────────────────── the fit (§4) ───────────────────────────────────────────────

def _np(x) -> np.ndarray:
    return np.array(x)


def l0d_moved(before: Mapping[str, np.ndarray], now: Mapping[str, np.ndarray], exempt_names: Sequence[str]
              ) -> Dict[str, Any]:
    """L0-D (card §4.3), pure: which exempt (added) parameters moved at update 1. Only bn2.weight and bn2.bias may."""
    moved = [k for k in exempt_names if not k.endswith(BN2) and not np.array_equal(before[k], now[k])]
    opened = [k for k in exempt_names if k.endswith(BN2) and not np.array_equal(before[k], now[k])]
    return {"held": not moved, "moved_other_than_bn2": moved, "bn2_tensors_moved": len(opened)}


def fit_pilot(student, examples, orders: Sequence[Sequence[int]], recipe: P.Recipe = RECIPE,
              exempt: Sequence[str] = (), probe: Optional[Sequence[Mapping[str, Any]]] = None,
              on_step: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """`htb_onpolicy.fit`'s loop, line for line, with two changes (card §4.1-§4.3):
      * the L2 term sums over the trainable parameters whose names do not start with an `exempt` prefix (the added
        blocks), in tree order; with no prefix it is the recipe's term bitwise;
      * the batches follow `orders` (one index list per pass) instead of re-deriving the epoch order, and the student
        need not equal a reference.
    With prefixes, L0-D is checked after update 1: every exempt parameter except bn2.weight / bn2.bias bitwise
    unchanged, else VOID. Every LOG_EVERY updates: the recipe's log plus the clip scale and, per added block, mean
    |gamma2| and |beta2|, conv norms and displacement, data-gradient norms (no L2 term, so the gradient IS the data
    gradient) and, with `probe`, the branch norm; the shared parameters' norm and displacement."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from .trainer import clip_grad_norm, compute_masked_log_probs

    P._require_eval(student, "the student")
    src = P._source(examples)
    n = len(src)
    if n < recipe.rows_per_batch or n % recipe.rows_per_batch:
        raise Void("fit", f"{n} rows do not divide into batches of {recipe.rows_per_batch}")
    if len(orders) != recipe.epochs or any(sorted(o) != list(range(n)) for o in orders):
        raise Void("fit", "the orders are not one permutation of the rows per pass")
    names = P.surface_names(student)
    exempt = tuple(exempt)
    l2_names = [k for k, _ in tree_flatten(student.trainable_parameters()) if not k.startswith(exempt or ("\0",))]
    exempt_names = [k for k in names if exempt and k.startswith(exempt)]
    if exempt and not exempt_names:
        raise Void("fit", f"no parameter starts with {exempt}")
    l2_set = frozenset(l2_names)
    before = P._snapshot(student)
    opt = optim.Adam(learning_rate=recipe.learning_rate)
    resolved = {"betas": [float(b) for b in opt.betas], "eps": float(opt.eps), "bias_correction": bool(opt.bias_correction)}
    if resolved != P.ADAM_DEFAULTS:
        raise Void("optimizer", f"MLX's Adam resolves to {resolved}, not {P.ADAM_DEFAULTS}")
    keys = src.keys
    if len(set(keys)) != n:
        raise Void("fit", "duplicate keys among the training rows")

    def loss_fn(model, boards, rows, cols, mask, target, tv):
        logits, values, _ = model.forward_padded(boards, rows, cols, mask, active_size=P.BOARD)
        policy = mx.mean(-mx.sum(target * compute_masked_log_probs(logits, mask), axis=1))
        value = mx.mean((values - tv) ** 2)
        l2 = sum(mx.sum(p ** 2) for k, p in tree_flatten(model.trainable_parameters()) if k in l2_set)
        return policy + recipe.value_weight * value + recipe.l2_weight * l2, policy, value

    blocks = sorted({int(k.split(".")[2]) for k in exempt_names})
    probe_batch = P._batch([e["record"] for e in probe]) if probe else None

    def added_log(grads_flat):
        cur = dict(tree_flatten(student.parameters()))
        out = {}
        for b in blocks:
            pre = f"encoder.blocks.{b}."
            d = {"gamma2_mean_abs": float(np.mean(np.abs(_np(cur[pre + "bn2.weight"])))),
                 "beta2_mean_abs": float(np.mean(np.abs(_np(cur[pre + "bn2.bias"]))))}
            for c in ("conv1.weight", "conv2.weight"):
                now, b0 = _np(cur[pre + c]), before[pre + c]
                d[c] = {"norm_over_init": float(np.linalg.norm(now) / np.linalg.norm(b0)),
                        "displacement_over_init": float(np.linalg.norm(now - b0) / np.linalg.norm(b0))}
            d["data_grad_norm"] = {p: float(np.linalg.norm(_np(grads_flat[pre + p]))) for p in FEATURE_PARTS + BN2}
            if probe_batch is not None:
                x = block_input(student, *probe_batch[:4], b)
                blk = student.encoder.blocks[b]
                br = blk.bn2(blk.conv2(nn.relu(blk.bn1(blk.conv1(x)))))
                mx.eval(br)
                d["branch_norm_over_input"] = float(np.linalg.norm(_np(br)) / max(np.linalg.norm(_np(x)), 1e-30))
            out[str(b)] = d
        shared_now = np.concatenate([_np(cur[k]).ravel() for k in l2_names])
        shared_0 = np.concatenate([before[k].ravel() for k in l2_names])
        out["shared"] = {"norm": float(np.linalg.norm(shared_now)),
                         "displacement": float(np.linalg.norm(shared_now - shared_0))}
        return out

    grad_fn = nn.value_and_grad(student, loss_fn)
    log, step, l0d = [], 0, None
    for epoch, order in enumerate(orders):
        for b in range(0, n, recipe.rows_per_batch):
            idx = list(order[b:b + recipe.rows_per_batch])
            recs, tv = [], []
            for e in src.take(idx):
                recs += [e["record"], e["mirror"]]
                tv += [e["value"]] * 2
            boards, rows, cols, mask, target = P._batch(recs)
            (loss, policy, value), grads = grad_fn(student, boards, rows, cols, mask, target,
                                                   mx.array(np.asarray(tv, dtype=np.float32)))
            raw = dict(tree_flatten(grads)) if step % LOG_EVERY == 0 and blocks else None
            grads, norm = clip_grad_norm(grads, recipe.clip_norm)
            opt.update(student, grads)
            mx.eval(student.parameters(), opt.state, loss, policy, value, norm)
            del recs, boards, rows, cols, mask, target, grads
            vals = (float(loss), float(policy), float(value), float(norm))
            if not all(np.isfinite(vals)):
                raise Void("fit", f"update {step}: non-finite loss or gradient norm {vals}")
            if step == 0 and exempt_names:
                now = {k: _np(v) for k, v in tree_flatten(student.parameters())}
                l0d = {**l0d_moved(before, now, exempt_names), "l2_names": len(l2_names)}
                moved = l0d["moved_other_than_bn2"]
                if moved:
                    raise Void("L0-D", f"after update 1, {len(moved)} added parameters other than gamma2/beta2 moved: "
                                       f"{moved[:4]}")
            if step % LOG_EVERY == 0:
                entry = {"update": step, "epoch": epoch, "loss": vals[0], "policy": vals[1], "value": vals[2],
                         "grad_norm": vals[3], "clip_scale": min(1.0, recipe.clip_norm / (vals[3] + 1e-8))}
                if blocks:
                    entry["added"] = added_log(raw)
                log.append(entry)
                if on_step is not None:
                    on_step(entry)
            step += 1
    P._require_eval(student, "the student after the fit")
    after = P._snapshot(student)
    stats = sorted(k for k in before if k.endswith(("running_mean", "running_var")))
    moved_stats = [k for k in stats if not np.array_equal(before[k], after[k])]
    if moved_stats:
        raise Void("batchnorm", f"running statistics changed: {moved_stats[:5]}")
    moved = [k for k in names if not np.array_equal(before[k], after[k])]
    groups = {g: any(k.startswith(g) for k in moved) for g in ("encoder.", "policy_head.", "value_head.")}
    if not all(groups.values()):
        raise Void("surface", f"a part of the network never moved: {groups}")
    return {"recipe": dataclasses.asdict(recipe), "optimizer": {"name": "Adam", **resolved}, "updates": step,
            "log": log, "l2": {"names": len(l2_names), "names_sha256": P._jsha(l2_names), "exempt": list(exempt),
                               "exempt_names": len(exempt_names)},
            "l0d": l0d, "surface_tensors": len(names), "surface_tensors_changed": len(moved),
            "running_statistics_unchanged": len(stats), "student_digest": P._digest(student)}


# ───────────────────────────────────────── scores, bootstrap, verdict (§5) ─────────────────────────────────────────

def score_rows(network, examples) -> Dict[str, np.ndarray]:
    """`htb_pilot.score`, row by row: each row's mirror-averaged KL(T || .), top-1 agreement and squared value error."""
    src = P._source(examples)
    kls, tops, sqs = [], [], []
    for i in range(0, len(src), P.SCORE_CHUNK):
        part = src.take(range(i, min(i + P.SCORE_CHUNK, len(src))))
        q, vq = P.mirror_averaged(network, part, chunk=P.SCORE_CHUNK)
        for e, qi, v in zip(part, q, vq):
            t = e["target"]
            pos = t > 0
            if np.any(qi[pos] <= 0):
                raise Void("score", "a mirror-averaged probability underflowed to zero where the target has mass")
            kls.append(float(np.sum(t[pos] * (np.log(t[pos]) - np.log(qi[pos])))))
            tops.append(P.top1(qi) == P.top1(t))
            sqs.append(float((float(v) - e["value"]) ** 2))
        del part, q
    out = {"kl": np.array(kls), "top1": np.array(tops, dtype=np.float64), "sq": np.array(sqs)}
    if not all(np.all(np.isfinite(v)) for v in out.values()):
        raise Void("score", "a non-finite row score")
    return out


def boot_indices(n_games: int, n: int = BOOT_N, tag: str = BOOT_TAG) -> np.ndarray:
    return np.random.default_rng(_seed(tag)).integers(0, n_games, size=(n, n_games))


def game_bootstrap(d: np.ndarray, row_game: Sequence[str], games: Sequence[str], idx: np.ndarray) -> Dict[str, float]:
    """Card §5.2: the row-weighted paired mean, and its 2.5th percentile over resamples of whole games."""
    g_index = {g: i for i, g in enumerate(games)}
    gi = np.array([g_index[g] for g in row_game])
    sums = np.bincount(gi, weights=d, minlength=len(games))
    counts = np.bincount(gi, minlength=len(games)).astype(np.float64)
    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {"mean": float(d.mean()), "lower": float(np.percentile(stats, BOOT_PCT)), "resamples": int(idx.shape[0])}


def verdict(gamma: Mapping[str, float], s: Mapping[str, Mapping[str, np.ndarray]], row_game: Sequence[str],
            games: Sequence[str], idx: np.ndarray) -> Dict[str, Any]:
    """Pure. L1-L3 as written (card §5.3), each computed; the first failing check names the outcome. `s` holds the
    row scores of C6, C9, C9-ablated, C9-reset (L1-F) and any single-block ablation "C9-ablate-<k>"."""
    kl6, kl9 = s["C6"]["kl"], s["C9"]["kl"]
    l1 = {"per_block_gamma2_mean_abs": dict(gamma), "threshold": L1_GAMMA,
          "held": all(v >= L1_GAMMA for v in gamma.values())}
    b2 = game_bootstrap(s["C9-ablated"]["kl"] - kl9, row_game, games, idx)
    l2 = {**b2, "held": b2["mean"] > 0 and b2["lower"] > 0}
    b3 = game_bootstrap(kl6 - kl9, row_game, games, idx)
    mse6, mse9 = float(s["C6"]["sq"].mean()), float(s["C9"]["sq"].mean())
    l3 = {**b3, "kl_c6": float(kl6.mean()), "kl_c9": float(kl9.mean()), "required_gain": L3_FRAC * float(kl6.mean()),
          "mse_c6": mse6, "mse_c9": mse9, "mse_ratio": mse9 / mse6 if mse6 else None,
          "held": b3["mean"] >= L3_FRAC * float(kl6.mean()) and b3["lower"] > 0 and mse9 <= L3_MSE * mse6}
    desc = {"L1-F": game_bootstrap(s["C9-reset"]["kl"] - kl9, row_game, games, idx)}
    for k in sorted(x for x in s if x.startswith("C9-ablate-")):
        desc[k] = game_bootstrap(s[k]["kl"] - kl9, row_game, games, idx)
    desc["top1"] = {a: float(v["top1"].mean()) for a, v in s.items()}
    outcome = next((name for name, c in (("NO_OPENING", l1), ("NO_CONTRIBUTION", l2), ("NO_DEPTH_GAIN", l3))
                    if not c["held"]), "LEARNABLE")
    return {"L1": l1, "L2": l2, "L3": l3, "descriptive": desc, "outcome": outcome}


# ─────────────────────────────────────────────── the run (§5, §10) ───────────────────────────────────────────────

@dataclasses.dataclass
class Config:
    """The card's numbers; tests pass smaller ones of the same shape."""
    recipe: P.Recipe = RECIPE
    updates: int = UPDATES
    stats_batches: int = STATS_BATCHES
    probe_rows: int = PROBE_ROWS
    boot_n: int = BOOT_N
    base: int = BASE_BLOCKS
    depth: int = DEPTH
    hidden: int = HIDDEN


class Seams:
    """What touches the real world: the start checkpoint, the labelled rows, the spawned fit, the cache. Tests replace
    each; the real ones are never called under the build approval."""

    def load_start(self):                                     # pragma: no cover - loads 5dafde11; launch only
        from .probe_eval import load_network_for_scoring
        if T.sha256_file(START_MLX) != START_SHA256:
            raise Void("start", "the start file is not 5dafde11...")
        net, in_ch, hidden, nb = load_network_for_scoring(str(START_MLX), verbose=False)
        P._require_eval(net, "the start")
        if (nb, hidden) != (BASE_BLOCKS, HIDDEN) or P._digest(net) != START_DIGEST:
            raise Void("start", f"blocks {nb}, hidden {hidden}, digest {P._digest(net)}")
        return net, in_ch

    def examples(self, rows: Sequence[Sequence[Any]]):       # pragma: no cover - reads labels; launch only
        """The given H-TB training rows, in order, from the pinned label shards (manifest ec28e768..., training arm
        only) and the C0 corpus's move lists, through htb_pilot's own loaders."""
        sel_rows = read_approved_metadata(ROOT)["train"]
        meta, target, value = P.load_label_compact(P.CACHE / "labels-train",
                                                   "ec28e768bb57ea25ad0426caada4446219fb02695919bd38226dae88eea89282")
        if [(m["game_id"], int(m["ply"]), m["key"]) for m in meta] != sel_rows:
            raise Void("labels", "the training labels are not the selection's rows, in order")
        at = {m["key"]: i for i, m in enumerate(meta)}
        idx = [at[r[2]] for r in rows]
        games = {g["id"]: g["moves"] for g in P.eligible_games(P.main_checkout(ROOT) / P.CORPUS, arms=("train",))}
        return P.ExampleStore([meta[i] for i in idx], target[idx], value[idx], games)

    def spawn(self, arm: str, root: pathlib.Path) -> int:    # pragma: no cover - a fresh process per arm
        ev = root / EV_REL
        with open(ev / f"fit_{arm}.log", "x") as fh:
            return subprocess.run([sys.executable, "-B", "-m", "scripts.GPU.alphazero.hdn_pilot", "fit", "--arm", arm],
                                  cwd=root, env={**os.environ, "MLX_ENABLE_TF32": "0", "PYTHONPATH": str(root)},
                                  stdout=fh, stderr=subprocess.STDOUT).returncode

    cache = CACHE


def _bindings(root: pathlib.Path, *, for_fit: bool = False) -> Dict[str, Any]:
    if not gate_open(root):
        raise Refused(f"{GATE} is closed")
    if T.sha256_file(root / CARD_REL) != CARD_SHA256:
        raise Refused(f"{CARD_REL} is not revision 0 ({CARD_SHA256[:8]})")
    if not (root / SPLIT_REL).is_file() or not (root / PINS_REL).is_file():
        raise Refused("the split is not frozen (Post-closure entry 113: the E1-E3 key source awaits approval)")
    pins = json.loads((root / PINS_REL).read_text())
    if T.sha256_file(root / SPLIT_REL) != pins.get(SPLIT_REL):
        raise Refused("split.json is not the pinned file")
    sp = json.loads((root / SPLIT_REL).read_text())
    if not for_fit and (root / EV_REL).exists():
        raise Refused(f"{EV_REL} exists (one-shot)")
    if for_fit and not (root / EV_REL / "record.json.open").exists():
        raise Refused("a fit runs only inside an open run")
    return {"split": sp, "pins": pins}


def _orders_and_rows(sp: Mapping[str, Any]):
    train = [tuple(r) for r in sp["training"]["rows"]]
    val = [tuple(r) for r in sp["validation"]["rows"]]
    return train, val


def fit_arm(arm: str, root: pathlib.Path, seams: Seams, cfg: Config = Config()) -> Dict[str, Any]:
    """One arm, in its own process (card §4.1). C9: the identity blocks, their statistics from the first
    `stats_batches` training batches, L0 against the start on every validation row and orientation (bitwise logits
    and values), then the fit with the added blocks exempt from L2 and L0-D. Saves create-only; writes fit_<arm>.json."""
    if arm not in ("C6", "C9"):
        raise Refused(f"unknown arm {arm}")
    b = _bindings(root, for_fit=True)
    ev = root / EV_REL
    train, val = _orders_and_rows(b["split"])
    start, in_ch = seams.load_start()
    start_digest = P._digest(start)
    rec: Dict[str, Any] = {"arm": arm, "start_digest": start_digest, "started": time.time()}
    tr = P._source(seams.examples(train))
    rpb = cfg.recipe.rows_per_batch
    if len(tr) != cfg.updates * rpb:
        raise Void("rows", f"{len(tr)} training rows for {cfg.updates} updates of {rpb}")
    exempt: Tuple[str, ...] = ()
    probe = None
    if arm == "C6":
        net = network_from(flat(start), cfg.base, in_ch, cfg.hidden)
    else:
        net = network_from(deepen_identity(flat(start), cfg.base, cfg.depth, cfg.hidden), cfg.depth, in_ch, cfg.hidden)

        def batches():
            for i in range(cfg.stats_batches):
                recs = []
                for e in tr.take(range(i * rpb, (i + 1) * rpb)):
                    recs += [e["record"], e["mirror"]]
                yield P._batch(recs)[:4]
        rec["added_stats"] = set_added_stats(net, batches, cfg.base, cfg.depth)
        va = P._source(seams.examples(val))
        rec["L0"] = l0_check(start, net, va)
        if not rec["L0"]["held"]:
            raise Void("L0", f"C9 differs from C6 before update 1 on {rec['L0']['rows_differing']} rows")
        exempt = added_prefixes(cfg.base, cfg.depth)
        init_path = seams.cache / "C9-init.safetensors"
        net.save_weights(str(_create_only(init_path)))
        rec["init_sha256"] = T.sha256_file(init_path)
        probe = list(va.take(range(cfg.probe_rows)))          # card §4.3: the first 32 validation rows, norms only
        del va
    rec["fit"] = fit_pilot(net, tr, [list(range(len(tr)))], cfg.recipe, exempt=exempt, probe=probe)
    if rec["fit"]["updates"] != cfg.updates:
        raise Void("fit", f"{rec['fit']['updates']} updates, not {cfg.updates}")
    if P._digest(start) != start_digest:
        raise Void("start", "the start network changed during the fit")
    out = seams.cache / f"{arm}.safetensors"
    net.save_weights(str(_create_only(out)))
    rec["weights_sha256"] = T.sha256_file(out)
    rec["ended"] = time.time()
    with open(ev / f"fit_{arm}.json", "x") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def _create_only(p: pathlib.Path) -> pathlib.Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        raise Void("cache", f"{p} exists")
    return p


def l0_check(c6, c9, examples) -> Dict[str, Any]:
    """L0 (card §5.3): raw policy logits and values of both orientations of every row, bitwise."""
    import mlx.core as mx

    src = P._source(examples)
    differ = 0
    for i in range(0, len(src), P.SCORE_CHUNK):
        part = src.take(range(i, min(i + P.SCORE_CHUNK, len(src))))
        for which in ("record", "mirror"):
            boards, rows, cols, mask, _ = P._batch([e[which] for e in part])
            a = c6.forward_padded(boards, rows, cols, mask, active_size=P.BOARD)
            b = c9.forward_padded(boards, rows, cols, mask, active_size=P.BOARD)
            mx.eval(a[0], a[1], b[0], b[1])
            la, lb, va, vb = (np.array(x) for x in (a[0], b[0], a[1], b[1]))
            differ += int(np.sum(np.any(la != lb, axis=1) | (va.reshape(len(part), -1) != vb.reshape(len(part), -1)).any(axis=1)))
    return {"rows": len(src), "rows_differing": differ, "held": differ == 0}


def run(root: pathlib.Path = ROOT, seams: Optional[Seams] = None, cfg: Config = Config(),
        spawn: Optional[Callable[[str, pathlib.Path], int]] = None) -> int:
    b = _bindings(root)                                           # refuses before anything is written
    seams = seams or Seams()
    if seams.cache.exists():
        raise Refused(f"{seams.cache} exists (one-shot)")
    spawn = spawn or seams.spawn
    ev = root / EV_REL
    ev.mkdir(parents=True)
    (ev / "record.json.open").write_text("")
    rec: Dict[str, Any] = {"schema": "hard-deeper-pilot-record/1", "written_by": "script", "status": "RUNNING",
                           "card_sha256": CARD_SHA256, "pins": b["pins"], "started": time.time()}
    try:
        for arm in ("C6", "C9"):
            rc = spawn(arm, root)
            if rc != 0 or not (ev / f"fit_{arm}.json").exists():
                raise Void(f"fit {arm}", f"the fit process exited {rc}; see fit_{arm}.log")
        fits = {a: json.loads((ev / f"fit_{a}.json").read_text()) for a in ("C6", "C9")}
        for a in ("C6", "C9"):
            if T.sha256_file(seams.cache / f"{a}.safetensors") != fits[a]["weights_sha256"]:
                raise Void("weights", f"{a}'s saved weights are not the fit's")
        if fits["C6"]["start_digest"] != fits["C9"]["start_digest"]:
            raise Void("start", "the arms did not start from the same state")
        rec["fits"] = {a: {k: v for k, v in f.items() if k != "fit"} | {"fit": {k: v for k, v in f["fit"].items()
                                                                              if k != "log"}} for a, f in fits.items()}
        start, in_ch = seams.load_start()
        _, val = _orders_and_rows(b["split"])
        va = seams.examples(val)
        row_game = [r[0] for r in val]
        games = list(b["split"]["validation"]["games"])
        added = list(range(cfg.base, cfg.depth))
        p6 = _load(seams.cache / "C6.safetensors")
        p9 = _load(seams.cache / "C9.safetensors")
        init = _load(seams.cache / "C9-init.safetensors")
        nets = {"S": (flat(start), cfg.base), "C6": (p6, cfg.base), "C9": (p9, cfg.depth),
                "C9-ablated": (ablate(p9, added), cfg.depth), "C9-reset": (reset_features(p9, init, added), cfg.depth)}
        for k in added:
            nets[f"C9-ablate-{k}"] = (ablate(p9, [k]), cfg.depth)
        scores = {a: score_rows(network_from(p, nb, in_ch, cfg.hidden), va) for a, (p, nb) in nets.items()}
        gamma = {str(k): float(np.mean(np.abs(np.array(p9[f"encoder.blocks.{k}.bn2.weight"])))) for k in added}
        idx = boot_indices(len(games), cfg.boot_n)
        rec["verdict"] = verdict(gamma, scores, row_game, games, idx)
        rec["L0"], rec["L0-D"] = fits["C9"]["L0"], fits["C9"]["fit"]["l0d"]
        rec["scores_mean"] = {a: {m: float(v.mean()) for m, v in sc.items()} for a, sc in scores.items()}
        with open(ev / "rows.json", "x") as fh:
            fh.write(json.dumps({"row_game": row_game, "scores": {a: {m: v.tolist() for m, v in sc.items()}
                                                                  for a, sc in scores.items()}}, sort_keys=True) + "\n")
        rec["status"], rec["outcome"] = "COMPLETED", rec["verdict"]["outcome"]
        code = EXIT["COMPLETED"]
    except Void as e:
        rec["status"], rec["void"] = "VOID", {"step": e.step, "detail": e.detail}
        code = EXIT["VOID"]
    rec["ended"] = time.time()
    with open(ev / "record.json", "x") as fh:
        fh.write(json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n")
    (ev / "record.json.open").unlink()
    return code


def _load(path: pathlib.Path) -> Dict[str, Any]:
    import mlx.core as mx
    return dict(mx.load(str(path)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="hdn_pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record-dropped-keys")
    sub.add_parser("freeze")
    sub.add_parser("run")
    f = sub.add_parser("fit")
    f.add_argument("--arm", required=True, choices=("C6", "C9"))
    a = ap.parse_args(argv)
    try:
        if a.cmd == "record-dropped-keys":
            record_dropped_keys()
            return 0
        if a.cmd == "freeze":
            freeze()
            return 0
        if a.cmd == "fit":                                     # pragma: no cover - the spawned arm process
            try:
                fit_arm(a.arm, ROOT, Seams())
                return 0
            except Void as e:
                print(f"VOID {e.step}: {e.detail}", file=sys.stderr)
                return EXIT["VOID"]
        return run()
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return EXIT["REFUSED"]


if __name__ == "__main__":
    sys.exit(main())

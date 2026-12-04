# Durable Training Replay Capture Implementation Plan

**Status, revised 2026-10-11:** DESIGN ONLY. Start with the small viability checkpoint below if implementation and its synthetic tests are subsequently authorized. The earlier ten-task draft is retained below as deferred reference; its commands, commits, searches, model tests and wiring sequence are not an approved execution plan.

## First checkpoint: preserve targets, reopen them, then review

The user wants a quick viability check before comprehensive guards. Spec §2A now controls this checkpoint. Do not build the trainer/parallel machinery to discover whether the basic capture representation works.

**Question:** can a CPU-only sidecar preserve the exact scripted native targets, history and model attribution through a write/read round trip? This qualifies capture mechanics only; no claim about target quality or playing strength follows.

**Scope:** one pure capture module and one focused test file. No changes to `train()`, `play_game`, workers, IPC, search, selection, gates or seeds. Native implementation is the proposed workflow, followed by review at this checkpoint. No installations, commits or pushes.

### A1. Freeze the small fixtures and expected results

- One hand-authored completed 24×24 history, replayed under the unchanged rules and 280-ply cap. Its decision snapshots are scripted, not obtained from MCTS or `play_game`.
- Include both mover colours, a zero count, inherited visits and one explicit selection-count adjustment. State the expected cumulative policy target independently as rational counts/total.
- One own-link crossing state fixture; no tactical outcome discovery or old held-out material.
- Synthetic model identities marked `fixture:` and small named-tensor arrays covering a parameter and BN buffers. No network construction, model file or MLX access.
- Explicit learner membership and transform metadata. No augmentation or cap resampling.

### A2. Implement only the pure representation

- Owned copies of the scripted state/count/selection observations, complete legal order and row identities.
- Minimal context containing actual fixture rules/settings, source identity, synthetic model/encoder identity, scheduled fixture id and byte limits.
- Canonical hashes and existing RNG-state observations; do not draw from an RNG.
- Preserve search counts independently of selection counts. Validate the specific adjustment instead of treating any non-null adjustment as permission for arbitrary differences.
- Keep root-before/root-after and child-before/child-after distinct. The fixture cannot qualify live MCTS budget equalities; report that limitation explicitly.

### A3. Write, reopen and compare

- Write into a new temporary capture directory; refuse an existing final target. Use the simple same-filesystem create-only publication primitive already proposed.
- Reopen through the pure rules reader; compare full legal order/count arrays, state/mover/outcome, model/context binding and learner membership with the fixed expected values.
- Require the single scheduled fixture and its required rows before emitting a completion marker. Failed validation leaves no marker.
- Limits: at most 32 decision rows, context at most 64 KiB, game envelope at most 1 MiB and all published files at most 2 MiB total. Check actual output bytes against these ceilings. Since inputs and fixture size are fixed, full streaming/hostile-input defenses are deferred.
- Record bytes and write/read elapsed time as prototype measurements, not real-game throughput estimates.

### A4. Run the focused acceptance check only after authorization

Use one focused test file for: exact round trip including zeros/inheritance; selection separation and adjustment; history/rules/attribution; source-copy and RNG non-interference; missing-row or wrong-identity rejection; existing-output refusal and failure without completion.

Budget: fixed fixtures, at most two invocations, at most 60 seconds wall time each. Do not run the broader regression suite, generate extra games, search fixtures or add a parameter grid. A confirmed implementation defect may be corrected within that checkpoint; a representation or budget failure stops for review.

### A5. Report the first result and stop

Report exact target/provenance round-trip results, output bytes, write/read time, any blocker and remaining unverified behavior. A pass means the representation is feasible on scripted inputs. It does not authorize generation/training or establish production readiness.

Next, if justified and separately authorized, propose a minimal serial wiring check. Add failure handling for the paths actually introduced then. Concurrent workers, shared budgets, full fault/corruption matrices, model snapshot export/loading, mutation suites and broad regression are deferred until a concrete supported path needs them.

**Authorization is unchanged:** this revision is documentation only. Existing prohibitions on models, engine queries, games, training, seed registration, gates, commits and pushes remain. All 30 gates remain closed; the independent-teacher NO_GO remains.

### Checkpoint implementation detail (revision 2, 2026-10-11, for review; nothing here is authorized)

The A1–A5 steps above are the authority; this subsection only makes them executable. Workflow is native, as you chose. There are **no commits**. The only command is the focused test run in step C4, at most twice, with a 60-second timeout each.

**Files:**
- Create `scripts/GPU/alphazero/training_replay_capture.py` (pure).
- Create `tests/test_training_replay_capture.py`.
- Nothing else changes.

#### C1. Fixtures (A1)

All of these were verified with `TwixtState` while this plan was being written; no game was generated.

- **History, 25 plies, completed.** Red builds a knight chain down columns 5/6 over rows 0–22 (12 pegs). Black plays far away in column 18 (rows 1–21, odd) and then at (2, 20). Red then wins with (23, 4). Both colours move, and the game ends in a win under the unchanged rules and the 280-ply cap.
- **Own-crossing state.** The moves (5,5), (10,10), (7,6), (10,12), (5,6), (12,10), (7,5) leave exactly one bridge, ((5,5),(7,6)). Red's link (5,6)–(7,5) is refused because it would cross red's own link.
- **Scripted snapshots per ply `i`, with move `m_i` and `alt_i` = the first legal move ≠ `m_i`:**

  | Field | Value |
  |---|---|
  | before | `{m_i: 1}` for `i ≥ 2` (inherited visits), else `{}` |
  | after | `{m_i: 3 + i % 3, alt_i: 1}` |
  | every other legal move | 0 |

- **The adjusted ply, `i = 10`.** Search counts are `after = {alt: 5, m: 3}`. The selection counts are identical except `m → max(after) + 1 = 6`. The adjustment is `{"kind": "closeout_tiebreak", "overrode_to": "endpoint", "target_move": m}`. The expected cumulative target, stated by hand, is `alt = 5/8`, `m = 3/8` and 0 elsewhere; the adjustment does **not** change it.
- **Attribution.** Red is `fixture:model-A`, the learner. Black is `fixture:model-B`. The learner player is red.
- **Membership.** Every red row is noted once as `identity`. There is no augmentation and no cap resampling.
- **Model identities.** These are `model_state_digest` values over small named numpy tensors: a weight, a bias, and `bn.running_mean`/`bn.running_var` buffers. There is no network, file or MLX.

#### C2. Module (A2–A3)

```python
"""Durable training replay capture -- FIRST VIABILITY CHECKPOINT (spec 2A).

Pure and CPU-only: no MLX, search, game, model, worker or trainer. Records scripted decision snapshots of one
fixed 24x24 history, publishes them create-only, reopens them through the rules engine and compares.
Not a production corpus reader or a training source.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import struct
import time
import uuid
from fractions import Fraction
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from .game.twixt_state import TwixtState

SCHEMA = "twixt-training-capture/1"
MODEL_DIGEST_VERSION = "named-tensors/1"
BOARD, CAP_PLIES = 24, 280
MAX_ROWS = 32
CONTEXT_MAX_BYTES = 64 << 10
ENVELOPE_MAX_BYTES = 1 << 20
TOTAL_MAX_BYTES = 2 << 20
ADJUSTMENT_KINDS = ("closeout_tiebreak",)


class CaptureError(RuntimeError):
    """The capture cannot be completed faithfully; no completion marker is written."""


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def state_digest(state) -> str:
    body = {"board_size": state.board_size, "active_size": state.active_size, "to_move": state.to_move,
            "ply": state.ply, "max_plies_limit": state.max_plies_limit,
            "pegs": sorted([r, c, col] for (r, c), col in state.pegs.items()),
            "bridges": sorted(sorted([list(a), list(b)]) for a, b in state.bridges)}
    return sha256_hex(canonical_bytes(body))


def model_state_digest(tensors: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    h.update(MODEL_DIGEST_VERSION.encode("utf-8") + b"\x00")
    for name in sorted(tensors):
        a = tensors[name]
        if not isinstance(a, np.ndarray) or a.dtype.fields is not None or a.dtype.kind not in "biuf":
            raise CaptureError(f"{name}: unsupported dtype")
        dt = a.dtype.newbyteorder("<") if a.dtype.itemsize > 1 else a.dtype
        data = np.ascontiguousarray(a, dtype=dt).tobytes(order="C")
        header = canonical_bytes({"name": name, "shape": list(a.shape), "dtype": dt.str})
        h.update(struct.pack("<Q", len(header)) + header + struct.pack("<Q", len(data)) + data)
    return h.hexdigest()


def encode_rng_state(rng) -> dict:
    version, internal, gauss_next = rng.getstate()              # observation: draws nothing
    return {"algorithm": "python-random", "python_version": platform.python_version(),
            "state_version": version, "internal_state": list(internal), "gauss_next": gauss_next}


def policy_target(row) -> List[Fraction]:
    total = sum(row["child_visits_after"])
    return [Fraction(v, total) for v in row["child_visits_after"]]


def _counts(mapping, legal, what) -> List[int]:
    extra = set(mapping) - set(legal)
    if extra:
        raise CaptureError(f"{what}: moves outside the legal set")
    out = [mapping.get(m, 0) for m in legal]
    if any(type(v) is not int or v < 0 for v in out):
        raise CaptureError(f"{what}: counts must be non-negative ints")
    return out


def _check_adjustment(after, sel, adj, legal) -> None:
    """The adjustment must EXPLAIN the change: only its target differs, raised to max(search) + 1 (the
    closeout tie-break's exact transformation, mcts.apply_closeout_selection_tiebreak)."""
    if adj is None:
        if sel != after:
            raise CaptureError("selection differs from search with no recorded adjustment")
        return
    if adj.get("kind") not in ADJUSTMENT_KINDS or adj.get("overrode_to") not in ("endpoint", "reducer"):
        raise CaptureError("adjustment: unsupported kind")
    if adj.get("target_move") not in legal:
        raise CaptureError("adjustment: target is not a legal move")
    expected = list(after)
    expected[legal.index(adj["target_move"])] = max(after) + 1
    if sel != expected:
        raise CaptureError("adjustment does not explain the selection counts")


def _reason(final) -> str:
    if final.winner() is not None:
        return "win"
    if final.ply >= CAP_PLIES:
        return "state_cap"
    if not final.legal_moves():
        return "board_full"
    raise CaptureError("the history is not a completed game")


class DecisionCapture:
    def __init__(self, *, context, context_sha256, game_id, game_rng):
        if game_id not in context["scheduled_game_ids"]:
            raise CaptureError(f"game {game_id} is not scheduled")
        g = context["games"][str(game_id)]
        self.context_sha256, self.game_id = context_sha256, game_id
        self.models_by_colour, self.learner_player = dict(g["models_by_colour"]), g["learner_player"]
        self.rng_at_entry = encode_rng_state(game_rng)
        self.rows: List[dict] = []
        self._open: Optional[dict] = None
        self._legal: List[tuple] = []
        self._refs: Dict[int, tuple] = {}
        self.envelope: Optional[dict] = None

    def _need(self) -> dict:
        if self._open is None:
            raise CaptureError("no decision is open")
        return self._open

    def begin_decision(self, *, state, child_visits_before, root_visits_before):
        if self._open is not None or self.envelope is not None:
            raise CaptureError("a decision is open, or the game is finished")
        if state.ply != len(self.rows) or len(self.rows) >= MAX_ROWS:
            raise CaptureError("row count does not match the ply, or exceeds the checkpoint bound")
        self._legal = [tuple(m) for m in state.legal_moves()]
        mover = state.to_move
        self._open = {"row_id": f"{self.game_id}:{state.ply}", "ply": state.ply, "to_move": mover,
                      "model_id": self.models_by_colour[mover],
                      "learner_side": self.learner_player is None or mover == self.learner_player,
                      "state_sha256": state_digest(state), "legal_moves": [list(m) for m in self._legal],
                      "child_visits_before": _counts(child_visits_before, self._legal, "before"),
                      "root_visits_before": int(root_visits_before)}

    def after_search(self, *, visit_counts, root_visits_after, root_value):
        row = self._need()
        if set(visit_counts) != set(self._legal):
            raise CaptureError("search counts do not cover exactly the legal set")
        after = _counts(visit_counts, self._legal, "after")
        if sum(after) == 0 or any(a < b for a, b in zip(after, row["child_visits_before"])):
            raise CaptureError("zero after-mass, or a child count decreased")
        rv = float(root_value)
        if not math.isfinite(rv):
            raise CaptureError("non-finite root value")
        row.update(child_visits_after=after, root_visits_after=int(root_visits_after), root_value=rv)

    def note_training_row(self, obj, transform="identity"):
        row = self._need()
        if transform != "identity" or not row["learner_side"] or id(obj) in self._refs:
            raise CaptureError("bad, repeated or opponent-side training-row reference")
        self._refs[id(obj)] = (obj, row["row_id"], transform)

    def before_selection(self, *, selection_counts, adjustment):
        row = self._need()
        if "child_visits_after" not in row or set(selection_counts) != set(self._legal):
            raise CaptureError("selection before search, or not over the legal set")
        sel = _counts(selection_counts, self._legal, "selection")
        adj = None if adjustment is None else json.loads(canonical_bytes(adjustment))
        _check_adjustment(row["child_visits_after"], sel, adj, row["legal_moves"])
        row.update(selection_counts=sel, selection_adjustment=adj)

    def after_selection(self, *, move):
        row = self._need()
        if "selection_counts" not in row or tuple(move) not in self._legal:
            raise CaptureError("selection not observed, or an illegal move")
        row["selected_move"] = [int(move[0]), int(move[1])]
        self.rows.append(row)
        self._open = None

    def finish(self, *, move_history, start_player, final_state, kept_positions) -> dict:
        if self._open is not None or self.envelope is not None:
            raise CaptureError("finish: a decision is open or the game was already finished")
        winner, reason = final_state.winner(), _reason(final_state)
        if len(move_history) != len(self.rows) or final_state.ply != len(self.rows):
            raise CaptureError("finish: rows, moves and final ply disagree")
        for row in self.rows:
            row["z"] = 0 if winner is None else (1 if row["to_move"] == winner else -1)
        members = []
        for obj in kept_positions:
            ref = self._refs.get(id(obj))
            if ref is None or ref[0] is not obj:
                raise CaptureError("a retained training row has no captured source")
            members.append({"source_row_id": ref[1], "transform": ref[2]})
        self.envelope = {"schema": SCHEMA, "context_sha256": self.context_sha256, "game_id": self.game_id,
                         "start_player": start_player, "models_by_colour": self.models_by_colour,
                         "learner_player": self.learner_player, "rng_at_entry": self.rng_at_entry,
                         "move_history": [[int(m[0]), int(m[1])] for m in move_history], "rows": self.rows,
                         "outcome": {"winner": winner, "reason": reason, "final_ply": final_state.ply,
                                     "final_state_sha256": state_digest(final_state)},
                         "buffer_membership": members}
        return self.envelope


def _no_constants(name):
    raise CaptureError(f"non-finite constant {name}")


def validate_envelope(data: bytes, context, context_sha256: str) -> dict:
    if len(data) > ENVELOPE_MAX_BYTES or sha256_hex(canonical_bytes(context)) != context_sha256:
        raise CaptureError("envelope too large, or context hash mismatch")
    env = json.loads(data.decode("utf-8"), parse_constant=_no_constants)
    if env.get("schema") != SCHEMA or env.get("context_sha256") != context_sha256:
        raise CaptureError("envelope schema or context binding is wrong")
    gid = env.get("game_id")
    if gid not in context["scheduled_game_ids"]:
        raise CaptureError("unscheduled game")
    g = context["games"][str(gid)]
    for key in ("start_player", "learner_player", "models_by_colour"):
        if env.get(key) != g[key]:
            raise CaptureError(f"{key} differs from the context")
    if set(env["models_by_colour"].values()) - set(context["models"]):
        raise CaptureError("a model not bound in the context")
    hist, rows = [tuple(m) for m in env["move_history"]], env["rows"]
    if not 0 < len(rows) <= MAX_ROWS or len(rows) != len(hist):
        raise CaptureError("rows are missing or extra")
    s = TwixtState(active_size=BOARD, to_move=env["start_player"], max_plies_limit=CAP_PLIES)
    for i, (row, mv) in enumerate(zip(rows, hist)):
        legal = [list(m) for m in s.legal_moves()]
        if row.get("row_id") != f"{gid}:{i}" or row.get("ply") != i or row.get("legal_moves") != legal:
            raise CaptureError(f"row {i}: identity, ply or legal order differs from the replay")
        for k in ("child_visits_before", "child_visits_after", "selection_counts"):
            v = row.get(k)
            if not isinstance(v, list) or len(v) != len(legal) or any(type(x) is not int or x < 0 for x in v):
                raise CaptureError(f"row {i}: {k} is not {len(legal)} non-negative ints")
        if any(a < b for a, b in zip(row["child_visits_after"], row["child_visits_before"])) \
                or sum(row["child_visits_after"]) == 0:
            raise CaptureError(f"row {i}: a decreasing count or zero after-mass")
        for k in ("root_visits_before", "root_visits_after"):
            if type(row.get(k)) is not int or row[k] < 0:
                raise CaptureError(f"row {i}: {k} is not a non-negative int")
        if type(row.get("root_value")) is not float or not math.isfinite(row["root_value"]):
            raise CaptureError(f"row {i}: root value")
        if row.get("state_sha256") != state_digest(s) or row.get("to_move") != s.to_move:
            raise CaptureError(f"row {i}: state or mover differs from the replay")
        if row.get("model_id") != g["models_by_colour"][s.to_move] or row.get("learner_side") is not (
                g["learner_player"] is None or s.to_move == g["learner_player"]):
            raise CaptureError(f"row {i}: model attribution or learner side differs")
        _check_adjustment(row["child_visits_after"], row["selection_counts"], row.get("selection_adjustment"), legal)
        if row.get("selected_move") != list(mv) or list(mv) not in legal:
            raise CaptureError(f"row {i}: selected move is not the played, legal move")
        s = s.apply_move(mv)
    out, winner = env["outcome"], s.winner()
    if out != {"winner": winner, "reason": _reason(s), "final_ply": s.ply, "final_state_sha256": state_digest(s)}:
        raise CaptureError("outcome differs from the replay")
    for r in rows:
        if type(r.get("z")) is not int or r["z"] != (0 if winner is None else (1 if r["to_move"] == winner else -1)):
            raise CaptureError(f"row {r['row_id']}: z differs from the completed game")
    by_id, seen = {r["row_id"]: r for r in rows}, set()
    for m in env["buffer_membership"]:
        src = by_id.get(m.get("source_row_id"))
        if src is None or not src["learner_side"] or m.get("transform") != "identity" or m["source_row_id"] in seen:
            raise CaptureError("membership names a missing, opponent, repeated or transformed row")
        seen.add(m["source_row_id"])
    return env


def _publish(root: str, rel: str, data: bytes) -> str:
    final = os.path.join(root, rel)
    os.makedirs(os.path.dirname(final), exist_ok=True)
    staging = os.path.join(os.path.dirname(final), f".staging-{uuid.uuid4().hex}")
    try:
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(staging, final)                               # no-replace publication
        except FileExistsError:
            raise CaptureError(f"{rel}: the final path already exists") from None
    finally:
        if os.path.exists(staging):
            os.unlink(staging)
    return sha256_hex(data)


def _read(root: str, rel: str, limit: int) -> bytes:
    with open(os.path.join(root, rel), "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise CaptureError(f"{rel}: exceeds {limit} bytes")
    return data


def read_phase(capture_dir: str):
    marker = json.loads(_read(capture_dir, "finalized.json", CONTEXT_MAX_BYTES))
    ctx_bytes = _read(capture_dir, "context.json", CONTEXT_MAX_BYTES)
    env_bytes = _read(capture_dir, marker["game_path"], ENVELOPE_MAX_BYTES)
    if sha256_hex(ctx_bytes) != marker["context_sha256"] or sha256_hex(env_bytes) != marker["game_sha256"]:
        raise CaptureError("files differ from the completion marker")
    ctx = json.loads(ctx_bytes)
    return ctx, validate_envelope(env_bytes, ctx, marker["context_sha256"])


def write_phase(capture_dir: str, context, envelope) -> dict:
    """Publish context and game, REOPEN and validate them, and only then publish the marker (last)."""
    if os.path.exists(capture_dir):
        raise CaptureError("capture directory already exists")
    os.makedirs(capture_dir)
    t0 = time.perf_counter()
    ctx_bytes, env_bytes = canonical_bytes(context), canonical_bytes(envelope)
    if len(ctx_bytes) > CONTEXT_MAX_BYTES or len(env_bytes) > ENVELOPE_MAX_BYTES:
        raise CaptureError("context or envelope exceeds its checkpoint ceiling")
    ctx_sha = _publish(capture_dir, "context.json", ctx_bytes)
    game_path = f"games/game_{envelope['game_id']}.json"
    game_sha = _publish(capture_dir, game_path, env_bytes)
    t1 = time.perf_counter()
    reopened_ctx = json.loads(_read(capture_dir, "context.json", CONTEXT_MAX_BYTES))
    validate_envelope(_read(capture_dir, game_path, ENVELOPE_MAX_BYTES), reopened_ctx, ctx_sha)
    t2 = time.perf_counter()
    marker = canonical_bytes({"schema": SCHEMA, "context_sha256": ctx_sha, "game_path": game_path,
                              "game_sha256": game_sha, "rows": len(envelope["rows"])})
    total = len(ctx_bytes) + len(env_bytes) + len(marker)
    if total > TOTAL_MAX_BYTES:
        raise CaptureError(f"published bytes {total} exceed {TOTAL_MAX_BYTES}")
    _publish(capture_dir, "finalized.json", marker)
    return {"bytes": {"context": len(ctx_bytes), "game": len(env_bytes), "marker": len(marker), "total": total},
            "write_s": t1 - t0, "reopen_validate_s": t2 - t1}
```

#### C3. Focused tests (A4)

```python
"""First viability checkpoint (spec 2A): scripted snapshots of one fixed 24x24 history. No engine-generated
history, search, model, MLX, worker or trainer."""
import hashlib
import json
import pathlib
import random
from fractions import Fraction

import numpy as np
import pytest

from scripts.GPU.alphazero import training_replay_capture as C
from scripts.GPU.alphazero.game.twixt_state import TwixtState

ROOT = pathlib.Path(__file__).resolve().parents[1]
RED_CHAIN = [(r, 5 if (r // 2) % 2 == 0 else 6) for r in range(0, 23, 2)]
BLACK_FAR = [(r, 18) for r in range(1, 23, 2)] + [(2, 20)]
HISTORY = [m for pair in zip(RED_CHAIN, BLACK_FAR) for m in pair] + [(23, 4)]
OWN_CROSS = [(5, 5), (10, 10), (7, 6), (10, 12), (5, 6), (12, 10), (7, 5)]
ADJUSTED = 10
TENSORS_A = {"enc.conv.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
             "enc.bn.running_mean": np.zeros(2, np.float32), "enc.bn.running_var": np.ones(2, np.float32),
             "policy_head.fc.bias": np.array([0.5], np.float32)}
TENSORS_B = {**TENSORS_A, "enc.bn.running_var": np.full(2, 2.0, np.float32)}


def _state(moves=()):
    s = TwixtState(active_size=24, to_move="red", max_plies_limit=280)
    for m in moves:
        s = s.apply_move(m)
    return s


def _context():
    files = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
             for p in ("scripts/GPU/alphazero/training_replay_capture.py", "scripts/GPU/alphazero/game/twixt_state.py")}
    return {"schema": C.SCHEMA, "run_id": "fixture:run", "phase_id": "fixture:checkpoint-1",
            "source_kind": "fixture:scripted", "scheduled_game_ids": [0],
            "games": {"0": {"family_id": "fixture:f0", "start_player": "red", "learner_player": "red",
                            "models_by_colour": {"red": "fixture:model-A", "black": "fixture:model-B"}}},
            "rules": {"board_size": 24, "active_size": 24, "automatic_links": True, "link_removal": False,
                      "own_crossing_forbidden": True, "opponent_crossing_forbidden": True, "swap": False,
                      "max_plies": 280, "start": "empty",
                      "rules_source_sha256": files["scripts/GPU/alphazero/game/twixt_state.py"]},
            "settings": {"selection_adjustment": "closeout_tiebreak", "mirror_prob": 0.0, "position_cap": None},
            "source_identity": {"commit": "fixture:uncommitted-working-tree", "files": files},
            "models": {"fixture:model-A": {"state_digest": C.model_state_digest(TENSORS_A),
                                           "encoder": {"function": "TwixtState.to_tensor", "in_channels": 30}},
                       "fixture:model-B": {"state_digest": C.model_state_digest(TENSORS_B),
                                           "encoder": {"function": "TwixtState.to_tensor", "in_channels": 30}}},
            "limits": {"rows": C.MAX_ROWS, "context": C.CONTEXT_MAX_BYTES, "envelope": C.ENVELOPE_MAX_BYTES,
                       "total": C.TOTAL_MAX_BYTES}}


def _scripted(i, legal, move):
    alt = next(m for m in legal if m != move)
    if i == ADJUSTED:
        return {move: 1}, {alt: 5, move: 3}, alt
    return ({move: 1} if i >= 2 else {}), {move: 3 + i % 3, alt: 1}, alt


def _record(rng=None, sources=None):
    ctx = _context()
    sha = C.sha256_hex(C.canonical_bytes(ctx))
    cap = C.DecisionCapture(context=ctx, context_sha256=sha, game_id=0, game_rng=rng or random.Random(3))
    s, kept = _state(), []
    for i, move in enumerate(HISTORY):
        legal = s.legal_moves()
        before, after_sparse, alt = _scripted(i, legal, move)
        after = {m: after_sparse.get(m, 0) for m in legal}
        cap.begin_decision(state=s, child_visits_before=before, root_visits_before=sum(before.values()))
        cap.after_search(visit_counts=after, root_visits_after=sum(before.values()) + 4, root_value=0.1 * (i % 5))
        if s.to_move == "red":
            obj = object(); cap.note_training_row(obj); kept.append(obj)
        sel, adj = after, None
        if i == ADJUSTED:
            sel = dict(after); sel[move] = max(after.values()) + 1
            adj = {"kind": "closeout_tiebreak", "overrode_to": "endpoint", "target_move": list(move)}
        cap.before_selection(selection_counts=sel, adjustment=adj)
        cap.after_selection(move=move)
        if sources is not None:
            sources.append((before, after, sel))
        s = s.apply_move(move)
    env = cap.finish(move_history=HISTORY, start_player="red", final_state=s, kept_positions=kept)
    return ctx, sha, env, s


def test_fixtures_are_a_completed_game_and_a_blocked_own_crossing():
    final = _state(HISTORY)
    assert (final.ply, final.winner(), len(HISTORY) <= C.MAX_ROWS) == (25, "red", True)
    assert _state(OWN_CROSS).bridges == {((5, 5), (7, 6))}


def test_round_trip_keeps_exact_targets_zeros_inheritance_and_the_rational_policy(tmp_path):
    ctx, sha, env, _ = _record()
    stats = C.write_phase(str(tmp_path / "cap"), ctx, env)
    ctx2, env2 = C.read_phase(str(tmp_path / "cap"))
    assert ctx2 == ctx and env2 == json.loads(C.canonical_bytes(env))
    row = env2["rows"][ADJUSTED]
    legal = [tuple(m) for m in row["legal_moves"]]
    move, alt = HISTORY[ADJUSTED], next(m for m in legal if m != HISTORY[ADJUSTED])
    expected = [Fraction(5, 8) if m == alt else Fraction(3, 8) if m == move else Fraction(0) for m in legal]
    assert C.policy_target(row) == expected                                   # unchanged by the adjustment
    assert row["child_visits_before"][legal.index(move)] == 1                 # inherited visits kept
    assert row["child_visits_after"].count(0) == len(legal) - 2               # every zero kept
    assert stats["bytes"]["total"] <= C.TOTAL_MAX_BYTES
    print("checkpoint-measurements", json.dumps(stats))                      # prototype numbers, not throughput


@pytest.mark.parametrize("bad", ["extra_change", "wrong_value", "unknown_kind", "no_record"])
def test_the_adjustment_must_explain_the_selection_change(bad):
    ctx, sha, env, _ = _record()
    row = env["rows"][ADJUSTED]
    if bad == "extra_change":  row["selection_counts"][0] += 1
    if bad == "wrong_value":   row["selection_counts"][row["legal_moves"].index(list(HISTORY[ADJUSTED]))] = 50
    if bad == "unknown_kind":  row["selection_adjustment"]["kind"] = "anything"
    if bad == "no_record":     row["selection_adjustment"] = None
    with pytest.raises(C.CaptureError, match="adjust|selection"):
        C.validate_envelope(C.canonical_bytes(env), ctx, sha)


def test_history_rules_and_attribution_are_reconstructed():
    ctx, sha, env, final = _record()
    out = C.validate_envelope(C.canonical_bytes(env), ctx, sha)
    assert out["outcome"] == {"winner": "red", "reason": "win", "final_ply": 25,
                              "final_state_sha256": C.state_digest(final)}
    assert {r["model_id"] for r in out["rows"] if r["to_move"] == "black"} == {"fixture:model-B"}
    assert [m["source_row_id"] for m in out["buffer_membership"]] == [f"0:{i}" for i in range(0, 25, 2)]


def test_sources_are_copied_and_capture_draws_no_rng():
    rng, sources = random.Random(5), []
    before_state = rng.getstate()
    ctx, sha, env, _ = _record(rng=rng, sources=sources)
    assert rng.getstate() == before_state
    snapshot = C.canonical_bytes(env)
    for before, after, sel in sources:
        before.clear(); after.clear(); sel.clear()
    assert C.canonical_bytes(env) == snapshot


@pytest.mark.parametrize("bad", ["missing_row", "swapped_models", "context_hash", "membership_opponent"])
def test_missing_rows_or_mismatched_identity_fail_and_leave_no_marker(tmp_path, bad):
    ctx, sha, env, _ = _record()
    if bad == "missing_row":         env["rows"].pop(7)
    if bad == "swapped_models":      env["models_by_colour"] = {"red": "fixture:model-B", "black": "fixture:model-A"}
    if bad == "context_hash":        env["context_sha256"] = "0" * 64
    if bad == "membership_opponent": env["buffer_membership"].append({"source_row_id": "0:1", "transform": "identity"})
    with pytest.raises(C.CaptureError):
        C.write_phase(str(tmp_path / "cap"), ctx, env)
    assert not (tmp_path / "cap" / "finalized.json").exists()


def test_existing_output_is_refused(tmp_path):
    ctx, sha, env, _ = _record()
    C.write_phase(str(tmp_path / "cap"), ctx, env)
    with pytest.raises(C.CaptureError, match="exists"):
        C.write_phase(str(tmp_path / "cap"), ctx, env)
    with pytest.raises(C.CaptureError, match="exists"):
        C._publish(str(tmp_path / "cap"), "games/game_0.json", b"x")


def test_a_byte_ceiling_breach_stops_before_the_marker(tmp_path, monkeypatch):
    ctx, sha, env, _ = _record()
    monkeypatch.setattr(C, "TOTAL_MAX_BYTES", 1000)
    with pytest.raises(C.CaptureError, match="exceed"):
        C.write_phase(str(tmp_path / "cap"), ctx, env)
    assert not (tmp_path / "cap" / "finalized.json").exists()


def test_model_identity_covers_parameters_and_bn_buffers():
    assert C.model_state_digest(TENSORS_A) != C.model_state_digest(TENSORS_B)   # differ only in a BN buffer
    assert C.model_state_digest(dict(reversed(list(TENSORS_A.items())))) == C.model_state_digest(TENSORS_A)
```

#### C4. The only execution: two invocations at most, 60 seconds each (needs your authorization)

```bash
timeout 60 .venv/bin/python -m pytest tests/test_training_replay_capture.py -q -s -p no:cacheprovider
```

The `-s` flag keeps the `checkpoint-measurements` line (bytes, write time, reopen+validate time) in the output for the A5 report. A confirmed implementation defect may be fixed and the command run once more. A representation or budget failure stops for review.

#### C5. Known limitation reported at A5

- Root counters are scripted. Their relation to the live search budget is **unmeasured**.
- The adjustment check verifies the count transformation only. It does **not** recompute goal-completion candidates; that belongs to the deferred serial-wiring check.
- No game, search, model or wiring is exercised.

### Result of the first checkpoint (2026-10-11, accepted)

- 16 of 16 tests passed in 0.42 s, on one invocation, exit 0.
- Bytes: context 1,404; game 187,849; marker 244; total 189,497.
- Timings: write 3.3 ms; reopen and validate 7.0 ms.
- The files are uncommitted. This establishes scripted capture feasibility only.

## Serial-wiring checkpoint (prepared 2026-10-11; nothing here is authorized)

**Question.** Can the accepted recorder ride inside the real `play_game` loop without changing what the game produces, and do the reopened targets equal what was observed at the capture boundaries?

**Scope.**
- One guarded hook set in `self_play.play_game`, plus one focused test file.
- `play_game` is driven by a **scripted agent**: a subclass of the real `MCTS` that overrides `search_from_root`, `select_move` and `advance_root`. It replays the same fixed 25-ply history with the scripted counts of the first checkpoint.
- The evaluator is a tripwire that fails if it is touched, so no search and no model are involved.
- Deferred: parallel workers, live model binding, augmentation and capping with capture, tie-break wiring, and broader hardening.

**Approval needed.** This checkpoint **executes `play_game`**, three times per test with the scripted agent. It needs your explicit approval.

**Budget.** At most two invocations of the C4-style command, at most 60 seconds each. There are no commits.

#### S1. Hooks in `self_play.py` (all guarded by `training_capture is not None`)

1. `from typing import Any, Dict, List, Optional, Tuple`, adding `Any`.
2. One kwarg after `learner_player`, still last:

```python
    # Durable training replay capture (spec 2026-10-11, serial-wiring checkpoint). None = absent: no
    # accumulator, no snapshot, no hashing, no file. DELIBERATELY LAST.
    training_capture: Optional[Any] = None,
```

3. Immediately after `rng = rng or random.Random()`, before `MCTS(...)` is constructed and before any RNG draw. This refuses the settings this checkpoint does not support:

```python
    if training_capture is not None:
        from .training_replay_capture import CaptureError
        _unsupported = [name for name, bad in (
            ("active_size", active_size != 24), ("max_moves", max_moves != 280),
            ("resign_enabled", bool(resign_enabled)), ("adjudicate_enabled", bool(adjudicate_enabled)),
            ("td1_visit_forcing", bool(mcts_config.closeout_td1_visit_forcing_enabled)),
            ("closeout_selection_tiebreak", bool(mcts_config.closeout_selection_tiebreak_enabled)),
            ("mirror_prob", _MIRROR_PROB != 0.0), ("max_positions_per_game", bool(max_positions_per_game)),
            ("learner_player", training_capture.learner_player != learner_player)) if bad]
        if _unsupported:
            raise CaptureError(f"training capture: unsupported in the serial-wiring checkpoint: {_unsupported}")
```

4. Immediately before `visit_counts, root_value, agent_root = agent.search_from_root(...)`:

```python
        if training_capture is not None:
            training_capture.begin_decision(
                state=state,
                child_visits_before={decode_move(mid): child.visit_count
                                     for mid, child in (agent_root.children or {}).items()},
                root_visits_before=agent_root.visit_count)
```

5. Immediately after the search, once `root`/`opp_root` are reassigned:

```python
        if training_capture is not None:
            training_capture.after_search(visit_counts=visit_counts, root_visits_after=agent_root.visit_count,
                                          root_value=root_value)
```

6. Right after the primary `positions.append(PositionRecord(...))`, inside `if learner_to_move:` and before the mirror block:

```python
            if training_capture is not None:
                training_capture.note_training_row(positions[-1])
```

7. Immediately before `move = agent.select_move(visit_counts, ply)`. The tie-break is refused in this checkpoint, so there is no adjustment:

```python
        if training_capture is not None:
            training_capture.before_selection(selection_counts=visit_counts, adjustment=None)
```

8. Immediately after `move = agent.select_move(...)`, before `advance_root`:

```python
        if training_capture is not None:
            training_capture.after_selection(move=move)
```

9. Right after `positions, _n_orig, n_positions_kept = apply_game_position_cap(...)`:

```python
    if training_capture is not None:
        training_capture.finish(move_history=move_history, start_player=start_player, final_state=state,
                                kept_positions=positions)
```

The pure module is unchanged.

#### S2. Focused test file `tests/test_training_replay_capture_serial.py`

```python
"""Serial-wiring checkpoint: play_game driven by a SCRIPTED agent over the fixed 25-ply history. The evaluator
is a tripwire; no search, model, MLX, worker or generated history. Capture off vs on, and reopened targets vs
the observations made at the capture boundaries."""
import ast
import inspect
import random

import pytest

from scripts.GPU.alphazero import self_play as sp
from scripts.GPU.alphazero import training_replay_capture as C
from scripts.GPU.alphazero.mcts import MCTS, MCTSConfig, MCTSNode, decode_move, encode_move
from tests.test_training_replay_capture import HISTORY, _context, _scripted


class _TripwireEvaluator:
    def build_input_tensor(self, state):
        raise AssertionError("the evaluator was touched")

    def infer(self, *a, **k):
        raise AssertionError("the evaluator was touched")


def _agent_class(log):
    class ScriptedMCTS(MCTS):
        """Replays the first checkpoint's scripted counts; records what each boundary saw."""

        def search_from_root(self, root, add_noise=True, ply=0, gc_state_full=None):
            s = root.state
            legal = s.legal_moves()
            _before, after, _alt = _scripted(ply, legal, HISTORY[ply])
            obs = {"ply": ply, "root_before": root.visit_count,
                   "children_before": {decode_move(k): c.visit_count for k, c in root.children.items()}}
            for m, c in after.items():
                mid = encode_move(*m)
                if mid not in root.children:
                    root.children[mid] = MCTSNode(state=s.apply_move(m))
                root.children[mid].visit_count = c
            root.visit_count += 4
            counts = {m: (root.children[encode_move(*m)].visit_count if encode_move(*m) in root.children else 0)
                      for m in legal}
            value = 0.1 * (ply % 5)
            obs.update(counts=dict(counts), root_after=root.visit_count, value=value)
            log.append(obs)
            return counts, value, root

        def select_move(self, visit_counts, ply):
            log[-1]["selection"] = dict(visit_counts)
            self.rng.random()                          # stands in for temperature sampling's single draw
            return HISTORY[ply]

        def advance_root(self, root, move):
            nxt = root.state.apply_move(move)
            node = MCTSNode(state=nxt)
            if nxt.ply < len(HISTORY) and not nxt.is_terminal():
                before, _after, _alt = _scripted(nxt.ply, nxt.legal_moves(), HISTORY[nxt.ply])
                for m, c in before.items():                 # inherited visits, as tree reuse would carry
                    node.children[encode_move(*m)] = MCTSNode(state=nxt.apply_move(m), visit_count=c)
                node.visit_count = sum(before.values())
            return node

    return ScriptedMCTS


def _selfplay_context():
    ctx = _context()
    ctx["games"]["0"].update(learner_player=None,
                             models_by_colour={"red": "fixture:model-A", "black": "fixture:model-A"})
    return ctx, C.sha256_hex(C.canonical_bytes(ctx))


def _play(monkeypatch, rng, capture=None, **kw):
    log = []
    monkeypatch.setattr(sp, "MCTS", _agent_class(log))
    monkeypatch.setattr(sp, "_MIRROR_PROB", kw.pop("mirror_prob", 0.0))
    args = dict(mcts_config=MCTSConfig(n_simulations=4), rng=rng, max_moves=280, active_size=24,
                start_player="red", goal_completion_emit_enabled=False, goal_completion_record_enabled=False,
                training_capture=capture)
    args.update(kw)
    return sp.play_game(_TripwireEvaluator(), **args), log


def _signature(game):
    return (list(game.move_history), game.winner,
            [(p.ply, p.to_move, list(p.legal_moves), list(p.visit_counts), p.outcome, p.board_tensor.tobytes())
             for p in game.positions])


def test_capture_off_vs_on_changes_no_learner_row_move_or_rng(monkeypatch):
    rng_off = random.Random(7)
    off, log_off = _play(monkeypatch, rng_off)
    ctx, sha = _selfplay_context()
    rng_on = random.Random(7)
    cap = C.DecisionCapture(context=ctx, context_sha256=sha, game_id=0, game_rng=rng_on)
    on, log_on = _play(monkeypatch, rng_on, capture=cap)
    assert list(off.move_history) == HISTORY and off.winner == "red"
    assert _signature(off) == _signature(on)
    assert rng_off.getstate() == rng_on.getstate()
    assert log_off == log_on


def test_reopened_targets_equal_the_boundary_observations(monkeypatch, tmp_path):
    ctx, sha = _selfplay_context()
    rng = random.Random(7)
    cap = C.DecisionCapture(context=ctx, context_sha256=sha, game_id=0, game_rng=rng)
    game, log = _play(monkeypatch, rng, capture=cap)
    stats = C.write_phase(str(tmp_path / "cap"), ctx, cap.envelope)
    _, env = C.read_phase(str(tmp_path / "cap"))
    assert len(env["rows"]) == len(log) == len(HISTORY)
    for row, obs in zip(env["rows"], log):
        legal = [tuple(m) for m in row["legal_moves"]]
        assert legal == list(obs["counts"]), obs["ply"]                    # the search's own legal order
        assert row["child_visits_before"] == [obs["children_before"].get(m, 0) for m in legal], obs["ply"]
        assert row["child_visits_after"] == [obs["counts"][m] for m in legal], obs["ply"]
        assert row["selection_counts"] == [obs["selection"][m] for m in legal], obs["ply"]
        assert (row["root_visits_before"], row["root_visits_after"], row["root_value"]) == \
            (obs["root_before"], obs["root_after"], obs["value"]), obs["ply"]
        assert row["selected_move"] == list(HISTORY[obs["ply"]])
    assert [m["source_row_id"] for m in env["buffer_membership"]] == [f"0:{p.ply}" for p in game.positions]
    assert env["outcome"]["winner"] == game.winner == "red"
    print("serial-checkpoint-measurements", stats)


@pytest.mark.parametrize("bad", [dict(max_moves=200), dict(resign_enabled=True), dict(adjudicate_enabled=True),
                                 dict(mirror_prob=0.5), dict(max_positions_per_game=10),
                                 dict(learner_player="red")])
def test_unsupported_settings_refuse_before_any_search(monkeypatch, bad):
    ctx, sha = _selfplay_context()
    rng = random.Random(7)
    cap = C.DecisionCapture(context=ctx, context_sha256=sha, game_id=0, game_rng=rng)
    before = rng.getstate()
    with pytest.raises(C.CaptureError, match="unsupported"):
        _play(monkeypatch, rng, capture=cap, **bad)
    assert rng.getstate() == before


def test_hooks_are_guarded_last_and_at_the_boundaries():
    params = list(inspect.signature(sp.play_game).parameters.values())
    assert params[-1].name == "training_capture" and params[-1].default is None
    tree = ast.parse(inspect.getsource(sp.play_game))
    hooks = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "training_capture"]
    guarded = {id(c) for g in ast.walk(tree) if isinstance(g, ast.If)
               and "training_capture is not None" in ast.unparse(g.test) for c in ast.walk(g)}
    assert hooks and all(id(h) in guarded for h in hooks)
    line = lambda name: min(n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
                            and ast.unparse(n.func).endswith(name))
    hook = lambda name: min(h.lineno for h in hooks if h.func.attr == name)
    assert line("CaptureError") < line("MCTS")
    assert hook("begin_decision") < line("search_from_root") < hook("after_search")
    assert hook("before_selection") < line("select_move") < hook("after_selection") < line("advance_root")
    assert line("apply_game_position_cap") < hook("finish")
```

`learner_player="red"` without an opponent evaluator is refused by the capture binding check (the context says `None`). That happens before `play_game`'s own opponent validation, so no search is ever reached.

#### S3. The only execution, needing your approval: two invocations at most, 60 seconds each

```bash
timeout 60 .venv/bin/python -m pytest tests/test_training_replay_capture_serial.py tests/test_training_replay_capture.py -q -s -p no:cacheprovider
```

The accepted pure file is included so that a hook edit cannot silently break the first checkpoint. **Stop and report** on any off-versus-on difference, any mismatch between reopened targets and observations, any refusal that reaches a search, or a budget overrun.

#### S4. Limitations to report

- The scripted agent is not MCTS. Real search-counter semantics and real temperature sampling are **unverified**.
- The tie-break, mirror augmentation and capping are **refused** with capture in this checkpoint. Their capture paths are not exercised.
- The existing `play_game` suites, which generate stub games, are not run. Capture-off behaviour is checked only on the scripted agent.
- Workers, IPC, parent finalization, `train()` and model binding remain deferred.

### Result of the serial-wiring checkpoint (2026-10-11, accepted)

- 28 of 28 tests passed in 0.54 s, on one invocation, exit 0: 12 serial and 16 pure.
- The serial artifact was 190,029 bytes; write 3.2 ms; reopen and validate 6.9 ms.
- The diff to `self_play.py` adds seven guarded hooks and the last kwarg `training_capture`.
- The files are uncommitted.

## Real-search counter probe (prepared 2026-10-11; nothing here is authorized)

**Question (plan R3; spec §8: "validate budget-counter equalities before adopting them").** Do the real `MCTS.search_from_root` counters behave as the capture contract assumes?
- The returned target is exactly the completed child counts, over the full legal order.
- No child count decreases.
- Each search's simulations show up once in the root counter and once across the root's children.

**Fixed configuration.**
- `MCTSConfig(n_simulations=16)`, with every other field at its default: `eval_batch_size` 14, so each search exercises a full flush and a tail flush, with td=1 forcing and the closeout tie-break off.
- `add_noise=True` with `random.Random(3)`, as in self-play.
- `gc_state_full=None`.
- The evaluator is the repo's existing deterministic CPU `FakeEvaluator` (`tests/fpu_search_fixture.py`: uniform priors over legal moves, value 0, no network). One `MCTS` instance is used across all three cases.

**Three 24×24 searches, 16 simulations each, 48 in total:**

| Case | Root |
|---|---|
| fresh | the empty board, red to move, cap 280 |
| reused | `advance_root` from the fresh root into its most-visited child (ties broken by legal order). It arrives with inherited visits, and its `visit_count` must equal that child's count from the fresh search, which proves tree reuse. |
| near-terminal | the fixed red knight chain to row 22 (red to move, ply 24). Engine-verified wins at once: exactly (23,4) and (23,8). |

**No** full games, model, MLX, workers, trainer or capture module are involved. The probe reads the search's own counters only.

#### P1. Probe test `tests/test_training_replay_capture_search_probe.py`

```python
"""Real-search counter probe (plan R3, spec 8): the real MCTS.search_from_root with the repo's deterministic CPU
FakeEvaluator (uniform priors, value 0; no network). Three 24x24 searches of 16 simulations each (48 total):
fresh root, reused root with inherited visits, fixed near-terminal position. Observations are printed BEFORE the
contract assertions, so a mismatch is reported with its numbers."""
import json
import math
import random

from scripts.GPU.alphazero.game.twixt_state import TwixtState
from scripts.GPU.alphazero.mcts import MCTS, MCTSConfig, MCTSNode, decode_move
from tests.fpu_search_fixture import FakeEvaluator
from tests.test_training_replay_capture import BLACK_FAR, RED_CHAIN

SIMS = 16


def _children(root):
    return {decode_move(k): c.visit_count for k, c in root.children.items()}


def _search(case, mcts, root, ply):
    rb, cb = root.visit_count, _children(root)
    forced0 = mcts._closeout_td1_forced_sims_total
    counts, value, out = mcts.search_from_root(root, add_noise=True, ply=ply, gc_state_full=None)
    ra, ca = out.visit_count, _children(out)
    obs = {"case": case, "same_root_object": out is root, "root_before": rb, "root_after": ra,
           "root_delta": ra - rb, "child_sum_before": sum(cb.values()), "child_sum_after": sum(ca.values()),
           "child_sum_delta": sum(ca.values()) - sum(cb.values()), "children_before": len(cb),
           "children_after": len(ca), "forced_delta": mcts._closeout_td1_forced_sims_total - forced0,
           "root_value": float(value), "nonzero_targets": sum(1 for v in counts.values() if v),
           "legal": len(out.state.legal_moves())}
    print("search-probe", json.dumps(obs))
    return counts, out, cb, ca, obs


def _check_target(counts, out, cb, ca, obs):
    legal = out.state.legal_moves()
    assert list(counts) == legal, obs                                     # full legal order, in order
    assert all(type(v) is int and v >= 0 for v in counts.values()), obs
    assert counts == {m: ca.get(m, 0) for m in legal}, obs                # target == completed child counts
    assert set(ca) <= set(legal), obs
    assert all(ca.get(m, 0) >= v for m, v in cb.items()), obs             # no child count decreased
    assert obs["same_root_object"] and math.isfinite(obs["root_value"]) and obs["forced_delta"] == 0, obs


def _check_budget(obs):
    # The capture contract under test (R3): every simulation completes and is backed up once through the root
    # and once through exactly one root child. A failure here is the STOP condition.
    assert obs["root_delta"] == SIMS, obs
    assert obs["child_sum_delta"] == SIMS, obs


def _chain_state():
    s = TwixtState(active_size=24, to_move="red", max_plies_limit=280)
    for a, b in zip(RED_CHAIN, BLACK_FAR):
        s = s.apply_move(a).apply_move(b)
    assert [x for x in s.legal_moves() if s.apply_move(x).winner() == "red"] == [(23, 4), (23, 8)]
    return s


def test_real_search_counters_on_three_fixed_roots():
    mcts = MCTS(FakeEvaluator(), MCTSConfig(n_simulations=SIMS), random.Random(3))
    searches = 0

    fresh = MCTSNode(state=TwixtState(active_size=24, to_move="red", max_plies_limit=280))
    counts, out, cb, ca, obs = _search("fresh", mcts, fresh, 0); searches += 1
    _check_target(counts, out, cb, ca, obs)
    assert obs["root_before"] == 0 and obs["child_sum_before"] == 0, obs
    _check_budget(obs)

    legal = out.state.legal_moves()
    move = max(legal, key=lambda m: (ca.get(m, 0), -legal.index(m)))      # most visited; ties by legal order
    reused = mcts.advance_root(out, move)
    assert reused.visit_count == ca[move] and reused.visit_count >= 1     # tree reuse carries the visits
    counts, out, cb, ca, obs = _search("reused", mcts, reused, 1); searches += 1
    _check_target(counts, out, cb, ca, obs)
    _check_budget(obs)

    counts, out, cb, ca, obs = _search("near_terminal", mcts, MCTSNode(state=_chain_state()), 24); searches += 1
    _check_target(counts, out, cb, ca, obs)
    _check_budget(obs)

    assert searches * SIMS == 48
```

#### P2. The only execution, needing your approval: two invocations at most, 60 seconds each

```bash
timeout 60 .venv/bin/python -m pytest tests/test_training_replay_capture_search_probe.py -q -s -p no:cacheprovider
```

**Stop and report**, without changing the code under test or relaxing an assertion, if any of these occurs:
- a target does not equal the completed child counts;
- a child count decreases;
- the root or child-sum delta differs from 16 in any case;
- the run exceeds its budget.

The printed observation lines give the numbers for every case. A reused or near-terminal mismatch would be explained only by reading the source of `search_from_root`, `_flush_pending_batch` and the backup path. Any explanation, and any amendment to R3, comes back to you before more infrastructure is built.

#### P3. What a pass would and would not establish

- **Would establish:** on these three fixed roots and this one configuration, `child_visits_after` is the search's own completed child counts, and each simulation appears once at the root and once among the root's children. The capture contract's budget check is then grounded on the real search for these cases.
- **Would not establish:** other configurations (td=1 forcing, other batch sizes, the closeout tie-break), real-network priors, full-game behaviour, or anything about target quality or learning benefit.

## Corrections the deferred draft needs before any use (your review of 2026-10-11)

These must be designed in before any deferred path is enabled. Proposed resolutions were worked out during this revision and are summarized so they are not lost:

1. **Finalization last.**
   - The marker is written only after verified cleanup **and** equality of the live model digests to the context.
   - Both are checked before `receipts.jsonl` and `finalized.json`, in the serial and parallel paths alike.
   - The draft's Task 8 re-check after finalization is wrong.
2. **Snapshots.**
   - Staged inside `models/`, read as bytes, and verified by a pure safetensors parse plus `model_state_digest` against the live digest.
   - Budget reserved, then published with no replace.
   - Listed in the context and the marker, and re-verified (hash, length, digest) on reopen. `exists()` followed by `save_weights()` is dropped.
3. **Strict reopen.**
   - `load_phase` requires exactly one receipt per scheduled game, with no duplicate ids or paths.
   - Receipt bytes and rows must equal the file and the envelope, and the marker's game count must equal the schedule.
   - Per-file ceilings and the phase total are enforced with bounded reads.
   - Unlisted files or stray staging files in any directory are rejected.
4. **Provenance and adjustments.**
   - A full required context shape (identities, resolved settings, encoder descriptor taken from `network.in_channels` exactly as `LocalGPUEvaluator.build_input_tensor` decides).
   - A source closure of `REQUIRED_CLOSURE`, which includes `network.py`, `evaluator.py`, `local_evaluator.py`, `remote_evaluator.py`, `inference_server.py`, `ipc_messages.py`, `self_play_worker.py` and `connectivity_diagnostics.py`, plus every repo module loaded at binding time.
   - Adjustments validated by recomputing the goal-completion candidates from the replayed board and re-applying an independent implementation of the tie-break rule. That implementation is pinned against `MCTS.apply_closeout_selection_tiebreak` by pure calls.
5. **Failures and limits.**
   - Every public capture entry is wrapped so that any `Exception` becomes `CaptureError(RuntimeError)`.
   - A capture-enabled parent raises on a dead worker; this changes failure propagation and needs review.
   - `train()` re-raises an unfinished capture phase instead of treating it as an interruption.
   - Serialization is incremental and bounded (byte-identical to the canonical form); reads are bounded; rows are capped at 280 × 528.
6. **Scope.**
   - No automatic commits.
   - Exact commands only.
   - Search, MLX, stub-game, transport and regression checks are separately authorized items, with their runtime claims marked unverified until run.

## Deferred original draft — reference only

Everything below requires revision and a separate scope decision before use. In particular, the draft's commit instructions and stub-driven search/game/model tests are not authorized, and its finalization/model-check order and reader validation defects must be corrected before supporting those paths. It does not override the small checkpoint above.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in, default-absent sidecar that persists every searched decision of a native 24×24 self-play game. Each game's sidecar holds the complete legal order, the visit counts and their provenance, in a validated, create-only artifact.

**Architecture:**
* **Pure module.** A new module, `scripts/GPU/alphazero/training_replay_capture.py`, owns the schema, the canonical digests, the per-game accumulator, the strict reader, and create-only publication. It imports no MLX, `mcts`, `self_play` or evaluator.
* **Seams.** `self_play.play_game` calls the accumulator's hooks only when a `training_capture` object is passed.
* **Workers.** Each worker publishes its own game files and sends only a receipt on `GameComplete`.
* **Parent.** The parent (`trainer.run_parallel_selfplay` or the serial loop in `trainer.train`) verifies the receipts and writes `finalized.json` only when the phase is complete and cleanup has been verified.

**Tech Stack:** Python 3.14 (`.venv`), numpy, stdlib `json`/`hashlib`/`os.link`, and pytest. MLX appears only in the trainer seam and in tests marked `needs_mlx`.

**Spec:** `docs/superpowers/specs/2026-10-11-training-replay-capture-design.md`. It is uncommitted as of `484e32c1`, and executors read both documents. Where this plan resolves a spec ambiguity, the resolution is listed under **Review resolutions** and needs the user's confirmation before the task that depends on it.

## Global Constraints

- Schema id `twixt-training-capture/1`; model digest version `named-tensors/1`; `source_kind` exactly `native_self_play`.
- Physical and active board size both **24**. There is an empty initial board, an explicit starting player and a **280-ply draw cap**. Links are automatic, with no link removal. Crossings are forbidden for both owners. Swap is disabled. Resignation and adjudication are disabled.
- Capture defaults to absent (`training_capture=None`). When it is disabled, there is no accumulator, no extra state or RNG snapshot, no model hash, no file and no extra queue message.
- The context is at most 1 MiB. Non-array metadata is at most 64 KiB per game. The proposed per-game ceiling is **8 MiB**. The phase byte ceiling is supplied explicitly, and context, game, receipt and finalization bytes all count against it.
- All hashes are SHA-256. Canonical JSON uses `sort_keys=True`, `separators=(",", ":")`, `ensure_ascii=False` and `allow_nan=False`.
- Authority-bearing files are create-only. They are published with no-replace via `os.link`. There is no overwrite, resume, repair or automatic retry.
- Nothing in this plan opens a gate, adds a gate, registers a seed, loads a real checkpoint, runs real generation, trains or pushes. **All 30 gates stay closed.** Commits are local only.
- Never write a seed-band literal (a nine-digit number beginning `2026`) into any file under `scripts/`, `tests/` or `docs/superpowers/`. Test seeds are small integers.
- Tests use hand-authored 24×24 fixtures or the repository's CPU stub evaluators only. They never use historical held-out rows, closed tactical outputs, model files, teacher queries or T1j.
- Synthetic identities start with `fixture:`. Production validation (`allow_fixture=False`) rejects them.

## Review resolutions (confirm before the task that cites them)

These came out of reviewing the spec against the source at `484e32c1`. The spec's §3 observations were all confirmed. Each item below is a decision this plan makes where the spec is silent or cannot be met as written.

| # | Finding | Resolution in this plan | Needed by |
|---|---|---|---|
| R1 | **Hang risk.** `self_play_worker_main` forwards only `BrokenPipeError`, `EOFError` and `RuntimeError` as `worker_error`. Any other exception kills the worker with no `WorkerDone`, and the parent's loop then waits forever (its own comment says so). | `CaptureError` subclasses `RuntimeError`. Every capture failure, including I/O, is raised as `CaptureError` so that it travels the existing fail-closed path. No change to failure propagation. | Task 1 |
| R2 | **Phase byte limit across processes.** Workers publish concurrently, so no single serializer can see the phase total; §9's "stops before exceeding" cannot hold per process. | A `ByteBudget` backed by a shared `ctx.Value("q")`. Each game's bytes are reserved under the lock **before** publication, and a refused reservation raises `CaptureError`. | Task 4 |
| R3 | **No explicit completed-simulation counter.** `search_from_root` exposes no counter of completed sims; the inherited root visit counter is the only observable. | Task 5 measures, on CPU stubs, whether `root_visits_after − root_visits_before == n_simulations` on fresh, reused and near-terminal roots. If any case differs, **stop and amend the spec** (§8's own rule). | Task 5 |
| R4 | **Forced visits (td=1 forcing) change the budget path** and would need their own counter qualification. | V1 **refuses** `closeout_td1_visit_forcing_enabled=True`. `forced_simulations` is recorded as the per-search delta of the active agent's `_closeout_td1_forced_sims_total` and validated `== 0`. The closeout *selection tie-break* is supported, because it only changes selection. | Task 2 |
| R5 | **Spec §10 says wiring tests use "injected collaborators and scripted events, not real evaluators or self-play"**, and that the disabled test must "not call a live game generator". The repo's established seam tests (`test_frozen_opponent_seam.py`, `test_frozen_opponent_transport.py`) run `play_game` and `run_parallel_selfplay` with network-free `StubEvaluator`s. | Pure tests (Tasks 1–4) use scripted snapshots only. Wiring tests (Tasks 6–8) drive `play_game`, worker and parent with `StubEvaluator` and a `SpyMCTS` at 2–4 simulations. **Needs the user's OK that a stub-driven `play_game` is not a "live game generator".** If refused, Tasks 6–8 keep only source-level checks and scripted-hook tests. | Task 6 |
| R6 | **Model binding happens inside `train()`.** The model served in iteration *k* exists only inside `train()`, after *k−1* training phases. | `train(..., training_capture: Optional[CaptureRequest] = None)` captures exactly the request's `iteration`. Static contract checks run at `train()` entry, before model setup. No CLI flag is added, so capture is inert without a code-level call; for that reason **no new gate**. | Task 8 |
| R7 | **Dirty source closure.** The spec allows only "an approved, hashed patch identity" for a dirty tree. | V1 has no patch-identity input: any dirty file in the closure refuses. | Task 8 |
| R8 | **`receipts.jsonl` is "create-only"**, yet a line-by-line append is not create-only. | The parent writes `receipts.jsonl` **once**, after all receipts verify, and then `finalized.json`. A crash before that leaves orphans, which are never adopted. | Task 4 |
| R9 | **Terminal-reason mapping.** `play_game` has six draw reasons. | `winner` → `win`, `terminal_state_cap` → `state_cap`, `terminal_board_full` → `board_full`. `terminal_unknown`, `timeout_selfplay`, `resign` and `adjudicated` each raise `CaptureError`. A test pins the strings to `self_play`'s constants. | Task 2 |
| R10 | **Scope of serial callers.** `self_play.play_games()` is a third serial caller. | It is out of scope: it gets no capture parameter. Only the trainer's serial and parallel seams are wired. | — |
| R11 | **`delta` vector.** | It is derived by the reader (`after − before`), not stored, which saves about 1 MB per long game. | Task 3 |
| R12 | **Minor spec wording.** §2 says "their §6 corrections" of three 2026-10-10 memos, but the result note has no §6; only the successor and criterion memos do. | No code impact; flag it to the spec author. | — |

## File Structure

- **Create** `scripts/GPU/alphazero/training_replay_capture.py`. This is the pure module: constants, `CaptureError`, canonical encodings, `CaptureRequest`, context build/validate, `DecisionCapture` accumulator, strict reader, `ByteBudget`, publication, receipts and finalization.
- **Create** `tests/test_training_replay_capture.py`, the pure tests for Tasks 1–4.
- **Create** `tests/test_training_replay_capture_search_contract.py`, the Task 5 counter probe.
- **Create** `tests/test_training_replay_capture_wiring.py`, the Tasks 6–8 seam tests.
- **Modify** `scripts/GPU/alphazero/self_play.py`. `play_game` gets a last kwarg, `training_capture`, and the hook calls (Task 6).
- **Modify** `scripts/GPU/alphazero/ipc_messages.py`. `GameComplete` gets a last optional field, `capture_receipt` (Task 7).
- **Modify** `scripts/GPU/alphazero/self_play_worker.py`. Workers build a `DecisionCapture` per game, publish, and attach the receipt (Task 7).
- **Modify** `scripts/GPU/alphazero/trainer.py`. `run_parallel_selfplay` verifies and finalizes (Task 7), and `train()` gets its serial seam and model binding (Task 8).

---

### Task 0: Baseline before any edit

**Files:** none (scratch logs only).

- [ ] **Step 1: Record the regression baseline on the real tree.**
  Use the T1j regression command from the operational playbook (memory `t1j-procedures`), run with `bash -c` in the background. Save the log to `<scratchpad>/rc_base.log` and extract the failure set:

  ```bash
  grep -E "^(FAILED|ERROR) " <scratchpad>/rc_base.log | sed -E 's/ - .*//' | sort -u > <scratchpad>/rc_base_fail.txt
  ```

  Expected: 3,501 passed, and a failure set equal to the 30-id baseline (`<scratchpad>/base30c.txt` or memory `regression-baseline-30-ids`).
- [ ] **Step 2: Record a seam baseline.**

  ```bash
  .venv/bin/python -m pytest tests/test_self_play.py tests/test_self_play_per_move_capture.py tests/test_frozen_opponent_seam.py tests/test_frozen_opponent_transport.py tests/test_self_play_closeout_diagnostics.py tests/test_goal_completion_save_load.py tests/test_game_saver_per_game_fields.py tests/test_replay_warmup.py -q -p no:cacheprovider -rfE > <scratchpad>/seam_base.log 2>&1; echo $?
  ```

  Save the pass count and the failure set. Every later task re-runs this selection and must reproduce the same failure set.

---

### Task 1: Canonical encodings, digests and RNG state

**Files:**
- Create: `scripts/GPU/alphazero/training_replay_capture.py`
- Test: `tests/test_training_replay_capture.py`

**Interfaces:**
- Produces:
  - constants `SCHEMA`, `MODEL_DIGEST_VERSION`, `SOURCE_KIND`, `BOARD`, `CAP_PLIES`, `CONTEXT_MAX_BYTES`, `GAME_META_MAX_BYTES`, `DEFAULT_GAME_MAX_BYTES`, `FIXTURE_PREFIX`, `REASONS`, `TRANSFORMS`;
  - `class CaptureError(RuntimeError)`;
  - `canonical_bytes(obj) -> bytes`;
  - `sha256_hex(data: bytes) -> str`;
  - `state_digest(state) -> str`;
  - `model_state_digest(tensors: Mapping[str, np.ndarray]) -> str`;
  - `encode_rng_state(rng: random.Random) -> dict`;
  - `decode_rng_state(d: Mapping) -> tuple`.

- [ ] **Step 1: Write the failing tests**

```python
"""Pure tests for training_replay_capture (spec 2026-10-11). Hand-authored 24x24 fixtures only; no MLX,
no model, no agent-generated game."""
import json
import random
import struct
import hashlib

import numpy as np
import pytest

from scripts.GPU.alphazero import training_replay_capture as C
from scripts.GPU.alphazero.game.twixt_state import TwixtState


def _state(moves=(), start="red"):
    s = TwixtState(active_size=24, to_move=start, max_plies_limit=280)
    for m in moves:
        s = s.apply_move(tuple(m))
    return s


def test_capture_error_rides_the_workers_existing_fail_closed_path():
    # self_play_worker_main forwards only BrokenPipeError/EOFError/RuntimeError as worker_error
    assert issubclass(C.CaptureError, RuntimeError)


def test_canonical_bytes_are_sorted_compact_utf8_and_refuse_nan():
    assert C.canonical_bytes({"b": 1, "a": "é"}) == '{"a":"é","b":1}'.encode("utf-8")
    with pytest.raises(ValueError):
        C.canonical_bytes({"x": float("nan")})


def test_state_digest_is_independent_of_dict_and_set_order_and_includes_the_cap():
    s = _state([(5, 5), (10, 10), (7, 6)])           # red 5,5 ; black 10,10 ; red 7,6 bridges to 5,5
    assert s.bridges, "fixture must contain a bridge"
    body = {"board_size": 24, "active_size": 24, "to_move": "black", "ply": 3, "max_plies_limit": 280,
            "pegs": [[5, 5, "red"], [7, 6, "red"], [10, 10, "black"]],
            "bridges": [[[5, 5], [7, 6]]]}
    expected = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    assert C.state_digest(s) == expected
    capless = TwixtState(active_size=24, to_move=s.to_move, pegs=dict(s.pegs), bridges=set(s.bridges),
                         ply=s.ply, max_plies_limit=None)
    assert C.state_digest(capless) != expected       # the cap is part of the identity


def test_model_state_digest_matches_an_independent_byte_layout():
    t = {"b.bias": np.array([1.5, -2.0], dtype=np.float32),
         "a.running_mean": np.arange(6, dtype=np.float32).reshape(2, 3)}
    h = hashlib.sha256()
    h.update(b"named-tensors/1\x00")
    for name in ("a.running_mean", "b.bias"):                      # lexicographic
        a = t[name]
        header = json.dumps({"dtype": "<f4", "name": name, "shape": list(a.shape)}, sort_keys=True,
                            separators=(",", ":")).encode()
        data = a.astype("<f4").tobytes(order="C")
        h.update(struct.pack("<Q", len(header)) + header + struct.pack("<Q", len(data)) + data)
    assert C.model_state_digest(t) == h.hexdigest()


@pytest.mark.parametrize("bad", [np.array(["x"], dtype=object),
                                 np.zeros(2, dtype=[("a", "<f4")]),
                                 np.array([1 + 2j], dtype=np.complex64)])
def test_model_state_digest_refuses_unsupported_dtypes(bad):
    with pytest.raises(C.CaptureError, match="dtype"):
        C.model_state_digest({"w": bad})


def test_model_state_digest_sees_one_changed_running_statistic():
    a = {"bn.running_var": np.ones(4, dtype=np.float32)}
    b = {"bn.running_var": np.array([1, 1, 1, 1.0000001], dtype=np.float32)}
    assert C.model_state_digest(a) != C.model_state_digest(b)


def test_rng_state_round_trips_without_drawing():
    r = random.Random(7)
    r.random(); r.gauss(0, 1)                                      # leaves a cached gauss_next
    before = r.getstate()
    enc = C.encode_rng_state(r)
    assert r.getstate() == before                                  # observation only
    json.dumps(enc, allow_nan=False)
    r2 = random.Random()
    r2.setstate(C.decode_rng_state(enc))
    assert [r2.random() for _ in range(3)] == [r.random() for _ in range(3)]


def test_rng_state_refuses_an_unknown_algorithm():
    enc = C.encode_rng_state(random.Random(1))
    with pytest.raises(C.CaptureError, match="algorithm"):
        C.decode_rng_state({**enc, "algorithm": "numpy-pcg64"})
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: collection error, `ModuleNotFoundError: ... training_replay_capture`.

- [ ] **Step 3: Write the minimal implementation**

```python
"""Durable training replay capture -- schema twixt-training-capture/1 (the PURE part).

Spec: docs/superpowers/specs/2026-10-11-training-replay-capture-design.md. Plan:
docs/superpowers/plans/2026-10-11-training-replay-capture.md.

Imports no MLX, mcts, self_play or evaluator; instantiates no agent; reserves no seed. Callers pass plain
values (states, counts, numpy arrays). Every failure is a CaptureError, a RuntimeError, so a worker's
existing fail-closed handler forwards it to the parent (plan R1).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import struct
import time
from typing import Any, Mapping

import numpy as np

SCHEMA = "twixt-training-capture/1"
MODEL_DIGEST_VERSION = "named-tensors/1"
SOURCE_KIND = "native_self_play"
BOARD = 24
CAP_PLIES = 280
CONTEXT_MAX_BYTES = 1 << 20
GAME_META_MAX_BYTES = 64 << 10
DEFAULT_GAME_MAX_BYTES = 8 << 20
FIXTURE_PREFIX = "fixture:"
REASONS = ("win", "board_full", "state_cap")
TRANSFORMS = ("identity", "mirror_lr")
_DTYPE_KINDS = "biuf"                       # bool, signed, unsigned, float -- nothing else is digested


class CaptureError(RuntimeError):
    """An enabled capture cannot be completed faithfully; nothing is finalized."""


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def state_digest(state) -> str:
    body = {"board_size": state.board_size, "active_size": state.active_size, "to_move": state.to_move,
            "ply": state.ply, "max_plies_limit": state.max_plies_limit,
            "pegs": sorted([r, c, col] for (r, c), col in state.pegs.items()),
            "bridges": sorted(sorted([list(a), list(b)]) for a, b in state.bridges)}
    return sha256_hex(canonical_bytes(body))


def model_state_digest(tensors: Mapping[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    h.update(MODEL_DIGEST_VERSION.encode("utf-8") + b"\x00")
    for name in sorted(tensors):
        a = tensors[name]
        if not isinstance(a, np.ndarray) or a.dtype.fields is not None or a.dtype.kind not in _DTYPE_KINDS:
            raise CaptureError(f"{name}: unsupported dtype {getattr(a, 'dtype', type(a))!r}")
        dt = a.dtype.newbyteorder("<") if a.dtype.itemsize > 1 else a.dtype
        data = np.ascontiguousarray(a, dtype=dt).tobytes(order="C")
        header = canonical_bytes({"name": name, "shape": list(a.shape), "dtype": dt.str})
        h.update(struct.pack("<Q", len(header)) + header + struct.pack("<Q", len(data)) + data)
    return h.hexdigest()


def encode_rng_state(rng: random.Random) -> dict:
    version, internal, gauss_next = rng.getstate()          # observation: draws nothing
    if gauss_next is not None and not math.isfinite(gauss_next):
        raise CaptureError("rng: a non-finite cached Gaussian")
    return {"algorithm": "python-random", "python_version": platform.python_version(),
            "state_version": version, "internal_state": list(internal), "gauss_next": gauss_next}


def decode_rng_state(d: Mapping[str, Any]) -> tuple:
    if d.get("algorithm") != "python-random":
        raise CaptureError(f"rng: unknown algorithm {d.get('algorithm')!r}")
    return (d["state_version"], tuple(d["internal_state"]), d["gauss_next"])
```

  Note for the implementer: numpy's `dtype.str` already includes the kind and width (`"<f4"`, `"|u1"`, `"|b1"`). Keep it as the recorded `dtype`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/training_replay_capture.py tests/test_training_replay_capture.py
git commit -m "Capture 1/8: canonical encodings, state/model digests, reversible RNG state (pure)"
```

---

### Task 2: Context, supported-configuration contract, per-game accumulator

**Files:**
- Modify: `scripts/GPU/alphazero/training_replay_capture.py`
- Test: `tests/test_training_replay_capture.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `@dataclass(frozen=True) CaptureRequest(run_id: str, phase_id: str, iteration: int, capture_dir: str, scheduled_game_ids: tuple, family_assignment: Mapping[str, str], authorization_identity: str, game_max_bytes: int, phase_max_bytes: int)`;
  - `check_supported(cfg: Mapping) -> None`;
  - `build_context(request, *, code_identity, rules, models, configuration, runtime) -> dict`;
  - `validate_context(ctx, *, allow_fixture=False) -> None`;
  - `class DecisionCapture` with hooks `begin_decision`, `after_search`, `note_training_row`, `before_selection`, `after_selection` and `finish`, and the attribute `envelope`;
  - `reason_of(winner, draw_reason) -> str`.

The keys in `check_supported`'s `cfg` mapping (built by the trainer in Task 8, and by tests here) are exactly these:
`board_size, active_size, max_moves, start_empty, automatic_links, link_removal, own_crossing_forbidden, opponent_crossing_forbidden, swap, resign_enabled, adjudicate_enabled, td1_visit_forcing_enabled`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_training_replay_capture.py`)

```python
from scripts.GPU.alphazero import self_play as SP          # constants only; no game is played here

GOOD_CFG = dict(board_size=24, active_size=24, max_moves=280, start_empty=True, automatic_links=True,
                link_removal=False, own_crossing_forbidden=True, opponent_crossing_forbidden=True, swap=False,
                resign_enabled=False, adjudicate_enabled=False, td1_visit_forcing_enabled=False)


@pytest.mark.parametrize("key,bad", [("board_size", 12), ("active_size", 16), ("max_moves", 200),
                                     ("start_empty", False), ("link_removal", True), ("swap", True),
                                     ("own_crossing_forbidden", False), ("resign_enabled", True),
                                     ("adjudicate_enabled", True), ("td1_visit_forcing_enabled", True)])
def test_unsupported_configurations_refuse_by_name(key, bad):
    C.check_supported(GOOD_CFG)
    with pytest.raises(C.CaptureError, match=key):
        C.check_supported({**GOOD_CFG, key: bad})


def test_a_missing_configuration_key_refuses():
    cfg = dict(GOOD_CFG); cfg.pop("swap")
    with pytest.raises(C.CaptureError, match="swap"):
        C.check_supported(cfg)


def test_reason_mapping_is_pinned_to_self_plays_constants():
    assert C.reason_of("red", None) == "win"
    assert C.reason_of(None, SP.DRAW_STATE_CAP) == "state_cap"
    assert C.reason_of(None, SP.DRAW_BOARD_FULL) == "board_full"
    for bad in (SP.DRAW_UNKNOWN, SP.DRAW_TIMEOUT, SP.RESIGN, SP.ADJUDICATED):
        with pytest.raises(C.CaptureError):
            C.reason_of("red" if bad in (SP.RESIGN, SP.ADJUDICATED) else None, bad)


def fixture_request(**kw):
    base = dict(run_id="fixture:run", phase_id="fixture:phase", iteration=0, capture_dir="unused",
                scheduled_game_ids=(0, 1), family_assignment={"0": "fixture:f0", "1": "fixture:f1"},
                authorization_identity="fixture:auth", game_max_bytes=C.DEFAULT_GAME_MAX_BYTES,
                phase_max_bytes=64 << 20)
    base.update(kw)
    return C.CaptureRequest(**base)


def fixture_context(models=None, request=None):
    models = models or {"learner": {"model_id": "fixture:model-A", "state_digest": "0" * 64,
                                    "snapshot_sha256": "1" * 64, "architecture_digest": "2" * 64,
                                    "encoder_digest": "3" * 64, "inference_dtype": "float32",
                                    "verification": "fixture"}}
    return C.build_context(request or fixture_request(),
                           code_identity={"commit": "fixture:commit", "files": {"fixture.py": "4" * 64}},
                           rules=C.rules_record("fixture:" + "5" * 64), models=models,
                           configuration={"fixture": True, "check": GOOD_CFG}, runtime={"python": "fixture"})


def test_context_validates_and_production_rejects_the_fixture_namespace():
    ctx = fixture_context()
    C.validate_context(ctx, allow_fixture=True)
    with pytest.raises(C.CaptureError, match="fixture"):
        C.validate_context(ctx, allow_fixture=False)


def test_context_refuses_a_game_without_a_family_and_an_oversized_context():
    with pytest.raises(C.CaptureError, match="family"):
        fixture_context(request=fixture_request(family_assignment={"0": "fixture:f0"}))
    with pytest.raises(C.CaptureError, match="1 MiB"):
        fixture_context(models={"learner": {"model_id": "fixture:" + "x" * (C.CONTEXT_MAX_BYTES + 1)}})
```

The accumulator tests are driven by a hand-scripted "search", meaning a fake root object with `children` and `visit_count`:

```python
class _Node:
    def __init__(self, visits=0): self.visit_count = visits


def _child_visits(counts_by_move):
    """What self_play passes: a list aligned to state.legal_moves()."""
    return counts_by_move


def _one_decision(cap, state, *, before, after, root_before, root_after, model="fixture:model-A",
                  learner=True, selection=None, adjustment=None, move=None, forced=(0, 0)):
    legal = state.legal_moves()
    cap.begin_decision(state=state, child_visits_before=[before.get(m, 0) for m in legal],
                       root_visits_before=root_before, model_id=model, learner_side=learner,
                       forced_total=forced[0], configured_simulations=4,
                       rngs={"learner": random.Random(1)})
    counts = {m: after.get(m, 0) for m in legal}
    cap.after_search(visit_counts=counts, root_value=0.25, root_visits_after=root_after, forced_total=forced[1])
    sel = counts if selection is None else selection
    cap.before_selection(selection_counts=sel, adjustment=adjustment)
    move = move or max(sel, key=sel.get)
    cap.after_selection(move=move)
    return move


def _capture(game_id=0):
    ctx = fixture_context()
    return C.DecisionCapture(context=ctx, context_sha256=C.sha256_hex(C.canonical_bytes(ctx)),
                             game_id=game_id, family_id=f"fixture:f{game_id}", colour_arm=None, worker_id=None,
                             execution_mode="serial",
                             seed_provenance={"game_seed": 11, "derivation": "serial:master_rng.randint/1",
                                              "parent_seed_identity": "fixture:master"},
                             game_rng=random.Random(11))


def test_inherited_visits_keep_cumulative_after_and_exact_before():
    s = _state()
    cap = _capture()
    _one_decision(cap, s, before={(5, 5): 3}, after={(5, 5): 6, (6, 6): 1}, root_before=4, root_after=8)
    row = cap.rows[0]
    i, j = row["legal_moves"].index([5, 5]), row["legal_moves"].index([6, 6])
    assert (row["child_visits_before"][i], row["child_visits_after"][i]) == (3, 6)
    assert row["child_visits_after"][j] == 1 and sum(row["child_visits_after"]) == 7
    assert (row["root_visits_before"], row["root_visits_after"], row["completed_simulations"]) == (4, 8, 4)
    # spec §10 "Inherited visits": a sum(after) == fresh-budget assertion would be wrong here
    assert sum(row["child_visits_after"]) != row["configured_simulations"]


def test_selection_adjustment_never_touches_the_captured_search_counts():
    s = _state()
    cap = _capture()
    after = {(5, 5): 3, (6, 6): 1}
    counts = {m: after.get(m, 0) for m in s.legal_moves()}
    legal = s.legal_moves()
    cap.begin_decision(state=s, child_visits_before=[0] * len(legal), root_visits_before=0,
                       model_id="fixture:model-A", learner_side=True, forced_total=0, configured_simulations=4,
                       rngs={"learner": random.Random(1)})
    cap.after_search(visit_counts=counts, root_value=0.0, root_visits_after=4, forced_total=0)
    counts[(5, 5)] = 999                                          # a later mutation of the source dict
    adjusted = dict(counts); adjusted[(6, 6)] = 1000
    cap.before_selection(selection_counts=adjusted, adjustment={"overrode_to": "endpoint"})
    cap.after_selection(move=(6, 6))
    row = cap.rows[0]
    assert row["child_visits_after"][legal.index((5, 5))] == 3     # owned copy
    assert row["selection_counts"][legal.index((6, 6))] == 1000
    assert row["selected_move"] == [6, 6] and row["selection_adjustment"] == {"overrode_to": "endpoint"}


def test_search_counts_must_cover_exactly_the_legal_set():
    s = _state()
    cap = _capture()
    legal = s.legal_moves()
    cap.begin_decision(state=s, child_visits_before=[0] * len(legal), root_visits_before=0,
                       model_id="fixture:model-A", learner_side=True, forced_total=0, configured_simulations=4,
                       rngs={"learner": random.Random(1)})
    counts = {m: 0 for m in legal[:-1]}
    with pytest.raises(C.CaptureError, match="legal"):
        cap.after_search(visit_counts=counts, root_value=0.0, root_visits_after=4, forced_total=0)


def test_zero_mass_after_search_invalidates_capture():
    s = _state()
    cap = _capture()
    with pytest.raises(C.CaptureError, match="zero"):
        _one_decision(cap, s, before={}, after={}, root_before=0, root_after=4)


def test_forced_simulations_are_refused_in_v1():
    s = _state()
    cap = _capture()
    with pytest.raises(C.CaptureError, match="forced"):
        _one_decision(cap, s, before={}, after={(5, 5): 4}, root_before=0, root_after=4, forced=(0, 1))
```

`finish` is tested in Task 3 together with the reader, because a finished envelope is exactly what the reader validates.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: FAIL on `AttributeError: ... has no attribute 'check_supported'` and similar.

- [ ] **Step 3: Write the minimal implementation** (append to the module)

```python
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

_SUPPORTED = {"board_size": BOARD, "active_size": BOARD, "max_moves": CAP_PLIES, "start_empty": True,
              "automatic_links": True, "link_removal": False, "own_crossing_forbidden": True,
              "opponent_crossing_forbidden": True, "swap": False, "resign_enabled": False,
              "adjudicate_enabled": False, "td1_visit_forcing_enabled": False}
_REASON = {"terminal_state_cap": "state_cap", "terminal_board_full": "board_full"}


def check_supported(cfg: Mapping[str, Any]) -> None:
    for key, want in _SUPPORTED.items():
        if key not in cfg:
            raise CaptureError(f"{key}: missing from the generation configuration")
        if type(cfg[key]) is not type(want) or cfg[key] != want:
            raise CaptureError(f"{key}: {cfg[key]!r} is not supported by {SCHEMA} (needs {want!r})")


def reason_of(winner: Optional[str], draw_reason: Optional[str]) -> str:
    if winner is not None:
        if draw_reason is not None:
            raise CaptureError(f"terminal reason: a winner with draw reason {draw_reason!r} (resign/adjudicated?)")
        return "win"
    if draw_reason not in _REASON:
        raise CaptureError(f"terminal reason: {draw_reason!r} is not a supported V1 ending")
    return _REASON[draw_reason]


def rules_record(rules_source_sha256: str) -> dict:
    return {"board_size": BOARD, "active_size": BOARD, "automatic_links": True, "link_removal": False,
            "own_crossing_forbidden": True, "opponent_crossing_forbidden": True, "swap": False,
            "max_plies": CAP_PLIES, "start": "empty", "rules_source_sha256": rules_source_sha256}


@dataclass(frozen=True)
class CaptureRequest:
    run_id: str
    phase_id: str
    iteration: int
    capture_dir: str
    scheduled_game_ids: tuple
    family_assignment: Mapping[str, str]
    authorization_identity: str
    game_max_bytes: int
    phase_max_bytes: int


def build_context(request: CaptureRequest, *, code_identity, rules, models, configuration, runtime) -> dict:
    ids = list(request.scheduled_game_ids)
    if not ids or len(set(ids)) != len(ids) or any(type(g) is not int or g < 0 for g in ids):
        raise CaptureError("scheduled_game_ids: a non-empty set of distinct non-negative ints is required")
    if set(request.family_assignment) != {str(g) for g in ids}:
        raise CaptureError("family_assignment: every scheduled game needs exactly one family")
    if not (0 < request.game_max_bytes <= DEFAULT_GAME_MAX_BYTES) or request.phase_max_bytes <= 0:
        raise CaptureError("limits: positive byte limits are required (per game at most 8 MiB)")
    ctx = {"schema": SCHEMA, "run_id": request.run_id, "phase_id": request.phase_id,
           "iteration": request.iteration, "source_kind": SOURCE_KIND, "scheduled_game_ids": sorted(ids),
           "family_assignment": dict(request.family_assignment),
           "authorization_identity": request.authorization_identity, "code_identity": code_identity,
           "rules": rules, "models": models, "configuration": configuration,
           "limits": {"scheduled_games": len(ids), "game_max_bytes": request.game_max_bytes,
                      "phase_max_bytes": request.phase_max_bytes, "context_max_bytes": CONTEXT_MAX_BYTES,
                      "game_meta_max_bytes": GAME_META_MAX_BYTES},
           "runtime": runtime}
    if len(canonical_bytes(ctx)) > CONTEXT_MAX_BYTES:
        raise CaptureError("context: exceeds 1 MiB")
    return ctx


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield str(k); yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def validate_context(ctx: Mapping[str, Any], *, allow_fixture: bool = False) -> None:
    if ctx.get("schema") != SCHEMA or ctx.get("source_kind") != SOURCE_KIND:
        raise CaptureError("context: wrong schema or source kind")
    for key in ("run_id", "phase_id", "iteration", "scheduled_game_ids", "family_assignment",
                "authorization_identity", "code_identity", "rules", "models", "configuration", "limits", "runtime"):
        if ctx.get(key) in (None, "", [], {}):
            raise CaptureError(f"context: {key} is missing")
    check_supported(ctx["configuration"]["check"])
    if not allow_fixture and any(s.startswith(FIXTURE_PREFIX) for s in _strings(ctx)):
        raise CaptureError("context: a fixture identity is not accepted in production")
    if len(canonical_bytes(ctx)) > CONTEXT_MAX_BYTES:
        raise CaptureError("context: exceeds 1 MiB")
```

  The `configuration` mapping always contains `"check"`, the exact `check_supported` mapping, next to the resolved MCTS settings. The context therefore carries the evidence for its own eligibility.

```python
class DecisionCapture:
    """One game's accumulator. Hooks are called by play_game in this order per decision:
    begin_decision -> after_search -> [note_training_row ...] -> before_selection -> after_selection;
    finish once at the end. Every value is copied on entry; nothing here draws from any RNG."""

    def __init__(self, *, context, context_sha256, game_id, family_id, colour_arm, worker_id,
                 execution_mode, seed_provenance, game_rng):
        if execution_mode not in ("serial", "worker"):
            raise CaptureError(f"execution_mode {execution_mode!r}")
        if game_id not in context["scheduled_game_ids"]:
            raise CaptureError(f"game {game_id} is not scheduled in this phase")
        if context["family_assignment"].get(str(game_id)) != family_id:
            raise CaptureError(f"game {game_id}: family {family_id!r} is not its assigned family")
        if seed_provenance.get("game_seed") is None:
            raise CaptureError("rng_provenance: the actual game seed is missing")
        self.context, self._ctx_sha = context, context_sha256
        self._t0 = time.perf_counter()
        self.ids = {"run_id": context["run_id"], "phase_id": context["phase_id"],
                    "iteration": context["iteration"], "game_id": game_id, "family_id": family_id,
                    "colour_arm": colour_arm, "worker_id": worker_id, "execution_mode": execution_mode}
        self._rng = {"seed": dict(seed_provenance), "at_game_entry": encode_rng_state(game_rng),
                     "at_first_search": None}
        self.rows: List[dict] = []
        self._open: Optional[dict] = None
        self._legal: List[Tuple[int, int]] = []
        self._refs: Dict[int, Tuple[Any, str, str]] = {}
        self.envelope: Optional[dict] = None

    def begin_decision(self, *, state, child_visits_before, root_visits_before, model_id, learner_side,
                       forced_total, configured_simulations, rngs):
        if self._open is not None or self.envelope is not None:
            raise CaptureError("a decision is already open, or the game is finished")
        if state.ply != len(self.rows):
            raise CaptureError(f"ply {state.ply} but {len(self.rows)} rows captured")
        legal = [tuple(m) for m in state.legal_moves()]
        if len(child_visits_before) != len(legal):
            raise CaptureError("child_visits_before is not aligned with the legal order")
        if self._rng["at_first_search"] is None:
            self._rng["at_first_search"] = {k: encode_rng_state(r) for k, r in sorted(rngs.items())}
        self._legal = legal
        self._open = {"row_id": f"{self.ids['game_id']}:{state.ply}", "ply": state.ply,
                      "to_move": state.to_move, "model_id": model_id, "learner_side": bool(learner_side),
                      "state_sha256": state_digest(state), "legal_moves": [list(m) for m in legal],
                      "child_visits_before": [int(v) for v in child_visits_before],
                      "root_visits_before": int(root_visits_before),
                      "configured_simulations": int(configured_simulations), "_forced0": int(forced_total)}

    def after_search(self, *, visit_counts, root_value, root_visits_after, forced_total):
        row = self._need_open()
        if set(visit_counts) != set(self._legal) or len(visit_counts) != len(self._legal):
            raise CaptureError(f"row {row['row_id']}: search counts do not cover exactly the legal set")
        after = [int(visit_counts[m]) for m in self._legal]
        if sum(after) <= 0:
            raise CaptureError(f"row {row['row_id']}: zero total after-visits supply no policy target")
        forced = int(forced_total) - row.pop("_forced0")
        if forced != 0:
            raise CaptureError(f"row {row['row_id']}: forced simulations are not supported in V1 (plan R4)")
        rv = float(root_value)
        if not math.isfinite(rv):
            raise CaptureError(f"row {row['row_id']}: non-finite root value")
        row.update({"child_visits_after": after, "root_visits_after": int(root_visits_after),
                    "completed_simulations": int(root_visits_after) - row["root_visits_before"],
                    "forced_simulations": forced, "root_value": rv})

    def note_training_row(self, obj, transform: str):
        row = self._need_open()
        if transform not in TRANSFORMS or id(obj) in self._refs:
            raise CaptureError(f"row {row['row_id']}: bad or repeated training-row reference")
        self._refs[id(obj)] = (obj, row["row_id"], transform)       # holding obj pins its id

    def before_selection(self, *, selection_counts, adjustment):
        row = self._need_open()
        if set(selection_counts) != set(self._legal):
            raise CaptureError(f"row {row['row_id']}: selection counts are not over the legal set")
        row["selection_counts"] = [int(selection_counts[m]) for m in self._legal]
        row["selection_adjustment"] = None if adjustment is None else json.loads(canonical_bytes(adjustment))

    def after_selection(self, *, move):
        row = self._need_open()
        if "selection_counts" not in row or tuple(move) not in self._legal:
            raise CaptureError(f"row {row['row_id']}: selection not observed, or an illegal move")
        row["selected_move"] = [int(move[0]), int(move[1])]
        self.rows.append(row)
        self._open = None

    def _need_open(self) -> dict:
        if self._open is None:
            raise CaptureError("no decision is open")
        return self._open
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/training_replay_capture.py tests/test_training_replay_capture.py
git commit -m "Capture 2/8: context, supported-configuration contract, per-decision accumulator (pure)"
```

---

### Task 3: Finishing an envelope, and the strict reader

**Files:**
- Modify: `scripts/GPU/alphazero/training_replay_capture.py`
- Test: `tests/test_training_replay_capture.py`

**Interfaces:**
- Consumes: Tasks 1–2.
- Produces:
  - `DecisionCapture.finish(*, move_history, start_player, models_by_colour, learner_player, winner, draw_reason, final_state, positions_before_cap, kept_positions) -> dict`;
  - `serialize_envelope(env, *, game_max_bytes) -> bytes`;
  - `validate_envelope(data: bytes, ctx: Mapping, *, context_sha256: str, allow_fixture=False) -> dict`;
  - `policy_target(row) -> list[Fraction]`;
  - `delta(row) -> list[int]`.

- [ ] **Step 1: Write the failing tests**

  Two hand-authored, engine-verified fixtures are used.

  `OWN_CROSS` is a red link (5,5)–(7,6) followed by red pegs at (5,6) and (7,5). Their knight link would cross red's own link, so the engine must not create it. This was verified with `TwixtState` while writing the plan: the final bridge set is exactly `{((5, 5), (7, 6))}`. Every row's scripted `after` counts include zeros.

```python
from fractions import Fraction

OWN_CROSS = [(5, 5), (10, 10), (7, 6), (10, 12), (5, 6), (12, 10), (7, 5)]
EXPECTED_OWN_CROSS_BRIDGES = {((5, 5), (7, 6))}             # (5,6)-(7,5) is blocked by red's own link


def _scripted(moves):
    """One row per move; before = k visits on the played move (inheritance), after = before + 4."""
    cap = _capture()
    s = _state()
    for k, m in enumerate(moves):
        _one_decision(cap, s, before={m: k}, after={m: k + 4}, root_before=k, root_after=k + 4, move=m)
        s = s.apply_move(m)
    return cap, s


def test_rule_reconstruction_fixture_really_contains_a_blocked_own_crossing():
    s = _state(OWN_CROSS)
    assert s.bridges == EXPECTED_OWN_CROSS_BRIDGES
    assert s.to_move == "black" and s.ply == 7


def test_rows_replay_through_the_engine_including_the_blocked_crossing():
    cap, s = _scripted(OWN_CROSS)
    final = C.check_rows(cap.rows, OWN_CROSS, "red", {"red": "fixture:model-A", "black": "fixture:model-A"}, None)
    assert final.bridges == EXPECTED_OWN_CROSS_BRIDGES and C.state_digest(final) == C.state_digest(s)


def test_full_target_round_trip_keeps_every_zero_and_an_exact_rational_target():
    cap, _ = _scripted(OWN_CROSS)
    row = json.loads(C.canonical_bytes(cap.rows[2]))                    # through JSON and back
    assert row["child_visits_after"].count(0) == len(row["legal_moves"]) - 1
    total = sum(row["child_visits_after"])
    assert C.policy_target(row) == [Fraction(v, total) for v in row["child_visits_after"]]
    assert C.delta(row) == [a - b for a, b in zip(row["child_visits_after"], row["child_visits_before"])]
    assert sum(C.delta(row)) == 4 and total == 6                         # 2 inherited + 4 new


def _finish(cap, s, history, *, winner=None, draw_reason=None, kept=None, before_cap=None,
            models_by_colour=None, learner_player=None):
    return cap.finish(move_history=history, start_player="red",
                      models_by_colour=models_by_colour or {"red": "fixture:model-A", "black": "fixture:model-A"},
                      learner_player=learner_player, winner=winner, draw_reason=draw_reason, final_state=s,
                      positions_before_cap=before_cap or [], kept_positions=kept or [])


def _ctx_and_sha():
    ctx = fixture_context()
    return ctx, C.sha256_hex(C.canonical_bytes(ctx))


def test_a_state_cap_claimed_before_ply_280_is_rejected():
    cap, s = _scripted(OWN_CROSS)
    env = _finish(cap, s, OWN_CROSS, draw_reason=SP.DRAW_STATE_CAP)
    ctx, sha = _ctx_and_sha()
    with pytest.raises(C.CaptureError, match="state_cap"):
        C.validate_envelope(C.serialize_envelope(env, game_max_bytes=C.DEFAULT_GAME_MAX_BYTES), ctx,
                            context_sha256=sha, allow_fixture=True)


def test_serial_and_worker_capture_paths_give_the_same_semantic_envelope():
    """Spec §10 'Serial/worker envelope equivalence': one scripted decision list through both modes."""
    envs = []
    for mode, wid in (("serial", None), ("worker", 0)):
        ctx = fixture_context()
        cap = C.DecisionCapture(context=ctx, context_sha256=C.sha256_hex(C.canonical_bytes(ctx)), game_id=0,
                                family_id="fixture:f0", colour_arm=None, worker_id=wid, execution_mode=mode,
                                seed_provenance={"game_seed": 11, "derivation": "fixture",
                                                 "parent_seed_identity": "fixture:master"},
                                game_rng=random.Random(11))
        s = _state()
        for k, m in enumerate(OWN_CROSS):
            _one_decision(cap, s, before={m: k}, after={m: k + 4}, root_before=k, root_after=k + 4, move=m)
            s = s.apply_move(m)
        env = _finish(cap, s, OWN_CROSS, draw_reason=SP.DRAW_STATE_CAP)
        envs.append({k: v for k, v in env.items() if k not in ("execution_mode", "worker_id", "capture_summary")})
    assert envs[0] == envs[1]
```

  Use a **real terminal** for the reader's positive path. The cheapest is a cap game: 280 scripted plies of legal moves with deterministic choices (each row moves the first legal move). That is pure and fast. Build it with a helper that loops `s.legal_moves()[0]` until `s.ply == 280` or `s.winner()` is not None, and assert which ending happened before checking it:

```python
def _first_legal_game():
    cap = _capture()
    s = _state()
    history = []
    while not s.is_terminal():
        m = s.legal_moves()[0]
        _one_decision(cap, s, before={}, after={m: 4}, root_before=0, root_after=4, move=m)
        history.append(m)
        s = s.apply_move(m)
    winner = s.winner()
    draw = None if winner else (SP.DRAW_STATE_CAP if s.ply >= 280 else SP.DRAW_BOARD_FULL)
    return cap, s, history, winner, draw


def test_reader_accepts_a_complete_pure_game_and_recomputes_every_row():
    cap, s, history, winner, draw = _first_legal_game()
    env = _finish(cap, s, history, winner=winner, draw_reason=draw)
    ctx, sha = _ctx_and_sha()
    data = C.serialize_envelope(env, game_max_bytes=C.DEFAULT_GAME_MAX_BYTES)
    out = C.validate_envelope(data, ctx, context_sha256=sha, allow_fixture=True)
    assert out["outcome"]["final_ply"] == len(out["rows"]) == len(out["move_history"]) == s.ply
    assert all(r["z"] == (0 if winner is None else (1 if r["to_move"] == winner else -1)) for r in out["rows"])


@pytest.mark.parametrize("corrupt", [
    "extra_legal", "missing_legal", "reordered_counts", "negative", "fractional", "bool_count",
    "decreasing", "zero_mass", "wrong_state", "wrong_mover", "wrong_outcome", "wrong_context",
    "wrong_model", "truncated", "nan_value", "duplicate_row", "selected_not_history",
])
def test_corruption_fails_explicitly(corrupt):
    cap, s, history, winner, draw = _first_legal_game()
    env = json.loads(C.serialize_envelope(_finish(cap, s, history, winner=winner, draw_reason=draw),
                                          game_max_bytes=C.DEFAULT_GAME_MAX_BYTES))
    ctx, sha = _ctx_and_sha()
    r = env["rows"][3]
    if corrupt == "extra_legal":        r["legal_moves"].append([0, 0]); [r[k].append(0) for k in
                                         ("child_visits_before", "child_visits_after", "selection_counts")]
    elif corrupt == "missing_legal":    [r[k].pop() for k in ("legal_moves", "child_visits_before",
                                         "child_visits_after", "selection_counts")]
    elif corrupt == "reordered_counts": r["child_visits_after"].reverse()
    elif corrupt == "negative":         r["child_visits_before"][0] = -1
    elif corrupt == "fractional":       r["child_visits_after"][0] = 0.5
    elif corrupt == "bool_count":       r["child_visits_after"][0] = True
    elif corrupt == "decreasing":       r["child_visits_before"][r["child_visits_after"].index(4)] = 5
    elif corrupt == "zero_mass":        r["child_visits_after"] = [0] * len(r["child_visits_after"])
    elif corrupt == "wrong_state":      r["state_sha256"] = "0" * 64
    elif corrupt == "wrong_mover":      r["to_move"] = "black" if r["to_move"] == "red" else "red"
    elif corrupt == "wrong_outcome":    env["outcome"]["reason"] = next(x for x in C.REASONS
                                                                    if x != env["outcome"]["reason"])
    elif corrupt == "wrong_context":    env["context_sha256"] = "0" * 64
    elif corrupt == "wrong_model":      r["model_id"] = "fixture:model-B"
    elif corrupt == "nan_value":        r["root_value"] = float("nan")
    elif corrupt == "duplicate_row":    env["rows"].insert(4, dict(r))
    elif corrupt == "selected_not_history": env["move_history"][3] = env["move_history"][4]
    data = (json.dumps(env).encode()[:-7] if corrupt == "truncated"
            else json.dumps(env, allow_nan=True).encode())
    with pytest.raises(C.CaptureError):
        C.validate_envelope(data, ctx, context_sha256=sha, allow_fixture=True)
```

  The `reordered_counts` case can, by chance, leave a still-valid vector (for example, all zeros except a symmetric pair). The implementer uses `row 3`, where `after` has its 4 at index 0, so reversing it moves mass off the recorded selection and `selection_adjustment is None ⇒ selection_counts == after` fails. Assert that precondition in the test before corrupting.

  Model-provenance and membership tests:

```python
def test_distinct_models_on_opposite_colours_and_a_swapped_attribution_fails():
    cap = _capture()
    s = _state()
    hist = []
    for _ in range(6):
        m = s.legal_moves()[0]
        _one_decision(cap, s, before={}, after={m: 4}, root_before=0, root_after=4, move=m,
                      model="fixture:model-A" if s.to_move == "red" else "fixture:model-B",
                      learner=s.to_move == "red")
        hist.append(m); s = s.apply_move(m)
    # a 6-ply prefix is not a terminal game: validate only the per-row attribution via the reader's
    # row checker, exposed for tests as C.check_rows(env_rows, history, start, models_by_colour, learner)
    good = {"red": "fixture:model-A", "black": "fixture:model-B"}
    C.check_rows(cap.rows, hist, "red", good, "red")
    with pytest.raises(C.CaptureError, match="model"):
        C.check_rows(cap.rows, hist, "red", {"red": "fixture:model-B", "black": "fixture:model-A"}, "red")


def test_membership_names_only_learner_rows_with_their_transform_and_survives_capping():
    cap = _capture()
    s = _state()
    hist, objs = [], []
    for k in range(4):
        m = s.legal_moves()[0]
        legal = s.legal_moves()
        cap.begin_decision(state=s, child_visits_before=[0] * len(legal), root_visits_before=0,
                           model_id="fixture:model-A", learner_side=True, forced_total=0,
                           configured_simulations=4, rngs={"learner": random.Random(1)})
        counts = {x: (4 if x == m else 0) for x in legal}
        cap.after_search(visit_counts=counts, root_value=0.0, root_visits_after=4, forced_total=0)
        prim, mir = object(), object()
        cap.note_training_row(prim, "identity"); objs.append(prim)
        if k % 2:
            cap.note_training_row(mir, "mirror_lr"); objs.append(mir)
        cap.before_selection(selection_counts=counts, adjustment=None)
        cap.after_selection(move=m)
        hist.append(m); s = s.apply_move(m)
    kept = [objs[0], objs[2], objs[-1]]                     # a cap keeping 3 of 6
    member = C.membership(cap, positions_before_cap=objs, kept_positions=kept)
    assert member == {"before_cap": 6, "after_cap": 3, "rows": [
        {"source_row_id": "0:0", "transform": "identity"},
        {"source_row_id": "0:1", "transform": "mirror_lr"},
        {"source_row_id": "0:3", "transform": "mirror_lr"}]}
    with pytest.raises(C.CaptureError, match="no captured source"):
        C.membership(cap, positions_before_cap=objs, kept_positions=[object()])
```

  The same-model self-play pass case is `test_reader_accepts_a_complete_pure_game_and_recomputes_every_row` above: one model, both colours.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: FAIL on missing `finish`, `serialize_envelope`, `validate_envelope`, `check_rows`, `membership`, `policy_target` and `delta`.

- [ ] **Step 3: Write the minimal implementation**

```python
from fractions import Fraction


def membership(cap: "DecisionCapture", *, positions_before_cap, kept_positions) -> dict:
    rows = []
    for obj in kept_positions:
        ref = cap._refs.get(id(obj))
        if ref is None or ref[0] is not obj:
            raise CaptureError("a retained training row has no captured source")
        rows.append({"source_row_id": ref[1], "transform": ref[2]})
    return {"before_cap": len(positions_before_cap), "after_cap": len(kept_positions), "rows": rows}


def _finish(self, *, move_history, start_player, models_by_colour, learner_player, winner, draw_reason,
            final_state, positions_before_cap, kept_positions):
    if self._open is not None or self.envelope is not None:
        raise CaptureError("finish: a decision is open or the game was already finished")
    reason = reason_of(winner, draw_reason)
    n = len(self.rows)
    if len(move_history) != n or final_state.ply != n:
        raise CaptureError(f"finish: {n} rows, {len(move_history)} moves, final ply {final_state.ply}")
    for row in self.rows:
        row["z"] = 0 if winner is None else (1 if winner == row["to_move"] else -1)
    env = {"schema": SCHEMA, "context_sha256": self._ctx_sha, **self.ids, "rng_provenance": self._rng,
           "start_player": start_player, "models_by_colour": dict(models_by_colour),
           "learner_player": learner_player, "move_history": [list(m) for m in move_history],
           "rows": self.rows,
           "outcome": {"winner": winner, "reason": reason, "final_ply": final_state.ply,
                       "final_state_sha256": state_digest(final_state)},
           "buffer_membership": membership(self, positions_before_cap=positions_before_cap,
                                           kept_positions=kept_positions),
           "capture_summary": {"row_count": n, "legal_actions": sum(len(r["legal_moves"]) for r in self.rows),
                               "elapsed_s": round(time.perf_counter() - self._t0, 6)}}
    self.envelope = env
    return env


DecisionCapture.finish = _finish


def serialize_envelope(env: Mapping[str, Any], *, game_max_bytes: int) -> bytes:
    meta = {k: v for k, v in env.items() if k not in ("rows", "move_history")}
    if len(canonical_bytes(meta)) > GAME_META_MAX_BYTES:
        raise CaptureError("game metadata exceeds 64 KiB")
    data = canonical_bytes(env)
    if len(data) > game_max_bytes:
        raise CaptureError(f"game {env.get('game_id')}: {len(data)} bytes exceed the {game_max_bytes} limit")
    return data


def policy_target(row) -> List[Fraction]:
    total = sum(row["child_visits_after"])
    return [Fraction(v, total) for v in row["child_visits_after"]]


def delta(row) -> List[int]:
    return [a - b for a, b in zip(row["child_visits_after"], row["child_visits_before"])]


def _ints(xs, n, what, rid):
    if not isinstance(xs, list) or len(xs) != n:
        raise CaptureError(f"row {rid}: {what} has the wrong length")
    for v in xs:
        if type(v) is not int or v < 0:
            raise CaptureError(f"row {rid}: {what} holds {v!r}, not a non-negative int")


def check_rows(rows, history, start_player, models_by_colour, learner_player, *, cap=CAP_PLIES):
    """Replay `history` from the empty board, checking every row against the reconstructed state."""
    from .game.twixt_state import TwixtState          # the rules engine; numpy-only, no MLX
    s = TwixtState(active_size=BOARD, to_move=start_player, max_plies_limit=cap)
    seen = set()
    if len(rows) != len(history):
        raise CaptureError(f"{len(rows)} rows for {len(history)} moves")
    for i, (row, mv) in enumerate(zip(rows, history)):
        rid = row.get("row_id")
        if rid in seen or row.get("ply") != i:
            raise CaptureError(f"row {rid}: duplicate or out-of-order")
        seen.add(rid)
        legal = [list(m) for m in s.legal_moves()]
        if row["legal_moves"] != legal:
            raise CaptureError(f"row {rid}: legal order differs from the engine's")
        n = len(legal)
        for k in ("child_visits_before", "child_visits_after", "selection_counts"):
            _ints(row[k], n, k, rid)
        for k in ("root_visits_before", "root_visits_after", "configured_simulations",
                  "completed_simulations", "forced_simulations"):
            if type(row[k]) is not int or row[k] < 0:
                raise CaptureError(f"row {rid}: {k} is not a non-negative int")
        if any(a < b for a, b in zip(row["child_visits_after"], row["child_visits_before"])):
            raise CaptureError(f"row {rid}: a child count decreased")
        if sum(row["child_visits_after"]) == 0:
            raise CaptureError(f"row {rid}: zero after-visits")
        if row["completed_simulations"] != row["root_visits_after"] - row["root_visits_before"]:
            raise CaptureError(f"row {rid}: completed simulations disagree with the root counters")
        if row["completed_simulations"] != row["configured_simulations"] or row["forced_simulations"] != 0:
            raise CaptureError(f"row {rid}: the search-budget contract (plan R3/R4) does not hold")
        if not isinstance(row["root_value"], float) or not math.isfinite(row["root_value"]):
            raise CaptureError(f"row {rid}: root value is not a finite float")
        if row["state_sha256"] != state_digest(s) or row["to_move"] != s.to_move:
            raise CaptureError(f"row {rid}: state or mover differs from the replay")
        if row["model_id"] != models_by_colour.get(s.to_move):
            raise CaptureError(f"row {rid}: model attribution differs from models_by_colour")
        if row["learner_side"] is not (learner_player is None or s.to_move == learner_player):
            raise CaptureError(f"row {rid}: learner_side differs from learner_player")
        if row["selection_adjustment"] is None and row["selection_counts"] != row["child_visits_after"]:
            raise CaptureError(f"row {rid}: selection differs from search with no recorded adjustment")
        if row["selected_move"] != list(mv) or list(mv) not in legal:
            raise CaptureError(f"row {rid}: selected move is not the played, legal move")
        s = s.apply_move(tuple(mv))
    return s


def _no_constants(name):
    raise CaptureError(f"non-finite constant {name} in an envelope")


def validate_envelope(data: bytes, ctx: Mapping[str, Any], *, context_sha256: str,
                      allow_fixture: bool = False) -> dict:
    validate_context(ctx, allow_fixture=allow_fixture)
    if sha256_hex(canonical_bytes(ctx)) != context_sha256:
        raise CaptureError("context hash does not match the context")
    try:
        env = json.loads(data.decode("utf-8"), parse_constant=_no_constants)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CaptureError(f"unreadable envelope: {e}") from None
    if env.get("schema") != SCHEMA or env.get("context_sha256") != context_sha256:
        raise CaptureError("envelope schema or context binding is wrong")
    gid = env.get("game_id")
    if gid not in ctx["scheduled_game_ids"] or env.get("family_id") != ctx["family_assignment"].get(str(gid)):
        raise CaptureError(f"game {gid}: not scheduled, or the wrong family")
    known = {m["model_id"] for m in ctx["models"].values()}
    if set(env["models_by_colour"].values()) - known:
        raise CaptureError(f"game {gid}: a model not bound in the context")
    final = check_rows(env["rows"], [tuple(m) for m in env["move_history"]], env["start_player"],
                       env["models_by_colour"], env["learner_player"])
    out = env["outcome"]
    winner = final.winner()
    if out["final_ply"] != final.ply or out["final_state_sha256"] != state_digest(final) or out["winner"] != winner:
        raise CaptureError(f"game {gid}: outcome differs from the replay")
    if out["reason"] == "win":
        ok = winner is not None
    elif out["reason"] == "state_cap":
        ok = winner is None and final.ply == CAP_PLIES
    elif out["reason"] == "board_full":
        ok = winner is None and not final.legal_moves()
    else:
        ok = False
    if not ok:
        raise CaptureError(f"game {gid}: terminal reason {out['reason']!r} disagrees with the replay")
    for r in env["rows"]:
        want = 0 if winner is None else (1 if r["to_move"] == winner else -1)
        if r.get("z") != want or type(r.get("z")) is not int:
            raise CaptureError(f"row {r['row_id']}: z differs from the completed game")
    by_id = {r["row_id"]: r for r in env["rows"]}
    mem = env["buffer_membership"]
    if mem["after_cap"] != len(mem["rows"]) or mem["after_cap"] > mem["before_cap"]:
        raise CaptureError(f"game {gid}: membership cap counts are inconsistent")
    for m in mem["rows"]:
        src = by_id.get(m["source_row_id"])
        if src is None or m["transform"] not in TRANSFORMS or not src["learner_side"]:
            raise CaptureError(f"game {gid}: membership names a missing, opponent or untransformable row")
    return env
```

  Note on `parse_constant`: `json.loads` calls it for `NaN`, `Infinity` and `-Infinity`. `_no_constants` raises there, which turns a non-finite scalar into a `CaptureError`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: all pass. The first-legal pure game may end by a win, by board-full or at the cap; the test asserts whichever happened.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/training_replay_capture.py tests/test_training_replay_capture.py
git commit -m "Capture 3/8: envelope finish, membership, strict replaying reader + corruption suite (pure)"
```

---

### Task 4: Create-only publication, byte budget, receipts, finalization

**Files:**
- Modify: `scripts/GPU/alphazero/training_replay_capture.py`
- Test: `tests/test_training_replay_capture.py`

**Interfaces:**
- Produces:
  - `publish_create_only(root: str, relpath: str, data: bytes) -> str` (returns the sha256);
  - `class ByteBudget(limit: int, shared=None)` with `.reserve(n: int) -> None`;
  - `write_context(capture_dir, ctx, budget) -> str` (returns the context sha);
  - `write_game(capture_dir, env, *, game_max_bytes, budget) -> dict` (returns the receipt);
  - `verify_receipt(capture_dir, receipt, ctx, *, context_sha256, allow_fixture=False) -> None`;
  - `finalize(capture_dir, ctx, receipts, *, context_sha256, cleanup_verified: bool, budget, allow_fixture=False) -> None`;
  - `load_phase(capture_dir, *, allow_fixture=False) -> tuple[dict, list[dict]]`.

- [ ] **Step 1: Write the failing tests**

```python
import os
import threading


def test_publish_is_create_only_even_for_identical_bytes(tmp_path):
    sha = C.publish_create_only(str(tmp_path), "games/game_0.json", b"abc")
    assert sha == hashlib.sha256(b"abc").hexdigest() and (tmp_path / "games/game_0.json").read_bytes() == b"abc"
    with pytest.raises(C.CaptureError, match="exists"):
        C.publish_create_only(str(tmp_path), "games/game_0.json", b"abc")
    assert not [p for p in tmp_path.rglob("*") if ".staging" in p.name]           # staging cleaned up


@pytest.mark.parametrize("bad", ["../x.json", "/abs.json", "games/../../x.json", ""])
def test_publish_confines_paths_to_the_capture_directory(tmp_path, bad):
    with pytest.raises(C.CaptureError, match="path"):
        C.publish_create_only(str(tmp_path), bad, b"x")


def test_link_failure_leaves_no_final_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C.os, "link", lambda *a: (_ for _ in ()).throw(OSError(18, "cross-device")))
    with pytest.raises(C.CaptureError):
        C.publish_create_only(str(tmp_path), "games/game_0.json", b"x")
    assert not (tmp_path / "games/game_0.json").exists()


def test_concurrent_duplicate_publication_yields_exactly_one_winner(tmp_path):
    results = []
    def go():
        try:
            C.publish_create_only(str(tmp_path), "games/game_0.json", b"same"); results.append("ok")
        except C.CaptureError:
            results.append("refused")
    ts = [threading.Thread(target=go) for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert sorted(results) == ["ok"] + ["refused"] * 7


def test_byte_budget_refuses_before_exceeding_and_is_shared():
    import multiprocessing as mp
    shared = mp.get_context("spawn").Value("q", 0)
    a, b = C.ByteBudget(100, shared), C.ByteBudget(100, shared)        # two "processes", one counter
    a.reserve(60)
    with pytest.raises(C.CaptureError, match="phase byte limit"):
        b.reserve(41)
    b.reserve(40)
    assert shared.value == 100


def _phase(tmp_path, ids=(0, 1)):
    ctx = fixture_context(request=fixture_request(capture_dir=str(tmp_path), scheduled_game_ids=ids,
                                                  family_assignment={str(g): f"fixture:f{g}" for g in ids}))
    budget = C.ByteBudget(64 << 20)
    sha = C.write_context(str(tmp_path), ctx, budget)
    receipts = []
    for g in ids:
        cap = C.DecisionCapture(context=ctx, context_sha256=sha, game_id=g, family_id=f"fixture:f{g}",
                                colour_arm=None, worker_id=None, execution_mode="serial",
                                seed_provenance={"game_seed": g + 1, "derivation": "fixture",
                                                 "parent_seed_identity": "fixture:master"},
                                game_rng=random.Random(g))
        s, hist = _state(), []
        while not s.is_terminal():
            m = s.legal_moves()[0]
            _one_decision(cap, s, before={}, after={m: 4}, root_before=0, root_after=4, move=m)
            hist.append(m); s = s.apply_move(m)
        w = s.winner()
        env = _finish(cap, s, hist, winner=w,
                      draw_reason=None if w else (SP.DRAW_STATE_CAP if s.ply >= 280 else SP.DRAW_BOARD_FULL))
        receipts.append(C.write_game(str(tmp_path), env, game_max_bytes=C.DEFAULT_GAME_MAX_BYTES, budget=budget))
    return ctx, sha, receipts, budget


def test_complete_phase_finalizes_and_reloads_after_reopen(tmp_path):
    ctx, sha, receipts, budget = _phase(tmp_path)
    for r in reversed(receipts):                                         # arrival order is irrelevant
        C.verify_receipt(str(tmp_path), r, ctx, context_sha256=sha, allow_fixture=True)
    C.finalize(str(tmp_path), ctx, list(reversed(receipts)), context_sha256=sha, cleanup_verified=True,
               budget=budget, allow_fixture=True)
    ctx2, games = C.load_phase(str(tmp_path), allow_fixture=True)
    assert ctx2 == ctx and sorted(g["game_id"] for g in games) == [0, 1]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "cleanup", "orphan", "tampered", "unlisted_member"])
def test_incomplete_or_faulty_phases_never_finalize_or_load(tmp_path, fault):
    ctx, sha, receipts, budget = _phase(tmp_path)
    kw = dict(context_sha256=sha, cleanup_verified=True, budget=budget, allow_fixture=True)
    if fault == "missing":
        with pytest.raises(C.CaptureError, match="missing"):
            C.finalize(str(tmp_path), ctx, receipts[:1], **kw)
    elif fault == "duplicate":
        with pytest.raises(C.CaptureError, match="duplicate"):
            C.finalize(str(tmp_path), ctx, receipts + receipts[:1], **kw)
    elif fault == "cleanup":
        with pytest.raises(C.CaptureError, match="cleanup"):
            C.finalize(str(tmp_path), ctx, receipts, **{**kw, "cleanup_verified": False})
    elif fault == "orphan":                       # a published game with no receipt: no finalization, no load
        with pytest.raises(C.CaptureError, match="missing"):
            C.finalize(str(tmp_path), ctx, receipts[1:], **kw)
        with pytest.raises(C.CaptureError, match="finalized"):
            C.load_phase(str(tmp_path), allow_fixture=True)
    elif fault == "tampered":
        p = tmp_path / receipts[0]["path"]
        os.chmod(p, 0o644); p.write_bytes(p.read_bytes()[:-1] + b" ")
        with pytest.raises(C.CaptureError, match="sha256"):
            C.verify_receipt(str(tmp_path), receipts[0], ctx, context_sha256=sha, allow_fixture=True)
    elif fault == "unlisted_member":
        C.finalize(str(tmp_path), ctx, receipts, **kw)
        (tmp_path / "games/game_9.json").write_bytes(b"{}")
        with pytest.raises(C.CaptureError, match="unlisted"):
            C.load_phase(str(tmp_path), allow_fixture=True)
    assert fault == "unlisted_member" or not (tmp_path / "finalized.json").exists()


def test_a_capture_directory_that_already_has_a_context_refuses(tmp_path):
    ctx, sha, receipts, budget = _phase(tmp_path)
    with pytest.raises(C.CaptureError, match="exists"):
        C.write_context(str(tmp_path), ctx, C.ByteBudget(64 << 20))


def test_game_byte_limit_refuses_before_publication(tmp_path):
    ctx, sha, receipts, budget = _phase(tmp_path, ids=(0,))
    env = json.loads((tmp_path / receipts[0]["path"]).read_bytes())
    with pytest.raises(C.CaptureError, match="limit"):
        C.write_game(str(tmp_path / "other"), env, game_max_bytes=100, budget=C.ByteBudget(64 << 20))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: FAIL on the missing functions.

- [ ] **Step 3: Write the minimal implementation**

```python
import os
import threading
import uuid


def _confined(root: str, relpath: str) -> str:
    if not relpath or os.path.isabs(relpath) or ".." in relpath.replace("\\", "/").split("/"):
        raise CaptureError(f"path {relpath!r} is not confined to the capture directory")
    full = os.path.realpath(os.path.join(root, relpath))
    if not full.startswith(os.path.realpath(root) + os.sep):
        raise CaptureError(f"path {relpath!r} escapes the capture directory")
    return full


def publish_create_only(root: str, relpath: str, data: bytes) -> str:
    """Exclusive staging file, fsync, then os.link (no-replace on this host), fsync the directory."""
    final = _confined(root, relpath)
    parent = os.path.dirname(final)
    staging = os.path.join(parent, f".staging-{uuid.uuid4().hex}")
    try:
        os.makedirs(parent, exist_ok=True)
        fd = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        with open(staging, "rb") as f:
            if f.read() != data:
                raise CaptureError(f"{relpath}: staged bytes differ from the serialized bytes")
        try:
            os.link(staging, final)
        except FileExistsError:
            raise CaptureError(f"{relpath}: the final path already exists") from None
        dfd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError as e:
        raise CaptureError(f"{relpath}: publication failed: {e}") from None
    finally:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass
    return sha256_hex(data)


class ByteBudget:
    """Phase byte accounting. `shared` is a multiprocessing Value('q') (from the parent's spawn context),
    so every worker reserves against ONE counter, under its lock, BEFORE publishing (plan R2)."""

    def __init__(self, limit: int, shared=None):
        self.limit = int(limit)
        self._shared = shared
        self._local = 0
        self._lock = threading.Lock()

    def reserve(self, n: int) -> None:
        lock = self._shared.get_lock() if self._shared is not None else self._lock
        with lock:
            used = self._shared.value if self._shared is not None else self._local
            if used + n > self.limit:
                raise CaptureError(f"phase byte limit {self.limit} would be exceeded ({used} + {n})")
            if self._shared is not None:
                self._shared.value = used + n
            else:
                self._local = used + n


def write_context(capture_dir: str, ctx: Mapping[str, Any], budget: ByteBudget) -> str:
    data = canonical_bytes(ctx)
    budget.reserve(len(data))
    return publish_create_only(capture_dir, "context.json", data)


def _game_path(game_id: int) -> str:
    return f"games/game_{game_id}.json"


def write_game(capture_dir, env, *, game_max_bytes, budget) -> dict:
    data = serialize_envelope(env, game_max_bytes=game_max_bytes)
    budget.reserve(len(data))
    sha = publish_create_only(capture_dir, _game_path(env["game_id"]), data)
    return {"game_id": env["game_id"], "path": _game_path(env["game_id"]), "sha256": sha,
            "rows": len(env["rows"]), "bytes": len(data), "context_sha256": env["context_sha256"]}


def verify_receipt(capture_dir, receipt, ctx, *, context_sha256, allow_fixture=False) -> None:
    if receipt.get("path") != _game_path(receipt.get("game_id")):
        raise CaptureError(f"receipt {receipt.get('game_id')}: path does not match its game id")
    with open(_confined(capture_dir, receipt["path"]), "rb") as f:
        data = f.read()
    if sha256_hex(data) != receipt["sha256"] or len(data) != receipt["bytes"]:
        raise CaptureError(f"receipt {receipt['game_id']}: sha256 or byte length differs from the file")
    env = validate_envelope(data, ctx, context_sha256=context_sha256, allow_fixture=allow_fixture)
    if env["game_id"] != receipt["game_id"] or len(env["rows"]) != receipt["rows"]:
        raise CaptureError(f"receipt {receipt['game_id']}: envelope identity differs from the receipt")


def finalize(capture_dir, ctx, receipts, *, context_sha256, cleanup_verified, budget, allow_fixture=False) -> None:
    if not cleanup_verified:
        raise CaptureError("cleanup was not verified: the phase is not finalized")
    ids = [r["game_id"] for r in receipts]
    if len(ids) != len(set(ids)):
        raise CaptureError("a duplicate receipt: the phase is not finalized")
    missing = set(ctx["scheduled_game_ids"]) - set(ids)
    if missing or set(ids) - set(ctx["scheduled_game_ids"]):
        raise CaptureError(f"missing or unscheduled games {sorted(missing)}: the phase is not finalized")
    ordered = sorted(receipts, key=lambda r: r["game_id"])
    for r in ordered:
        verify_receipt(capture_dir, r, ctx, context_sha256=context_sha256, allow_fixture=allow_fixture)
    lines = b"".join(canonical_bytes(r) + b"\n" for r in ordered)
    budget.reserve(len(lines))
    receipts_sha = publish_create_only(capture_dir, "receipts.jsonl", lines)
    fin = canonical_bytes({"schema": SCHEMA, "context_sha256": context_sha256, "receipts_sha256": receipts_sha,
                           "games": len(ordered)})
    budget.reserve(len(fin))
    publish_create_only(capture_dir, "finalized.json", fin)


def load_phase(capture_dir, *, allow_fixture=False):
    fin_path = os.path.join(capture_dir, "finalized.json")
    if not os.path.exists(fin_path):
        raise CaptureError("no finalized.json: incomplete-phase evidence, not a corpus")
    ctx_bytes = open(os.path.join(capture_dir, "context.json"), "rb").read()
    ctx, ctx_sha = json.loads(ctx_bytes), sha256_hex(ctx_bytes)
    fin = json.loads(open(fin_path, "rb").read())
    rec_bytes = open(os.path.join(capture_dir, "receipts.jsonl"), "rb").read()
    if fin["context_sha256"] != ctx_sha or fin["receipts_sha256"] != sha256_hex(rec_bytes):
        raise CaptureError("finalized.json does not bind this context and receipt list")
    receipts = [json.loads(l) for l in rec_bytes.splitlines()]
    listed = {r["path"] for r in receipts}
    present = {f"games/{n}" for n in os.listdir(os.path.join(capture_dir, "games")) if not n.startswith(".")}
    if present - listed:
        raise CaptureError(f"unlisted files offered as members: {sorted(present - listed)}")
    games = []
    for r in receipts:
        data = open(_confined(capture_dir, r["path"]), "rb").read()
        if sha256_hex(data) != r["sha256"]:
            raise CaptureError(f"{r['path']}: sha256 differs from its receipt")
        games.append(validate_envelope(data, ctx, context_sha256=ctx_sha, allow_fixture=allow_fixture))
    return ctx, games
```

  Note: files are published with mode `0o444`, so the `tampered` test does `chmod` first. Wrong-context and wrong-model receipts are already covered by Task 3's corruption suite through `validate_envelope`, which `verify_receipt` calls.

  On this host (macOS, APFS), `os.link` raises `FileExistsError` atomically. Any other `OSError` (such as `EXDEV` or `EPERM`) becomes `CaptureError`, and there is no fallback to `rename`.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/training_replay_capture.py tests/test_training_replay_capture.py
git commit -m "Capture 4/8: create-only publication, shared byte budget, receipts, finalization, strict loader"
```

---

### Task 5: Qualify the search-budget counter contract (STOP point)

This task is an observation of the **unchanged** search, made with network-free stubs. It adds no production code.

**Files:**
- Test: `tests/test_training_replay_capture_search_contract.py`

- [ ] **Step 1: Write the probe tests**

```python
"""Spec §8: validate the budget-counter equality before adopting it (plan R3). Network-free stub priors;
24x24; no game, no model. If any case fails, STOP: report to the user and amend the spec -- do not
relax check_rows."""
import random

import numpy as np
import pytest

from scripts.GPU.alphazero.mcts import MCTS, MCTSConfig, MCTSNode
from scripts.GPU.alphazero.game.twixt_state import TwixtState
from tests.eval_fakes import FakeEvaluator

SIMS = 16


def _search(root, mcts, ply):
    before = root.visit_count
    counts, value, root = mcts.search_from_root(root, add_noise=True, ply=ply, gc_state_full=None)
    return before, root.visit_count, counts


def _mcts(seed=3):
    return MCTS(FakeEvaluator(value=0.1), MCTSConfig(n_simulations=SIMS, eval_batch_size=4), random.Random(seed))


def test_fresh_root_root_counter_delta_equals_the_budget():
    m = _mcts()
    root = MCTSNode(state=TwixtState(active_size=24, to_move="red", max_plies_limit=280))
    before, after, counts = _search(root, m, 0)
    assert (before, after - before) == (0, SIMS)


def test_reused_root_root_counter_delta_equals_the_budget_and_children_inherit():
    m = _mcts()
    root = MCTSNode(state=TwixtState(active_size=24, to_move="red", max_plies_limit=280))
    _search(root, m, 0)
    move = max(root.children.items(), key=lambda kv: kv[1].visit_count)[0]
    from scripts.GPU.alphazero.mcts import decode_move
    child = m.advance_root(root, decode_move(move))
    before, after, counts = _search(child, m, 1)
    assert after - before == SIMS
    assert before >= 1, "the reused root should arrive with inherited visits"


# Red: a top-to-bottom knight chain to row 22; black: a far column. Engine-verified while writing the
# plan: red to move at ply 24, and exactly (23, 4) and (23, 8) win at once.
RED_CHAIN = [(r, 5 if (r // 2) % 2 == 0 else 6) for r in range(0, 23, 2)]
BLACK_FAR = [(r, 18) for r in range(1, 23, 2)] + [(2, 20)]


def test_near_terminal_root_root_counter_delta_equals_the_budget():
    # red to move with a one-move win: terminal children are reached by most simulations
    s = TwixtState(active_size=24, to_move="red", max_plies_limit=280)
    for a, b in zip(RED_CHAIN, BLACK_FAR):
        s = s.apply_move(a).apply_move(b)
    assert [x for x in s.legal_moves() if s.apply_move(x).winner() == "red"] == [(23, 4), (23, 8)]
    m = _mcts()
    before, after, counts = _search(MCTSNode(state=s), m, s.ply)
    assert after - before == SIMS
```

- [ ] **Step 2: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_search_contract.py -q`
Expected: PASS.

**If any test fails, stop the plan here.** Report the observed deltas to the user, because the spec needs an amendment (§8). Do not continue to Task 6 and do not weaken `check_rows`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_training_replay_capture_search_contract.py
git commit -m "Capture 5/8: qualify root-counter delta == budget on fresh, reused and near-terminal roots (stubs)"
```

---

### Task 6: Hooks in `play_game` (needs R5 confirmed)

**Files:**
- Modify: `scripts/GPU/alphazero/self_play.py`. That is `play_game`'s signature (the last kwarg) and five hook sites, all guarded by `if training_capture is not None`.
- Test: `tests/test_training_replay_capture_wiring.py`

**Interfaces:**
- Consumes: `DecisionCapture` (Tasks 2–3) and `check_supported` (Task 2).
- Produces: `play_game(..., training_capture: Optional[DecisionCapture] = None)`. When it is given, `training_capture.envelope` is set before `play_game` returns.

- [ ] **Step 1: Write the failing tests**

```python
"""Seam tests (plan R5): play_game driven by network-free StubEvaluators at tiny budgets. No model,
no checkpoint, no MLX. These qualify capture MECHANICS only -- not real-game behaviour or throughput."""
import json
import random

import numpy as np
import pytest

from scripts.GPU.alphazero import self_play as sp
from scripts.GPU.alphazero import training_replay_capture as C
from scripts.GPU.alphazero.mcts import MCTSConfig
from tests.test_frozen_opponent_seam import StubEvaluator
from tests.test_training_replay_capture import fixture_context, fixture_request, GOOD_CFG

SIMS = 3


def _cap(ctx, gid=0, rng=None):
    sha = C.sha256_hex(C.canonical_bytes(ctx))
    return C.DecisionCapture(context=ctx, context_sha256=sha, game_id=gid, family_id=f"fixture:f{gid}",
                             colour_arm=None, worker_id=None, execution_mode="serial",
                             seed_provenance={"game_seed": 5, "derivation": "fixture",
                                              "parent_seed_identity": "fixture:master"},
                             game_rng=rng), sha


def _play(rng, *, capture=None, opponent=None, learner=None, **kw):
    return sp.play_game(StubEvaluator(tag=0.9), mcts_config=MCTSConfig(n_simulations=SIMS, eval_batch_size=4),
                        rng=rng, max_moves=280, active_size=24, start_player="red",
                        goal_completion_emit_enabled=False, goal_completion_record_enabled=False,
                        opponent_evaluator=opponent, learner_player=learner, training_capture=capture, **kw)


def test_enabled_capture_yields_a_valid_envelope_and_leaves_training_rows_identical(monkeypatch):
    monkeypatch.setattr(sp, "_MIRROR_PROB", 0.5)
    ctx = fixture_context()
    base = _play(random.Random(21))
    rng = random.Random(21)
    cap, sha = _cap(ctx, rng=rng)
    game = _play(rng, capture=cap)
    # non-interference: same moves, same retained training rows
    assert game.move_history == base.move_history
    assert [(p.ply, p.legal_moves, p.visit_counts, p.outcome) for p in game.positions] == \
           [(p.ply, p.legal_moves, p.visit_counts, p.outcome) for p in base.positions]
    env = C.validate_envelope(C.serialize_envelope(cap.envelope, game_max_bytes=C.DEFAULT_GAME_MAX_BYTES),
                              ctx, context_sha256=sha, allow_fixture=True)
    assert len(env["rows"]) == len(game.move_history)
    assert env["buffer_membership"]["after_cap"] == len(game.positions)
    assert any(r["root_visits_before"] > 0 for r in env["rows"]), "tree reuse should show inheritance"


def test_frozen_opponent_rows_name_both_models_and_only_learner_rows_are_members():
    models = {"learner": {"model_id": "fixture:model-A"}, "opponent": {"model_id": "fixture:model-B"}}
    ctx = fixture_context(models=models)
    rng = random.Random(23)
    cap, sha = _cap(ctx, rng=rng)
    game = _play(rng, capture=cap, opponent=StubEvaluator(tag=0.1), learner="black",
                 training_capture_models={"red": "fixture:model-B", "black": "fixture:model-A"})
    env = C.validate_envelope(C.serialize_envelope(cap.envelope, game_max_bytes=C.DEFAULT_GAME_MAX_BYTES),
                              ctx, context_sha256=sha, allow_fixture=True)
    assert {r["model_id"] for r in env["rows"] if r["to_move"] == "red"} == {"fixture:model-B"}
    assert all(r["learner_side"] == (r["to_move"] == "black") for r in env["rows"])


@pytest.mark.parametrize("kw", [dict(max_moves=200), dict(active_size=16), dict(resign_enabled=True),
                                dict(adjudicate_enabled=True)])
def test_an_unsupported_game_refuses_before_any_search(kw):
    ctx = fixture_context()
    rng = random.Random(1)
    cap, _ = _cap(ctx, rng=rng)
    ev = StubEvaluator(tag=0.9)
    args = dict(mcts_config=MCTSConfig(n_simulations=SIMS), rng=rng, max_moves=280, active_size=24,
                start_player="red", goal_completion_emit_enabled=False, goal_completion_record_enabled=False,
                training_capture=cap)
    args.update(kw)
    with pytest.raises(C.CaptureError):
        sp.play_game(ev, **args)
    assert ev.calls == 0


def test_capture_disabled_touches_no_recorder_and_no_rng(monkeypatch):
    """Spec §10 'Capture disabled': spies on every capture entry point and on RNG observation."""
    called = []
    for name in ("DecisionCapture", "encode_rng_state", "state_digest", "check_supported"):
        monkeypatch.setattr(C, name, lambda *a, _n=name, **k: called.append(_n))
    a, b = random.Random(31), random.Random(31)
    g1 = _play(a)
    g2 = sp.play_game(StubEvaluator(tag=0.9), mcts_config=MCTSConfig(n_simulations=SIMS, eval_batch_size=4),
                      rng=b, max_moves=280, active_size=24, start_player="red",
                      goal_completion_emit_enabled=False, goal_completion_record_enabled=False)
    assert called == []
    assert g1.move_history == g2.move_history and a.getstate() == b.getstate()
```

  The disabled test runs a stub-driven game, which is exactly what R5 asks the user to permit. If R5 is refused, replace it with the source-level check below and drop the two enabled-game tests in favour of Task 2's scripted hooks.

```python
def test_every_capture_hook_in_play_game_is_guarded():
    import ast, inspect
    src = inspect.getsource(sp.play_game)
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "training_capture"]
    assert calls, "hooks were not found"
    guarded = {id(c) for g in ast.walk(tree) if isinstance(g, ast.If) and "training_capture is not None"
               in ast.unparse(g.test) for c in ast.walk(g)}
    assert all(id(c) in guarded for c in calls)
```

  Keep this AST test **in addition** in either case. It is cheap and catches an unguarded hook.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py -q`
Expected: FAIL with `TypeError: play_game() got an unexpected keyword argument 'training_capture'`.

- [ ] **Step 3: Implement the hooks in `self_play.py`**

1. Append two kwargs **after** `learner_player` (still last; positional calls stay valid):

```python
    # Durable training replay capture (spec 2026-10-11). None = absent: no accumulator, no snapshot,
    # no hashing, no file. DELIBERATELY LAST.
    training_capture: Optional[Any] = None,
    training_capture_models: Optional[Dict[str, str]] = None,
```

   `training_capture_models` maps each colour to its model id. When it is `None` with capture enabled, both colours take the context's `learner` model id; that is ordinary self-play.

2. Immediately after `rng = rng or random.Random()` and **before** `MCTS(...)` and the opponent seed draw, refuse any unsupported game before a search can start:

```python
    if training_capture is not None:
        from . import training_replay_capture as _trc
        _trc.check_supported({
            "board_size": 24, "active_size": active_size, "max_moves": max_moves, "start_empty": True,
            "automatic_links": True, "link_removal": False, "own_crossing_forbidden": True,
            "opponent_crossing_forbidden": True, "swap": False, "resign_enabled": resign_enabled,
            "adjudicate_enabled": adjudicate_enabled,
            "td1_visit_forcing_enabled": bool((mcts_config or MCTSConfig()).closeout_td1_visit_forcing_enabled),
        })
        _cap_models = training_capture_models or {
            c: training_capture.context["models"]["learner"]["model_id"] for c in ("red", "black")}
```

   The `DecisionCapture` was built by the caller and took its `at_game_entry` RNG snapshot then, before `play_game` was entered. That snapshot precedes the start-player and opponent-seed draws.

3. Immediately **before** `visit_counts, root_value, agent_root = agent.search_from_root(...)`:

```python
        if training_capture is not None:
            _legal = state.legal_moves()
            _ch = agent_root.children or {}
            training_capture.begin_decision(
                state=state,
                child_visits_before=[(_ch[encode_move(r, c)].visit_count if encode_move(r, c) in _ch else 0)
                                     for (r, c) in _legal],
                root_visits_before=agent_root.visit_count,
                model_id=_cap_models[state.to_move], learner_side=learner_to_move,
                forced_total=agent._closeout_td1_forced_sims_total,
                configured_simulations=agent.config.n_simulations,
                rngs={"learner": mcts.rng, **({"opponent": opp_mcts.rng} if opp_mcts is not None else {})})
```

4. Immediately **after** the search returns, and after `root`/`opp_root` are reassigned:

```python
        if training_capture is not None:
            training_capture.after_search(visit_counts=visit_counts, root_value=root_value,
                                          root_visits_after=agent_root.visit_count,
                                          forced_total=agent._closeout_td1_forced_sims_total)
```

5. After each `positions.append(PositionRecord(...))`, primary and mirror alike:

```python
            if training_capture is not None:
                training_capture.note_training_row(positions[-1], "identity")
...
                if training_capture is not None:
                    training_capture.note_training_row(positions[-1], "mirror_lr")
```

6. Immediately before `move = agent.select_move(visit_counts, ply)`, after the tie-break block, which leaves `tiebreak_record` defined only when it ran:

```python
        if training_capture is not None:
            training_capture.before_selection(
                selection_counts=visit_counts,
                adjustment=(tiebreak_record if (agent.config.closeout_selection_tiebreak_enabled
                                                and gc_state_full is not None) else None))
```

   Add `tiebreak_record = None` at the top of each loop iteration, so that the name is always bound.

7. Immediately after `move = agent.select_move(...)`, and before any `advance_root`:

```python
        if training_capture is not None:
            training_capture.after_selection(move=move)
```

8. Do the capping in two steps. First, just before `positions, _n_orig, n_positions_kept = apply_game_position_cap(...)`, take `_pre_cap = list(positions)` (guarded). Then, right after that line, call:

```python
    if training_capture is not None:
        training_capture.finish(move_history=move_history, start_player=start_player,
                                models_by_colour=_cap_models, learner_player=learner_player, winner=winner,
                                draw_reason=draw_reason, final_state=state, positions_before_cap=_pre_cap,
                                kept_positions=positions)
```

   Taking `list(positions)` neither draws from an RNG nor changes the cap's input.

- [ ] **Step 4: Run the wiring and seam tests**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py tests/test_training_replay_capture.py -q`
Expected: all pass.

Then re-run the Task 0 Step 2 seam selection. Expected: the same pass count and the same failure set as `seam_base.log`.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/self_play.py tests/test_training_replay_capture_wiring.py
git commit -m "Capture 6/8: play_game hooks (guarded, last kwarg); stub-driven envelope + non-interference tests"
```

---

### Task 7: Worker publication, `GameComplete` receipt, parallel parent

**Files:**
- Modify: `scripts/GPU/alphazero/ipc_messages.py` (`GameComplete`, a last field)
- Modify: `scripts/GPU/alphazero/self_play_worker.py` (`self_play_worker_main` / `_worker_loop` kwargs and the per-game block)
- Modify: `scripts/GPU/alphazero/trainer.py` (`run_parallel_selfplay`)
- Test: `tests/test_training_replay_capture_wiring.py`

**Interfaces:**
- Consumes: Tasks 2–4 and 6.
- Produces:
  - `GameComplete.capture_receipt: Optional[Tuple[Tuple[str, Any], ...]] = None`, a tuple of items because the dataclass is frozen;
  - worker kwargs `capture_spec: Optional[dict] = None` (carrying `capture_dir`, `context_bytes`, `context_sha256`, `game_max_bytes`, `phase_max_bytes`) and `capture_budget_value=None`;
  - `run_parallel_selfplay(..., training_capture_phase: Optional[dict] = None)`, which returns as before and, when capture is set, writes `finalized.json` only on full success.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_capture_error_in_a_worker_reaches_the_parent_as_worker_error_not_a_hang():
    """Review Focus #1: an unrouted exception would leave the parent waiting for WorkerDone forever."""
    import inspect
    from scripts.GPU.alphazero import self_play_worker as W
    src = inspect.getsource(W.self_play_worker_main)
    assert "RuntimeError" in src.split("except (")[1].split(")")[0]
    assert issubclass(C.CaptureError, RuntimeError)


def _parallel(tmp_path, games=2, workers=2, receipt_fault=None):
    from scripts.GPU.alphazero.curriculum import CurriculumManager
    from scripts.GPU.alphazero.trainer import ReplayBuffer, run_parallel_selfplay
    ids = tuple(range(games))
    req = fixture_request(capture_dir=str(tmp_path), scheduled_game_ids=ids,
                          family_assignment={str(g): f"fixture:f{g}" for g in ids})
    ctx = fixture_context(request=req)
    phase = {"request": req, "context": ctx, "allow_fixture": True, "receipt_fault": receipt_fault}
    return run_parallel_selfplay(
        evaluator=StubEvaluator(0.9), mcts_config=MCTSConfig(n_simulations=2, eval_batch_size=4),
        games_to_play=games, n_workers=workers, master_rng=random.Random(3), max_moves=280, active_size=24,
        curriculum=CurriculumManager(sizes=(24,)), buffer=ReplayBuffer(max_size=50000),
        training_capture_phase=phase), ctx


def test_parallel_phase_finalizes_with_one_receipt_per_scheduled_game(tmp_path):
    (_g, _p, stats), ctx = _parallel(tmp_path)
    loaded_ctx, games = C.load_phase(str(tmp_path), allow_fixture=True)
    assert sorted(g["game_id"] for g in games) == [0, 1]
    assert {g["execution_mode"] for g in games} == {"worker"}
    assert all(g["worker_id"] is not None and g["rng_provenance"]["seed"]["game_seed"] is not None for g in games)


@pytest.mark.parametrize("fault", ["drop_one", "duplicate_one"])
def test_a_missing_or_duplicate_receipt_withholds_finalization(tmp_path, fault):
    with pytest.raises(C.CaptureError):
        _parallel(tmp_path, receipt_fault=fault)
    assert not (tmp_path / "finalized.json").exists()
```

  `receipt_fault` is a **test-only** key of `training_capture_phase`, and it is honoured only when `allow_fixture` is true. It makes the parent drop or duplicate the first receipt it receives. That simulates queue loss or duplication without touching the transport. Production contexts cannot carry it, because `validate_context(allow_fixture=False)` rejects fixture namespaces, and a request outside the fixture namespace must not set `receipt_fault`; assert that in `run_parallel_selfplay`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py -q`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'training_capture_phase'`.

- [ ] **Step 3: Implement**

`ipc_messages.py`. Append, as the last field of `GameComplete`:

```python
    # Durable training capture receipt (spec 2026-10-11 §9). None when capture is absent.
    capture_receipt: Optional[Tuple[Tuple[str, Any], ...]] = None
```

  Add `Any` to the `typing` import if it is missing.

`self_play_worker.py`:
- Add kwargs `capture_spec=None` and `capture_budget_value=None` to both `self_play_worker_main` and `_worker_loop`, and thread them through.
- In the game loop, right after `game_rng = random.Random(game_seed)` and before `play_game`:

```python
        cap = None
        if capture_spec is not None:
            from . import training_replay_capture as _trc
            _ctx = json.loads(capture_spec["context_bytes"])
            cap = _trc.DecisionCapture(
                context=_ctx, context_sha256=capture_spec["context_sha256"], game_id=gid,
                family_id=_ctx["family_assignment"][str(gid)], colour_arm=None, worker_id=worker_id,
                execution_mode="worker",
                seed_provenance={"game_seed": game_seed, "worker_seed": seed,
                                 "derivation": "worker:(seed ^ (gid * 0x9E3779B1)) & 0x7FFFFFFF/1",
                                 "parent_seed_identity": "master_rng.randint(0, 2**31) per worker"},
                game_rng=game_rng)
```

  Then pass `training_capture=cap` and `training_capture_models=capture_spec.get("models_by_colour_of")(learner_player) if ...`. To keep it simple, compute that mapping inline: if `opponent_evaluator is None`, use `None` (self-play); otherwise use `{learner_player: <learner id>, other: <opponent id>}` from `_ctx["models"]`.

  After `play_game` returns, and **before** streaming positions:

```python
        receipt = None
        if cap is not None:
            receipt = _trc.write_game(capture_spec["capture_dir"], cap.envelope,
                                      game_max_bytes=capture_spec["game_max_bytes"],
                                      budget=_trc.ByteBudget(capture_spec["phase_max_bytes"], capture_budget_value))
```

  Finally, add `capture_receipt=(tuple(sorted(receipt.items())) if receipt else None)` to the `GameComplete(...)` call. Any failure raises `CaptureError` (a `RuntimeError`), which the existing handler reports as `worker_error` before exiting 1.

`trainer.py`, `run_parallel_selfplay`:
- Add the last kwarg `training_capture_phase: Optional[dict] = None`.
- At the top, when it is set:

```python
    capture = None
    if training_capture_phase is not None:
        from . import training_replay_capture as _trc
        _req, _ctx = training_capture_phase["request"], training_capture_phase["context"]
        _allow_fx = bool(training_capture_phase.get("allow_fixture"))
        if training_capture_phase.get("receipt_fault") and not _allow_fx:
            raise _trc.CaptureError("receipt_fault is a fixture-only test hook")
        _trc.validate_context(_ctx, allow_fixture=_allow_fx)
        if sorted(_req.scheduled_game_ids) != list(range(games_to_play)):
            raise _trc.CaptureError("scheduled game ids must equal the dispatch ids 0..games_to_play-1")
        _budget_value = ctx.Value("q", 0)
        _budget = _trc.ByteBudget(_req.phase_max_bytes, _budget_value)
        _ctx_sha = _trc.write_context(_req.capture_dir, _ctx, _budget)
        capture = {"ctx": _ctx, "sha": _ctx_sha, "budget": _budget, "receipts": [], "fault":
                   training_capture_phase.get("receipt_fault"), "allow_fixture": _allow_fx,
                   "spec": {"capture_dir": _req.capture_dir, "context_bytes": _trc.canonical_bytes(_ctx),
                            "context_sha256": _ctx_sha, "game_max_bytes": _req.game_max_bytes,
                            "phase_max_bytes": _req.phase_max_bytes}}
```

  This must be placed after `ctx = mp.get_context("spawn")`.
- Worker kwargs: `"capture_spec": capture and capture["spec"]` and `"capture_budget_value": capture and _budget_value`.
- In `process_stats_message`'s `GameComplete` branch:

```python
            if capture is not None:
                if msg.capture_receipt is None:
                    raise _trc.CaptureError(f"worker {msg.worker_id}: a game completed without a capture receipt")
                r = dict(msg.capture_receipt)
                _trc.verify_receipt(_req.capture_dir, r, capture["ctx"], context_sha256=capture["sha"],
                                    allow_fixture=capture["allow_fixture"])
                if capture["fault"] == "drop_one" and not capture.get("_faulted"):
                    capture["_faulted"] = True
                elif capture["fault"] == "duplicate_one" and not capture.get("_faulted"):
                    capture["_faulted"] = True
                    capture["receipts"] += [r, r]
                else:
                    capture["receipts"].append(r)
```

- After the existing `finally:` cleanup block, and before `if interrupted: raise KeyboardInterrupt()`:

```python
    if capture is not None:
        cleanup_verified = (not interrupted and all((not p.is_alive()) and p.exitcode == 0 for p in workers)
                            and not server_thread.is_alive())
        _trc.finalize(_req.capture_dir, capture["ctx"], capture["receipts"], context_sha256=capture["sha"],
                      cleanup_verified=cleanup_verified, budget=capture["budget"],
                      allow_fixture=capture["allow_fixture"])
```

  When the main loop raised (for example, through `worker_error`), the exception propagates through `finally` and `finalize` is never reached. That is the intended fail-closed behaviour.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py tests/test_frozen_opponent_transport.py -q`
Expected: all pass. `test_frozen_opponent_transport.py`'s source-shape assertions still hold: one server, one handler, `stats_queue=stats_queue` appearing once.

Then re-run the Task 0 Step 2 selection and compare it with the baseline.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/ipc_messages.py scripts/GPU/alphazero/self_play_worker.py scripts/GPU/alphazero/trainer.py tests/test_training_replay_capture_wiring.py
git commit -m "Capture 7/8: worker-side publication, GameComplete receipt, parent verification + gated finalization"
```

---

### Task 8: Serial seam and model binding in `train()` (needs R6 and R7 confirmed)

**Files:**
- Modify: `scripts/GPU/alphazero/trainer.py`. `train()` gets its signature (last kwarg), an entry check, binding at the named iteration, the serial loop, and the parallel call.
- Test: `tests/test_training_replay_capture_wiring.py`

**Interfaces:**
- Consumes: Tasks 2–4, 6 and 7.
- Produces:
  - `train(..., training_capture: Optional[CaptureRequest] = None)`;
  - helpers in `trainer.py`: `_capture_model_identity(network, snapshot_path) -> dict` (MLX) and `_capture_code_identity(root) -> dict`.

- [ ] **Step 1: Write the failing tests**

```python
CLOSURE = ("scripts/GPU/alphazero/training_replay_capture.py", "scripts/GPU/alphazero/game/twixt_state.py",
           "scripts/GPU/alphazero/mcts.py", "scripts/GPU/alphazero/self_play.py",
           "scripts/GPU/alphazero/self_play_worker.py", "scripts/GPU/alphazero/ipc_messages.py",
           "scripts/GPU/alphazero/trainer.py", "scripts/GPU/alphazero/inference_server.py",
           "scripts/GPU/alphazero/local_evaluator.py")


def test_code_identity_hashes_the_closure_and_refuses_a_dirty_file(monkeypatch):
    from scripts.GPU.alphazero import trainer as T
    ident = T._capture_code_identity(".")
    assert set(ident["files"]) == set(CLOSURE) and len(ident["commit"]) == 40
    monkeypatch.setattr(T, "_git_porcelain", lambda paths: " M scripts/GPU/alphazero/mcts.py\n")
    with pytest.raises(C.CaptureError, match="dirty"):
        T._capture_code_identity(".")


# train() plays at curriculum.active_size with scaled_max_moves = MAX_MOVES_TABLE[size] (280 at 24); the
# only way to pin 24/280 for every iteration is curriculum_sizes == (24,).
@pytest.mark.parametrize("kw", [dict(curriculum_sizes=(16, 24)), dict(curriculum_sizes=(8, 10, 12, 16, 20, 24)),
                                dict(curriculum_sizes=(24,), resign_enabled=True),
                                dict(curriculum_sizes=(24,), adjudicate_enabled=True),
                                dict(curriculum_sizes=(24,), games_per_iteration=3),
                                dict(curriculum_sizes=(24,), n_iterations=0)])
def test_train_refuses_an_unsupported_capture_before_model_setup(monkeypatch, kw, tmp_path):
    from scripts.GPU.alphazero import trainer as T
    monkeypatch.setattr(T, "create_network", lambda *a, **k: pytest.fail("model setup reached"))
    req = fixture_request(capture_dir=str(tmp_path))                  # 2 scheduled games, iteration 0
    args = dict(n_iterations=1, games_per_iteration=2, checkpoint_dir=str(tmp_path / "ck"),
                training_capture=req)
    args.update(kw)
    with pytest.raises(C.CaptureError):
        T.train(**args)
    assert not (tmp_path / "context.json").exists()
```

  The implementer confirms `checkpoint_dir` is `train()`'s keyword for the checkpoint directory (`grep -n "checkpoint_dir" scripts/GPU/alphazero/trainer.py`). They also confirm that nothing before `create_network` (trainer line ~2960) writes files or draws from an RNG that the refusal would need to precede. The capture check goes **above** `Path(checkpoint_dir).mkdir(...)`.

```python
@needs_mlx
def test_model_identity_binds_live_parameters_and_bn_buffers_to_the_snapshot(tmp_path):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from scripts.GPU.alphazero import trainer as T
    from scripts.GPU.alphazero.network import create_network
    net = create_network(hidden=16, n_blocks=1)
    ident = T._capture_model_identity(net, str(tmp_path / "learner.safetensors"))
    names = [k for k, _ in tree_flatten(net.parameters())]
    assert any("running_mean" in k for k in names) and any("running_var" in k for k in names)
    assert ident["state_digest"] == ident["snapshot_state_digest"]
    assert ident["snapshot_sha256"] == C.sha256_hex((tmp_path / "learner.safetensors").read_bytes())
```

  Define `needs_mlx` at the top of the wiring test file, exactly as in `tests/test_external_learning_stage2.py`: `pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="needs MLX")`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py -q`
Expected: FAIL on the missing helpers and the missing `training_capture` kwarg.

- [ ] **Step 3: Implement in `trainer.py`**

Code identity. This is a pure helper; it uses git through `subprocess`, as the external-learning `_git` does:

```python
CAPTURE_CLOSURE = ("scripts/GPU/alphazero/training_replay_capture.py", "scripts/GPU/alphazero/game/twixt_state.py",
                   "scripts/GPU/alphazero/mcts.py", "scripts/GPU/alphazero/self_play.py",
                   "scripts/GPU/alphazero/self_play_worker.py", "scripts/GPU/alphazero/ipc_messages.py",
                   "scripts/GPU/alphazero/trainer.py", "scripts/GPU/alphazero/inference_server.py",
                   "scripts/GPU/alphazero/local_evaluator.py")


def _git_porcelain(paths) -> str:
    return subprocess.run(["git", "status", "--porcelain", "--", *paths], capture_output=True, text=True,
                          check=True).stdout


def _capture_code_identity(root: str) -> dict:
    from . import training_replay_capture as _trc
    if _git_porcelain(CAPTURE_CLOSURE).strip():
        raise _trc.CaptureError("code identity: a dirty file in the capture source closure (plan R7)")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": commit, "files": {p: _trc.sha256_hex(open(os.path.join(root, p), "rb").read())
                                        for p in CAPTURE_CLOSURE}}
```

Model identity. This is MLX-side, and only the trainer imports it:

```python
def _capture_model_identity(network, snapshot_path: str) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from . import training_replay_capture as _trc
    live = {k: np.array(v) for k, v in tree_flatten(network.parameters())}
    live_digest = _trc.model_state_digest(live)
    if os.path.exists(snapshot_path):
        raise _trc.CaptureError(f"model snapshot {snapshot_path} already exists")
    network.save_weights(snapshot_path)
    os.chmod(snapshot_path, 0o444)
    snap = {k: np.array(v) for k, v in mx.load(snapshot_path).items()}
    snap_digest = _trc.model_state_digest(snap)
    if snap_digest != live_digest:
        raise _trc.CaptureError("model snapshot state differs from the live generation state")
    return {"state_digest": live_digest, "snapshot_state_digest": snap_digest,
            "snapshot_sha256": _trc.sha256_hex(open(snapshot_path, "rb").read()),
            "snapshot_path": snapshot_path, "digest_version": _trc.MODEL_DIGEST_VERSION,
            "inference_dtype": str(live[next(iter(sorted(live)))].dtype), "verification": "live==snapshot"}
```

  The snapshot sits at `<capture_dir>/models/<role>.safetensors`, created before `context.json`. It is not in the spec's layout list, so **flag it in the review**.

  The `model_id` used in rows is `f"{role}:{state_digest[:16]}"`.

  The architecture and encoder digests are `canonical_bytes` hashes of `network`'s constructor configuration and of the `to_tensor` version string (`"to_tensor_v1"`). The implementer locates the existing architecture descriptor; for example, `grep -n "arch\|config" scripts/GPU/alphazero/network*.py`. If none exists, record `{"class": type(network).__name__, "init_kwargs": <the kwargs train() passed>}`.

`train()`:
- Add the last kwarg, `training_capture: Optional["CaptureRequest"] = None`.
- At the very top of `train()`, before `Path(checkpoint_dir).mkdir(...)` and any network or optimizer construction, when it is set:
  - Build the `check_supported` mapping from `train()`'s own arguments: `board_size`/`active_size` are 24 only if `tuple(curriculum_sizes) == (24,)` (else refuse); `max_moves` is `get_scaled_max_moves(24)`, which is 280; plus `resign_enabled`, `adjudicate_enabled`, and td1 forcing from the MCTS settings `train()` will use.
  - Call `_trc.check_supported(...)` and `_capture_code_identity(".")`.
  - Refuse if `training_capture.iteration` is outside `range(n_iterations)`.
  - Refuse if `games_per_iteration != len(scheduled_game_ids)`.
- At the start of the named iteration's self-play, just before the `if use_parallel ...` branch:
  - bind each role with `_capture_model_identity` (the learner `network`, and `frozen_network` when the frozen opponent is active);
  - build `configuration` = `{"check": <mapping>, "mcts": dataclasses.asdict(iter_mcts_config), "mirror_prob": self_play._MIRROR_PROB, "max_positions_per_game": ..., "endgame_keep_positions": ..., "start_player_policy": "uniform(game_rng)", "n_workers": ..., "rng": "python-random"}`;
  - build `runtime` (`platform.python_version()`, `platform.platform()`, the `mlx` version, the evaluator backend class name);
  - call `ctx = _trc.build_context(training_capture, code_identity=..., rules=_trc.rules_record(<sha256 of game/twixt_state.py>), models=..., configuration=..., runtime=...)`.
- Parallel branch: pass `training_capture_phase={"request": training_capture, "context": ctx}` for the named iteration only.
- Serial branch, for the named iteration only:
  - Replace `game_rng = random.Random(master_rng.randint(0, 2**31))` with:

```python
                    game_seed = master_rng.randint(0, 2**31)        # same draw; the integer is now kept
                    game_rng = random.Random(game_seed)
```

  - Before the loop: `budget = _trc.ByteBudget(req.phase_max_bytes)` and `ctx_sha = _trc.write_context(req.capture_dir, ctx, budget)`.
  - Per game, create `DecisionCapture(... game_id=g, execution_mode="serial", worker_id=None, seed_provenance={"game_seed": game_seed, "derivation": "serial:master_rng.randint(0, 2**31)/1", "parent_seed_identity": "master_rng"}, game_rng=game_rng)`. Create it **before** `start_player = ...` draws, so that the at-entry snapshot precedes them.
  - Pass `training_capture=cap` to `play_game`, then `receipts.append(_trc.write_game(...))`.
  - After the loop, if it was not interrupted: `_trc.finalize(..., cleanup_verified=True, ...)`. Serial mode has no child processes, so "cleanup" is the loop completing without an exception.
- After the named iteration's self-play, re-digest each live role and raise `CaptureError` if any differs from the context (spec §6: a model change invalidates the phase). Do this before training steps begin for that iteration.
- Disabled capture changes nothing. The `game_seed` variable split is draw-for-draw identical, which a test asserts: two `master_rng` sequences, old and new form, produce the same `game_rng.getstate()`.

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_training_replay_capture_wiring.py -q`
Expected: pass. Under the homebrew Python without MLX, the `needs_mlx` test skips, which is expected; run it under `.venv`.

Then re-run the Task 0 Step 2 selection and compare it with the baseline.

- [ ] **Step 5: Commit**

```bash
git add scripts/GPU/alphazero/trainer.py tests/test_training_replay_capture_wiring.py
git commit -m "Capture 8/8: train() serial seam + entry-time contract + model/code identity binding (no CLI, no gate)"
```

---

### Task 9: Freeze for review

- [ ] **Step 1:** Run the full T1j regression (Task 0 Step 1's command), adding the three new test files explicitly. Expected: 3,501 + the new tests passed, and a failure set **equal** to the 30-id baseline. Compare an md5 fingerprint of every changed file before and after the run.
- [ ] **Step 2:** Re-run the seam selection (Task 0 Step 2). Expected: the same failure set as `seam_base.log`.
- [ ] **Step 3:** Confirm that the gates are unchanged:
  `.venv/bin/python -c "from scripts.GPU.alphazero import gate_inventory as G; g=G.discover_gates(); print(len(g), [k for k,v in g.items() if v])"`
  Expected: `30 []`.
- [ ] **Step 4:** Run the pinned seed scanner over every new or changed file. Expected: `{}` for each.
- [ ] **Step 5:** Run scratch mutation checks, in a disposable worktree; none are committed. Each mutant must be caught by a named test:
  - drop the `RuntimeError` base from `CaptureError`;
  - replace `os.link` with `os.replace`;
  - skip `ByteBudget.reserve` in `write_game`;
  - copy `child_visits_after` from the post-tie-break dict;
  - swap the order of `note_training_row` and `begin_decision`;
  - allow `forced != 0`;
  - remove the `allow_fixture` check;
  - make `finalize` ignore `cleanup_verified`.
- [ ] **Step 6:** Report to the user, then stop: commits, test counts, mutants caught, and the open review items (R5–R8, plus the snapshot location). No push.

---

## Self-review notes

- **Spec coverage:**

  | Spec section | Task(s) |
  |---|---|
  | §4 sidecar, default absent | 1–2, 6 |
  | §5 contract and refusals | 2, 6, 8 |
  | §6 schema and canonical encodings | 1–3 |
  | §6 model identity | 8 |
  | §7 capture boundaries | 6 |
  | §8 reader | 3 |
  | §8 counter contract | 5 |
  | §9 publication, limits, receipts, finalization | 4, 7–8 |
  | §10 rows: round trip, reconstruction, inherited visits, selection separation, filtering, augmentation, model provenance | 2–3, 6 |
  | §10 row: serial/worker equivalence | 3 (`test_serial_and_worker_capture_paths_give_the_same_semantic_envelope`) |
  | §10 row: queue reordering | 4, 7 |
  | §10 row: disabled | 6 |
  | §10 row: corruption | 3 |
  | §10 row: unsupported | 2, 6, 8 |
  | §10 row: publication and shutdown | 4, 7 |
  | §11 boundary | every task |

- **Fixtures:** the own-crossing fixture (Task 3) and the win-in-one prefix (Task 5) were verified with `TwixtState` while writing this plan. Each test re-asserts its fixture before using it. Task 8's `train()` names (`curriculum_sizes`, `resign_enabled`, `adjudicate_enabled`, `create_network`, `MAX_MOVES_TABLE[24] == 280`) were read from `trainer.py` at `484e32c1`; `checkpoint_dir` is still to be confirmed with a single grep.
- **Elapsed capture time and the receipt byte count:** `capture_summary.elapsed_s` is measured from `__init__` to `finish`. It is excluded from the serial/worker equality test, and it never enters a state digest. The file byte count lives in the receipt (spec §6: it cannot be self-referential).

## Review Focus

1. **A capture failure inside a worker.** The parent must fail, not hang. The test is in Task 7, `test_a_capture_error_in_a_worker_reaches_the_parent_as_worker_error_not_a_hang`, and the `CaptureError(RuntimeError)` base is pinned in Task 1.
2. **Workers together exceed the phase byte limit.** The reservation must refuse before publication. The test is in Task 4, `test_byte_budget_refuses_before_exceeding_and_is_shared`.
3. **A reused root that arrives with inherited visits.** The before counts and the root delta must stay exact. Tests: Task 2 `test_inherited_visits_keep_cumulative_after_and_exact_before`, plus Task 6's inheritance assertion.
4. **A game that ends exactly at ply 280.** It must be a `state_cap` draw with z = 0, and a fake cap at another ply must be rejected. Tests: Task 3's reader cap paths, plus the first-legal pure game.
5. **A capture directory reused, or a game file republished.** Either must refuse, never overwrite. Tests: Task 4 `test_a_capture_directory_that_already_has_a_context_refuses` and `test_publish_is_create_only_even_for_identical_bytes`.

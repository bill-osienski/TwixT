"""Stage L card (98172cef) §3.1: recover and verify the 11 E1-E3 keys H-MX dropped from the H-TB pool, under the
user's key-source approval of 2026-12-03 ("yes, read"), without htb_onpolicy.build_exclusions.

Reads (and nothing else):
  * docs/superpowers/evidence/htb-label/selection.json (sha256 161babe3...): rows["train"] only (game_id, ply, key);
    the validation arm is parsed with the file and never accessed.
  * docs/superpowers/evidence/htb-mix-fit/record.json: the two fields selection.tb.order_sha256 and
    selection.tb_dropped_keys_sha256.
  * G3's 222 committed game files (htb_onpolicy.G3_GAMES): the field "moves", first 3 entries only. No other field.
  * Diagnostic O's teacher_in.json: the field "prefix" of the entries whose prefix has length 1 or 3 (220). Longer
    prefixes are skipped by length; no other field is accessed.
E1 (entry 65's benchmark) is re-derived from its opening generator (htb_onpolicy.bench_openings), reading no file.

Candidates are the training keys at plies 1-3. The recovered set is accepted only if it holds 11 keys, reproduces
H-MX's dropped-key hash and order hash, and leaves the card's 119,989-row pool (hdn_pilot.reconstruct_pool, the
function freeze() uses). Prints counts and hashes only, never a key or a game field.
"""
import collections
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.GPU.alphazero import hdn_pilot as L      # noqa: E402
from scripts.GPU.alphazero import htb_onpolicy as H   # noqa: E402
from scripts.GPU.alphazero import htb_pilot as P      # noqa: E402


def keys_after(moves, plies):
    """state_key of the positions after each listed ply (1-based) of a move list."""
    states = H.replay(moves[:max(plies)])
    return {P.state_key(states[p]) for p in plies if p < len(states)}


def main():
    raw = (ROOT / L.SELECTION_REL).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == L.SELECTION_SHA256, "selection.json is not the pinned bytes"
    train = [(r["game_id"], int(r["ply"]), r["key"]) for r in json.loads(raw)["rows"]["train"]]
    sel = json.loads((ROOT / L.MX_RECORD_REL).read_text())["selection"]
    order_sha, dropped_sha = sel["tb"]["order_sha256"], sel["tb_dropped_keys_sha256"]
    print(f"H-MX record: order_sha256 {order_sha[:12]}..., tb_dropped_keys_sha256 {dropped_sha[:12]}...")

    cand = {k: p for _, p, k in train if 1 <= p <= 3}
    print(f"training rows {len(train)}; candidate keys at plies 1-3: {len(cand)}")

    e1 = set()
    for moves in H.bench_openings():
        e1 |= keys_after(moves, (1, 2, 3))
    g3_files = H._game_files(ROOT, H.G3_GAMES)
    e2 = set()
    for f in g3_files:
        e2 |= keys_after(json.loads(f.read_text())["moves"][:3], (1, 2, 3))
    diag = [p["prefix"] for p in json.loads((ROOT / H.DIAG_O).read_text()) if len(p["prefix"]) in (1, 3)]
    e3 = {P.state_key(H.replay(p)[-1]) for p in diag}
    print(f"sources: E1 generator {len(H.bench_openings())} openings -> {len(e1)} keys; "
          f"E2 {len(g3_files)} G3 files -> {len(e2)} keys; E3 {len(diag)} prefixes (length 1 or 3) -> {len(e3)} keys")

    hits = {k for k in cand if k in e1 or k in e2 or k in e3}
    print(f"hits: {len(hits)} (in E1 {len(hits & e1)}, E2 {len(hits & e2)}, E3 {len(hits & e3)}); by ply "
          f"{dict(sorted(collections.Counter(cand[k] for k in hits).items()))}")
    print("dropped-key hash reproduced:", P._jsha(sorted(hits)) == dropped_sha)

    pool = L.reconstruct_pool(train, hits, order_sha256=order_sha, dropped_sha256=dropped_sha)   # refuses on any miss
    rec = pool["record"]
    print(f"reconstruct_pool ACCEPTED: rows {rec['rows']}, dropped {rec['dropped']}, H-MX used {rec['mx_used']}, "
          f"pool {rec['pool']}")
    print(f"dropped_keys_sha256 {rec['dropped_keys_sha256']}")
    print(f"pool_keys_sha256    {rec['pool_keys_sha256']}")


if __name__ == "__main__":
    main()

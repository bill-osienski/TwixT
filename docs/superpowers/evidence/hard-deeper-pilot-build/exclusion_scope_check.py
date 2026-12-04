"""Stage L card (98172cef) §3.1, the user's build approval of 2026-12-03: can the 11 E1-E3 keys H-MX dropped from the
H-TB pool be recovered and verified WITHIN THE APPROVED SCOPE, without htb_onpolicy.build_exclusions?

Approved reads (and nothing else):
  * docs/superpowers/evidence/htb-label/selection.json (sha256 161babe3...): rows["train"] only, fields game_id, ply,
    key. The validation arm is parsed with the file (its bytes are hashed) and never accessed.
  * docs/superpowers/evidence/htb-mix-fit/record.json: the one field selection.tb.order_sha256.
Also used: htb_onpolicy.bench_openings(), which RE-DERIVES entry 65's openings from their generator rule and reads
no file (E1's positions at plies 1-3 are prefixes of those openings: the benchmark started every game from one).
No label, model, game file, benchmark record or other field is read. Prints counts and hashes only, never a key.
"""
import collections
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from scripts.GPU.alphazero import htb_onpolicy as H   # noqa: E402
from scripts.GPU.alphazero import htb_pilot as P      # noqa: E402

SEL = ROOT / "docs/superpowers/evidence/htb-label/selection.json"
SEL_SHA = "161babe33e7cb32371a0d830ece02077e81051f08d66399e1623d3d1fe32ed3d"
MX_REC = ROOT / "docs/superpowers/evidence/htb-mix-fit/record.json"
N_TB, DROPPED = 120_000, 11


def order_hash(keys):
    return P._jsha(keys)


def main():
    raw = SEL.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SEL_SHA, "selection.json is not the pinned bytes"
    train = [(r["game_id"], int(r["ply"]), r["key"]) for r in json.loads(raw)["rows"]["train"]]
    want = json.loads(MX_REC.read_text())["selection"]["tb"]["order_sha256"]
    keys = [k for _, _, k in train]
    print(f"train rows {len(train)}, distinct keys {len(set(keys))}, games {len({g for g, _, _ in train})}")
    by_ply = collections.Counter(min(p, 4) for _, p, _ in train)
    print("rows by ply (4 = 4 or more):", dict(sorted(by_ply.items())))
    early = {k for _, p, k in train if 1 <= p <= 3}
    print(f"candidate keys at plies 1-3 (the ledger records all 11 hits there): {len(early)}")

    rank = sorted(range(len(keys)), key=lambda i: P._sha(f"htb-mix-fit/1|tb|{keys[i]}".encode()))
    ordered = [keys[i] for i in rank]
    pos = {k: j for j, k in enumerate(ordered)}
    cut = N_TB + DROPPED
    early_top = sorted(pos[k] for k in early if pos[k] < cut)
    print(f"plies 1-3 candidates ranked inside the first {cut} of the full order (the only ranks that can change "
          f"H-MX's used list): {len(early_top)}; outside: {len(early) - len(early_top)}")

    # E1 at plies 1-3, re-derived from the generator (no file read)
    e1 = set()
    for moves in H.bench_openings():
        for s in H.replay(moves[:3])[1:]:      # the positions after plies 1, 2 and 3
            e1.add(P.state_key(s))
    hits1 = early & e1
    print(f"E1 (entry 65's 201 openings, plies 1-3) keys {len(e1)}; hits among the candidates {len(hits1)}")

    def used_without(x):
        return [k for k in ordered if k not in x][:N_TB]

    print("order_sha256 reproduced with no key removed:", order_hash(used_without(set())) == want)
    print("order_sha256 reproduced with the E1 hits removed:", order_hash(used_without(hits1)) == want)
    print(f"E1 hits ranked inside the first {cut}: {sum(pos[k] < cut for k in hits1)}")


if __name__ == "__main__":
    main()

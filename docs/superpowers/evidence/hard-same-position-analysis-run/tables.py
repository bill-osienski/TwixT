"""Descriptive tabulation of the committed analysis.json rows only (decides nothing; no other input is read)."""
import collections, hashlib, json, sys
p = sys.argv[1]
raw = open(p, 'rb').read()
a = json.loads(raw)
print(f"source {p} sha256 {hashlib.sha256(raw).hexdigest()}")
rows = a["rows"]
dis = [r for r in rows if r.get("fate")]
print(f"disagreements at ply >= 20 (seed pair 1): {len(dis)}")
t = collections.Counter((r["fate"]["class"], r["fate"]["stage"], r["fate"].get("visits")) for r in dis)
print("fate class x where dropped x T's visits at that ranking:")
for k in sorted(t, key=lambda k: (k[0], str(k[1]), k[2] or 0)):
    print(f"  {k[0]:<10} {k[1]:<8} visits {k[2]!s:<5} {t[k]}")
lq = [r["fate"]["visits"] for r in dis if r["fate"]["class"] == "LOW_Q"]
print(f"LOW_Q_EARLY (3 or 9 visits) {sum(v in (3, 9) for v in lq)}; LOW_Q_LATE (21 or ~49) {sum(v not in (3, 9) for v in lq)}")
print("fate class by colour x in-game role (descriptive):")
for k, n in sorted(collections.Counter((r["colour"], r["role"], r["fate"]["class"]) for r in dis).items()):
    print(f"  {k}: {n}")
q2 = a["q2"]["rows"]
print("Q2 T status x S status by colour (plies 20-39):")
for k, n in sorted(collections.Counter((r["colour"], r["T_status"], r["S_status"]) for r in q2).items()):
    print(f"  {k}: {n}")
print("Q2 verdict x fate class:")
for k, n in sorted(collections.Counter((r["verdict"], r["fate"]) for r in q2).items()):
    print(f"  {k}: {n}")

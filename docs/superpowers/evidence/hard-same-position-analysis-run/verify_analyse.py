"""Pre-analysis verification (model-free). Run from the hdef worktree with PYTHONPATH=. ; prints verify_check lines."""
import hashlib, json, pathlib, subprocess, sys

from scripts.GPU.alphazero import hsp_run as R
from scripts.GPU.alphazero import hsp_schedule as S
from scripts.GPU.alphazero import hsp_analyse as AN

root = R.ROOT
E = "docs/superpowers/evidence"
sha = lambda rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
fails = []
def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)

head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
print(f"checked at {head} python {sys.version.split()[0]} {sys.executable}")
check(sha(S.CARD_REL) == S.CARD_SHA256, f"card revision {S.CARD_REVISION} {S.CARD_SHA256[:8]}")
for g in ("HSP_SMOKE_AUTHORIZED", "HSP_GENERATE_AUTHORIZED", "HSP_MEASURE_AUTHORIZED", "HSP_ADJUDICATE_AUTHORIZED"):
    check(not S.gate_open(g, root), f"gate {g} closed")
check(not (root / R.RUN_REL["analyse"]).exists(), f"{R.RUN_REL['analyse']} absent (one-shot)")

# (rel, expected sha256 prefix or full, evidence commit it must equal)
EXPECT = [
    (f"{E}/hard-same-position-generate/record.json", "72a63e3763105de6d7caf91505e903529a35859b1973e26a659bfad7d27b8bb0", "ee424fa4"),
    (f"{E}/hard-same-position-generate/positions.json", "f492c1f9", "ee424fa4"),
    (f"{E}/hard-same-position-generate/generation/record.json", "90e49ef8", "ee424fa4"),
    (f"{E}/hard-same-position-measure/record.json", "397ca1220e42f767ac0ddd1d73624772420fa94eb7e24a3683c8c1ff76af8d9b", "89207c3f"),
    (f"{E}/hard-same-position-measure/teacher.json", "f666bd1f", "89207c3f"),
    (f"{E}/hard-same-position-measure/hard/hard.jsonl", "b9ea8eaf", "89207c3f"),
    (f"{E}/hard-same-position-measure/hard/record.json", "b72cb8df", "89207c3f"),
    (f"{E}/hard-same-position-adjudicate/record.json", "ec3fb1aa", "e900c648"),
    (f"{E}/hard-same-position-adjudicate/adjudication.json", "381d9b8d", "e900c648"),
    (f"{E}/hard-same-position-adjudicate-run/outer.json", "e4498eb1", "e900c648"),
]
for rel, exp, commit in EXPECT:
    h = sha(rel)
    same_commit = subprocess.run(["git", "diff", "--quiet", commit, "--", rel], cwd=root).returncode == 0
    check(h.startswith(exp), f"{rel} sha256 {h} expected {exp[:8]}")
    check(same_commit, f"{rel} unchanged since evidence commit {commit}")
p = R.committed_unchanged(root, [rel for rel, _, _ in EXPECT])
check(not p, f"all {len(EXPECT)} inputs committed and equal to HEAD {p}")

gen = json.loads((root / E / "hard-same-position-generate/record.json").read_text())
gen_inner = json.loads((root / E / "hard-same-position-generate/generation/record.json").read_text())
check(gen["status"] == "FROZEN" and gen["positions"] == 480 and gen_inner["status"] == "COMPLETED",
      f"generation FROZEN 480 (inner {gen_inner['status']})")
for stage in ("generate", "measure", "adjudicate"):
    o = json.loads((root / E / f"hard-same-position-{stage}-run/outer.json").read_text())
    clean = (o["inner_exit"], o["outer_exit"], o["outcome"], o["gate_restored"], o["survivors"], o["record_by"]) == \
        (0, 0, "COMPLETED", True, "", "script")
    check(clean, f"{stage} outer.json clean wrapper completion (wall {o['wall_seconds']} s)")
positions, doc = R._frozen(root)
check(True, f"hsp_run._frozen: positions {gen['positions_sha256'][:8]} and 22 code hashes match the freeze record")
code = R.code_hashes(root)
check(len(code) == 22 and code == gen["code_sha256"], f"code hashes {sum(code[k] == gen['code_sha256'].get(k) for k in code)} of {len(gen['code_sha256'])}")

meas = json.loads((root / E / "hard-same-position-measure/record.json").read_text())
hrec = json.loads((root / E / "hard-same-position-measure/hard/record.json").read_text())
check(meas["status"] == "COMPLETED" and meas["dropped"] == [], "measurement COMPLETED, 0 dropped")
check(hrec["status"] == "COMPLETED" and hrec["rows_sha256"] == sha(f"{E}/hard-same-position-measure/hard/hard.jsonl")
      and hrec["positions_sha256"] == gen["positions_sha256"], "hard record COMPLETED; rows and positions hashes bind")
check(all(x["same"] for x in hrec["i1"]) and all(x["same"] for x in hrec["i3"]) and len(hrec["i1"]) == len(hrec["i3"]) == 10,
      "hard I1 10/10, I3 10/10")
teacher = json.loads((root / E / "hard-same-position-measure/teacher.json").read_text())
pids = {x["id"] for x in doc["positions"]}
extra = set(teacher["scores"]) - pids
check(pids <= set(teacher["scores"]) and len(pids) == 480 and len(extra) == 10 and all(k.startswith("i3 ") for k in extra),
      f"teacher scores: all 480 study ids, plus {len(extra)} I3 prefix entries (not read by the analyser)")
check(not any("value" in s for s in teacher["scores"].values()), "no teacher value field")

adj_rec = json.loads((root / E / "hard-same-position-adjudicate/record.json").read_text())
adj = json.loads((root / E / "hard-same-position-adjudicate/adjudication.json").read_text())
check(adj_rec["status"] == "COMPLETED" and adj_rec["disputed"] == 0 and adj_rec["unknown"] == 0 and adj_rec["moves"] == 244,
      "adjudication COMPLETED, 244 moves, 0 unknown, 0 disputed")
check(adj["wiring"]["ok"] is True, "wiring ok")
hard = AN.load_hard(root / E / "hard-same-position-measure/hard/hard.jsonl")
items = R.adjudication_items(doc, teacher, hard, smoke=False)
got = [(r["id"], r["label"], r["move"]) for r in adj["results"]]
check(sorted(got) == sorted((i["id"], i["label"], i["move"]) for i in items),
      f"adjudication results = the {len(items)} items re-derived from the committed inputs")
check({r["status"] for r in adj["results"]} <= set(R.ADJ.STATUSES), "every status is a card status")
print("RESULT", "PASS" if not fails else f"FAIL {len(fails)}")
sys.exit(1 if fails else 0)

# HARD DEFENCE D2 TRACE — WHAT HAD HARD SEEN WHEN IT ELIMINATED A DEFENCE? — CARD (draft, revision 1)

**Written 2026-11-29. PROPOSAL ONLY: nothing is built, loaded, searched or played under this card.** The deployed
Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running. Model loads, games, training and push are
held. Each stage below needs its own approval.

**Follows** the Hard defence diagnostic (card `docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md`,
revision 4; ledger entries 88-91, #233-#243). Its analysis (`42a6ab31`) found D2 SEARCH: on fresh, exactly labelled
tactics at ply ≥ 54, Hard usually loses a verified defence during root halving after the defence has entered round 1
(ELIM: 18 of 23 Black and 26 of 28 Red miss positions). Its §8 says D2 justifies a visit-allocation investigation
before any setting change. This is that investigation.

**Diagnostic, not a strength test.** It records what the search had seen at the elimination. It selects no fix,
changes no setting, makes no strength claim, and draws no conclusion about the value head.

### Changes from revision 0 (the user's review, 2026-11-29)

1. **A test-only tracer that can see the tree.** Revision 0 observed through `protocolMove`'s `onProgress`. That
   could not have worked: `protocolMove` keeps its search instance local (`server/protocol_move.js:58-62`), and the
   callback receives only `{done, total, elapsed, valueEstimate}`. Revision 1 runs a **dedicated instance** of the
   shipped class `RootSequentialHalvingMCTS`, built as `protocolMove` builds it, and observes it at simulation and
   ranking boundaries (§4.1). The tracer must preserve the move, visits and round survivors on fake inference
   (stage 2) and on all 448 real T200 rows (stage 4). It records **actual** visit counts, including any extra visit
   in the final round.
2. **Visiting a reply is not seeing why it wins.** The certificate trace now reports three separate things: whether
   the first refuting reply was visited, how far the search followed the certified line, and whether it reached a
   terminal attacker win (§4.3). The single "reached" class U is split by those findings (§5.1). The classes are
   **trace findings**. The network's own value evaluations are dropped: conclusions about the value head are
   reserved for a test that isolates it (§6).
3. **Recovery and cause kept apart.** Revision 0 said reweighting cannot rescue d when q_d < q_b. That holds for the
   pair (d, b) but not for the decision: d survives if it beats enough of the **whole** candidate set, and a larger
   weight can drop a high-prior, low-q survivor below d. The reweight check now **re-ranks the entire frozen T200
   candidate set** at the higher budget's weight and is labelled an **offline comparison** (§5.3). Where the ladder
   recovers a defence, the card reports which parts of the trace changed (earlier survivors, values, weight,
   certificate trace), without attributing the recovery to one of them (§5.4).

Unchanged: the 44 ELIM positions, the 12 matched hit controls, `selection.json` (`85710b4e…`), the eight seed pairs,
and the budget ladder 200 / 800 / 3,200.

---

## 1. Questions

At the elimination that removes the last acceptable reply (the *decisive elimination* E), what had the search seen?

- **Q-K, ranking.** Did the search's values favour (or tie) the defence, so that the prior term discarded it?
- **Q-T, the refutation of the move that beat it.** When the beating move's value stayed above the defence's, had
  the search visited the attacker's certified refuting reply, followed the certified line, or reached a terminal
  attacker win on it?

And, reported **separately from these trace findings**:

- **Q-B, budget.** Does the same search with more visits keep the defence (800 and 3,200 simulations)? Does it break
  defences it already finds? Where it recovers one, what in the trace changed?

## 2. What the shipped search does (`server/root_halving.js`, read, not changed)

- From ply 20 on the 24×24 board, with no noise: the m = 16 highest shipped-prior legal moves enter. Ties go by
  (row, col).
- R = ceil(log2 m) = 4 rounds. Each round but the last gives every survivor floor(N / (R · survivors)) visits,
  round-robin in rank order, then keeps the top ceil(survivors / 2) by score. The last round splits the rest
  evenly; any remainder is **one extra visit each to the first survivors in rank order**, so final survivors can
  have unequal visits.
- **Score** = log(max(prior, 1e-12)) + (50 + maxN) · (q + 1) / 2.
  - prior is the shipped (mirror-averaged) prior.
  - q is the candidate's mean value from the root player's side (−child.qValue).
  - maxN is the largest visit count among **all** the root's children at ranking time.
  - Rank ties go to the higher prior, then (row, col).
- Below the root: ProtocolMCTS PUCT (c_puct 1.5, FPU 0). The search seed enters only in breaking selection ties
  within 1e-8, which is why the recorded choice was the same under all 8 seed pairs at every position.

Planned per-survivor cumulative visits and the value weight (50 + maxN) at each ranking, from the formula with
m = 16. At these budgets the final remainder is 0 (56 / 2, 208 / 2, 800 / 2), so the planned final visits are equal.
**The tracer records the actual counts; this table is not used in place of them.**

| Budget | After round 1 | After round 2 | After round 3 | Final ranking |
|---|---|---|---|---|
| 200 | 3 visits, weight 53 | 9, 59 | 21, 71 | 49, 99 |
| 800 | 12, 62 | 37, 87 | 87, 137 | 191, 241 |
| 3,200 | 50, 100 | 150, 200 | 350, 400 | 750, 800 |

**A larger budget changes three things at once:** the values (more evidence per candidate), the weight on those
values against the fixed log-prior term, and possibly which candidates survive the earlier rounds. §5.3-§5.4 keep
these apart and never use them to assign a cause.

## 3. Positions and seeds (frozen; model-free; unchanged from revision 0)

Frozen by `docs/superpowers/evidence/hard-defence-d2trace-build/select.py`, which reads the committed fixtures and
measurement rows through the frozen analyser's own functions. The output is `selection.json` (sha256 `85710b4e…`),
byte-equal over two runs.

- **ELIM set, 44 positions:** every stratum fixture whose shipped-arm miss was attributed to ELIM-k (entry 91).
  - By cell: Black L1 2, L2 8, L3 8; Red L1 3, L2 11, L3 12.
  - By stage: ELIM-2 8, ELIM-3 12, ELIM-4 10, ELIM-final 14.
  - The best acceptable reply's shipped-prior rank is 1 at 13 positions, 2 at 11 and 3-14 at 20.
- **Controls, 12 hit positions:** 2 per class × colour cell, each a hit under all 8 seeds, matched on the best
  acceptable reply's shipped-prior rank inside the cell's ELIM rank band, ordered by
  sha256(`hard-defence-d2trace/20261129/control/<id>`). All 12 fell inside their band.
- **Seeds:** the measurement's eight frozen pairs, unchanged: sha256(`hard-defence-diag/measure/20261127/seed
  <s>`), s = 0-7, the same at every position and budget.
- **Certificates:** the committed `certificates.json.gz`, the C2-verified loss proofs.
  - A certificate node is either an immediate attacker win `{win: cell}`, or an attacker move `{move, replies}`
    after which every defender reply either has a listed sub-certificate or allows an immediate attacker win
    (`certOk`, `tests/hdd/hdd_verify.mjs:259`).
  - **Checked model-free for this revision:** every non-acceptable move among the 56 positions' halving candidates
    has a certificate (763 of 763; the candidate set is the top 16 by shipped prior, the same at every budget). Their
    certificate depths, in attacker moves, are 1 (450), 2 (140), 3 (95), 4 (41), 5 (21), 6 (10), 7 (3), 9 (1) and
    11 (2). The stage-2 driver re-checks this before any load and refuses otherwise.

## 4. Measurements (stage 4; need approval; they load the deployed Hard; no games)

The deployed Hard is loaded as the product loads it, after the same pre-load verification as the measurement
driver (card, fixtures, certificates, the selection and its source hashes, the Hard pin, onnxruntime-node 1.23.2).
**No product file is edited**: `server/root_halving.js`, `server/protocol_mcts.js`, `server/mcts.js` and
`server/protocol_move.js` are imported unchanged.

### 4.1 The tracer (test-only, `tests/hdd/`)

- **A dedicated instance of the shipped class.** For each (position, budget, seed) the driver builds
  `new RootSequentialHalvingMCTS(inference, { nSimulations: N, cPuct: 1.5, rng: new PyRandom(seeds.search) })`,
  exactly as `protocolMove` builds it, and calls its `search(gameState)`. The readout stream is never used from
  ply 20. The class and its prototype are not touched.
- **Observation by instance-level wrappers only**, each calling the original unchanged and reading, never writing:
  - `_simulate(root, key)`: after the original returns, a **simulation boundary**. The tracer checks that exactly
    one root child, `key`, gained exactly one visit and that the root's total is the simulation count. It records
    the simulation in the current round's **observed allotment** (key → simulations).
  - `_backup(path, value)`: before calling the original, it records the leaf's kind (expanded, or terminal with
    its winner) and the path length. It keeps per-child, per-round aggregates only, not a per-simulation log.
- **Ranking boundaries.** `rank()` is a closure inside `search`, so the tracer cannot call it. It knows a boundary
  from the shipped schedule: the simulation count at which each round's allotment is complete. At that boundary the
  tree is static until the product ranks: between the last `_simulate` and `rank()`, only the `done` counter and
  `progress()` run. The tracer snapshots every child of the root:
  - prior, actual visits N, valueSum and q (root side);
  - maxN over all the root's children;
  - L, W and S as in §4.2, using the exported `score()` and the shipped tie rule;
  - the certificate trace of §4.3 for every survivor with a certificate.
- **Self-checks, each making the search VOID on failure:**
  - After the search, the tracer's top ceil(survivors / 2) at each ranking must equal the product's next
    `lastRounds` entry, and its top-ranked final survivor must equal the product's `choice`.
  - Each round's observed allotment must match the product's `lastRounds` membership, with summed counts equal to
    `visitCounts`.
  - A snapshot taken at the wrong simulation count would rank on different numbers, so the first check is also the
    check on the boundary schedule.
- **Actual visit counts** are recorded at every ranking from the tree, including any final-round extra visit. maxN
  is read from the tree, never from §2's table.

### 4.2 Logs

**At each ranking** (every budget), for every survivor:
- visits N;
- q from the root player's side;
- the log-prior term L = log(max(prior, 1e-12));
- the weighted value term W = (50 + maxN)(q + 1)/2;
- the score S = L + W and the rank.

**At the decisive elimination E** (ELIM positions, and wherever a defence is eliminated at another budget):
- **d** is the best-scored acceptable reply eliminated at E. **b** is the lowest-scored survivor, the move that took
  the last place d needed. At the final ranking, b is the chosen move.
- For both: N, q, L, W, S. Their differences ΔL = L_b − L_d and ΔW = W_b − W_d, the margin S_b − S_d = ΔL + ΔW,
  and the weight 50 + maxN.
- The **full candidate set at E** (every survivor entering that ranking, with prior, N and q) is kept for the
  offline comparison of §5.3.

**Controls:** the same per-ranking log, and at the final ranking the chosen acceptable reply against the runner-up.

### 4.3 Certificate trace (trace findings, not conclusions)

For each survivor x with a certificate, at each ranking, the tracer walks x's subtree along the certificate. Attacker
moves are as the certificate gives them. Defender replies are any the search visited. A listed reply follows its
sub-certificate. For an unlisted reply, the next certified attacker move is any immediate attacker win. It reports
**three separate findings**:

| Finding | Definition |
|---|---|
| **V, first reply visited** | the visits of the certificate's first attacker move under x (for a `{win}` root, the winning move itself) |
| **D, line followed** | the largest number of certified attacker moves on any visited path of x's subtree that follows the certificate, beside the certificate's own depth on that branch |
| **W, attacker win reached** | whether some visited path that follows the certificate ends at a terminal node won by the attacker, and how many of x's simulations ended there (each backed up as an exact loss for the root player) |

- Also descriptive: terminal attacker wins in x's subtree **off** the certificate, with their simulation count.
- For d, which has no certificate: the attacker's most-visited reply under d and its visits, and terminal attacker
  wins anywhere in d's subtree, with their simulation count.
- **What these do not show.** Visiting the first reply (V ≥ 1) does not establish that the search saw why it wins.
  Reaching a certified win (W) shows that some simulations scored an exact loss along a certified line. It does not
  show whether the remaining simulations through x, the visit split among defender replies, or the network's values
  kept q_x high. This card separates none of those. In particular it makes no claim about the value head.

### 4.4 Budgets and determinism

- **T200** (56 positions × 8 seeds = 448 searches) runs first.
- **Reproduction gate (real):** every T200 row's choice, root visit map (non-zero entries, as `measureShipped`
  builds it) and round survivors must equal the committed measurement row's (`5125bb3d`), and every T200 self-check
  must pass, for **all 448** rows. Any mismatch makes the run VOID; **T800 and T3200 never start**.
- **T800 and T3200:** the same 56 positions and 8 seeds on the same tracer, with only N changed, and the same logs.
  Recorded: choice, hit, the stage at which the last acceptable reply was eliminated (CUT is impossible for these
  positions: the candidate set does not depend on the budget), every ranking's log and the certificate traces.
- **Determinism:** 4 (position, seed) pairs, the first 4 by sha256(`hard-defence-d2trace/20261129/determinism/<id>/<s>`),
  are re-run at 800 and at 3,200 on a freshly loaded session. They must be byte-equal, excluding seconds; otherwise
  the run is VOID.

**Outputs:** `rows.jsonl` (one row per position, budget and seed, holding the rankings, the observed allotments and
the certificate traces), `determinism.json`, `record.json`. Progress lines carry counts and seconds only. Nothing is
analysed or reported by outcome until the analysis stage is approved.

## 5. Frozen interpretation (fixed now, before any build or load)

### 5.1 Trace classes at 200 simulations (T200; ELIM positions)

Each (position, seed) gets exactly one class, taken in this order. A position's shares are the mean over its seeds.
A class's rate is the mean over the 44 positions.

| Class | Condition at E | What the trace shows |
|---|---|---|
| **K: RANKING** | q_d ≥ q_b | The values favoured (or tied) d; the prior term (ΔL > 0) eliminated it. This needs b's prior above d's, unless prior and q both tie (then (row, col) decides). |
| **T0: REFUTATION NOT VISITED** | q_d < q_b, and V = 0 | The search never visited the certified refuting reply to b. |
| **T1: VISITED, NO CERTIFIED WIN** | q_d < q_b, V ≥ 1, and no visited certified path reached an attacker win | The search entered the refutation but did not follow it to a win. D reports how far it got. Impossible when b's certificate is a `{win}` root. |
| **T2: CERTIFIED WIN REACHED, b STILL AHEAD** | q_d < q_b, and a visited certified path reached a terminal attacker win | Some simulations through b ended in a certified loss, yet b's backed-up mean stayed above d's. |

- **Dominant class:** a class whose rate is ≥ 0.50, with a 95% cluster-bootstrap lower bound ≥ 0.30. The cluster is
  the position; 10,000 resamples; seed 20261129. If no class qualifies, or two both reach 0.50, the result is
  **MIXED**.
- **Reported beside the classes** (descriptive, deciding nothing):
  - the margin and its split into ΔL and ΔW;
  - N at E;
  - V, D (with the certificate's depth), W and the certified-win simulation count;
  - off-certificate wins under b; the attacker's best reply and any wins under d;
  - each class by stage, class and colour.
- **Limits of each class.**
  - T2 does not show that the value head is wrong. It shows that the search's mean for b stayed above d's after
    some certified losses had been backed up. A move in A survives only the class's horizon (L3: F12), so q_d can
    also be legitimately low.
  - T1 does not show that the search lacked depth or that the value head misjudged the line. It shows that the
    certified win was not reached.

### 5.2 Budget sensitivity (T800 and T3200; never used to assign a class)

- **Recovery rate R_N:** the mean over the 44 positions of the per-position hit fraction at budget N, with a 95%
  cluster-bootstrap interval.
  - **BUDGET-SENSITIVE:** R_3200 ≥ 0.50 with lower bound ≥ 0.30.
  - **BUDGET-INSENSITIVE:** R_3200 ≤ 0.20 with upper bound ≤ 0.35.
  - Otherwise **PARTIAL**. R_800 is reported with the same bands.
- **Controls broken at N:** the number of the 12 controls with a miss under any seed at budget N. A budget with 2 or
  more broken controls is **never proposed** as a setting.

### 5.3 Offline reweight comparison (labelled OFFLINE; T200 evidence only)

For each T200 ELIM (position, seed), and for each control at its final ranking:
- Take the **whole frozen T200 candidate set at E**: every survivor entering that ranking, with its T200 prior and q.
- Re-score it with the weight 50 + maxN that the budget-N run recorded at the ranking with the same index (same
  position and seed), and re-rank with the shipped tie rule.
- **OFFLINE-KEEPS:** d is within the top ceil(survivors / 2) (at the final ranking, first). For a control:
  whether its chosen acceptable reply stays first.
- Also reported: the exact set of weights w ≥ 0 at which d would survive that decision (the scores are linear in
  w), and the candidates d would pass or fall behind.
- **What it says:** whether the larger weight alone, applied to the evidence T200 had, would change that one
  decision. **What it does not say:** what the budget-N run did. There, the values and the earlier rounds'
  survivors may differ. It is never reported as a cause of recovery.

### 5.4 What changed where the ladder recovers a defence (descriptive)

For each ELIM (position, seed) that is a hit at budget N, and for each broken control (position, seed), the card
reports these components against T200 side by side:

| Component | Reported |
|---|---|
| **Earlier survivors** | whether the survivor set entering E's ranking index differs from T200's, and the first round where any set differs |
| **Values** | at that ranking: q_d and q_b at N against T200 (b is T200's b if present, else the lowest survivor), and whether the sign of q_d − q_b changed |
| **Weight** | the §5.3 offline result for N |
| **Certificate trace** | b's V, D and W at N against T200 |
| **Which defence** | which acceptable reply was chosen at N (it may not be T200's d) |

The components move together, so **no recovery is attributed to one of them**. The card reports the counts of each
pattern by T200 class.

### 5.5 Answers

- Q-K and Q-T are answered by the dominant class, or by MIXED, as trace findings.
- Q-B is answered by the budget band and the broken-control counts. §5.3 and §5.4 are reported beside it.
- Colour is reported, not decided (the diagnostic's Q2 is unresolved).
- A question no rule decides is **UNRESOLVED at this size**.

## 6. What each outcome would justify (each only a proposal, with its own card)

| Outcome | Justifies | Does not justify |
|---|---|---|
| K dominant | A games-judged test of halving's score balance (C_VISIT, C_SCALE or the prior term) | Training changes; a claim that the prior is wrong |
| T0 dominant, BUDGET-SENSITIVE | A games-judged budget test (the cost in move time stated), if no budget breaks 2 or more controls | Training changes |
| T0 dominant, not BUDGET-SENSITIVE | A below-root exploration diagnostic: the refuting reply's prior and PUCT allocation under the halving candidates | A budget increase |
| T1 dominant | A below-root depth diagnostic: how b's simulations split among defender replies under the threat, and how far each line runs | A value-head claim; a budget increase on this alone |
| T2 dominant | **A test that isolates the value head** on the certified lines: network evaluations along each certificate with no search, against the certified outcome. Only that test can support a value-head conclusion. | A value-head conclusion from this card; training; a search-setting change |
| MIXED | Recording the mix by stage, class and colour; no setting proposal | Any fix |

## 7. Runtime, measured basis, and caps

- **Measured basis:** the full measurement (entry 90) ran 1,552 shipped 200-simulation searches in 1,865.9 s, which
  is **1.202 s per search** on this machine, ORT 1.23.2, with the product running. The smoke (entry 89) measured
  1.288 s.
- **Estimate**, assuming the cost per simulation stays at about 6.0 ms and the tracer's overhead is small. Each
  boundary check is O(16), and each ranking's certificate walk is bounded by the tree. Deeper trees and the tracer
  may cost more, which is why the smoke measures both. Revision 1 drops revision 0's network evaluations.

  | Part | Searches | Estimate |
  |---|---|---|
  | T200 | 448 | 538 s |
  | T800 | 448 | 2,154 s |
  | T3200 | 448 | 8,617 s |
  | Determinism | 4 at 800 + 4 at 3,200 | 96 s |
  | Startup and two loads | | ~2 s |
  | **P** | | **~11,400 s (3.2 h)** |

  1.5 · P is about 17,100 s.
- **Timing smoke** (its own approval), on the tracer:
  - 4 positions, the first 4 of the 56 by sha256(`hard-defence-d2trace/20261129/smoke/<id>`), seeds 0 and 1, at all
    three budgets: 24 searches, about 200 s.
  - It records seconds per search for each budget, peak RSS, T200's reproduction booleans against the committed rows
    and the tracer self-check booleans. It writes no choice, visit count, q, prior, score or certificate finding.
  - Ceiling: TERM 3,590 s, KILL 3,600 s.
- **Pricing:** P = startup + 2·load + 448·(t200 + t800 + t3200) + 4·(t800 + t3200), with the t's the smoke's means.
  **LAUNCH_OK iff 1.5 · P ≤ 21,600 s.**
- **Run ceiling:** TERM 21,590 s, KILL 21,600 s (6 h), never raised. A capped, VOID or partial run is not analysed
  and not retried.
- **Memory:** a 3,200-simulation tree materializes at most about 3,200 children (lazy materialization), well inside
  the default heap. The tracer keeps aggregates and snapshots, not the tree. The smoke reports peak RSS.

## 7a. Prediction on record (mine, before any build; low confidence)

Revision 0's prediction stays on record in the ledger. Revision 1's classes differ, so this is restated for them:

- T200 reproduces all 448 committed rows, and every tracer self-check passes.
- Classes at 200: K about 20%, T0 about 25%, T1 about 25%, T2 about 30%. **MIXED** is the most likely result (about
  70%).
  - K is unlikely at the 13 positions where the best defence had the top shipped prior: K needs b's prior above
    d's.
  - At L1, b's certificate is often a single immediate win, so T1 is impossible there, and T0 or T2 is likely.
- Budget: R_800 about 0.25, R_3200 about 0.40 (PARTIAL). 0-1 broken controls at each budget.
- Offline (§5.3): OFFLINE-KEEPS at the 3,200 weight for about a third of T200 ELIM (position, seed)s, mostly K.
  Among recoveries, the survivor set entering E's ranking changed in about half.
- The smoke measures t3200 at 19-24 s, and LAUNCH_OK.

## 8. Approvals and constraints

- **Stages, each separately approved:**
  1. this card (revision 1);
  2. **a model-free build on fake inference:** the tracer, driver, gates, wrappers and the §5 analyser. Gates
     closed. It must pass:
     - **Tracer preservation:** on the fake sessions (`tests/hdd/hdd_measure_fake.mjs`, several logit offsets), the
       tracer's choice, root visit map and `lastRounds` equal `protocolMove`'s at 200, 800 and 3,200, and at 201
       (which forces a final-round extra visit, recorded on the first-ranked survivor). Positions are sampled from
       the fixtures, under several seeds.
     - **Self-checks hold on fake inference:** ranking reconstruction equals `lastRounds` and `choice`; observed
       allotments equal `visitCounts`.
     - **Mutation controls are caught:**
       - a tracer that consumes one draw of the search stream;
       - a snapshot one simulation late;
       - a reversed prior tie rule, on a fake with constructed prior ties;
       - a write to one child's valueSum.
     - **Certificate walker:** on hand-built trees with known certificates, it gives the right V, D and W,
       including a visited first reply with no certified win, an unlisted defender reply answered by an immediate
       win, and an off-certificate win. An off-by-one depth mutant is caught.
     - **Offline re-rank:** on constructed sets, including one where q_d < q_b and a larger weight still keeps d by
       dropping a high-prior, low-q survivor.
     - **No product file changed:** the four server files are byte-equal to `HEAD` before and after the suite.
  3. the timing smoke;
  4. the run;
  5. the analysis.
- **Gates:** a new `tests/hdd/hard_defence_d2trace_authorization.mjs` (SMOKE and RUN), closed, created in stage 2.
  Each launch is a one-line gate-open commit in a clean launch tree with `node_modules` APFS-cloned, through
  wrappers derived from the measurement's.
- **Not touched:**
  - the diagnostic's fixtures, certificates, rows, analysis and analyser (#233-#243);
  - the benchmark (#232);
  - the stale H-OP, H-TB and H-MX tests and evidence;
  - the shipped search code (no product file edited; observation is through the test-only tracer on a dedicated
    instance);
  - the deployed product, which keeps running and is never stopped.
- **Limitation:** fixtures come from heuristic play, so this card shows mechanisms on the tested tactics, not how
  often they arise in Hard's real losses. Budgets above 200 are not the shipped setting, and nothing here measures
  move time in play.

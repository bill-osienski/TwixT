# HARD DEFENCE BELOW-ROOT TRACE — WHY DID THE SEARCH NOT FOLLOW THE REFUTATION? — CARD (draft, revision 0)

**Written 2026-11-29. PROPOSAL ONLY: nothing is built, loaded, searched or played under this card.** The deployed
Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running. Model loads, games, training and push are
held. Each stage below needs its own approval.

**Follows** the Hard defence D2 trace (card `docs/superpowers/2026-11-29-hard-defence-d2-trace-card.md`, revision 1,
`52583dc0…`; ledger entries 92-95, #245-#249). Its analysis (`f5b62407`, `analysis.json` `70d1ced0…`) found the
classes MIXED at 200 simulations:
- **T0** (b's certified refuting reply never visited): 20 of 44;
- **T1** (visited, but the certified line was never followed past its first move: D = 1 at all 16): 16 of 44;
- K 4 and T2 4.

No budget can be proposed (2 broken controls at 800 and 3,200). The analysis recommended, as a judgement, one
model-only diagnostic of how the search spends its visits below b. This is that diagnostic.

**Diagnostic, not a strength test.** It records how the shipped search allocated visits under b up to the
decisive elimination E. It selects no fix, changes no setting, makes no strength claim and draws no conclusion
about the value head.

---

## 0. Read this before approving a build: can this trace change the next decision?

**Only through an exception to a closed line.** Every specific change this trace could point to is a change to
search below the root, and the ledger has closed those lines:

- **#47:** "tree-local search heuristics are closed".
- **The #47 scope exception (2026-10-19):** "FPU variants … stay closed".
- **#40-#45:** the absolute, parent-relative and policy-mass first-play values were rejected. In particular,
  `FPU = Q_parent` flipped 27.5% of controls (#43).
- **#57:** the 2026-10-16 flat-search probe "does **not** revive the rejected … FPU settings". It allows "a new,
  narrowly scoped test of this observed mechanism, chosen and reviewed on its own".

So the outcomes in §5 that justify anything justify only **a request for a narrow exception**: one fixed
below-root rule, games-judged, with its own card. **If you would not consider such an exception, every outcome of
this trace ends in "no search-change proposal". It would then be descriptive only and should not be built.** I am
stating this before any build, as asked.

**Already known from committed evidence; this trace would not change these decisions:**

- **The 5 L1 ELIM positions (all T0, certificate depth 1).** The move that beat the defence allows the opponent an
  immediate win. A **root-level** check ("does this candidate allow an immediate win?") would address exactly
  these. It needs no below-root trace and is not tree-local, so #47 does not cover it. #62 (no rescuing the stopped
  root-halving variant by changing its rules) and its own card would apply. It is listed here only so the decision
  is not wrongly attributed to this trace. It is not proposed by this card.
- **T1-A (§4.2) is 2 of 16 and cannot dominate.** At 2 T1 positions the reply was visited once (V = 1), both with
  49 visits on b.
- **A visit-allocation change at the root** (more visits for b, fewer candidates, another schedule) is weighed
  against by the D2 trace's budget results: R_800 0.159 (BUDGET-INSENSITIVE), R_3200 0.273 (PARTIAL,
  non-monotone), and 2 broken controls at each budget. Changes of this kind are also restricted by #62. No outcome
  here proposes one.

## 1. Questions

At the decisive elimination E, for the move b that beat the defence d:

- **Q-T0 (20 positions, the refuting reply r never visited):** what was r's prior rank among b's children, how
  many selections at b could have chosen it, and at each selection, did r lose on the exploration term or only
  because of the value term of the move chosen instead?
- **Q-T1 (16 positions, r visited, line not followed):**
  - which defender replies y under r received visits, and where did each line stop;
  - was the next certified attacker move a2 available at each visited y, and was it ever scored (did any selection
    at y compute its term);
  - if it was scored, why did it lose?

T0 and T1 are analysed and reported **separately**, and are never pooled into one rate.

## 2. What the shipped search does below the root (read, not changed)

From `server/root_halving.js` and `server/protocol_mcts.js` (`627c8d774df838a8` as shipped, `cPuct` 1.5):

- Every root simulation is forced to its candidate (`_simulate(root, key)`). Below that, each expanded node's child
  is chosen by `ProtocolMCTS._selectChild`.
- At node v with N_v visits, each child x has:
  - q_x = −child.qValue if visited, else **0 (first-play value 0)**;
  - u_x = 1.5 · P_x · sqrt(N_v + 1) / (1 + n_x);
  - score s_x = q_x + u_x.
- The best score wins. Scores within 1e-8 of the best form a tie set, and `rng.choice` picks from it, iterating in
  the node's shuffled order. That shuffle and choice are the only uses of the seed. The D2 trace found every trace
  seed-invariant at all three budgets (entry 95).
- A node's first visit expands it (one network evaluation) and selects nothing. So the **chances** at a node up to E
  are its visits at E minus 1.
- b's children are the attacker's replies; r and the sub-certificates' next moves a2 are attacker moves; the
  children of r are the defender's replies y.

## 3. Positions, seed and the replay requirement (frozen; model-free)

- **Positions:** the 36 ELIM positions whose class at seed 0 is T0 or T1 in the committed D2 analysis
  (`analysis.json` `70d1ced0…`, `trace_classes_200.rows`).
  - **T0, 20 positions:** E at ranking index 0 (6), 1 (7), 2 (6), 3 (1). b's visits at E are 3 / 9 / 21 / 49, so
    the chances at b are 2 / 8 / 20 / 48. Loss class: L1 5, L2 7, L3 8. Certificate depth: 1 at 5 (all L1, so r is
    an immediate win), 2 at 7, and 3-7 at 8.
  - **T1, 16 positions:** E at ranking index 0 (1), 1 (5), 2 (3), 3 (7). V is 1-33. Loss class: L2 7, L3 9.
    Certificate depth 2 at 7.
  - The model-free build writes the list as `selection.json` (create-only) and checks these counts.
- **One fixed seed per position:** seed pair 0 of the measurement's namespace (`hard-defence-diag/measure/20261127`;
  search seed 163837185379665, as in the committed rows). The traces are seed-invariant, so one seed loses nothing.
- **Budget:** 200 simulations, the shipped setting. No other budget is run.
- **Replay requirement.** Before any log is accepted, each search must meet both of the following, or the run is
  **VOID** at the first mismatch:
  1. **Measurement row:** it reproduces the committed T200 measurement row (`hard-defence-diag-measure/rows.jsonl`,
     choice, root visit map and round survivors), as the D2 trace driver already checks.
  2. **D2 trace row:** the unchanged D2 tracer's row for (position, 200, seed 0) is re-derived **byte-equal** in
     every field except `seconds`. This covers E, b, d, q_b, q_d, V, D, W, the class and the snapshots.
  - Every existing tracer self-check must also pass. A failure makes the run VOID, with no partial reading and no
    retry.

## 4. Measurements (stage 4; needs approval; loads the deployed Hard; no games)

### 4.1 The tracer extension (test-only, `tests/hdd/`)

- **Reuse:** the D2 tracer (`tests/hdd/hdd_d2trace_tracer.mjs`, built `9dd95bf8`, unchanged) on a dedicated
  `RootSequentialHalvingMCTS`, with its `_simulate` / `_backup` wrappers, boundary self-checks and certificate walk.
  - The extension is a new file. It imports the tracer and adds **one more instance-level, read-only wrapper**,
    around `_selectChild(node)`.
  - Before the wrapper calls the shipped method, it reads the node's priors, children, visits and qValues, and
    computes every child's q, u and s exactly as written in §2. It then calls the shipped method unchanged and
    records the key it returns.
  - It never calls the search stream, never writes to a node and never changes iteration order.
- **Watched nodes:** b (the root child), and r and every child y of r once they exist. Logging stops at E's ranking
  boundary, which the tracer already knows from the schedule. The search then runs to completion for the replay
  check.
- **New self-checks** (any failure makes the search VOID):
  - at every logged selection, the shipped choice lies in the tie set (scores within 1e-8 of the best) that the
    recomputed scores give;
  - the number of logged selections at b equals b's visits at E minus 1;
  - at r, it equals V − 1;
  - at each y, it equals y's visits at E minus 1;
  - the search's fingerprint (D2 tracer `searchFingerprint`) is unchanged by the extra wrapper.

### 4.2 What is logged

**At b (every T0 and T1 position).**
- r's prior P_r and its prior rank among b's children (1 = highest; ties by the shipped (row, col) order). b's
  number of children.
- The chances at b up to E.
- At each selection: the chosen child w (key, prior, prior rank, n_w, q_w, u_w, s_w), r's (n_r, q_r, u_r, s_r), r's
  score rank at that selection, the size of the tie set, and the **loss category** (§4.3) if w ≠ r.

**T0 only.**
- Whether r is an immediate attacker win: certificate depth 1, or checked by the rules engine.

**T1 only, under r.**
- For each defender reply y visited by E:
  - its visits at E, prior and prior rank among r's children;
  - whether the certificate lists y;
  - its chances.
- The next certified attacker move(s) a2 at y:
  - **listed y:** the sub-certificate's first move;
  - **unlisted y:** the set of immediate attacker wins at y, found by the rules engine. This is model-free: one
    pass over y's legal moves, each checked for a win.
- **Available:** a2 is non-empty and present in y's move list.
- **Scored:** y had at least one selection by E, so a2's term was computed.
- If scored, at each selection at y: the chosen child w's terms, the best a2's terms, and the loss category.
- **Where each line stopped:** for every visited path through r, its depth below the root and its leaf kind at E.
  The leaf kinds are: expansion of a new node, terminal attacker win, or terminal other.
- At each selection at r: the chosen y, whether it was new (unvisited), and against the best already-visited reply
  v*, the loss category of v* (§4.3).

**Nothing else.** No network evaluations beyond the search's own, no other position, no budget above 200.

### 4.3 Loss category of a target t at one selection (frozen)

Here w is the chosen child, w ≠ t, and all terms are as in §2.

| Category | Condition | Reading |
|---|---|---|
| **TIE** | \|s_w − s_t\| ≤ 1e-8 | t was in the tie set and the search stream chose w |
| **EXPLORE** | not TIE, and u_w > u_t | t loses on the exploration term alone (prior and visit counts) |
| **VALUE-FPU** | not TIE, u_w ≤ u_t, s_w > s_t, and t **unvisited** | t would win on exploration but loses because w's value term beats t's first-play value 0 |
| **VALUE-Q** | not TIE, u_w ≤ u_t, s_w > s_t, and t **visited** | t would win on exploration but loses on its own backed-up value |

At r in T1, the target is v*, the best visited defender reply, and w is a new reply. VALUE-FPU there is the #57
mechanism: a visited reply's value near −1 falls below the unvisited replies' first-play 0. The category is
assigned with v* as t, but the comparison is reversed in meaning: it says why the search widened instead of
deepening.

## 5. Frozen interpretation (fixed now, before any build or load)

### 5.1 Sub-classes, per position, in this order

**T0** (target r, unvisited at every selection, since V = 0), over all selections at b up to E:

1. **T0-V (first-play):** at least half of those selections are VALUE-FPU.
2. **T0-A (rank-limited):** otherwise, if r's prior rank > the chances at b.
3. **T0-X (exploration):** otherwise.

**T1:**

1. **T1-A (undescended):** V = 1. Known in advance: 2 positions. The b-level re-selection categories for r (mostly
   VALUE-Q or mostly EXPLORE) are reported beside it.
2. **T1-C (scored, not chosen):** otherwise, if some visited y has ≥ 1 selection by E, so a2 was scored.
   - **T1-C-V:** at least half of the a2-losing selections are VALUE-FPU.
   - **T1-C-A:** otherwise, if a2's prior rank exceeds the chances at every scored y.
   - **T1-C-X:** otherwise.
   - If a2 is unavailable at a scored y, this is reported as **T1-C-U**. Expected 0; any occurrence is listed
     position by position.
3. **T1-B (spread):** otherwise. V ≥ 2, but no visited y was selected below by E, so every line stopped at a
   defender reply's expansion.
   - **T1-B-V:** at least half of the selections at r are VALUE-FPU against v*.
   - **T1-B-X:** otherwise.

### 5.2 Mechanism groups (fixed now; used for the decision)

| Group | Sub-classes |
|---|---|
| **FIRST-PLAY** | T0-V, T1-B-V, T1-C-V |
| **PRIOR** | T0-A, T0-X, T1-C-A, T1-C-X |
| **BREADTH** | T1-B-X |
| **VISITED-VALUE** | T1-A (cannot dominate: 2 of 16, known) |

- **Rates** are taken within T0 (20 positions) and within T1 (16 positions) separately, as counts over positions,
  each with a 95% bootstrap interval (positions resampled; 10,000 resamples; seed 20261129).
- **DOMINANT** in a class iff the group's rate is ≥ 0.50 with lower bound ≥ 0.30. Otherwise the class is
  **MIXED**.
- **Reported beside, deciding nothing:**
  - every sub-class count;
  - r's and a2's prior ranks against the chances;
  - the per-selection category counts;
  - the immediate-win share among targets;
  - the stop depths and leaf kinds;
  - each by E's ranking index, loss class and colour.

### 5.3 What each outcome would justify (each only a proposal, with its own card and a ledger exception)

| Outcome | Justifies | Does not justify |
|---|---|---|
| **FIRST-PLAY dominant** in T0 or T1 | Asking for a **narrow #57 exception** to test **one** fixed below-root first-play rule, games-judged against shipped Hard. The rule must apply below the halving root only, and the card must say why #43's `Q_parent` control-flip failure (flat search, old model) does or does not transfer. | A first-play sweep or grid; any root change; a value-head claim |
| **PRIOR dominant** in T0 or T1, **and** at least half of that group's targets are immediate wins | Asking for a **narrow #47 exception** to test **one** fixed tactical ordering rule below the root: immediate attacker wins considered first. Its cost per expansion must be measured first. | A general tactical search; training |
| **PRIOR dominant**, targets mostly not immediate wins | Nothing in search. The certified moves are deeper tactics with no cheap detector, which points to the policy, and training is held. Recorded only. | Any search change; training (held) |
| **BREADTH dominant** in T1 | Nothing new. More visits at r is a budget or allocation change, already weighed against (§0). Recorded only. | A budget or allocation change |
| **MIXED** in both classes | Recording the mix. No proposal. | Any change |

If T0 and T1 point to different groups, each is reported. At most **one** follow-up is proposed: the FIRST-PLAY
row's if it fired, else the PRIOR immediate-win row's. FIRST-PLAY is the single mechanism #57 already names.

- **Already bounded, before any run:** at most 5 of 20 T0 targets are immediate wins (certificate depth 1, all
  L1). So the PRIOR immediate-win row can fire in T0 only if PRIOR holds at no more than 10 T0 positions,
  including all 5 L1 positions. It is more likely, if at all, in T1-C, where a2 is an immediate win at the
  certificate-depth-2 positions (up to 7 of 16).

### 5.4 What this trace does not show

- **A category is not a cause of the loss.** Even had r been visited, the search might not have followed it (T1
  shows exactly that) or valued it correctly (T2).
- **VALUE-FPU does not show that another first-play value would help.** The other children's values would also
  change under one, and only games can judge it.
- **VALUE-Q at r is the backed-up value of r's subtree.** That mixes network evaluations and visits, so it is not
  a value-head finding.
- Fixtures come from heuristic play, so this shows mechanisms on the tested tactics, not their frequency in Hard's
  real losses.

## 6. Runtime, measured basis and ceiling

- **Measured basis:** the D2 trace run (entry 94) traced 448 searches at 200 simulations in 608.4 s, **1.358 s per
  search**, with the product running. Startup 0.43 s, load 0.015 s.
- **Estimate:** 36 traced searches × 1.358 s = 49 s.
  - The extra wrapper logs at most 48 selections at b, plus at most 33 at r and their y's, per search, each O(number
    of children). This is small beside 200 network evaluations. **Allowing 2× for it gives about 98 s.**
  - **Determinism:** 4 positions (the first 4 of the 36 by sha256(`hard-defence-belowroot/20261129/det/<id>`)),
    re-run in a fresh session and compared byte-equal: about 11 s.
  - **P is about 110 s; 1.5 P is about 165 s.**
- **No separate timing smoke is proposed.** The whole run is about 2 minutes, priced from 448 measured searches of
  the same tracer. The fake-inference build tests cover the extension's correctness.
- **Ceiling:** TERM 1,790 s, KILL 1,800 s, never raised. That is about 11 times 1.5 P. A capped, VOID or partial
  run is not analysed and not retried.
- **Memory:** the D2 run's peak RSS was 1,336,448 KB at 3,200 simulations; 200 is well inside it.

## 7. Prediction on record (mine, before any build; low confidence)

- All 36 replays reproduce, and every self-check passes.
- **T0:** PRIOR about 55% (T0-A common at the six positions with 2 chances), FIRST-PLAY about 45%. PRIOR dominant
  in T0 with probability about 0.40, FIRST-PLAY about 0.25.
- **T1:**
  - T1-A 2 (known);
  - T1-B about 55%, mostly T1-B-V (the #57 widening at the defender's node);
  - T1-C about 30%.
  - FIRST-PLAY dominant in T1 with probability about 0.40.
- Some group dominant in at least one class: about 0.55. MIXED in both: about 0.45.
- The PRIOR immediate-win row fires: about 0.10.
- So, if built, the trace most likely ends either in a #57 exception request for one below-root first-play rule,
  or in MIXED with no proposal.

## 8. Approvals and constraints

- **Stages, each separately approved:**
  1. this card (revision 0);
  2. **a model-free build on fake inference.** It covers the extension, the driver (`run` and `plan` only), a new
     closed gate `HARD_DEFENCE_BELOWROOT_RUN_AUTHORIZED` in `tests/hdd/hard_defence_belowroot_authorization.mjs`,
     one wrapper derived from the D2 run wrapper (TERM 1,790 / KILL 1,800), the §5 analyser, and `selection.json`
     derived from `analysis.json` `70d1ced0…`. It must pass:
     - **Preservation:** on `SaltedFake` sessions, the search's choice, root visit map, `lastRounds` and
       `searchFingerprint` with the extension equal those without it, at 200 and 201.
     - **Recomputed scores:** on hand-built nodes with known priors, visits and values, the recomputed q, u and s
       equal §2's formula. Each loss category (TIE, EXPLORE, VALUE-FPU, VALUE-Q) is produced by a constructed
       case.
     - **Mutation controls caught:**
       - a wrapper that draws once from the search stream;
       - a wrapper that writes one child's valueSum;
       - a first-play value of 0.01 in the recomputation;
       - a selection logged one simulation past E;
       - a chances count off by one.
     - **Certificate a2:** the listed-y and unlisted-y (immediate-win set) rules, on hand-built trees, including an
       unavailable a2 (reported T1-C-U).
     - **The analyser** on constructed logs reaches every sub-class and every §5.3 row, including MIXED, and is
       refused on a VOID or incomplete run.
     - **No product file changed:** the four server files are byte-equal to `HEAD` before and after the suite,
       and the D2 tracer file is unchanged.
  3. the run (one launch, clean launch tree, `node_modules` APFS-cloned, one-line gate-open commit);
  4. the analysis.
- **Not touched:**
  - the D2 trace's card, tracer, driver, analyser, evidence and analysis (#245-#249);
  - the diagnostic's fixtures, certificates, rows and analysis (#233-#243);
  - the benchmark (#232);
  - H-OP, H-TB and H-MX research files and evidence;
  - the shipped search code;
  - the deployed product, which keeps running.
- **Held:** model loads, games, training and push, until each stage is approved.

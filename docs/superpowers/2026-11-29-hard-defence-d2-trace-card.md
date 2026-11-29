# HARD DEFENCE D2 TRACE — WHY DOES HALVING ELIMINATE A DEFENCE IT HAS ALREADY ADMITTED? — CARD (draft, revision 0)

**Written 2026-11-29. PROPOSAL ONLY: nothing is built, loaded, searched or played under this card.** The deployed
Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running. Model loads, games, training and push are
held. Each stage below needs its own approval.

**Follows** the Hard defence diagnostic (card `docs/superpowers/2026-11-25-hard-defence-diagnostic-card.md`,
revision 4; ledger entries 88-91, #233-#243). Its analysis (`42a6ab31`) found D2 SEARCH: on fresh, exactly labelled
tactics at ply ≥ 54, Hard usually loses a verified defence during root halving after the defence has entered round 1
(ELIM: 18 of 23 Black and 26 of 28 Red miss positions). Its §8 says D2 justifies a visit-allocation investigation
before any setting change. This is that investigation.

**Diagnostic, not a strength test.** It locates the mechanism of the ELIM losses. It selects no fix, changes no
setting, and makes no strength claim.

---

## 1. Questions

At the elimination that removes the last acceptable reply (the *decisive elimination*), which of these explains the
loss?

- **Q-K, ranking.** Did the search's evidence favour the defence, but halving's score discarded it anyway?
- **Q-M, refutation missed.** Did the move that beat the defence look better only because the search never reached
  its refutation?
- **Q-U, refutation undervalued.** Did the search reach the refutation, yet still value the beating move above the
  defence?

And, reported **separately from cause**:

- **Q-B, budget.** Does the same search with more visits keep the defence (800 and 3,200 simulations)? Does it break
  defences it already finds?

## 2. What the shipped search does (`server/root_halving.js`, read, not changed)

- From ply 20 on the 24×24 board, with no noise: the 16 highest shipped-prior legal moves enter. Ties go by
  (row, col).
- R = ceil(log2 16) = 4 rounds. Each round but the last gives every survivor floor(N / (R · survivors)) visits,
  round-robin in rank order, then keeps the top half by score. The last round splits the rest evenly.
- **Score** = log(max(prior, 1e-12)) + (50 + maxN) · (q + 1) / 2.
  - prior is the shipped (mirror-averaged) prior.
  - q is the candidate's mean value from the root player's side.
  - maxN is the largest visit count among the root's children at ranking time.
  - Rank ties go to the higher prior, then (row, col).
- Below the root: ProtocolMCTS PUCT (c_puct 1.5, FPU 0). The search seed enters only in breaking selection ties
  within 1e-8, which is why the recorded choice was the same under all 8 seed pairs at every position.
- At any ranking, all survivors have **equal visits**. So a decisive comparison is between equally visited
  candidates, and only the budget changes how much evidence each gets.

Per-survivor cumulative visits and the value weight (50 + maxN) at each ranking:

| Budget | After round 1 | After round 2 | After round 3 | Final ranking |
|---|---|---|---|---|
| 200 | 3 visits, weight 53 | 9, 59 | 21, 71 | 49, 99 |
| 800 | 12, 62 | 37, 87 | 87, 137 | 191, 241 |
| 3,200 | 50, 100 | 150, 200 | 350, 400 | 750, 800 |

**Consequence for reading Q-B.** A larger budget brings more evidence and also a larger value weight against the
fixed log-prior term. Recovery at a higher budget can therefore come from either. §5 separates them.

## 3. Positions and seeds (frozen now; model-free)

Frozen by `docs/superpowers/evidence/hard-defence-d2trace-build/select.py`, which reads the committed fixtures and
measurement rows through the frozen analyser's own functions. The output is `selection.json`, byte-equal over two
runs.

- **ELIM set, 44 positions:** every stratum fixture whose shipped-arm miss was attributed to ELIM-k (entry 91).
  - By cell: Black L1 2, L2 8, L3 8; Red L1 3, L2 11, L3 12.
  - By stage: ELIM-2 8, ELIM-3 12, ELIM-4 10, ELIM-final 14.
  - The best acceptable reply's shipped-prior rank is 1 at 13 positions, 2 at 11 and 3-14 at 20.
- **Controls, 12 hit positions:** 2 per class × colour cell, each a hit under all 8 seeds. They are matched on the
  best acceptable reply's shipped-prior rank, inside the cell's ELIM rank band, ordered by
  sha256(`hard-defence-d2trace/20261129/control/<id>`). All 12 fell inside their band.
- **Seeds:** the measurement's eight frozen pairs, unchanged: sha256(`hard-defence-diag/measure/20261127/seed
  <s>`), s = 0-7, the same at every position and budget.
- **Certificates:** the committed `certificates.json.gz`, the C2-verified loss proofs. Every reply outside A has
  one, so every move that beats a defence has one.
  - A certificate is the attacker's refuting move: either an immediate win, or a threat move after which each
    defender reply either has a sub-certificate or allows an immediate win.

## 4. Measurements (stage 3; need approval; they load the deployed Hard; no games)

The deployed Hard is loaded as the product loads it, after the same pre-load verification as the measurement
driver (card, fixtures, certificates, the selection and its source hashes, the Hard pin, onnxruntime-node 1.23.2).
The shipped code is not edited.

**T200, instrumented replay at 200 simulations** (56 positions × 8 seeds = 448 searches).
- The search is the product's `protocolMove` with the shipped policy (nSims 200). It is observed through its existing
  `onProgress` callback, set to fire after every simulation. At each round boundary, before ranking, the callback
  snapshots the root: for every survivor, its visits, q, prior and subtree.
  - Observation only: no state is changed and no random stream is consumed.
- **Reproduction gate:** every T200 row's choice, full root visit map and round survivors must equal the committed
  measurement row's, byte for byte. Any mismatch makes the run VOID before any other budget runs.

**At each ranking** (every budget), for every survivor:
- visits N;
- q from the root player's side;
- the log-prior term L = log(max(prior, 1e-12));
- the weighted value term W = (50 + maxN)(q + 1)/2;
- the score S = L + W and the rank.

**At the decisive elimination E** (ELIM positions, and wherever a defence is eliminated at another budget):
- **d** is the best-scored acceptable reply eliminated at E. **b** is the lowest-scored survivor, the move that took
  the last place d needed; at the final ranking, b is the chosen move.
- For both: N, q, L, W, S. Their differences ΔL = L_b − L_d, ΔW = W_b − W_d, the margin S_b − S_d = ΔL + ΔW, and
  the weight 50 + maxN.
- Two counterfactual orders, computed from the logged numbers only: value alone (q_d vs q_b) and prior alone.
- **Refutation tracing in b's subtree at E**, using b's certificate:
  - the visits of the certificate's first attacker move under b;
  - whether b's subtree holds a terminal attacker win, and its visits;
  - the certificate depth reached: the longest path in b's search tree that follows the certificate, counted in
    attacker moves.
  - The same three are logged for d's subtree, with the attacker's best-visited reply, descriptively.
- **The network's own value** of the positions after d and after b: one evaluation each, after the search, so it
  cannot affect it. It is reported descriptively, to separate the value head from the search's backed-up q.

**Controls:** the same per-ranking log, and at the final ranking the chosen acceptable reply against the runner-up.

**T800 and T3200:** the same 56 positions and 8 seeds through `protocolMove`, with only nSims changed (800, then
3,200), and the same instrumentation. Recorded: choice, hit, stage (CUT is impossible, since round 1 does not
depend on the budget), and every ranking's log.

**Determinism:** 4 (position, seed) pairs, the first 4 by sha256(`hard-defence-d2trace/20261129/determinism/<id>/<s>`),
are re-run at 800 and at 3,200 on a freshly loaded session. They must be byte-equal, excluding seconds; otherwise
the run is VOID.

**Outputs:** `rows.jsonl` (one row per position, budget and seed), `determinism.json`, `record.json`. Progress lines
carry counts and seconds only. Nothing is analysed or reported by outcome until the analysis stage is approved.

## 5. Frozen interpretation (fixed now, before any build or load)

**Cause at 200 simulations** (T200; ELIM positions). Each (position, seed) gets exactly one class. A position's
shares are the mean over its seeds. A cause's rate is the mean over the 44 positions.

| Class | Condition at E (in this order) | Reading |
|---|---|---|
| **K: RANKING** | q_d ≥ q_b | The search's evidence favoured (or tied) the defence; the prior term (ΔL > 0) eliminated it. It needs b's prior to exceed d's, unless both prior and q tie (then (row, col) decides). |
| **M: REFUTATION MISSED** | q_d < q_b, and in b's subtree the certificate's first attacker move has 0 visits and no terminal attacker win is present | b looked better because the search never reached a refutation of b |
| **U: REFUTATION UNDERVALUED** | q_d < q_b, and the refutation was reached (the certificate's first attacker move has ≥ 1 visit, or b's subtree holds a terminal attacker win) | The search reached the refuting line, yet b's backed-up value stayed above d's |

- **Dominant cause:** a class whose rate is ≥ 0.50, with a 95% cluster-bootstrap lower bound ≥ 0.30. The cluster is
  the position; 10,000 resamples; seed 20261129. If no class qualifies, or two both reach 0.50, the result is
  **MIXED**.
- **Reported beside the classes** (descriptive, deciding nothing):
  - the margin and its split into ΔL and ΔW;
  - N at E;
  - the certificate depth reached;
  - the network's own values after d and b;
  - each class by stage, class and colour.
- A U position does not show that the value head is wrong. A move in A survives only the class's horizon (L3: F12),
  so q_d can be legitimately low. U says the search reached the refutation of b and still preferred b.

**Budget sensitivity** (T800 and T3200; reported separately, and never used to assign a cause).
- **Recovery rate R_N:** the mean over the 44 positions of the per-position hit fraction at budget N, with a 95%
  cluster-bootstrap interval.
  - **BUDGET-SENSITIVE:** R_3200 ≥ 0.50 with lower bound ≥ 0.30.
  - **BUDGET-INSENSITIVE:** R_3200 ≤ 0.20 with upper bound ≤ 0.35.
  - Otherwise **PARTIAL**. R_800 is reported with the same bands.
- **Controls broken at N:** the number of the 12 controls with a miss under any seed at budget N. A budget with 2 or
  more broken controls is **never proposed** as a setting.
- **Evidence or reweighting.** Recovery is tabulated against the T200 cause:
  - **K positions:** a *reweight-only* check uses T200's q's with the higher budget's weight at the same round. If d
    would then have survived, the recovery can come from reweighting alone, and it is labelled
    REWEIGHT-SUFFICIENT.
  - **M and U positions:** reweighting cannot flip the comparison (q_d < q_b, and a larger weight only widens b's
    lead), so any recovery means the evidence changed. For M positions, whether the higher budget visits the
    refutation is reported.

**Questions:**
- Q-K, Q-M and Q-U are answered by the dominant cause, or by MIXED.
- Q-B is answered by the budget band and the broken-control counts.
- Colour is reported, not decided (the diagnostic's Q2 is unresolved).
- A question no rule decides is **UNRESOLVED at this size**.

## 6. What each outcome would justify (each only a proposal, with its own card)

| Outcome | Justifies | Does not justify |
|---|---|---|
| K dominant | A games-judged test of halving's score balance (C_VISIT, C_SCALE or the prior term) | Training changes; a claim that the prior is wrong |
| M dominant, BUDGET-SENSITIVE | A games-judged budget test (the cost in move time stated), if no budget breaks controls | Training changes |
| M dominant, not BUDGET-SENSITIVE | A below-root exploration diagnostic: the attacker's refuting reply's prior and PUCT allocation under the halving candidates | A budget increase |
| U dominant | A value-side diagnostic along the certified lines (the network's values on forced-loss continuations) | Training on this alone; a search-setting change |
| MIXED | Recording the mix by stage, class and colour; no setting proposal | Any fix |

## 7. Runtime, measured basis, and caps

- **Measured basis:** the full measurement (entry 90) ran 1,552 shipped 200-simulation searches in 1,865.9 s, which
  is **1.202 s per search** on this machine, ORT 1.23.2, with the product running. The smoke (entry 89) measured
  1.288 s.
- **Estimate**, assuming the cost per simulation stays at about 6.0 ms. Deeper trees may cost more, which is why the
  smoke measures it:

  | Part | Searches | Estimate |
  |---|---|---|
  | T200 | 448 | 538 s |
  | T800 | 448 | 2,154 s |
  | T3200 | 448 | 8,617 s |
  | Determinism | 4 at 800 + 4 at 3,200 | 96 s |
  | Startup and two loads | | ~2 s |
  | **P** | | **~11,400 s (3.2 h)** |

  1.5 · P is about 17,100 s.
- **Timing smoke** (its own approval):
  - 4 positions, the first 4 of the 56 by sha256(`hard-defence-d2trace/20261129/smoke/<id>`), seeds 0 and 1, at all
    three budgets: 24 searches, about 200 s.
  - It records seconds per search for each budget, plus T200's reproduction booleans. It writes no choice, visit
    count, q, prior or score.
  - Ceiling: TERM 3,590 s, KILL 3,600 s.
- **Pricing:** P = startup + 2·load + 448·(t200 + t800 + t3200) + 4·(t800 + t3200), with the t's the smoke's means.
  **LAUNCH_OK iff 1.5 · P ≤ 21,600 s.**
- **Run ceiling:** TERM 21,590 s, KILL 21,600 s (6 h), never raised. A capped, VOID or partial run is not analysed
  and not retried.
- **Memory:** a 3,200-simulation tree materializes at most 3,200 children (lazy materialization), well inside the
  default heap. The smoke reports peak RSS.

## 7a. Prediction on record (mine, before any build; low confidence)

- T200 reproduces all 448 committed rows (the seed only breaks exact ties).
- Cause at 200: U about 45%, M about 30%, K about 20%, so **MIXED** is the most likely result (about 60%).
  - K is unlikely at the 13 positions where the best defence had the top shipped prior: K needs b's prior above
    d's. M is most likely at L1, where b's refutation is a single immediate win.
- Budget: R_800 about 0.25, R_3200 about 0.40 (PARTIAL). 0-1 broken controls at each budget.
- The smoke measures t3200 at 19-23 s, and LAUNCH_OK.

## 8. Approvals and constraints

- **Stages, each separately approved:**
  1. this card;
  2. a fake-inference build: driver, gates, wrappers and the analyser for §5. Model-free, tested on fake inference,
     gates closed;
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
  - the shipped search code;
  - the deployed product, which keeps running and is never stopped.
- **Limitation:** fixtures come from heuristic play, so this card shows mechanisms on the tested tactics, not how
  often they arise in Hard's real losses. Budgets above 200 are not the shipped setting, and nothing here measures
  move time in play.

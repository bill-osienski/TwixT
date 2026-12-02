# WHERE DO HARD AND THE TEACHER PART WAYS ON THE SAME BOARD? — SAME-POSITION DIVERGENCE CARD (revision 2)

**Written 2026-11-30, at the user's request, after the context-sensitivity probe scored SMALL and its line closed
(ledger Post-closure entry 102, #265). Revision 1 the same day, after the user's review, before anything is built
(revision 0 was `38e425e7…`). Revision 2 on 2026-12-01, at the user's direction after the smoke (ledger Post-closure
entry 105, #270) and before any study play (revision 1 was `4143d1dd…`): the quotas change, nothing else is
reopened.** The smoke ran under revision 1 and its evidence stands as written. Revision 1 was a proposal only when
written; its text below is kept where revision 2 does not change it.

**Changes in revision 2** (the user's amendment, 2026-12-01; questions, measurements, readouts, rules, caps and the
1.5× launch margin are unchanged):

1. **Quotas** (§3.2). The study keeps 480 positions: **40 per colour × engine-to-move group at plies 6-19** (160) and
   **80 per group at plies 20-39** (320). **Plies 40-59 are dropped:** the late subcells have quota 0, are full from
   the start and are never attempted. Ply ≥ 20 still means 320 positions, so §6.3's N = 320 thresholds, §9.2's
   evaluation budget and §9.3's worst case (640 adjudicated moves) are unchanged.
2. **Both Q1 and Q2 are kept**, including the independent tactical check, on plies 20-39 only. Q1's stage cells are
   opening and middle. **Q2 now speaks only for plies 20-39** (§6, §7): a NO_TACTICAL_ROUTE there says nothing about
   plies ≥ 40, where the defence diagnostic (#243) found Hard's tactical misses.
3. **Generation is repriced from the committed smoke pricing only** (§9.3): the smoke's per-group projections
   (`pricing.json`, `7cc5f963…`, priced at 40 per subcell in every stage) scaled to the revision-2 quotas, which is
   exact under the frozen rule because a group's cost is linear in its quota. The yield bounds, role pooling, per-ply
   time, 1.5× margin and caps are the frozen ones. The omitted late band adds no cost and cannot leave the projection
   unestablished; a retained group with missing data still blocks launch. No smoke is rerun, and the smoke's T = S
   count (#270) is not used.
4. **Predictions are restated** (§8.2) before any study play; revision 1's stay on record (§8.1).

**Revision 1 status line (kept as written then; since then the build and the smoke have run, ledger entries 103-105).** This card is a proposal only. Nothing is built, generated, loaded, played or scored.
No gate exists for it yet. The deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running and is
never stopped, restarted or loaded through the product server. Each stage in §10 needs its own approval. Nothing is
pushed.

**Purpose.** Find which differences between Hard's and the teacher's choices are worth testing as explanations of the
strength gap. The study locates and, where it can, certifies differences; it does not test any explanation.

**Changes in revision 1** (the user's review; the position source, cells and the T / P / S comparison are unchanged):

1. **Search attribution is separated from model diagnosis** (§5.2). At the ranking that drops the teacher's move,
   the whole candidate set entering that ranking is reranked by backed-up q alone, with the same survivor count and a
   fixed tie rule. The move's classes are CUT, **PRIOR_TERM** (it would survive the q-only reranking, so the halving
   score's log-prior term removed it) and **LOW_Q** (it would not), each reported with its visit count. LOW_Q is a
   search observation, never a value-head finding. Revision 0's single-survivor q comparison and its VALUE / RANKING
   classes are withdrawn. The follow-up rules (§7) are rewritten to match.
2. **The tactical verdict states what the solver proves** (§6). Each move gets one status: PROVEN_WIN, REFUTED_F12,
   UNREFUTED_F12, or unknown (CAPPED, UNVERIFIED, DISPUTED). The counted case is renamed
   **HARD_REFUTED_TEACHER_UNREFUTED_F12**; the reverse and the proven-win cases are reported separately.
   NO_TACTICAL_ROUTE now counts every unknown that could be a positive as one; if they could change the verdict, it
   is UNRESOLVED.
3. **Adjudication is priced before 480 positions are committed** (§9). The smoke is enlarged (40 positions) and runs
   generation, measurement and adjudication on its own namespace, writing pricing only. A per-move JavaScript wall cap
   (900 s) bounds the heavy tail (the defence diagnostic's slowest single root reply took 6.5 h; entry 88). Each stage
   has written evidence it needs to proceed (§9.3). §7 states which follow-up, if any, a descriptive result justifies
   when the tactical check is inconclusive.
4. **Prefix replays are kept as explicit integrity evaluations** (§4.3), listed in the permissions (§10) and the
   evaluation budget (§9.2). They are the only evaluations outside the frozen file, and they decide nothing but
   integrity.

**What this card does not reopen.** The context-sensitivity line stays closed under #265: none of its 232 frozen
items, scores or rules are used. The flip-pair line stays closed under #260. The Hard-vs-teacher match stays spent
under #232: no game record, outcome field or analysis output of that benchmark is read, pooled or re-cut; its
openings enter only as exclusions, re-derived from the committed generator (§3.2). The student–teacher benchmark
(#195) and the one-move-loss check (#256) stay closed. No search, ranking, budget, prior or protocol change is
proposed or tested here (#47, #57, #62, #249, #251).

## 1. What is already established (permitted ledger material only)

| Source | What it established | What it did not |
|---|---|---|
| Source comparison, first and second pass (2026-11-03; #166) | twixtbot's evaluated weights are upstream `six-917000`. The variable index showed 20 residual blocks, 48 filters and 5×5 kernels against our 6 × 128 × 3×3; a spatial value head, `abs` activation, 4-way augmentation; training scale roughly 917 K steps (inferred) against 65-82 K (estimated). | Which difference, if any, causes the gap. No measurement was made. |
| Student–teacher benchmark (entry 65; #195) | Under our rules the teacher's raw policy (mirror-averaged, argmax, no search) beat the H-TB student: network 0.045 TRAILS, shipped `hard` (78c16a31, 200 simulations, T 1.0 readout through ply 19) 0.118 TRAILS. Descriptively, the shipped player scored lower as Black (0.045) than as Red (0.191). Arm P games: mean 53.9 plies, median 35, range 25-572. | An Elo or a gap size; why search closed little of the gap (arm P mixes the network, our search and the T 1.0 opening sampling). |
| H-TB fit (entry 52, as cited in entry 65) | The old student agreed with the teacher's top-1 at 65.1% (policy KL 0.574) on its fit's held-out set. | Agreement on positions the matchup reaches; agreement after search; whether agreement matters for strength (#53). |
| Hard-vs-teacher match (entry 85; #232) | NOT SHOWN: the new Hard was not shown closer to the teacher than the previous Hard. | Anything else is not used here (#232, #253). |
| Defence diagnostic (entries 86-91; #243) | On fresh heuristic-play tactics at ply ≥ 54, Hard as shipped missed verified defences at 0.16-0.38 per class. The dominant loss is during halving after round 1 (ELIM), not the first-round cut: the defence usually had shipped-prior rank 1-6 and entered search. The shipped choice was seed-invariant at all 192 positions. No colour disparity was established. | How often this arises in Hard's real games; positions the matchup reaches. |
| D2 trace (entries 92-95; #249) | Among the 44 ELIM losses, the defence held the better q against the move it lost to, and the prior term removed it, at 4 of 44 (K). Most losses had the refutation unvisited (T0, 0.45) or visited without the certificate being followed (T1, 0.36). More budget recovered some and broke 2 controls; no budget was proposed. | Whether the same pattern governs non-tactical, matchup positions; a whole-set q-only reranking (not computed). |
| One-move-loss count (entry 97; #253, #256) | In the 600 recorded new-Hard benchmark games (approved fields only), Hard's final choice at ply ≥ 20 lost at once while a safe move existed in 16 of 11,249 moves (0.14%); 507 moves were UNDEFENDABLE. | Deeper tactics; any strength effect. |
| Context lines (entries 98, 102; #260, #265) | F1 found no verified flip pair. The probe found that one distant opponent move almost never shifts the teacher's raw preference between two model-free local candidates (S = 0, R = 0 of 200; upper95(S/N) 0.0149). | That whole-board context never matters; anything about the teacher's own choices (its top move was A or B in 2 of 400 positions). |

**The open gap.** No study has put deployed Hard and the teacher on the same positions from the matchup itself
and asked where their choices part: in Hard's prior, in Hard's search, or in the opening readout. Every earlier
tactic result used heuristic-play fixtures, and every earlier agreement figure was the old student's prior on its
fit's held-out set.

## 2. The two questions

- **Q1 — where do the bots diverge?** On fresh positions from the matchup, compare the teacher's actual greedy move
  T with Hard's top move by shipped prior P and Hard's final 200-simulation choice S. Where T ≠ S, trace T through
  Hard's decision: its prior rank, whether it enters search, the ranking at which it is dropped, and whether a
  q-only reranking of that ranking's whole candidate set would have kept it. Report by side-to-move colour and game
  stage. This is search attribution; it diagnoses neither network.
- **Q2 — on the disagreements, is one move provably better within a stated family?** An exact, rules-only tactical
  check, defined in §6 before any output exists, run by two independent implementations on every ply ≥ 20
  disagreement. It judges only what the F12 forcing family decides. It does not use either network or teacher
  agreement.

## 3. Position source

### 3.1 Why matchup positions

The strength gap is measured in games between these two players, so the positions that matter are the ones those
games reach. Heuristic-play positions (the defence fixtures, the probe items) show mechanisms, not how often they
arise against this opponent. Hard self-play shows Hard's own distribution. Teacher self-play shows positions Hard
never steers into. Hard-vs-teacher prefixes from fresh openings are the closest available route to strong-play
relevance; no independent expert game source exists (R1 NO_GO).

### 3.2 Schedule (fixed before any engine runs)

- **Namespaces:** study `hard-same-position/20261130`; smoke `hard-same-position/20261130/smoke` (never part of the
  study). Openings and seeds use the benchmark generator's rule (`hard_bench_schedule.py`: 4-ply openings by hash
  over our legal moves in rows and columns 4-19; seeds `sha256(f"{NS}/{stage}/slot {j}/hard {colour}/ply {ply}")`,
  hex 0-11 search, 12-23 readout) in each namespace.
- **Exclusions by position after ply 3, under the four goal-preserving symmetries:** the benchmark card's §5.1 sets
  (1,317 four-ply evaluation openings, 324 six-ply evaluation prefixes, 6,546 training openings); entry 65's
  openings; the Hard-vs-teacher benchmark's smoke opening and 300 openings. The last two are **re-derived in memory
  from the committed generators** (their namespaces and rules), not read from either benchmark's evidence. Every
  skip is recorded with its reason. The study and smoke openings are disjoint from each other. Within the study, a
  position equal under the symmetries to an earlier frozen position is a DUPLICATE.
- **Cells (revision 2):** side to move (Red at even ply, Black at odd) × engine to move (Hard or the teacher) ×
  stage — **opening** plies 6-19 (Hard's PUCT search and T 1.0 readout), **40 positions per group, 160**; **middle**
  plies 20-39 (root halving), **80 per group, 320**. **480 total.** Plies 40-59 (the revision-1 late band) are not
  sampled: their subcells have quota 0 and never enter the rotation.
  *(Revision 1 read: "**middle** 20-39 and **late** 40-59 (root halving). Six cells, 80 positions each, 480 total.
  Within a cell, Hard's game colour alternates by slot, so 40 positions have Hard to move and 40 the teacher." The
  smoke ran under it.)*
- **Target ply** t for slot j: `band_lo + (h mod width)`, h from `sha256(f"{NS}/target/slot {j}")`, then the
  cell's parity. Slots are assigned to cells round-robin; a filled cell drops out of the rotation, and a quota-0
  cell is filled from the start.

### 3.3 Generation (model loads: both engines; no sampled position is scored)

- From the slot's opening, plies 4 to t − 1 are played: Hard as shipped (`protocolMove`, hard policy, the slot's
  seeds) on its colour, the teacher at entry 65's configuration (`hard_bench_teacher.py`: twixtbot-ui `83749f23`
  through the H-TB label path's wrapper, mirror-averaged raw policy, argmax over our legal moves, no search; value
  discarded unread) on the other.
- **The game stops when the position with t moves made is reached.** Neither engine acts on the sampled position
  during generation, so nothing has scored it before the freeze. The winner of a game is never computed.
- If the position is terminal before or at ply t, the slot is NO_POSITION (TERMINAL); a DUPLICATE is NO_POSITION
  (DUPLICATE). Only the reason is kept. The cell takes its next slot. No retry of a slot.
- **Kept per slot:** opening, Hard's colour, target ply, seeds, the move list, the reason if NO_POSITION, and wall
  time. **Not kept:** priors, visits, values, logits, per-move times.
- **Cap:** TERM 28,790 s / KILL 28,800 s. A cell short at the cap is reported short with its count; there is no
  top-up and no second run. The frozen file holds what was reached.
- **Freeze:** `positions.json` (sha256 recorded) and `record.json` (counts by cell and reason, attempts, wall,
  exclusion counts, the integrity-replay plies of §4.3, and the sha256 of the measurement, adjudication and analysis
  code) are committed before any measurement approval is requested.
- **Limitation, stated now:** positions in later bands exist only in games that last that long. TERMINAL counts by
  cell reveal game-length frequencies, never who won; they are reported as counts only and decide nothing.

## 4. Measurement (once, on the frozen positions)

Two separate processes. **Lockstep first, with no network loaded:** every position replays from the empty board
under our rules (`server/gameLogic.js`) and under the teacher adapter's replay, with identical pegs, links, side to
move and legal set, before either network loads (as entry 102's run did).

### 4.1 The three moves

- **T — the teacher's move:** `hard_bench_teacher.py`'s move selection unchanged (the same call the generator used),
  argmax over our legal moves, ties by (row, col). The top 16 by mirror-averaged policy are kept, descriptive. The
  value output is not read.
- **Hard M1:** raw logits and softmax in both orientations, and the shipped prior, checked to be the float32 mean of
  the two softmaxes (`hdd_measure.mjs`'s M1, unchanged). **P** = argmax of the shipped prior, ties by (row, col) —
  the same order halving uses to pick its candidates.
- **Hard S, ply ≥ 20:** the shipped halving choice from a dedicated `RootSequentialHalvingMCTS` built as
  `protocolMove` builds it, traced read-only by the D2 tracer (`tests/hdd/hdd_d2trace_tracer.mjs`; self-checks
  against `lastRounds`, the choice and the visit counts). At every ranking it records each candidate's prior,
  visits, q and halving score. **Seed pair 1 is the score of record**; seed pair 2 is run and any change is reported
  (entry 91 found none at 192 positions).
- **Hard S, ply < 20:** the shipped `ProtocolMCTS` at 200 simulations, seed pairs 1 and 2. The T 1.0 readout plays
  each move with probability visits / 200, so **q_T = N(T) / 200 exactly** (mean over the two seed pairs); the modal
  move M is reported. No sample is drawn.

### 4.2 Scope

Every readout uses only positions in the frozen file. The only other evaluations are the integrity evaluations of
§4.3, whose outputs are compared with a recorded value and otherwise discarded.

### 4.3 Integrity evaluations (explicit; decide only VOID / not VOID)

| Id | What | Positions | Per engine | Pass condition |
|---|---|---|---|---|
| **I1** | Hard determinism | 10 frozen positions, by hash, re-run in a fresh Hard session, seed pair 1 | 10 M1 + 10 searches | every recorded field byte-equal (seconds excluded) |
| **I2** | Teacher repeat | 10 frozen positions, by hash, re-evaluated in a fresh teacher process | 10 move selections (20 raw evaluations) | the same T |
| **I3** | Generation replay | 10 Hard-moved and 10 teacher-moved **prefix plies** (not in the frozen file), drawn by hash from the generation record and listed in `record.json` at the freeze | Hard 10 searches with the generation seeds; teacher 10 move selections (20 raw evaluations) | the recorded move; nothing else is kept |

I3 verifies that generation played the pinned engines as shipped. Its positions are never scored for any readout.
Any I1-I3 failure is VOID.

## 5. Q1 readout (frozen before generation)

### 5.1 Agreement (descriptive, by colour × stage and pooled)

a_P = share with P = T; a_S = share with S = T at ply ≥ 20, and mean q_T at ply < 20. Wilson 95% intervals
(bootstrap for mean q_T). Positions are one per game, so they are independent.

### 5.2 Fate of T where S ≠ T, ply ≥ 20 (the primary readout)

**Where T was dropped:**

| Stage | Definition |
|---|---|
| **CUT** | T's shipped-prior rank > the candidate count m (16 unless fewer moves are legal): it never enters search. |
| **ELIM-r** | T entered and was dropped at the ranking that ends round r (r < R). |
| **FINAL** | T reached the last round and S outranked it. |

**Why, by a q-only reranking of the same ranking.** At the ranking that dropped T, take **every candidate entering
that ranking**, rerank them by backed-up q alone (q from the root player's side), and keep the same number the
schedule kept (⌈n/2⌉; 1 at FINAL). Tie rule, fixed: higher q, then more visits, then lower (row, col). The prior
does not enter.

- **PRIOR_TERM:** T would survive the q-only reranking. Its q was good enough among that set; the halving score's
  log-prior term removed it.
- **LOW_Q:** T would not survive. Its backed-up q, at the visits it had, ranked below the kept number.

Each ELIM or FINAL case is reported with **T's visits at the drop** and its q-only rank. With m = 16 and 200
simulations, the schedule fixes those visits: 3 at the first ranking, 9 at the second, 21 at the third, and about
49 per finalist (entry 95's traces). Every candidate at one ranking has the same visits up to the final round's
remainder, so the q-only comparison is like for like.

**What the classes mean.** PRIOR_TERM and LOW_Q attribute the drop inside the search. **LOW_Q is a search
observation:** a low q after 3 or 9 visits mostly reflects which few lines the search sampled. Neither class
isolates a value-head or policy-head defect, and neither says T was the better move.

Collapsed classes: **CUT**, **PRIOR_TERM**, **LOW_Q** (with a visits-at-drop breakdown: 3 / 9 / 21 / ~49).
Clopper–Pearson 95% intervals on the pooled ply ≥ 20 disagreements n_d.

**Rule (pooled; by colour × stage descriptive):**
- n_d < 60: UNDERPOWERED; no location is named.
- **PRIOR_TERM_LED** if lower95(PRIOR_TERM) ≥ 0.50; **LOW_Q_LED** if lower95(LOW_Q) ≥ 0.50; **CUT_LED** if
  lower95(CUT) ≥ 0.50; otherwise **MIXED**.
- LOW_Q_LED is reported with its visits breakdown. LOW_Q_EARLY (dropped at 3 or 9 visits) and LOW_Q_LATE (21 or
  ~49) are descriptive; neither changes the verdict.

### 5.3 Opening band (ply < 20)

T's fate in PUCT: **UNVISITED** (N(T) = 0), **MINOR** (0 < N(T) < max), **LEADER** (N(T) is the maximum). The
expected disagreement 1 − q_T is split across the three. **READOUT_LED** if the bootstrap lower95 of LEADER's share of
Σ(1 − q_T) is ≥ 0.50: the opening divergence comes from sampling at T 1.0, not from the search's ranking.

### 5.4 Also reported, deciding nothing

T's shipped-prior and raw ranks (both orientations); prior mass on T; P→S switches (P = T but S ≠ T, and P ≠ T but
S = T, with the caveat that the first is partly mechanical when a_P is high); the split by in-game role (Hard to move
vs the teacher to move); seed pair 2 changes.

## 6. Q2 — the independent check (frozen before generation)

**Scope (revision 2):** every ply ≥ 20 position is now at plies 20-39. Every Q2 count, status and verdict describes
plies 20-39 only and is never extended to plies ≥ 40.

**Subset:** every ply ≥ 20 position with S ≠ T (seed pair 1), in frozen order; no selection by any score. The
opening band is not adjudicated: every F12 attacker move must leave an immediate win, so the attacker needs a 12-peg
chain, and no position of any F12 class exists before ply 21 (defence card revision 2, fact 7). Middle-band positions
near ply 20 will mostly be UNREFUTED for both moves for the same reason.

### 6.1 One status per move

For each move m ∈ {T, S}, on the position after m with the opponent to move, using the committed solver's rules
(defence card revision 4: immediate wins, Lemma 1's attacker set, the F12 forcing family of up to 12 attacker moves):

| Status | Condition | What it proves |
|---|---|---|
| **PROVEN_WIN** | m wins at once; or after m the opponent has no immediate win, faces an immediate threat, and every opponent reply is refuted within F12 | m wins by force. |
| **REFUTED_F12** | the opponent has an immediate win, or a win within F12 | m loses by force. |
| **UNREFUTED_F12** | neither, with both searches complete | No covered forcing sequence wins for either side. m may still lose or win outside the family. |
| CAPPED | the Python search hit its node cap (200,000) | unknown |
| UNVERIFIED | the JavaScript check did not finish within its per-move cap (900 s) or the stage cap | unknown |
| DISPUTED | the two implementations returned different statuses | unknown |

The REFUTED and UNREFUTED checks for every move run first, in frozen order; the PROVEN_WIN checks (computed only
when after m the opponent faces an immediate threat) run after them. A PROVEN_WIN check that does not finish leaves
the move's REFUTED / UNREFUTED status in force and is reported UNVERIFIED in the win table only.

**Two implementations:** the Python solver (`hdd_solver.py`, unchanged) and the independent JavaScript re-derivation
(`hdd_verify.mjs`'s rules: every defender move scanned, no Chebyshev reduction, the product's win check), 8 workers
on a work queue. Neither network, the teacher's value, nor agreement enters.

### 6.2 Position verdicts

| Verdict | Condition |
|---|---|
| **HARD_REFUTED_TEACHER_UNREFUTED_F12** | S is REFUTED_F12; T is UNREFUTED_F12 or PROVEN_WIN. Hard's move loses by force within F12; the teacher's does not lose within F12. The teacher's move is at least as good, and strictly better unless it also loses outside the family. |
| **TEACHER_REFUTED_HARD_UNREFUTED_F12** | the reverse. |
| BOTH_REFUTED_F12 | both lose within F12. |
| **Proven-win table** (reported separately) | T PROVEN_WIN with S not; S PROVEN_WIN with T not; both. |
| BOTH_UNREFUTED_F12 | not judged. |
| **UNKNOWN** | either move CAPPED, UNVERIFIED or DISPUTED. |

The full status-by-status table (T's status × S's status) is reported, pooled and by colour × stage.

### 6.3 Rule, with unknowns counted

Let N be all ply ≥ 20 positions measured (agreements cannot be positives). Let K be the confirmed
HARD_REFUTED_TEACHER_UNREFUTED_F12 count. Let **U** be the UNKNOWN positions that could be positives: S is not
confirmed UNREFUTED_F12 or PROVEN_WIN, and T is not confirmed REFUTED_F12. One-sided Clopper–Pearson 95%:

- **TACTICAL_ROUTE** iff lower95(K / N) ≥ 0.02 (at N = 320: K ≥ 12);
- **NO_TACTICAL_ROUTE** iff upper95((K + U) / N) < 0.02 (at N = 320: K + U ≤ 2);
- **UNRESOLVED** otherwise, including whenever the unknowns alone could move the result across the threshold.
- **VOID** if a wiring control fails, or if 3 or more positions are DISPUTED (the two implementations then cannot
  be trusted to confirm anything). 1-2 disputes are counted in U.

The reverse count, the proven-win table, BOTH_REFUTED and each unknown kind are reported beside the verdict, deciding
nothing. Cross with §5.2: confirmed positives by fate class.

**Wiring controls (before any study position):** 12 committed defence fixtures (6 Black, 6 Red; L1 and L2 strata),
each with one reply from its proven-losing set L and one from its surviving set A, are judged by both
implementations. Every L reply must be REFUTED_F12 and every A reply UNREFUTED_F12, or the stage is VOID.

**What Q2 can and cannot do.** It is exact and independent, but narrow: most disagreements will be
BOTH_UNREFUTED_F12, and that says nothing about which move is better. A broader judge was considered and rejected for
this card:

- **Deeper search by either engine** is not independent of that engine.
- **Move-substitution games** (play T instead of S, continue Hard vs the teacher) measure consequences in the real
  matchup but decide single positions by one game result. Detecting a mean gain near +0.03 per substitution would
  need on the order of 800 paired continuations. That is a strength test of a mechanism and belongs to a later card.
- **T1j** is evaluation-only and failed its low-ply qualification.

## 7. What the study can establish, and what decision it changes

It can establish: where, on matchup positions, Hard's choice departs from the teacher's (prior cut, the halving
prior term, low backed-up q at a stated visit count, or the opening readout), by colour and stage; and, for the
tactical slice only, how often Hard's move is refuted within F12 where the teacher's is not, with unknowns counted
against a negative verdict. It cannot establish that the teacher's moves are better outside that slice, that any
divergence causes the score gap, what any change would gain, or anything about either network's value head.
Agreement is never read as strength.

**Rule for follow-ups.** A descriptive divergence result never justifies a product change. It can justify at most
**one games-judged test card**, and only when the named location maps to a specific change that is not already
closed. Q2 decides whether a tactical card is warranted.

| Q1 outcome | With Q2 TACTICAL_ROUTE | With Q2 UNRESOLVED or not run (inconclusive) | With Q2 NO_TACTICAL_ROUTE |
|---|---|---|---|
| **PRIOR_TERM_LED** | Two candidates: a games-judged root-ranking card (needs a new #62-scope exception: #62 closed the tested variant), and a deeper tactical-check card. The user picks at most one. | **One games-judged root-ranking card**, with a new #62-scope exception. Justified because Hard's own q would keep T, so the change is specific; the match, not this study, judges it. | Same as inconclusive. |
| **LOW_Q_LED** | A deeper post-search tactical-check card, judged by games (beyond entry 96's one-move rule; needs its own exception). | **No follow-up card.** Low q at few visits is a search observation; the budget route was already studied (#249: partial recovery, broken controls), and a value-side question needs independent labels this study did not supply. | No follow-up card. |
| **CUT_LED** | A deeper tactical-check card. | **No follow-up card** without a named policy mechanism (#66, #87/#165 decisions). | No follow-up card. |
| **MIXED / UNDERPOWERED** | A deeper tactical-check card. | **None.** | None. |
| **READOUT_LED** (opening, independent of the rows above) | | **One games-judged opening-readout card** (a protocol change; its own match). Q2 does not cover the opening band. | |

NO_TACTICAL_ROUTE also means: do not propose a tactical guard on the evidence of these positions.

**Revision 2 scope.** Every "Q2" cell above refers to plies 20-39. NO_TACTICAL_ROUTE there does not mean that no
tactical route exists at plies ≥ 40 and does not reopen or contradict #243; TACTICAL_ROUTE there is a finding about
plies 20-39 only.

## 8. Prediction

### 8.2 Revision 2 (2026-12-01; after the smoke, before any study play; low confidence)

Basis: revision 1's reasoning, plus only the permitted committed smoke pricing (per-ply time, yields, per-group
costs, measurement times, adjudication time and unknown counts). The smoke's T = S count is not used (#270).

- **Generation:** repriced projection 16,489 s (launch limit 19,200 s). At the smoke's point yields instead of their
  lower bounds the same rule gives about 9,500 s. Expected wall time **about 2.6-3.5 h**; **COMPLETED (all 480)
  ~90%**, STOP_CAP ~10%.
- **Q1 agreement and fate: unchanged from revision 1.** Revision 1 gave no stage split for a_S or the fate shares,
  and nothing permitted bears on one. Pooled over plies 20-39: a_S about 0.45 (0.30-0.60); CUT about 0.10,
  PRIOR_TERM about 0.30, LOW_Q about 0.60; LOW_Q_LED ~50%, MIXED ~40%, PRIOR_TERM_LED ~8%, CUT_LED ~2%. a_P about
  0.55; mean q_T in the opening band about 0.30; READOUT_LED ~25% (the opening band is unchanged).
- **Q2 (plies 20-39 only), revised.** No F12 class exists before ply 21 and middle-band positions near ply 20 are
  mostly UNREFUTED for both moves (§6); the one-move-loss count (#256) found immediate losses rare even over all
  plies ≥ 20. So positives and unknowns should both be rarer than revision 1 assumed for plies 20-59: K about 1
  (0-4) of 320; reverse about 1; unknowns about 0-3 (the smoke had no unknown move). **NO_TACTICAL_ROUTE ~45%,
  UNRESOLVED ~50%, TACTICAL_ROUTE ~5%.**
- Measurement (1,447 s) and adjudication (ADJ_OK, worst case 189 s) pricing are unchanged: the counts they price did
  not change.

### 8.1 Revision 1 (on record; superseded where §8.2 differs)

Revision 0's predictions stay on record in the ledger. The classes changed, so the fate prediction is restated
here; nothing has run.

- a_P about 0.55 (0.40-0.70). a_S at ply ≥ 20 about 0.45 (0.30-0.60), lower at Black to move by about 0.05. Mean
  q_T in the opening band about 0.30.
- Fate at ply ≥ 20: CUT about 0.10, PRIOR_TERM about 0.30, LOW_Q about 0.60 (most at 3 or 9 visits). **LOW_Q_LED
  ~50%, MIXED ~40%, PRIOR_TERM_LED ~8%, CUT_LED ~2%.**
- Opening: LEADER share of expected disagreement about 0.35. READOUT_LED ~25%.
- Q2: K about 3 of about 320; reverse about 1; unknowns about 3-8. **UNRESOLVED ~60%, NO_TACTICAL_ROUTE ~25%,
  TACTICAL_ROUTE ~15%.**
- Smoke adjudication pricing (§9.3): ADJ_OK ~45%, ADJ_WEAK ~40%, ADJ_TOO_COSTLY ~15%.

## 9. Smoke, pricing and runtime

### 9.1 The smoke prices all three stages

One smoke, in its own namespace, under one gate (`HSP_SMOKE_AUTHORIZED`), KILL 10,800 s:

1. **Generation:** target 4 positions per opening cell and 8 per middle and late cell (40), at most 120 attempts.
2. **Measurement:** the §4 driver on those positions, with I1-I3 at 5 each.
3. **Adjudication:** both implementations on **T and S of every ply ≥ 20 smoke position** (one move when S = T),
   about 32 positions and 50 moves, plus the 12 wiring controls, 8 JS workers, per-move JS cap 900 s, smoke
   adjudication cap 7,200 s.

**The smoke writes pricing only:**
- per-ply generation time and yield by cell (TERMINAL and DUPLICATE counts);
- measurement time per position;
- per-move Python node counts and wall times, per-move JS wall times, and the counts of CAPPED, UNVERIFIED and
  DISPUTED moves;
- the wiring-control result.

No move, status, fate, agreement or verdict leaves the process. Smoke positions are never part of the study.

### 9.2 Evaluation budget

| Stage | Teacher | Hard |
|---|---|---|
| Smoke | prefix play; 40 move selections + I2/I3 10 (≤ 100 raw evaluations beyond play) | prefix play; 40 × (M1 + 2 searches) + I1/I3 10 searches |
| Generation | prefix play only (one move selection per teacher ply) | prefix play only (one shipped search per Hard ply) |
| Measurement | 480 move selections + I2 10 + I3 10 = **at most 1,000 raw evaluations** | 480 × (M1 + 2 searches) + I1 10 searches + I3 10 searches = **at most 980 searches** |
| Adjudication | none | none |

### 9.3 Evidence each stage needs to proceed

| From → to | Evidence required (all of it; otherwise the stage returns to the user; nothing changes automatically) |
|---|---|
| Build → smoke | Committed test record: fake-engine tests pass, including the stop-at-ply rule, exclusions re-derived byte-equal to both generators, the q-only reranking on hand-built rankings (ties included), the status table on the 12 wiring fixtures by both implementations, I1-I3 failure paths, refusals and VOID paths. |
| Smoke → generation | Smoke COMPLETED, gate restored, no survivors, deployed Hard unchanged; the wiring controls and I1-I3 pass; **generation:** 1.5 × P_gen ≤ 28,800 s, with P_gen for 480 positions from the smoke's per-ply time and each cell's yield at its 95% lower bound; **measurement:** 1.5 × P_meas ≤ 3,600 s; **adjudication class** (below) recorded. |
| Smoke → generation, **revision 2** | The smoke row above, except that **generation** is judged by the committed repricing record (`hsp_run reprice`, model-free): the smoke's committed per-group projections scaled from 40 per subcell to the revision-2 quotas; every retained (stage, role) group, the per-ply time and the smoke start-up must be established; the quota-0 late band is omitted and prices nothing; 1.5 × P_gen ≤ 28,800 s. **Measurement** and the **adjudication class** carry over from the smoke unchanged, because the study still has 320 positions at ply ≥ 20, 160 below and a 640-move worst case. |
| Generation → measurement | `positions.json` and `record.json` committed (FROZEN, or STOP_CAP with what was frozen); no VOID; clean wrapper completion. |
| Measurement → adjudication | Measurement COMPLETED; lockstep and I1-I3 pass; the actual disagreement count n_d; **P_adj = 2 n_d × the smoke's mean per-move JS time (unfinished moves counted at the 900 s cap) / 8 workers, plus the Python time;** 1.5 × P_adj ≤ 14,400 s. |
| Adjudication → analysis | Adjudication COMPLETED or capped (unfinished moves UNVERIFIED and counted in U); wiring controls pass; fewer than 3 disputes. |
| Analysis | The frozen analyser run twice, byte-equal. |

**Adjudication classes, decided at the smoke:**
- **ADJ_OK:** the projection for the worst case (all 320 ply ≥ 20 positions disagreeing: 640 moves) passes, and no
  smoke move was CAPPED, UNVERIFIED or DISPUTED.
- **ADJ_WEAK:** the projection passes, but at least one smoke move was unknown. NO_TACTICAL_ROUTE is then unlikely to
  be reachable (it needs K + U ≤ 2 at N = 320).
- **ADJ_TOO_COSTLY:** the projection fails.
- Under ADJ_WEAK or ADJ_TOO_COSTLY, generation proceeds only if the user approves Q1 with Q2 reduced or dropped. The
  §7 "inconclusive" column then applies.
- **The smoke cannot guarantee that a negative verdict is reachable:** 0 unknown in about 50 moves still allows a
  per-move unknown rate up to 5.8% (upper95). The verdict uses the full run's actual U.

**If the 480 projection fails**, the stage returns. Reducing N is the user's decision. For reference, at 240
positions (N = 160 at ply ≥ 20), NO_TACTICAL_ROUTE needs K + U = 0 and TACTICAL_ROUTE needs K ≥ 7.

### 9.4 Runtime (planning; derived from ledger figures)

| Stage | Planning basis | Projection | Cap |
|---|---|---|---|
| Model-free build | | | |
| Smoke | generation ~1,500 s (0.64 s per ply from entry 65 arm P: 7,618 s / 220 games / 53.9 plies; late yield ~0.35); measurement ~200 s; adjudication ~50 moves, unknown tail bounded by the 900 s per-move cap and the 7,200 s stage cap | **~1-2.5 h** | KILL 10,800 s |
| Generation, 480 positions (revision 1, superseded) | opening 160 × ~8.5 plies; middle ~213 attempts (~75% reach the band); late ~460 attempts (~35% reach 40-59; entry 65's median length 35, from the old student, planning only) | ~15,000 s (4.2 h) | TERM 28,790 / KILL 28,800 s |
| **Generation, 480 positions (revision 2)** | the smoke's committed pricing repriced: opening 80 per role at its lower-bound yield, middle 160 per role at its lower-bound yield, no late band | **16,489 s priced (4.6 h); ~9,500 s at point yields** | TERM 28,790 / KILL 28,800 s |
| Measurement | Hard 2 seed pairs × ~1.36 s (entry 95 traced) + M1; teacher ~0.071 s per evaluation (entry 102); lockstep ~0.24 s per position; integrity ~1 min | ~1,500 s | TERM 3,590 / KILL 3,600 s |
| Adjudication | n_d about 160-180 → 320-360 moves; priced by the smoke | set at the measurement → adjudication step | 14,400 s (unfinished moves UNVERIFIED) |
| Analysis | frozen analyser, twice, byte-equal | < 1 min | |

The deployed product keeps running throughout, as in entries 89-95 and 102. BOINC quit and Unreal closed; idle
gate checked at launch.

## 10. Stages and exact permissions needed

Each item needs its own approval. Nothing is requested by implication.

1. **Model-free build:**
   - schedule and exclusion re-derivation;
   - a generator (`tests/hdd/hsp_generate.mjs`, reusing the benchmark's game loop with the stop-at-ply rule);
   - the measurement driver (reusing M1 and the D2 tracer; the q-only reranking in the analyser);
   - the teacher scorer (reusing `hard_bench_teacher.py` and the HCS lockstep);
   - the adjudicator (reusing `hdd_solver.py` and the `hdd_verify.mjs` rules, per-move cap, work queue);
   - a frozen analyser;
   - gates `HSP_SMOKE_AUTHORIZED`, `HSP_GENERATE_AUTHORIZED`, `HSP_MEASURE_AUTHORIZED`, `HSP_ADJUDICATE_AUTHORIZED`
     (all False);
   - wrappers and fake-engine tests (§9.3's first row).

   No model loads.
2. **A new narrow #52/#195 exception** (the earlier ones are spent: #229, #232, #265). It covers only twixtbot's
   pinned network at entry 65's teacher configuration:
   - as Hard's opponent in game prefixes stopped at their target ply: the smoke (at most 120 attempts) and one
     generation run (until 480 positions or the cap);
   - scoring the smoke's positions once, and the frozen study positions once (at most 2 raw evaluations each);
   - the integrity evaluations I2 and I3 (§4.3): at most 20 move selections in measurement and 10 in the smoke,
     I3's at prefix plies outside the frozen file, compared only with the recorded move.

   No full game, no outcome, no other configuration.
3. **Read-only loads of Hard `627c8d774df838a8`** in separate processes for the smoke, generation and measurement,
   including I1 and I3, from a launch tree with its own APFS-cloned `node_modules` resolving onnxruntime-node 1.23.2.
4. **A narrow #232/#195 clarification:** re-deriving the two benchmarks' openings in memory from their committed
   generators, **only as exclusions**, is permitted. No benchmark evidence file, game record or analysis is read.
5. **Use of 12 committed defence fixtures** (#233-#250 evidence, labels only, no measurement rows) as Q2 wiring
   controls.
6. **One-line gate commits** in clean launch trees, one per stage: smoke, generation, measurement, adjudication.
   Then the analysis. Each needs its own approval after the previous result and its §9.3 evidence are committed.
7. Push and fast-forward stay held.

## 11. VOID and STOP rules

- Generation: any illegal engine move, lockstep mismatch, canonical-state mismatch or non-finite output is VOID
  (nothing frozen). The cap is STOP_CAP with whatever was frozen kept, not VOID.
- Measurement: lockstep failure on more than 2% of positions; a shipped prior that is not the mean of the
  softmaxes; any I1-I3 failure — VOID.
- Adjudication: a wiring-control miss, or 3 or more DISPUTED positions — VOID. Unfinished moves are UNVERIFIED,
  not VOID.
- A VOID stage is preserved and stops the line. No automatic retry.

## 12. Constraints preserved

- #232: no benchmark outcome, record or analysis is read; the 300 openings are used only as re-derived exclusions.
- #253: its field limits.
- #260: no flip-pair material.
- #265: no probe item or score.
- #195 and #229: those exceptions are spent.
- No change to `server/root_halving.js`, `server/protocol_mcts.js`, `server/mcts.js` or `server/protocol_move.js`.
- H-OP, H-TB and H-MX research files and evidence stay unedited.
- The deployed Hard is left running.

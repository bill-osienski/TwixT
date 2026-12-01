# WHERE DO HARD AND THE TEACHER PART WAYS ON THE SAME BOARD? — SAME-POSITION DIVERGENCE CARD (revision 0)

**Written 2026-11-30, at the user's request, after the context-sensitivity probe scored SMALL and its line closed
(ledger Post-closure entry 102, #265).** This card is a proposal only. Nothing is built, generated, loaded, played or
scored. No gate exists for it yet. The deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps
running and is never stopped, restarted or loaded through the product server. Each stage in §10 needs its own
approval. Nothing is pushed.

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
| D2 trace (entries 92-95; #249) | Among the 44 ELIM losses the root-level ranking (K: the defence held the better q and the prior term removed it) was 4 of 44; most losses had the refutation unvisited (T0, 0.45) or visited without the certificate being followed (T1, 0.36). More budget recovered some and broke 2 controls; no budget was proposed. | Whether the same pattern governs non-tactical, matchup positions. |
| One-move-loss count (entry 97; #253, #256) | In the 600 recorded new-Hard benchmark games (approved fields only), Hard's final choice at ply ≥ 20 lost at once while a safe move existed in 16 of 11,249 moves (0.14%); 507 moves were UNDEFENDABLE. | Deeper tactics; any strength effect. |
| Context lines (entries 98, 102; #260, #265) | F1 found no verified flip pair. The probe found that one distant opponent move almost never shifts the teacher's raw preference between two model-free local candidates (S = 0, R = 0 of 200; upper95(S/N) 0.0149). | That whole-board context never matters; anything about the teacher's own choices (its top move was A or B in 2 of 400 positions). |

**The open gap.** No study has put deployed Hard and the teacher on the same positions from the matchup itself
and asked where their choices part: in Hard's prior, in Hard's search, or in the opening readout. Every earlier
tactic result used heuristic-play fixtures, and every earlier agreement figure was the old student's prior on its
fit's held-out set.

## 2. The two questions

- **Q1 — where do the bots diverge?** On fresh positions from the matchup, compare the teacher's actual greedy move
  T with Hard's top move by shipped prior P and Hard's final 200-simulation choice S. Where T ≠ S, trace T through
  Hard's decision: its prior rank, whether it enters search, the ranking at which it is eliminated, and whether
  Hard's own value or the halving score's prior term removed it. Report by side-to-move colour and game stage.
- **Q2 — on the disagreements, is one move provably better?** An exact, rules-only tactical check, defined in §6
  before any output exists, run by two independent implementations on every ply ≥ 20 disagreement. It judges only
  what the covered forcing family can decide. It does not use either network or teacher agreement.

## 3. Position source

### 3.1 Why matchup positions

The strength gap is measured in games between these two players, so the positions that matter are the ones those
games reach. Heuristic-play positions (the defence fixtures, the probe items) show mechanisms, not how often they
arise against this opponent. Hard self-play shows Hard's own distribution. Teacher self-play shows positions Hard
never steers into. Hard-vs-teacher prefixes from fresh openings are the closest available route to strong-play
relevance; no independent expert game source exists (R1 NO_GO).

### 3.2 Schedule (fixed before any engine runs)

- **Namespace** `hard-same-position/20261130`. Openings and seeds use the benchmark generator's rule
  (`hard_bench_schedule.py`: 4-ply openings by hash over our legal moves in rows and columns 4-19; seeds
  `sha256(f"{NS}/{stage}/slot {j}/hard {colour}/ply {ply}")`, hex 0-11 search, 12-23 readout) in this namespace.
- **Exclusions by position after ply 3, under the four goal-preserving symmetries:** the benchmark card's §5.1 sets
  (1,317 four-ply evaluation openings, 324 six-ply evaluation prefixes, 6,546 training openings); entry 65's
  openings; the Hard-vs-teacher benchmark's smoke opening and 300 openings. The last two are **re-derived in memory
  from the committed generators** (their namespaces and rules), not read from either benchmark's evidence. Every
  skip is recorded with its reason. Within the study, a position equal under the symmetries to an earlier frozen
  position is a DUPLICATE.
- **Cells:** side to move (Red at even ply, Black at odd) × stage — **opening** plies 6-19 (Hard's PUCT search and
  T 1.0 readout), **middle** 20-39 and **late** 40-59 (root halving). Six cells, **80 positions each, 480 total.**
  Within a cell, Hard's game colour alternates by slot, so 40 positions have Hard to move and 40 the teacher.
- **Target ply** t for slot j: `band_lo + (h mod width)`, h from `sha256(f"{NS}/target/slot {j}")`, then the
  cell's parity. Slots are assigned to cells round-robin; a filled cell drops out of the rotation.

### 3.3 Generation (model loads: both engines; no position is scored)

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
- **Cap:** the run stops at TERM 28,790 s / KILL 28,800 s. A cell short at the cap is reported short with its
  count; there is no top-up and no second run. The frozen file holds what was reached.
- **Freeze:** `positions.json` (sha256 recorded) and `record.json` (counts by cell and reason, attempts, wall,
  exclusion counts, and the sha256 of the measurement, adjudication and analysis code) are committed before any
  measurement approval is requested.
- **Limitation, stated now:** positions in later bands exist only in games that last that long. TERMINAL counts by
  cell reveal game-length frequencies, never who won; they are reported as counts only and decide nothing.

## 4. Measurement (once, on the frozen positions)

Two separate processes. **Lockstep first, with no network loaded:** every position replays from the empty board
under our rules (`server/gameLogic.js`) and under the teacher adapter's replay, with identical pegs, links, side to
move and legal set, before either network loads (as entry 102's run did).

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
- **Integrity:** 10 positions re-run in a fresh Hard session must be byte-equal (seconds excluded); 10 teacher
  positions re-evaluated must give the same T; 10 recorded generation moves of each engine at random prefix plies are
  re-derived with their generation seeds and must match. Any failure is VOID.
- No position outside the frozen file is scored. No re-score.

## 5. Q1 readout (frozen before generation)

### 5.1 Agreement (descriptive, by colour × stage and pooled)

a_P = share with P = T; a_S = share with S = T at ply ≥ 20, and mean q_T at ply < 20. Wilson 95% intervals
(bootstrap for mean q_T). Positions are one per game, so they are independent.

### 5.2 Fate of T where S ≠ T, ply ≥ 20 (the primary readout)

| Class | Definition |
|---|---|
| **CUT** | T's shipped-prior rank > 16: it never enters search. |
| **ELIM-r** | T entered and was dropped at the ranking that ends round r (r < R). |
| **FINAL** | T reached the last round and S outranked it. |

Each ELIM or FINAL case is split at the ranking where T was dropped:

- **VALUE**: q_T was below the q of the lowest-scoring kept survivor (FINAL: below q_S). Hard's own backed-up
  value preferred other moves.
- **RANKING**: q_T was at least that survivor's q (FINAL: at least q_S). The halving score's log-prior term removed
  it.

Collapsed classes: **CUT**, **VALUE** (all VALUE subclasses), **RANKING** (all RANKING subclasses). Shares use
Clopper–Pearson 95% intervals on the pooled ply ≥ 20 disagreements n_d.

**Rule (pooled; by colour × stage descriptive):**
- n_d < 60: UNDERPOWERED; no location is named.
- **VALUE_LED** if lower95(VALUE) ≥ 0.50; **RANKING_LED** if lower95(RANKING) ≥ 0.50; **CUT_LED** if lower95(CUT)
  ≥ 0.50; otherwise **MIXED**.

### 5.3 Opening band (ply < 20)

T's fate in PUCT: **UNVISITED** (N(T) = 0), **MINOR** (0 < N(T) < max), **LEADER** (N(T) is the maximum). The
expected disagreement 1 − q_T is split across the three. **READOUT_LED** if the bootstrap lower95 of LEADER's share of
Σ(1 − q_T) is ≥ 0.50: the opening divergence comes from sampling at T 1.0, not from the search's ranking.

### 5.4 Also reported, deciding nothing

T's shipped-prior and raw ranks (both orientations); prior mass on T; visits at elimination; P→S switches (P = T
but S ≠ T, and P ≠ T but S = T, with the caveat that the first is partly mechanical when a_P is high); the split by
in-game role (Hard to move vs the teacher to move); seed pair 2 changes.

## 6. Q2 — the independent check (frozen before generation)

**Subset:** every ply ≥ 20 position with S ≠ T (seed pair 1), in frozen order; no selection by any score. The
opening band is not adjudicated: every F12 attacker move must leave an immediate win, so the attacker needs a 12-peg
chain, and no position of any F12 class exists before ply 21 (defence card revision 2, fact 7). Middle-band positions
near ply 20 will mostly be UNDECIDED for the same reason.

**For each move m ∈ {T, S}**, on the position after m with the opponent to move, using the committed solver's rules
(defence card revision 4: immediate wins, Lemma 1's attacker set, the F12 forcing family of up to 12 attacker moves,
node cap 200,000):

- **REFUTED(m):** the opponent has an immediate win, or a win within F12.
- **WINS(m):** m wins at once, or after m the opponent faces an immediate threat and every opponent reply is
  REFUTED within F12.
- **CAPPED:** any search hit the node cap; the move is unjudged.

**Two implementations:** the Python solver (`hdd_solver.py`, unchanged) and the independent JavaScript re-derivation
(`hdd_verify.mjs`'s rules: every defender move scanned, no Chebyshev reduction, the product's win check). A
disagreement on any move's REFUTED or WINS makes that position VOID; more than 2 VOID positions make the stage VOID.
Neither network, the teacher's value, nor agreement enters.

**Verdict per position:**

| Verdict | Condition | What it proves |
|---|---|---|
| **T_SAFE_S_LOST** | REFUTED(S), not REFUTED(T) | Hard chose a move that loses by force within F12; the teacher's does not lose that way. T is at least as good, and strictly better unless T also loses beyond the family. |
| **S_SAFE_T_LOST** | REFUTED(T), not REFUTED(S) | The same, the other way. |
| **T_WINS_ONLY / S_WINS_ONLY** | WINS for one move only, the other not REFUTED | The winning move is at least as good. |
| BOTH_LOST, BOTH_WIN | as named | Equal within the family. |
| UNDECIDED | neither REFUTED nor WINS for either | Not judged. |
| CAPPED, VOID | as above | Not judged; counted. |

**Wiring controls (before any study position):** 12 committed defence fixtures (6 Black, 6 Red; L1 and L2 strata),
each with one reply from its proven-losing set L and one from its surviving set A, are judged by both
implementations. Every L reply must be REFUTED and every A reply not REFUTED, or the stage is VOID.

**Readout and rule:**
- Counts of every verdict, pooled and by colour × stage; decided cases D = D_T + D_H.
- **Tactical rate** τ = T_SAFE_S_LOST / N_≥20, where N_≥20 is all ply ≥ 20 positions measured.
  - **TACTICAL_ROUTE** if lower95(τ) ≥ 0.02;
  - **NO_TACTICAL_ROUTE** if upper95(τ) < 0.02;
  - **UNRESOLVED** otherwise.
- If D ≥ 10, D_T / D with its interval, descriptive.
- Cross with §5.2: T_SAFE_S_LOST cases by fate class, especially VALUE (Hard's value preferred a certified-losing
  move).

**What Q2 can and cannot do.** It is exact and independent, but narrow: it judges only positions where a forcing
sequence of up to 12 moves decides one of the two moves. Most disagreements will be UNDECIDED, and an UNDECIDED pair
says nothing about which move is better. A broader judge was considered and rejected for this card:

- **Deeper search by either engine** is not independent of that engine.
- **Move-substitution games** (play T instead of S, continue Hard vs the teacher) measure consequences in the real
  matchup but decide single positions by one game result. Detecting a mean gain near +0.03 per substitution would
  need on the order of 800 paired continuations. That is a strength test of a mechanism and belongs to a later card.
- **T1j** is evaluation-only and failed its low-ply qualification.

## 7. What the study can establish, and what decision it changes

It can establish: where, on matchup positions, Hard's choice departs from the teacher's (prior, search value, halving
ranking, or opening readout), by colour and stage; and, for the tactical slice only, how often one engine's move is
certified to lose where the other's is not. It cannot establish that the teacher's moves are better outside that
slice, that the divergence causes the score gap, or what any change would gain. Agreement is never read as strength.

| Outcome | What it changes |
|---|---|
| **VALUE_LED** | The divergence sits in what Hard's search believes. A value-side comparison card becomes the candidate next step (it would need its own approval, a decision on reading the teacher's value, and #87/#165). Search-setting cards are not supported. |
| **RANKING_LED** | Hard's own values would keep T, and the halving prior term drops it. A root-ranking card becomes a candidate (closed by #62 for the tested variant; any new one needs its own justification and exception). |
| **CUT_LED** | The teacher's move rarely enters Hard's search. Policy-side work becomes the candidate (#66, #87/#165 decisions needed). |
| **MIXED / UNDERPOWERED** | No single location. No follow-up is selected by this study. |
| **READOUT_LED** (opening) | A games-judged opening-readout test could be proposed. It would be a protocol change needing its own card and match. |
| **TACTICAL_ROUTE** | A deeper post-search tactical check (beyond entry 96's one-move rule) could be worth a card, judged by games. |
| **NO_TACTICAL_ROUTE** | Tactical guards cannot explain much of the gap on these positions. Do not propose one. |

## 8. Prediction (before any build; low confidence)

- a_P about 0.55 (0.40-0.70). a_S at ply ≥ 20 about 0.45 (0.30-0.60), lower at Black to move by about 0.05. Mean q_T
  in the opening band about 0.30.
- Fate at ply ≥ 20: CUT about 0.10, VALUE about 0.65, RANKING about 0.25. **VALUE_LED ~55%, MIXED ~35%, RANKING_LED
  ~7%, CUT_LED ~3%.**
- Opening: LEADER share of expected disagreement about 0.35. READOUT_LED ~25%.
- Q2: T_SAFE_S_LOST about 3 of about 320 (1%); S_SAFE_T_LOST about 1. **NO_TACTICAL_ROUTE ~45%, UNRESOLVED ~40%,
  TACTICAL_ROUTE ~15%.** D < 10 is likely.

## 9. Runtime (planning; derived from ledger figures)

| Stage | Planning basis | Projection | Cap |
|---|---|---|---|
| Model-free build | | | |
| Smoke: 4 attempts per cell (24 prefixes) plus measurement of what they yield | entry 65 arm P: 7,618 s / 220 games / 53.9 plies ≈ 0.64 s per ply | ~15 min | KILL 3,600 s |
| Generation, 480 positions | opening 160 × ~8.5 plies; middle ~213 attempts (~75% reach the band); late ~460 attempts (~35% reach 40-59; entry 65's median length 35, from the old student, planning only) | **~15,000 s (4.2 h)** | TERM 28,790 / KILL 28,800 s; LAUNCH_OK iff 1.5 × the smoke-derived projection ≤ 28,800 s |
| Measurement | Hard 2 seed pairs × ~1.36 s (entry 95 traced) + M1; teacher ~0.071 s per evaluation (entry 102); lockstep ~0.24 s per position | ~1,500 s | TERM 3,590 / KILL 3,600 s |
| Adjudication | ~160 disagreements × 2 moves; Python F12 fast at most nodes; JS L1 < 1 s, L2 60-120 s per whole root (entry 86) | Python ≤ 30 min; JS ≤ 2 h | Python 3,600 s; JS 14,400 s (unverified at the cap = UNVERIFIED, never decided) |
| Analysis | frozen analyser, twice, byte-equal | < 1 min | |

The deployed product keeps running throughout, as in entries 89-95 and 102. BOINC quit and Unreal closed; idle
gate checked at launch.

## 10. Stages and exact permissions needed

Each item needs its own approval. Nothing is requested by implication.

1. **Model-free build:** the schedule and exclusion re-derivation; a generator (`tests/hdd/hsp_generate.mjs`,
   reusing the benchmark's game loop with the stop-at-ply rule); the measurement driver (reusing M1 and the D2
   tracer); the teacher scorer (reusing `hard_bench_teacher.py` and the HCS lockstep); the adjudicator (reusing
   `hdd_solver.py` and the `hdd_verify.mjs` rules); a frozen analyser; gates `HSP_SMOKE_AUTHORIZED`,
   `HSP_GENERATE_AUTHORIZED`, `HSP_MEASURE_AUTHORIZED`, `HSP_ADJUDICATE_AUTHORIZED` (all False); wrappers; fake-engine
   tests including VOID and refusal paths. No model loads.
2. **A new narrow #52/#195 exception** (the earlier ones are spent: #229, #232, #265). It covers only twixtbot's
   pinned network at entry 65's teacher configuration:
   - as Hard's opponent in game prefixes stopped at their target ply, for the smoke (24 attempts) and one generation
     run (until 480 positions or the cap);
   - and one scoring pass over the frozen positions (lockstep first, at most 2 evaluations per position plus 10
     re-evaluations).
   No full game, no outcome, no other configuration.
3. **Read-only loads of Hard `627c8d774df838a8`** in separate processes for generation and measurement, from a
   launch tree with its own APFS-cloned `node_modules` resolving onnxruntime-node 1.23.2.
4. **A narrow #232/#195 clarification:** that re-deriving the two benchmarks' openings in memory from their committed
   generators, **only as exclusions**, is permitted. No benchmark evidence file, game record or analysis is read.
5. **Use of 12 committed defence fixtures** (#233-#250 evidence, labels only, no measurement rows) as Q2 wiring
   controls.
6. **One-line gate commits** in clean launch trees, one per stage: smoke, generation, measurement, adjudication.
   Then the analysis. Each needs its own approval after the previous result is committed.
7. Push and fast-forward stay held.

## 11. VOID and STOP rules

- Generation: any illegal engine move, lockstep mismatch, canonical-state mismatch or non-finite output is VOID
  (nothing frozen). The cap is STOP_CAP with whatever was frozen kept, not VOID.
- Measurement: lockstep failure on more than 2% of positions; a shipped prior that is not the mean of the
  softmaxes; any integrity re-derivation mismatch (§4) — VOID.
- Adjudication: a wiring-control miss, or more than 2 implementation disagreements — VOID.
- A VOID stage is preserved and stops the line. No automatic retry.

## 12. Constraints preserved

#232 (no benchmark outcome, record or analysis read; the 300 openings only as re-derived exclusions); #253 field
limits; #260 (no flip-pair material); #265 (no probe item or score); #195 and #229 (exceptions spent); no change to
`server/root_halving.js`, `server/protocol_mcts.js`, `server/mcts.js` or `server/protocol_move.js`; H-OP, H-TB and
H-MX research files and evidence unedited; the deployed Hard left running.

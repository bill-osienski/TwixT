# DOES HARD SCORE BETTER WITH TWIXTBOT'S MOVE? — PAIRED MOVE-SUBSTITUTION CARD (revision 0, proposal only)

**Written 2026-12-02, at the user's request, after the same-position divergence study closed (ledger Post-closure
entry 110, #275).** This card is a proposal only. Nothing is built, generated, loaded, played or scored. No gate
exists for it. The deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running and is never
stopped, restarted or loaded through the product server. Nothing is pushed.

**Recommendation (§7): stop before a build.** At the smallest gain worth detecting (+0.03 per substitution, §5), one
substitution per source game needs about 1,600 disagreement pairs for useful power. That is 35-90 h of serial play
(53-135 h with the 1.5× launch margin), against 24 h, the largest cap this programme has used. The design is written
out in full so the decision rests on a complete plan.

**What this card does not reopen.**
- The same-position study stays closed under #275. Its positions, moves, fates and statuses are not used, re-cut or
  re-analysed. Its LOW_Q_LED verdict is not the basis of this card, and no root-ranking, opening-readout,
  tactical-check or value card is proposed. The closed card's §6.3 named move substitution as "a strength test of a
  mechanism [that] belongs to a later card"; this card answers the user's question, not that study's evidence.
  - Exactly two of entry 110's reported descriptive figures enter, **as planning inputs only**: a_S 0.619 at plies
    20-39 (to price wasted prefixes, §7) and, with it, the planning count of disagreements per game (§5). §7 shows
    that the cost verdict holds across a wide planning range for both, so neither decides anything.
- The Hard-vs-teacher benchmark stays spent under #229/#232: no game record, outcome, analysis or run figure of it is
  read; its openings enter only as exclusions re-derived from its committed generator. The student–teacher benchmark
  (#195), its exception, the probe exception (#265) and the same-position exception are spent. Entry 65 is cited only
  through figures already used by earlier cards (arm P's per-colour rates, game lengths and move times).
- No search, ranking, budget, prior, readout or protocol change is proposed or tested (#47, #57, #62, #249, #251).
  No training, fit or architecture change is proposed.

## 1. Question, and what this is not

**Question.** On fresh matchup positions where Hard is to move at a prespecified decision point and twixtbot's
choice T differs from Hard's own choice S, does Hard score better over the rest of the game when it plays T instead
of S, with everything else unchanged: the same Hard (as shipped) playing on, the same opponent, the same seeds?

- **The comparison is one move.** Before and after the decision point both arms are identical: Hard as shipped
  against the teacher at entry 65's configuration.
- **The judge is the game result,** not agreement, a network's value or a solver.
- **Not:** a test of any product change; a per-position verdict (one pair decides nothing about its position); a
  measure of the whole strength gap; a test of whether Hard could learn, represent or search its way to T (§8).

## 2. Basis (permitted ledger material only)

| Source | Used for |
|---|---|
| Entry 65 arm P (old Hard `78c16a31` vs this teacher), as cited in the benchmark card §7-§8 and the same-position card §1/§9.4 | Planning win rates per colour (Red 0.191, Black 0.045 mean score); game length (mean 53.9 plies, median 35, range 25-572; six 560-572-ply draws in 220 games, 2.7%); Hard move 1,346 ms, teacher 23 ms, 0.74 s other overhead per game |
| Same-position smoke pricing, repriced (`hard-same-position-reprice/pricing_r2.json`, `96b2b2b7`; entry 106) | Per-ply time 0.6905 s with the new Hard; the cost of one frozen Hard-to-move position at plies 20-39 (23.3 s at point yield 0.727, 38.9 s at the yield's lower bound 0.436) |
| Entry 110 (descriptive, planning only) | a_S 0.619 (Wilson 0.564-0.670) at plies 20-39, pooled over both colours and both engines-to-move |
| Benchmark card §6.2 (design text, not evidence) | The finite-sample betting rule, reused unchanged in form |
| Defence diagnostic (entries 86-91) and the same-position integrity checks (I3) | Hard's choice at ply ≥ 20 was seed-invariant on 192 positions; `protocolMove` reproduces a recorded move from its seeds |

**Unknown and not inferable here:** the new Hard's score against the teacher (#232: NOT SHOWN closer is all that is
used). Planning uses the old Hard's rates; the timing smoke would not measure outcomes.

## 3. Design (fixed before any engine runs)

### 3.1 Source games and the decision point

- **Namespace** `hard-move-substitution/20261202` (smoke: `…/smoke`, never part of the study). Openings by the
  benchmark generator's rule (4-ply, rows and columns 4-19, by hash); Hard's seeds per ply
  `sha256(f"{NS}/slot {j}/ply {p}")` (search and readout halves, as before).
- **Exclusions** by position after ply 3 under the four goal-preserving symmetries: the evaluation and training sets
  of the benchmark card §5.1; entry 65's openings; the Hard-vs-teacher benchmark's smoke opening and 300 openings,
  and the same-position study's and smoke's openings, all **re-derived in memory from their committed generators**.
  No evidence file of those runs is read. A within-card duplicate is skipped.
- **Colours.** Hard's colour alternates by slot (even slot Red, odd Black). Each colour has its own quota of n/2
  disagreement pairs; a filled colour's slots are skipped.
- **Decision point.** For slot j, d is drawn by hash from the plies in 20-39 at which Hard is to move
  (`sha256(f"{NS}/decision/slot {j}")`). Only plies 20-39 are used: Hard's search there is the shipped halving, so S
  is Hard's deterministic choice, not a T 1.0 sample (the opening band would mix the readout into the comparison).
  Most games reach this band; few reach 40 and beyond (the smoke's late yields were 5 of 41 and 6 of 46, entry 105).
- **The source game** is played from the opening to ply d − 1: Hard as shipped (`protocolMove`, hard policy, the
  slot's seeds), the teacher at entry 65's configuration (mirror-averaged raw policy, argmax over our legal moves, no
  search; value discarded unread). If the game ends before d, the slot is NO_POSITION (TERMINAL): only the reason is
  kept, never the result.
- **At d:** S = Hard's `protocolMove` choice with the slot's ply-d seeds; T = the teacher's argmax on the same board
  (one extra teacher evaluation on Hard's turn).

### 3.2 How agreements count

- **T = S: AGREEMENT.** The two continuations would be identical move for move: the teacher is deterministic and
  Hard's seeds depend on the ply, not the arm. So D = 0 by construction and nothing is played. Agreements are
  counted and reported, but they are not pairs and do not enter the primary test.
- **T ≠ S: a PAIR.** Both arms are played (§3.3). The run continues until each colour has n/2 pairs. The stopping
  count depends only on agreement, which is known before either continuation is played, never on a result.
- **Two estimands are reported:**
  - the primary, μ_d = E[D | T ≠ S], the gain per substitution;
  - the per-decision-point gain (1 − a) · μ_d, where a is the run's own agreement rate (descriptive).

### 3.3 The two continuations (paired)

- **Arm H:** Hard plays S at d. **Arm X:** Hard plays T at d. From d + 1 both games continue to the end under the
  product's game-end rule, with Hard as shipped (seeds by ply, shared by the arms) against the teacher.
- **Pairing:** same board, same players, same seeds; the arms differ only in the move at d and in everything that
  follows from it. Hard's choice at ply ≥ 20 is near seed-invariant, so the seeds matter little. Sharing them
  removes the remaining difference.
- **One continuation per arm.** Both players are deterministic given the position and seeds, so replaying an arm
  would only repeat it.
- **Score:** 1 Hard win, ½ draw, 0 loss. **D = score(X) − score(H)** ∈ {−1, −½, 0, ½, 1}.

### 3.4 Integrity (VOID, never a score)

- Lockstep: our rules engine and the teacher's must agree on legality and on the state after every move; any
  mismatch, illegal move or non-finite output is VOID.
- **I1 (determinism):** 10 pairs' arm-H games, listed at the start by hash, are replayed in a fresh process and must
  be identical move for move. This checks the claim behind "agreement ⇒ D = 0".
- The cap (if a run were ever approved) stops the run: VOID, no partial score.

## 4. Primary outcome and rule (fixed before any game)

- **Primary outcome:** the paired game score D per pair, in slot order. X = (D + 1) / 2 ∈ [0, 1].
- **Rule (the benchmark card's betting test, unchanged in form):** predictable plug-in bets
  λ_i = min(√(2 ln 20 / (n · s²_{i−1})), 1) with the shrunk running variance (prior weight 1 at mean ½, variance
  ¼); wealth W_i = ∏ (1 + λ_j (X_j − ½)).
  - **BETTER iff** W_i ≥ 20 for some i ≤ n **and** the full-sample mean D > 0. Valid at level 0.05 by Ville's
    inequality under the stated sampling assumptions (hash draws as random, exclusions as rejection sampling, pairs
    independent, fixed n, no outcome-dependent stopping).
  - Otherwise **NOT SHOWN**, which is not evidence of no effect.
  - The mirror test (bets on ½ − X) reaching 20 is reported as **WORSE**, descriptively.
- **Reported alongside, deciding nothing:**
  - mean D with an approximate 95% t interval;
  - the discordant counts (X wins and H does not; the reverse; draws);
  - each colour's mean D;
  - the agreement count and the per-decision-point gain;
  - TERMINAL counts as counts only.

## 5. The smallest score gain worth detecting

**+0.03 in mean D per substitution** (Hard's expected score with T minus with S, at a disagreement).

- **Why about this size.**
  - The old Hard scored 0.118 against this teacher (entry 65); colour-balanced parity is 0.5, so the gap is about
    0.38.
  - Hard makes about 25 moves a game (5,445 moves in 220 games), and on the order of 9-14 of them disagree with the
    teacher (planning: disagreement share 0.38 at plies 20-39, more in the opening; range 0.30-0.55).
  - If the gap were spread evenly over those decisions, one substitution would be worth about 0.028-0.052; 0.035 at
    the central figure.
  - A single substitution worth less than about +0.03 is below an even share of the gap. It could still matter in
    aggregate, but no affordable one-per-game design can resolve it (§6), so detecting it is not a goal this card
    can fund.
- **Why not larger.** +0.05 is cheaper (§7). But it is above the even share, so a NOT SHOWN at +0.05 would leave
  untested the range where single-move effects most plausibly lie (§9). It is offered as the user's alternative, not
  recommended.
- The figure sizes the run; it is not a pass threshold.

## 6. Power (planning model, `docs/superpowers/evidence/hard-move-substitution-plan/power_sub.py`)

- **Model.**
  - Colour-balanced pairs. Arm H's win rate per colour is entry 65 arm P's (Red 0.191, Black 0.045); arm X's is
    that plus δ.
  - Within-pair dependence is a Gaussian copula with correlation ρ between the arms' results. A higher ρ means one
    move flips fewer results. ρ 0.5 / 0.7 / 0.85 / 0.95 gives a discordance rate P(D ≠ 0) of 0.14-0.17 down to
    0.05-0.07.
  - Draws are ignored.
  - 4,000 runs per cell, seed 20261202 (`power_sub_output.txt`).
- **Level:** at δ = 0 the betting rule passed 0.021-0.034 of runs (t-test 0.042-0.057).

| δ (per substitution) | Pairs n | Betting rule power, ρ 0.5 / 0.7 / 0.85 / 0.95 | t-test (reference) |
|---|---|---|---|
| +0.02 | 3,200 | 0.78 / 0.87 / 0.96 / 1.00 | 0.90-1.00 |
| **+0.03 (smallest worth detecting)** | 1,200 | 0.68 / 0.77 / 0.90 / 0.99 | 0.82-1.00 |
| **+0.03** | **1,600** | **0.79 / 0.89 / 0.97 / 1.00** | 0.91-1.00 |
| +0.03 | 2,000 | 0.89 / 0.94 / 0.99 / 1.00 | 0.96-1.00 |
| +0.05 | 400 | 0.60 / 0.73 / 0.85 / 0.97 | 0.78-1.00 |
| +0.05 | 600 | 0.79 / 0.88 / 0.96 / 1.00 | 0.91-1.00 |

**The smallest design with useful power at +0.03 is about 1,600 pairs** (800 per colour): 0.79 in the worst
dependence case, 0.89 at ρ 0.7. ρ is the main unknown; nothing permitted measures it, and the smoke would not.

## 7. Price, and why I recommend stopping

**Per pair, serial, one game at a time** (`price_sub.py`, `price_sub_output.txt`):

| Component | Point | Conservative |
|---|---|---|
| Source prefix per frozen Hard-to-move position at 20-39 (incl. games that end first) | 23.3 s | 38.9 s |
| ÷ disagreement share (1 − a_S) | 0.381 | 0.330 |
| Source cost per **pair** | 61.2 s | 117.9 s |
| Two continuations (38 / 60 plies left × 0.6905 s, + 0.74 s each) | 54.0 s | 84.3 s |
| **Per pair** | **115 s** | **202 s** |

| Gain | Pairs | Serial play (point / conservative) | × 1.5 launch margin |
|---|---|---|---|
| +0.02 | 3,200 | 102 / 180 h | 154 / 270 h |
| **+0.03** | **1,600** | **51 / 90 h** | **77 / 135 h** |
| +0.03 | 1,200 | 38 / 67 h | 58 / 101 h |
| +0.05 | 600 | 19 / 34 h | 29 / 51 h |
| +0.05 | 400 | 13 / 23 h | 19 / 34 h |

**A cheaper selection rule, priced for completeness (variant B):** take the first Hard-to-move ply at or after d
where T ≠ S, rather than discarding an agreement at d. That still gives one position per source game, but
it changes the estimand to "the first disagreement after a random ply" (later plies; positions after a run of
agreement). Per pair 80 / 126 s. At +0.03 with 1,600 pairs: **35 / 56 h serial, 53 / 84 h with the margin**. At
+0.05 with 600: 13 / 21 h, 20 / 32 h with the margin.

**Robustness of the planning inputs.** With the disagreement share as high as 0.55 (fewer wasted prefixes), variant
A at +0.03 still needs about 43 h serial. The verdict below holds across 0.30-0.55 and does not rest on entry 110's
a_S.

**Verdict: too much compute for one substitution per game.**
- At the smallest gain worth detecting, every one-per-game variant needs 35-90 h of serial play. With the frozen
  1.5× margin that is 53-135 h: more than twice to more than five times the 24 h cap of the largest run this
  programme has made.
- The only size near a 24 h cap is +0.05 with variant B (20 h point, 32 h conservative, with margin). It would test
  only a gain above the even share of the gap; a NOT SHOWN there would say little.
- **I recommend stopping before a build.**
- **Parallel play is unmeasured.** Every Hard-vs-teacher run here has been serial (one ONNX Hard process and one
  teacher process), with the deployed server running. Running several game workers could cut wall time, since
  outcomes do not depend on timing, but nothing permitted measures the scaling on this machine. Finding out would
  itself need model loads, a new #52/#195 exception for teacher play, and a throughput smoke. That is a decision for
  the user, not a default.

## 8. What a result would and would not tell us

**A positive result (BETTER)** would establish, at level 0.05 under the stated sampling assumptions:
- On fresh openings, at a Hard-to-move decision at plies 20-39 where the two disagree, playing twixtbot's move once
  raises Hard's expected score against this teacher, with Hard as shipped playing on.
- That is **a move-quality difference that matters in games.** On average, the teacher's choice is the better move
  for Hard at those points, and Hard's own prior and search do not choose it.
- It speaks for the population of decisions, not for any single position.

**It would leave open:**
- **Training.** It would not show whether Hard can learn those moves, or what training would teach them.
  - Imitation is not implied. The old H-TB student matched the teacher's top move 65.1% of the time on its fit's
    held-out set and still lost (entries 52, 65; #53: agreement is not strength).
  - It would not show what a fit toward the teacher's moves would cost elsewhere, or whether the gain carries to
    positions outside plies 20-39 or to other opponents.
- **Architecture.** It would show that the moves differ in consequence, not why our network does not prefer them.
  - It does not separate representation (6 × 128 × 3×3, a ±13-cell view per logit, against twixtbot's
    20-block 5×5 net; #166) from training scale (about 917 K against 65-82 K steps).
  - Nor does it separate either of those from the value head.
- **Search.** It would not show whether more simulations, a different root ranking or a deeper tactical check would
  find T.
  - The halving schedule, its prior term and the budget are not varied (#62, #249).
  - It does not say which component of Hard's decision rejects T. The closed study's classes are not reopened
    (#275).
- **The gap itself.** It would not show whether substitutions add up across a game, how much of the 0.38 gap they
  explain, or anything about the opening band or plies ≥ 40.

**NOT SHOWN** is not evidence that the moves are equal: it bounds nothing below the planned gain. **WORSE**
(descriptive) would mean the teacher's move helps Hard less than Hard's own move when Hard must play on. That would
be consistent with moves that are good only inside the teacher's own continuation, and it would say nothing about the
teacher's play.

## 9. Prediction (on record before any build; low confidence)

- **True gain per substitution about +0.01** (plausible −0.01 to +0.03).
  - Reasons: one move in about 25; Hard plays the rest of the game; and against this teacher many middle-game
    positions are likely already decided for one side.
- **Agreement at d** about 0.6.
- **Discordance P(D ≠ 0)** about 0.08 (ρ high).
- **If run at 1,600 pairs:** BETTER ~25%, NOT SHOWN ~72%, WORSE ~3%.
- **If run at +0.05 sizing (600 pairs):** BETTER ~12%.

## 10. If the user nevertheless wants to proceed: stages and permissions (each its own approval)

1. **Model-free build:**
   - schedule, exclusions and decision-point draw;
   - a pair driver reusing `protocolMove`, the teacher wrapper (`htb_bench_teacher.py`) and the lockstep;
   - a frozen analyser with the betting rule (checked against the benchmark card's reference vectors);
   - a gate `HSM_*_AUTHORIZED = False`;
   - fake-engine tests.
2. **A new narrow #52/#195 exception:** the pinned teacher at entry 65's configuration, playing source prefixes,
   one extra evaluation at each decision point, and **full continuations to game end, with results computed**. This
   is unlike the same-position exception, which forbade results. Only for this card's smoke and one run.
3. **Read-only loads of Hard `627c8d774df838a8`** in separate processes, from a launch tree with its own APFS-cloned
   `node_modules`.
4. **A #232/#195 clarification** for re-deriving the benchmarks' and the same-position study's openings as
   exclusions only.
5. **A timing smoke** (its own namespace; results never read or reported): per-ply time, per-pair time, the
   agreement rate at d, and parallel scaling only if approved. The projection must pass 1.5 × P ≤ cap before the
   run.
6. **The run, once,** under a fixed cap set at the smoke approval, never raised. Then the analysis.
7. **Push and fast-forward stay held.**

## 11. Constraints preserved

- #275: the same-position study stays closed; nothing of it is reused beyond the two planning figures named above.
- #232, #253: no benchmark outcome, record, analysis or run figure is read; openings only as re-derived exclusions.
- #195, #229, #265 and the same-position exception: spent; a new exception would be needed (§10).
- #260, #265: no flip-pair or probe material.
- #270-#274: no smoke T = S count or `moves` / `moves_reached` / `timed_positions` field; no TERMINAL count read as
  an outcome; no M1 `value` field.
- No change to `server/root_halving.js`, `server/protocol_mcts.js`, `server/mcts.js` or `server/protocol_move.js`;
  H-OP, H-TB and H-MX files untouched.
- The deployed Hard keeps running. BOINC quit and Unreal closed for any future run; podman exempt.

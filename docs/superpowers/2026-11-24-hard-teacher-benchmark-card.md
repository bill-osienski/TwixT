# Benchmark card: did the new Hard close some of the gap to the twixtbot teacher?

**Status:** **FROZEN at revision 3** (2026-11-24). The user approved the revised design at 300 openings and the
narrow #52/#195 exception of §2 (the pinned teacher, these two Hard versions, 4 unscored smoke games and 1,200 scored
games), with two changes made before freezing (revision 3, below). **Nothing is built, loaded, generated or played
under this card.** All gates are closed. Still needed, each separately: approval of the model-free build, then one
launch review, then the smoke and the match, each run once with its own approval. Push and launch are held by the
user.

Earlier status (revisions 0–2): DRAFT for review, 2026-11-24. It needed three approvals before any game: the narrow
#52/#195 exception in §2, this card, and, after a model-free build, one launch review.

**Revision 1 (2026-11-24, the user's review), before any build.** Kept: the paired openings, both colours, the
pinned teacher, the historical 11.8% as context, the training-opening exclusions (now applied explicitly to the smoke
as well as the match), the 24 h cap with TERM 86,390 s / KILL 86,400 s and the 1.5× launch rule. Changed:
- **The pass rule now answers whether the mean paired score improved** (§6). Revision 0's exact sign-flip test
  answers a different question: it rejects the null that the two versions are exchangeable at every opening, which
  is not the same as a zero mean. Revision 1 compares a mean-based test with finite-sample bounds for scores in
  [−1, 1], including two asymmetric zero-mean cases, and recommends the **one-sided paired t-test** (§6.2).
- **Power is reported at +3 points (my prediction) and +5 points (the planning target)** (§7). The revision 0
  figures (sign-flip, 3,000 runs per cell) came from `power2.py`, not `power.py` as revision 0 said.
- **The planning target is separated from what CLOSER establishes** (§6.3).
- **The prediction's CLOSER probability is re-derived** from the power curve (§10); the D prediction is unchanged.
- Building, the #52/#195 exception and launch remain separate decisions.

**Revision 2 (2026-11-24, the user's second review), before any build.** Kept: the paired design, the 300-opening
plan and the fixed 24 h cap. Changed:
- **CLOSER now requires the finite-sample betting test to pass** under its stated sampling assumptions (§6.2). The
  mean paired gain and the t interval are reported alongside as approximate evidence and do not decide. Revision 1's
  t-test rule is withdrawn.
- **The betting test is fixed:** predictable plug-in bets, checked at every opening (Ville's inequality). It had the
  most power of four betting variants in planning (§6.3).
- **Its assumptions are stated for the deduplicated, filtered opening schedule** (§6.2), with a bound on what the
  within-card deduplication can add to the error rate (≤ 0.0002).
- **The sparse zero-mean cases are added** (D = 0 at about 96% of openings, symmetric and skewed) (§6.3).
- **Power at +3 and +5 points is reported for the betting rule** (§7). At 300 openings it is below 80% at +5 when
  the two versions' games are uncorrelated. **The sample size is not changed.** The trade-off is in §7.1 for the
  user's decision.
- The CLOSER probability in §10 is re-derived for the betting rule; the D prediction is unchanged.

**Revision 3 (2026-11-24, the user's approval with two changes), frozen.** Approved: the revised design at 300
openings and the narrow #52/#195 exception. Changed before freezing:
- **CLOSER also requires a positive full-sample mean** (§6.2): the wealth must reach 20 at some opening **and**
  mean D over all 300 openings must be > 0. An early crossing cannot yield CLOSER if the final average is zero or
  negative. The extra condition only removes rejections, so the level bound is unchanged.
- **The user's original sparse case is added** to the planning checks (§6.3): D = +0.25 with probability 0.02, −1
  with probability 0.005, 0 otherwise (E[D] = 0).
- **The collision bound is computed after conditioning on the opening exclusions** (§6.2, assumption 3), and the
  resulting **5.02% bound** (0.050172) is reported with its assumptions.
- The sample-size question of §7.1 is settled at **300 openings**.

## 1. Question, and what this is not

**Question:** under our rules, does the new Hard (`627c8d774df838a8`, deployed locally on 2026-11-24, entry 82)
score higher against the pinned twixtbot teacher than the previous Hard (`78c16a31c3dba37f`)?

- **Primary result:** the **paired score difference** D = new − previous, over the same fresh openings.
- **Reported alongside:** each version's own score against the teacher (draws count ½), and entry 65's 11.8% as
  historical context only.
- **Why this matters.** The H-MX update was accepted on a head-to-head match against the previous Hard (entry 78:
  mean pair score 0.519, decisive pairs 31–15). That match says nothing about distance to the teacher. Entry 65 put
  the previous Hard, as shipped, at 0.118 against this teacher. This card asks whether the update moved Hard toward
  it.

**What this is not:**
- **Not an anchor.** It calibrates nothing and produces no Elo, no absolute strength and no gap size or bound.
- **Not a deployment input.** The deployment stands on entries 78–82 whatever the result.
- **Not a rerun, extension or re-score of entry 65.** The previous Hard is re-measured on fresh openings, inside the
  paired design. Entry 65's numbers are never pooled with these, and its games and openings are not reused.
- **Not twixtbot's strength under its own rules.** The teacher was trained with own-link crossings allowed (entry
  65's card §3); it is measured here as it plays under ours.
- **Not a study of why.** It does not separate the network from search or opening sampling: both versions use the
  same shipped protocol, so the difference is attributable to the models as shipped.

## 2. Ledger items #52 and #195, and the narrow exception this card needs

**What they record.**
- **#52** closed the August 2026 twixtbot anchor pilot. It requires that "a future external anchor must be a
  *different* engine or a rules-matched one, and needs its own scope". Entry 65 ran under a narrow exception to it.
- **#195** closed entry 65's benchmark. Among other things it forbids rerunning, extending, topping up or re-scoring
  it, changing its configuration after the fact, and using twixtbot "as an anchor or play it in any other
  configuration (the #52 exception covered exactly these 4 + 620 games)".

**Why this card is not entry 65 again.**
- **Different question:** a paired comparison of two Hard versions, one of which did not exist on 2026-11-14. Entry
  65 asked whether the student trails its teacher.
- **Fresh openings, a fresh seed namespace and its own game counts** (§5). None of entry 65's games, openings or
  outcomes is reused, pooled or re-scored.
- **The same teacher configuration, unchanged** (§3). It is reused, not varied: nothing here moves toward the
  `trials` ladder or a weaker-anchor hunt that #52 forbids.

**Why it still needs an exception.** It plays new games against twixtbot's network, which #195 limited to entry 65's
4 + 620 games, and which #52 read broadly covers.

**The exception requested, stated narrowly.** Approve twixtbot's pinned network (§3) as an opponent **only**:
- at entry 65's one teacher configuration, fixed here before any game;
- against exactly two subjects, `627c8d774df838a8` and `78c16a31c3dba37f`, each as shipped (§4);
- on this card's openings and seeds (§5);
- for one run of exactly **4 smoke games** (unscored, timing only) and **1,200 scored games** (300 openings × 2
  versions × 2 colours), and no others.

**The exception does not cover:**
- any anchor use: Elo, calibration, or ranking any other checkpoint;
- twixtbot's own player, any `trials` setting or any other teacher configuration;
- any third subject, any other student budget, or changing the openings, counts, pass rule or cap after any result;
- rerunning, extending or topping up this run, or entry 65's;
- any rules change, handicap or ply cap;
- using these games or openings as training data, or as the evaluation set of a fit.

## 3. The teacher (unchanged from entry 65)

| Item | Identity |
|---|---|
| **Engine** | `github.com/stevens68/twixtbot-ui` @ `83749f230a0bae1766b46a05bfde0ed87f0a9a0a`, weights `variables.data` `1958f847…`, `saved_model.pb` `e0c2b882…`, `variables.index` `1d4073c4…`, checked at load |
| **Inference** | the H-TB label path's wrapper (`htb_pilot.TwixtbotTeacher` via `_load_teacher_real`): one raw network call per position, rotation off, softmax over our legal moves, averaged over the position and its left-right reflection (column c → 23 − c) |
| **Move rule** | argmax over our legal moves, ties to the lower (row, col). **No search.** Deterministic |
| **Runtime** | teacher venv: Python 3.13.15, TensorFlow 2.21.0, NumPy 2.5.2 (CPU), clone at `$HOME/twixt-cache/htb-teacher/twixtbot-ui`; versions checked before the model loads (exit 4 on a mismatch) |
| **Lockstep** | entry 65's: twixtbot's `Game` and its reflection kept in lockstep with our `TwixtState`, checked after every ply (`state_divergences` with the `terminal` field left out, §7 of entry 65's card); the full canonical state compared between Node and Python by sha256 after the opening and every ply |

## 4. The two Hard versions (each exactly as shipped)

| | New Hard | Previous Hard |
|---|---|---|
| **Model** | `627c8d774df838a8` (graph `3beaeed1…`, data `cf78b17f…`, manifest `abf3931d…`) | `78c16a31c3dba37f` (ONNX `bc68a274…`, from checkpoint `0e1cb621…`) |
| **Loaded from** | `models/627c8d774df838a8/manifest.json` | `models/78c16a31c3dba37f/manifest.json` |
| **Status** | served by the local product since entry 82 | served before entry 82; kept on disk as the tested rollback |

- **Both** through the product's code: `resolveHardModel` with the explicit manifest, `MirrorAveragingInference`
  over `AlphaZeroInference`, and `protocolMove` at **200 simulations**: cPuct 1.5, T 1.0 sampled readout through ply
  19, root sequential halving from ply 20. This is the shipped protocol for both; only the model differs.
- **Checks before any game:** each model id against its manifest; both artifact files by the product resolver;
  onnxruntime-node **1.23.2** resolved from the launch worktree's own `node_modules` (APFS-cloned before the gate
  commit); the non-finite guard on every evaluation (entry 65's Repair 2).
- **Per move:** exactly one evidence row per played ply; on every Hard move `nSimulations` = 200 and root `visits` =
  200, as entry 65 enforced.

## 5. Openings, colours, seeds and counts

- **Rules:** the empty 24×24 board, Red first, no swap, our rules (`allow_scl=False`, automatic links, no link
  removal). The product's game-end rule alone: play until `TwixtState.isTerminal()`, no ply cap; a win, or a draw
  when no legal moves remain. twixtbot's early-draw flag is recorded only and never ends a game.
- **Openings:** supplied **4-ply** openings (plies 0–3, Red–Black–Red–Black), fresh.
  - **Generation:** opening *i*, ply *k*, takes index
    `int(sha256("hard-teacher-bench/20261124/opening <i>/ply <k>")[:12], 16) mod n`, where *n* is the number of
    our legal moves in rows and columns 4–19 at that ply, in sorted (row, col) order. This is entry 65's rule in a
    new namespace.
  - **Equivalence is by position, not by move list.** Two openings are the same if their positions after ply 3
    (pegs and bridges by colour, side to move) are equal under any of the four symmetries that preserve both
    players' goals: the identity, the left-right reflection (c → 23 − c, the one mirror averaging uses), the
    top-bottom reflection (r → 23 − r) and the 180° rotation. Comparing positions also catches the same pegs played
    in another order.
  - **Within this card:** an opening equivalent to an earlier one is skipped, and the next *i* is used. The smoke
    opening is generated first, and no match opening may be equivalent to it.
  - **Against earlier work:** an opening is skipped if it is equivalent to any opening position in the exclusion
    set of §5.1, including the training openings. The same filter applies to the smoke opening and to the 300
    scored openings.
  - The list (300 match openings and 1 smoke opening, in a separate `smoke opening <i>` namespace) is generated and
    committed in the model-free build, with the number of skips of each kind. The analyser re-derives it.
- **Per opening, four games:** the new Hard as Red and as Black, and the previous Hard as Red and as Black, each
  against the teacher.
- **Seeds (common random numbers):** only the Hard side draws randomness. Seed material is
  `sha256("hard-teacher-bench/20261124/<stage>/opening <o>/hard <colour>/ply <ply>")`, hex digits 0–11 the search
  seed and 12–23 the readout seed, as in G3 and entry 65. **The seed does not depend on the version**, so at a given
  opening, colour and ply both versions draw the same numbers. This correlates the two versions' games where their
  play agrees and reduces the variance of D; it biases neither. The build checks that every reachable seed is below
  2^48 and that seeds are distinct across (stage, opening, colour, ply).
- **Game order:** opening by opening, the four games in a fixed order. Outcomes are fixed by the seeds and models
  (the gated H-MX check reproduced 845/845 recorded moves), so order cannot change a result.
- **Counts, fixed:** **300 openings, 1,200 games**; smoke 1 opening, 4 games.

### 5.1 The exclusion set

From a read-only inventory of every supplied-opening set in the repository (2026-11-24). Every set stores openings in
our 0-based (row, col) convention, including the T1j and twixtbot runs. A fresh opening is skipped if its position
after ply 3 is equivalent (§5) to any position below. Play that starts from the empty board (H4, H5, the
mirror-averaging and root-halving matches, checkpoint tournaments, self-play) supplies no opening and adds nothing.

**Required: openings used in evaluation (4-ply).**

| Set | Ledger | Count | Source |
|---|---|---|---|
| Student–teacher benchmark, match and smoke | entry 65 | 200 + 1 | re-derived from `teacher_bench.mjs` `openingList` (namespace `htb-teacher-bench/20261114`), checked against every played game's `opening` field and the recorded list sha `f4d3c11c…` |
| H-OP match and smoke | entries 71–72 | 272 + 2 | `htb-onpolicy-openings/openings.json`, keys `match`, `match_smoke` |
| H-MX match and smoke | entries 77–78 | 400 + 2 | `htb-mix-openings/openings.json`, keys `match`, `match_smoke` |
| Product-stack comparison pool (Aug 2026) | product-model alignment | 210 | `tests/product_match/openings.json` (ids 0–99 played, 200–209 timing, 100–199 never played; all 210 excluded) |
| twixtbot anchor pilot | #52 | 8 | `twixtbot_g3_schedule.py` `OPENINGS` |
| H-TB G3 match and smoke, first 4 plies | entries 62–63 | 222 | `htb-g3-{match,smoke}/games/*.json` `moves[:4]` (played from the empty board; excluded as H-OP and H-MX did) |

**Required: evaluation openings of 6 plies, excluded as prefixes.** A 4-ply opening cannot equal a 6-ply position,
but it can be the start of one. An opening is skipped if its position is equivalent to the position after ply 3 of:

| Set | Count | Source |
|---|---|---|
| T1j E4 screen, L0, H1 and H2 matches | 8 | `2026-08-25-t1j-e4-preflight-attempt4/06_endpoint_screen_plan.json` |
| T1j H3 full study | 296 | `2026-09-17-t1j-h3-study-openings-uniform/01_opening_set.json` (set digest `35932b3f…`) |
| T1j H3 pilot | 20 | **not committed as a list.** The build re-derives it with `h3_pilot_rules.generate_openings(seed=20260913, n=20)` and must reproduce the recorded set digest `4027efe3…`; if it does not, the build stops and returns for review |

**Added by me, for review: openings whose games became training data.** The new Hard was fitted on positions from
H-OP's self-play games, so an opening from that generation could favour it.

| Set | Ledger | Count | Source |
|---|---|---|---|
| H-OP generation, smoke and extension | entries 66–67 | 4,000 + 40 + 2,500 | `htb-onpolicy-openings/openings.json` (`gen`, `gen_smoke`), `gen-extension.json`; only 5,197 were played, but all are excluded, as H-MX did |
| External-engine learning, Stage 1 | #53 | 6 | `external-engine-learning-stage1/record.json` `steps.openings` |

- **In all:** 1,317 evaluation openings of 4 plies, 324 of 6 plies as prefixes, and 6,546 training openings,
  before symmetry. The build reports how many fresh candidates each set removed.
- **Stronger than earlier checks.** H-OP and H-MX compared move lists directly and under the left-right reflection
  only. This card compares positions under all four goal-preserving symmetries, so it also catches the top-bottom
  reflection, the 180° rotation and transposed move orders.
- **Expected effect:** the fresh openings are drawn from about 4 × 10^9 central 4-ply sequences, so I expect few or
  no skips; the count is recorded either way.

## 6. Primary result, uncertainty and the pass rule (fixed before any game)

### 6.1 The quantity

- **Scores.** A game scores 1 for a Hard win, ½ for a draw and 0 for a loss. For version *v* at opening *o*,
  S_v(o) is the mean of its two games (as Red and as Black). The opening's paired difference is
  D(o) = S_new(o) − S_prev(o), in {−1, −¾, …, ¾, 1}. The test works on X(o) = (D(o) + 1) / 2, in [0, 1].
- **Estimand:** μ_D, the expected paired difference when an opening is drawn from G_ex, the generation distribution of
  §5 (at each ply, a uniform choice among the legal moves in rows and columns 4–19) conditioned on the opening not
  being equivalent to any excluded opening (§5.1). G_ex is **not** uniform over positions; μ_D is a mean over this
  sampling scheme, against this teacher, under the shipped protocol, including each version's own randomness.
- **The question CLOSER answers:** is μ_D > 0? That is, did the mean paired score improve? H0: μ_D ≤ 0
  (equivalently E[X] ≤ ½).

### 6.2 The pass rule: the betting test, and its assumptions

**The rule (fixed before any game).**
- Openings are taken in **schedule order** (match opening index 0–299), whatever order the games are played in.
- **Bets** are predictable: before opening *i*, from openings 1 … *i*−1 only,
  λ_i = min( √(2 ln 20 / (300 · s²_{i−1})), 1 ), where s²_{i−1} is the shrunk running variance of X (prior weight 1 at
  mean ½ and variance ¼, as in `power4.py`).
- **Wealth** after opening *i*: W_i = ∏_{j ≤ i} (1 + λ_j (X(j) − ½)), with W_0 = 1. Every bet keeps W positive, since
  X − ½ ≥ −½ and λ ≤ 1.
- **CLOSER iff both** (revision 3):
  1. W_i ≥ 20 (= 1/α, α = 0.05) for some *i* in 1 … 300; **and**
  2. the full-sample mean, mean D over all 300 openings, is **> 0**.
  - All 1,200 games are played and reported whatever the wealth path; reaching 20 early does not stop the run, and
    an early crossing followed by a final mean of zero or below is **NOT SHOWN**.
  - Condition 2 only removes rejections, so the level bound below is unchanged.
- Otherwise **NOT SHOWN**, which is not evidence of no change. If the mirror-image test (bets on ½ − X) reaches 20,
  the result is reported as **LOWER**, descriptively.

**Why it is valid at level 0.05.** Under H0, if every opening's conditional mean satisfies E[X(i) | openings
1 … i−1] ≤ ½, then W is a non-negative supermartingale with W_0 = 1, and Ville's inequality gives
P(W_i ≥ 20 for some i) ≤ 0.05. No assumption is made about the shape of D's distribution: it may be skewed, sparse or
mostly zero.

**The sampling assumptions that give that conditional mean, for the deduplicated schedule:**
1. **Hash draws as random draws.** The opening rule (§5) and the seed rule are deterministic sha256 hashes, fixed
   before any model loads and not chosen with any knowledge of outcomes. The analysis treats each hash index as an
   independent uniform draw. This is an assumption about the hash, not a theorem.
2. **Exclusions are rejection sampling.** Skipping a draw equivalent to an excluded opening (§5.1) is rejection
   sampling from the generation distribution, so the accepted draws are independent draws from G_ex. The exclusion
   set is fixed before the draws; it does not depend on any outcome.
3. **Within-card deduplication is negligible, with a stated bound (revision 3: conditioned on the exclusions).**
   Skipping an opening equivalent to an earlier accepted one (including the smoke opening) makes the schedule a draw
   without replacement. Couple it with the independent sequence Y_1, Y_2, … of draws from G_ex: the schedule equals
   Y_1 … Y_301 unless two of those fall in the same equivalence class, and
   P(collision) ≤ Σ_{pairs} Σ_c G_ex(c)² ≤ C(301, 2) · max_c G_ex(c).
   - **Under the generation distribution G:** at ply k there are exactly 256 − k central legal moves (the 4–19 square
     holds 256 holes, all legal when empty), so each 4-ply sequence has probability 1 / (256 · 255 · 254 · 253) =
     2.384 × 10^-10. A class holds at most 16 sequences (4 symmetries × 2 Red orders × 2 Black orders), so
     max_c G(c) ≤ 3.814 × 10^-9.
   - **Conditioning on the exclusions:** G_ex(c) = G(c) / G(A), where A is the non-excluded set. At most 8,187
     excluded positions (1,317 + 6,546 four-ply, 324 six-ply prefixes) each remove at most 3.814 × 10^-9, so
     G(A) ≥ 1 − 3.12 × 10^-5 and max_c G_ex(c) ≤ 3.8142 × 10^-9. Exclusions outside the central square have
     probability 0 under G, so counting them is conservative.
   - **Bound:** C(301, 2) = 45,150, so P(collision) ≤ 45,150 × 3.8142 × 10^-9 = **1.72 × 10^-4**.
   - **The false-CLOSER rate is therefore at most 0.05 + 0.000172 = 0.050172, that is 5.02%**, under assumptions 1
     (hash draws as independent uniform draws), 2 (exclusions as rejection sampling, fixed before the draws), 4
     (independence in play) and 5 (fixed schedule), together with the supermartingale argument above.
   - Revision 2 used the looser 1/253^4 per sequence and did not condition (1.8 × 10^-4); revision 3's figure
     supersedes it.
4. **Openings are independent in play.** Each opening's four games use seeds that depend on that opening only (§5),
   the teacher is deterministic, and both models are fixed. So, given the opening, D(o) does not depend on earlier
   openings, and E[X(i) | past] = E[X] under G_ex.
5. **Fixed schedule, no selection.** The opening list and its order are committed before any model loads. n = 300 is
   fixed; there is no continuation past it and no re-run. A VOID run has no score, so no outcome-dependent stopping
   enters the test.

### 6.3 Why this betting rule, and what the planning checks show

Planning checks (revision 2): `docs/superpowers/evidence/hard-teacher-bench-plan/power4.py` (output
`power4_output.txt`), 3,000 runs per cell, the model of §7. Zero-mean cases: **sym0** (identical versions; D symmetric), **asymA** (a colour
shift), **asymB** (an opening mixture: many small gains, a few large losses), and the sparse cases **sparseS**
(at 90% of openings the new version's games repeat the previous version's exactly; at 10%, win probabilities ×1.6 or
×0.4 with equal chance) and **sparseK** (90% exact repeats; 8% ×1.25; 2% ×0). In the sparse cases D = 0 at about 96%
of openings.

| Rule | Decides? | False CLOSER at μ_D = 0: sym0 / asymA / asymB / sparseS / sparseK | Power +3 | Power +5 |
|---|---|---|---|---|
| **Betting, plug-in bets, Ville (the rule)** | **yes** | 0.019–0.024 / 0.018–0.028 / 0.020–0.024 / 0.000 / 0.000 | **0.33–0.46** | **0.69–0.86** |
| Betting, plug-in bets, final wealth only | no | 0.007–0.009 / 0.007–0.008 / 0.004–0.008 / 0 / 0 | 0.21–0.33 | 0.57–0.80 |
| Betting, mixture of constant bets {0.5, 1, 1.5}, Ville | no | 0.018–0.026 / 0.020–0.027 / 0.022–0.025 / 0 / 0 | 0.29–0.43 | 0.63–0.83 |
| Betting, approximate-GRAPA bets, Ville | no | 0.011–0.014 / 0.013–0.015 / 0.010–0.013 / 0–0.001 / 0–0.001 | 0.20–0.32 | 0.51–0.75 |
| One-sided paired t-test (reported only) | no | 0.046–0.048 / 0.053–0.057 / 0.044–0.050 / 0.046–0.057 / 0.045–0.050 | 0.49–0.66 | 0.84–0.96 |

- Ranges are over ρ = 0, 0.36 and 0.6. The Monte Carlo standard error is about 0.004 near 0.05 and 0.009 near 0.7.
- **The chosen variant** had the most power of the four betting variants in every effect cell, and it was chosen on
  these model-based checks before any game. Its false-CLOSER rate stayed below 0.03 in every zero-mean case, as the
  theory guarantees.
- **The cost of the guarantee:** against the t-test, the betting rule gives up about 0.16–0.20 power at +3 and about
  0.09–0.15 at +5. The t-test's level is only approximate; it reached 0.057 in the colour-shift and sparse-symmetric
  cases.

**Revision 3 checks** (`power5.py`, output `power5_output.txt`, 20,000 runs per cell; the frozen rule is "closer":
wealth crossing **and** mean D > 0):

| Case | Wealth crossing only | **Frozen rule (crossing and mean > 0)** | t-test (reported only) |
|---|---|---|---|
| sym0 (ρ 0 / 0.36 / 0.6) | 0.026 / 0.023 / 0.020 | **0.026 / 0.023 / 0.020** | 0.048 / 0.049 / 0.051 |
| asymA | 0.026 / 0.026 / 0.019 | **0.026 / 0.025 / 0.019** | 0.051 / 0.055 / 0.051 |
| asymB | 0.024 / 0.024 / 0.022 | **0.024 / 0.024 / 0.022** | 0.048 / 0.051 / 0.054 |
| sparseS, sparseK | 0.000 | **0.000** | 0.046–0.052 |
| **sparseU** (the user's: D = +0.25 w.p. 0.02, −1 w.p. 0.005, else 0) | 0.000 | **0.000** | **0.211** |
| +3 points | 0.318 / 0.381 / 0.452 | **0.318 / 0.381 / 0.452** | 0.490 / 0.564 / 0.662 |
| +5 points | 0.686 / 0.774 / 0.871 | **0.686 / 0.774 / 0.871** | 0.841 / 0.903 / 0.957 |

- The Monte Carlo standard error is about 0.0015 near 0.025 and 0.003 near 0.7.
- **The positive-mean condition** changed one cell, by 0.001: crossings with a final mean ≤ 0 are rare in these
  models, but the condition makes the reading coherent.
- **sparseU shows why the t-test cannot decide.** With probability 0.995^300 = 0.222 a run of 300 openings contains
  no −1 at all. The sample mean is then positive whenever any +0.25 occurs, and the t statistic is large, so the
  t-test passes 21% of the time at a true mean of 0. The betting rule never passed: six or so +0.25s multiply the
  wealth by about 1.125 each, far short of 20.

### 6.4 What CLOSER establishes, and what is reported alongside

- **CLOSER establishes:** μ_D > 0. The mean paired score against this teacher improved, under this protocol and the
  opening distribution G_ex, with a false-CLOSER rate of at most 5.02% (0.050172) under assumptions 1, 2, 4 and 5,
  with the bound of assumption 3. It does
  **not** establish an improvement of +5 points or any other size; the planning target only sized the run (§7).
- **Reported alongside, as approximate evidence, never deciding:**
  - the **mean paired gain**, mean D;
  - the **95% t interval** for μ_D (mean D ± t_{0.975, 299} · s_D / √300), labelled approximate;
  - the one-sided t statistic.
- **The betting record:** the full wealth path, its maximum and the opening at which it first reached 20, if it did.
- **Each version's score:** mean S_v with a two-sided 95% Hoeffding interval over openings, √(ln 40 / 600) =
  ± 0.078, the half-width rule entry 65 used. Also by colour, draws separately, game lengths and twixtbot's
  early-draw flag, all descriptive.
- **Historical context:** entry 65's previous Hard as shipped, 0.118 (110 pairs, [−0.011, 0.248]), is printed next to
  the previous Hard's new score. It is not pooled, tested or used to adjust anything.

## 7. Planning target, power and the number of openings

- **Planning target: +5 points** in mean score (about 0.118 → 0.168), about an eighth of the distance to 0.5. It
  sizes the run and is not a pass threshold (§6.4).
- **My prediction: +3 points** (§10).
- **Model:** the previous Hard's per-colour rates are entry 65 arm P's (as Red 18 W / 6 D / 86 L, as Black
  5 / 0 / 105; Red and Black results were uncorrelated within a pair, r = 0.005). The new version's win probabilities
  are scaled to raise the mean score by δ, evenly across colours and openings. A shared latent per (opening, colour)
  correlates the two versions' games with correlation ρ: 0 the worst case, 0.36 central (arm N and arm P pair scores
  correlated at 0.36), 0.6 plausible with shared seeds.
- **Power of the frozen rule at 300 openings** (`power5.py`, 20,000 runs per cell; revision 2's `power4.py` figures
  for the crossing alone, 0.33 / 0.38 / 0.46 and 0.69 / 0.78 / 0.86, agree within Monte Carlo error):

| | +3 points (my prediction) | +5 points (planning target) |
|---|---|---|
| ρ = 0 | 0.32 | **0.69** |
| ρ = 0.36 | 0.38 | **0.77** |
| ρ = 0.6 | 0.45 | **0.87** |

- Earlier figures, for the record: revision 0's sign-flip power came from `power2.py` (`power_output.txt`); revision
  1's t-test and betting comparison from `power3.py` and `power3n.py`.

### 7.1 The sample-size trade-off (revision 2; **settled at 300 by the user's approval, revision 3**)

At 300 openings the betting rule falls short of 80% at +5 in the worst case (0.69) and is near the target in the
central case (0.78). More openings fit under the fixed 24 h cap only up to about 400, and the margin narrows:

| Openings | Games | Planning time | × 1.5 | LAUNCH_OK needs r ≤ | Draw rate the cap tolerates | Power +5 (ρ 0 / 0.36 / 0.6) | Power +3 |
|---|---|---|---|---|---|---|---|
| **300 (plan)** | 1,200 | 11.5 h | 17.3 h | 1.40 | about 11% | 0.69 / 0.78 / 0.86 | 0.33 / 0.38 / 0.46 |
| 350 | 1,400 | 13.5 h | 20.2 h | 1.20 | about 9% | 0.77 / 0.85 / 0.92 | 0.38 / 0.42 / 0.53 |
| 400 | 1,600 | 15.4 h | 23.1 h | 1.04 | about 7% | 0.80 / 0.89 / 0.95 | 0.40 / 0.50 / 0.59 |

- r is the smoke's Hard-move time relative to entry 65's (§8). Entry 65's draw rate was 2.7%. Power figures for 350
  and 400 are from `power4.py` (3,000 runs per cell); 415 openings, the largest count whose 1.5× planning time fits
  the cap, would need r ≤ 1.00 and is not offered.
- **My reading:** 300 openings is not a poor use of the run if the question is "did the mean improve by about the
  planning target?": power is 0.69–0.86. It is a poor use if the question is the predicted +3 points, which no size
  under the cap can answer well (at most about 0.40–0.59). 400 openings reaches 80% at +5 in every case, but leaves
  almost no timing margin: a 4% slower smoke would return REVIEW. **350 is the middle option.** I recommend
  keeping 300 unless you want the worst case covered at +5, in which case 350 is safer than 400. The card stays at
  300 until you decide.

## 8. Timing smoke and the fixed compute cap

- **Planning estimate:** entry 65's arm P played 220 games against this teacher at 34.6 s per game (median 20 s; six
  560–572-ply draws at 415–475 s each). Its Hard moves averaged 1,346 ms (5,445 moves), the teacher's 23 ms, and
  other per-game overhead 0.74 s. Both Hard versions run the same 200-simulation search at matched speed (entry 78:
  search-seconds ratio 1.003). **1,200 games ≈ 41,600 s ≈ 11.6 h**, plus startup.
- **Fixed cap: 24 h for the match** (TERM 86,390 s, KILL 86,400 s), excluding the idle gate's wait. It is never
  raised. A run it stops is VOID, with no partial score. The margin covers a higher draw rate: each extra draw costs
  about 430 s, so the cap holds up to a draw rate of about 11%, against 2.7% in entry 65.
- **Timing smoke:** 1 opening, 4 games (each version as Red and as Black), its own namespace, TERM 3,590 s and KILL
  3,600 s (four 572-ply draws would take about 1,900 s). **Its outcomes are never read, scored or reported.** It
  measures, per stage, the startup seconds and the mean milliseconds per Hard move for each version.
- **Projection:** P = startup + 1,200 × (33.31 s × r + 1.32 s), where r = the smoke's mean Hard-move milliseconds
  (both versions) ÷ 1,346 ms. The 33.31 s and 1.32 s are entry 65 arm P's mean Hard-move seconds and other seconds
  per game. Game lengths come from 220 measured games, not from the smoke's four.
- **LAUNCH_OK iff** 1.5 × P ≤ 86,400 s (that is r ≤ about 1.40) **and** each version's mean Hard-move time is within
  ±10% of the other's. Otherwise **REVIEW**: no launch, and the numbers return to the user. The cap does not change.
- **Machine conditions:** the user's: BOINC quit, Unreal Editor closed (the wrapper refuses while it runs and never
  stops it), the idle gate passed. **The local product server must not be running** during the smoke or the match,
  or the wrapper refuses; stopping and restarting it is the user's call.

## 9. Validity and admission (fail-closed, entry 65's rules)

- **Stops (VOID, no score, no retry):** any lockstep or canonical-state divergence, illegal move, non-finite output,
  model-identity or runtime mismatch, process failure, a missing or duplicate per-ply row, a Hard move without 200
  simulations and 200 visits, or the cap.
- **Admission:** the frozen analyser admits a stage only with `outer.json` COMPLETED (inner and outer exit 0, gate
  restored, no survivors, record written by the script), the stage's ceiling in both records, the same launch commit
  in both, `pgid.txt` equal to the driver's PID, the pinned runtimes and model ids, exactly the scheduled game files,
  each replaying legally from its re-derived opening with re-derived seeds. The match admits only the committed
  smoke evidence and re-derives `timing.json` byte for byte.
- **Shutdown:** the driver sets `process.exitCode`, never calls `process.exit()`, and must pass
  `server/test_ort_shutdown.js` before launch.

## 10. Prediction on record

Mine, before any build or game, low confidence:
- **Previous Hard:** about 0.12 (0.07–0.18), consistent with entry 65.
- **New Hard:** about 0.15 (0.09–0.22).
- **Mean D:** about +0.03 (−0.02 to +0.08). **CLOSER: about a 35% chance** (revision 0).
- **Revision 1:** the D prediction is unchanged. Revision 0's 35% was not derived from a power curve. Averaging
  the recommended rule's power over my predicted range (about 0 at −0.02, 0.05 at 0, 0.50–0.67 at +0.03,
  0.84–0.96 at +0.05, about 1 at +0.08) gives **CLOSER about a 50% chance**.
- **Revision 2:** the D prediction is unchanged. Under the betting rule (power about 0.02 at 0, 0.33–0.46 at +0.03,
  0.69–0.86 at +0.05, about 1 at +0.08), averaging over my predicted range gives **CLOSER about a 40% chance**.
- **Revision 3:** unchanged. The positive-mean condition moved no planning cell by more than 0.001, so **CLOSER
  stays at about 40%**.
- **Basis:** the H-MX fit moved the network markedly toward the teacher on positions from Hard's own play (H-OP
  validation top-1 0.576 → 0.659, KL 0.707 → 0.452, entry 73) and slightly on the original H-TB positions (top-1
  0.651 → 0.660). But its head-to-head gain over the previous Hard was small (0.519, entry 78), and entry 65 found
  that our search closed little of the gap (arm P − arm N +0.070). So I expect a gain, but one near the detection
  threshold.

## 11. What each outcome would support

| Result | Reading | Supports |
|---|---|---|
| **CLOSER** | The mean paired score improved (μ_D > 0) under this protocol and opening distribution G_ex, with a false-CLOSER rate of at most 5.02% (0.050172) under §6.2's assumptions; no size is established | A statement that the H-MX update moved Hard toward its teacher in play. As context only, it could inform a future distillation proposal, which needs its own card |
| **NOT SHOWN** | No difference of the planned size was detected | Nothing. Not evidence of no change; no top-up, no re-score |
| **LOWER** (descriptive flag) | The new Hard scored less against the teacher | A note for the ledger only; the deployment decision rests on the head-to-head match |

None of them changes the deployment, opens a gate or authorizes training.

## 12. What a model-free build would contain

- **The opening list** (§5, §5.1), generated and committed with its skip counts, and the seed schedule with its
  distinctness check.
- **A Node driver** (`tests/htb_integration/hard_teacher_bench.mjs`), built from `teacher_bench.mjs`: arm P's code
  path for both versions (explicit manifests), the teacher process, the cross-engine checks, durable per-game records,
  `record.json`, `process.exitCode`.
- **The teacher process:** `htb_bench_teacher.py`'s serve loop and checks, unchanged in behaviour, behind this card's
  own gate.
- **A frozen analyser** (`hard_teacher_bench_analyse.mjs`): admission, the betting test (the rule: wealth path in
  schedule order, Ville threshold 20, **and** mean D > 0 over all 300 openings; the LOWER mirror), the mean paired gain, the t statistic and 95% t interval
  (reported only), the per-version scores and `timing`. Its sha256 is written into this card before any model loads.
- **Two wrappers** (smoke, match) on the G3 / entry 65 / H-MX pattern: one-line gate-open commit, idle gate, BOINC
  and Unreal checks, the local-product check, process-group supervisor with TERM and KILL, `outer.json`, gate restored
  on every exit, and the timing rule between stages.
- **Model-free tests:** opening generation and equivalence under all four symmetries, including move-order
  equivalence; the exclusion check against each listed set, applied to the smoke opening too; seed independence from
  the version; the betting test against `power4.py`'s reference implementation on fixed vectors, its predictable
  bets (no look-ahead), its Ville threshold and schedule-order processing, and the positive-mean condition (an
  early crossing with a final mean ≤ 0 must give NOT SHOWN); the t statistic and interval; admission failures against
  a clean control; both versions checked move for move against `protocolMove` with fake evaluators; the gate refusing
  while closed.

## 13. What this card does not authorize

- Building, loading either model, starting the teacher, generating openings or playing any game before the §2
  exception, approval of this card, and a launch review.
- Stopping or restarting the local product server.
- Any training, labelling or fit; any use of these games as training data.
- Pushing, a hosted deployment or a change to `main`.
- Rerunning, extending or re-scoring the run, or changing a setting after a result.

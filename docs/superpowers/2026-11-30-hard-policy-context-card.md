# DOES WHOLE-BOARD CONTEXT IMPROVE HARD'S MOVE POLICY? — CARD (draft, revision 0)

**Written 2026-11-30. PROPOSAL ONLY: nothing is built, generated, loaded, trained or played under this card.** The
deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running. Model loads, fixture generation,
training, games and push are held. Each stage in §9 needs its own approval.

## 0. Why this test, and the one difference it isolates

- **The gap.** The teacher (twixtbot `six-917000`, raw policy with no search) won 85.5% of its games against Hard
  (the user's figure). Our search-side fixes gave little reason to continue:
  - more simulations: the D2 trace, entry 95;
  - a one-move safety check: entries 96-97, closed (#256).
- **One verified architectural difference** (source comparison, 2026-11-03; corrections #168):
  - **twixtbot:** each cell's policy logit sees the whole board. It is a 1×1 per-cell head on 20 blocks of 5×5
    convolutions, with a convolutional receptive field of ±82.
  - **Our policy head** (`scripts/GPU/alphazero/network.py`, `PolicyHead`): a 1×1 convolution (128 → 2) with
    BatchNorm and ReLU. It gathers the 2 channels at the move's cell and applies an MLP (2 → 64 → 1). A move's
    logit therefore depends only on the encoder's features at that cell, which see **±13 cells** (one 3×3 stem and
    twelve 3×3 convolutions) **plus whatever the non-local connectivity planes (24-29) carry into that window**.
  - Our value head already pools the whole board. The policy path does not.
- **The question:** given the same frozen encoder and the same teacher labels, does a policy addition that also sees
  a spatial summary of the whole board learn to rank verified defences that depend on distant changes better than a
  matched addition that sees only the move's local features? It must do so without losing ordinary local tactics.
- **What it does not test:** playing strength (a match follows only under its own card); twixtbot's other
  differences (5×5 kernels, depth, input projections, targets, training scale); whether the teacher's own policy
  ranks these pairs correctly (the teacher is not loaded).

## 1. The two arms (both start from the deployed Hard)

- **Start:** the H-MX challenger `~/twixt-cache/htb-mix/challenger.safetensors` (sha256 `5dafde11…`, state
  `adba50fb…`). That is the MLX state exported as `627c8d774df838a8`, PARITY_PASS in entry 76. It is read-only
  (#214).
- **Frozen in both arms:** the encoder, the value head, and the shipped policy head. BatchNorm stays in evaluation
  mode with its running statistics unchanged.
- **Each arm adds a residual term to every legal move's logit:** logit′(m) = logit_shipped(m) + Δ(m). Δ's output
  layer is **zero-initialised**, so before training each arm's logits are **bitwise equal** to the challenger's.
  That is the reproduction requirement, checked in §9 stage 5. No BatchNorm is added.

| | **Arm L (local control)** | **Arm G (whole-board context)** |
|---|---|---|
| Per-move input | f(m): the 128 encoder channels at m's cell; p(m): m's (row, col) / 23 | the same f(m) and p(m) |
| Board input | none | s: a 1×1 convolution 128 → 8 with ReLU over every cell, average-pooled into a 4×4 grid of 6×6 blocks, giving 128 numbers that cover the whole board |
| Δ(m) | W₂·ReLU(W₁[f; p] + b₁) + b₂, hidden 134 | W₂·ReLU(W₁[f; p] + U·s + b₁) + b₂, hidden 64 (U·s is computed once per position) |
| Trainable parameters | 130 × 134 + 134 + 134 + 1 = 17,689 | 1,032 (conv) + 258 × 64 + 64 + 64 + 1 = 17,673 |

- **Sizes:** within 0.1% of each other. The only input G has that L lacks is s. Both have p, so absolute position is
  not a confound. Seeded first layers (`W₁`, the convolution) use fixed per-arm seeds from
  sha256("hard-policy-context/20261130/<arm>").
- **Inference cost, estimated.** These are multiply-accumulates per evaluation; the shipped trunk is about
  1.04 G (a 3×3 stem from 30 planes, plus twelve 3×3 × 128 × 128 convolutions, over 576 cells).
  - **L:** about 17.5 k per legal move. At about 400 moves that is about 7.0 M, roughly +0.7%.
  - **G:** the summary costs about 0.6 M once, then about 8.4 k per move (U·s is shared across moves). At about
    400 moves that is about 4.0 M, roughly +0.4%.
  - **Comparison:** G is cheaper per move than L because its board term is computed once. Both gather 128 channels
    per move instead of 2.
  - **Not measured.** Any match card must measure the real latency of the exported graph first. Exporting either arm
    changes the ONNX graph and needs its own export and parity stage.

## 2. Training (identical for both arms; H-MX's data stream)

- **Labels:** the cached teacher labels H-MX used, unchanged. These are the 120,000 H-OP training rows
  (`~/twixt-cache/htb-onpolicy/labels-train`) and the first 120,000 of the 239,989-row H-TB pool
  (`~/twixt-cache/htb-pilot/labels-train`), selected and ordered exactly as `htb_mix.py` selects them, with its
  S-reproduction and overlap checks.
- **Batches:** 16 + 16 rows per update in H-MX's sha256 order, both orientations of every row (64 raw evaluations).
- **Loss:** policy cross-entropy between each orientation's raw logits and the teacher's mirror-averaged target, as
  in H-MX. There is no value loss (the value head is frozen).
- **Optimiser:** Adam, learning rate 1e-4, defaults read back; gradient clip 1.0; L2 1e-4 on the added parameters
  only.
- **Updates:** **7,500** (one pass, H-MX's dose). The order is identical for both arms, with no random draw. Run on
  the CPU (MLX) with `MLX_ENABLE_TF32=0`, as for H-MX.
- **Logged:** the loss every 25 updates, the gradient norm, the trained-state digest, and a check that every frozen
  tensor is bitwise unchanged.
- **Not scored:** H-TB and H-OP validation sets. They were H-MX's one-time screens (#210).
- **Caveat:** the encoder was trained on these same rows during H-MX. The additions fit what the frozen trunk and
  shipped head left over on familiar rows. That is the same for both arms, so it does not bias the comparison, but
  imitation gains on these rows would not be held-out results.

## 3. The paired positions (feasibility first; model-free)

**Definition of a FLIP PAIR (P₁, P₂) with candidate moves a and b** (Hard to move in both):

1. **One edit apart:** P₂ differs from P₁ only by where one defender peg q stands. The record's move for q is
   x₁ in P₁ and x₂ in P₂, so the ply, the side to move and the phase plane are equal. Both records replay legally
   under the product's rules.
2. **Far:** x₁ and x₂ are at Chebyshev distance ≥ 14 from both a and b.
3. **Identical inputs near both candidates:** the 30-plane encoded input, in the network's canonical frame, is
   identical between P₁ and P₂ over the whole ±13 window around a and the whole ±13 window around b. This includes
   the connectivity planes 24-29 and every global plane. It is checked cell by cell with the product's encoder.
4. **Verified flip, under the diagnostic's definitions** (card `2026-11-25`, §5; `hdd_solver`; certificates
   re-verified by the independent JS verifier):
   - in P₁, a is a surviving reply (in A) and b loses (in L, with a certificate);
   - in P₂, b is in A and a is in L.
   - Both are judged at the source's class horizon (L2 or L3). A means "not refuted by a covered forcing sequence",
     not "proven best".

**Consequence, before any model is loaded:** by 3, any function of a move's local features gives a and b the same
logits in P₁ as in P₂. So arm L, the deployed raw policy and the shipped mirror-averaged policy all prefer the same
one of {a, b} in both positions: **they are right on exactly one side of every flip pair, never both.** Only G can
change its preference across a pair.

**The proposed construction (cheap, targeted).** The earlier generator moved random far pegs and found one usable
distant pair (#234-#243). This one aims edits at the forcing lines instead.

1. **Sources:** fresh heuristic games (the diagnostic's player, unchanged; namespace `hard-policy-context/20261130`,
   per colour). Take the first L2 and first L3 fixture per game, under the diagnostic's admission rules, excluding
   every diagnostic and one-move-loss position by key.
2. **Candidates:** in a source S, take two refuted replies a and b whose certificates contain attacker moves at
   distance ≥ 14 from both a and b, in different far regions: a ladder-like line that runs away from the threat.
   For each, the **breaker cells** are the certificate's far attacker-move cells and their knight neighbours,
   capped at 4 per reply in certificate order.
3. **Edits:** for each far defender peg q (distance ≥ 14 from a and b; at most 3 per source, in record order),
   build P₁ = S with q moved to a breaker cell of a's line and P₂ = S with q moved to a breaker cell of b's line.
   That gives at most 3 × 4 × 4 = 48 candidate pairs per source.
4. **Filters, cheapest first:** replay legality → distance → window identity (exact, from the encoder) → the four
   verdicts in 4, solved only for a and b (not a full partition). Then the independent JS re-verification of every
   certificate used.
5. **One pair per source** (the first in this order); pairs deduplicated by key.

**Fresh ordinary tactical controls**, from the same games, never paired: the first L1, L2 and L3 fixtures with a
full partition and admission (1 ≤ |A| ≤ 8). Quotas: L1 48, L2 40, L3 40 (128), split evenly by colour, with
shortfalls recorded.

**Early stop (frozen):**
- **Pilot:** at most 1 h wall on 16 CPU workers. If it yields **fewer than 8** verified flip pairs, the result is
  **STOP_INFEASIBLE**. Nothing further runs, and no model is loaded.
- **Full generation:** continue until **64** pairs (32 per Hard colour when available) or a **6 h** cap. **Fewer
  than 48** at the cap is **STOP_INFEASIBLE**, with no partial evaluation.
- **Every rejection is counted by filter step**, so a STOP says where the method failed.

## 4. #66 and the separation required before any fitting

- **#66** shelved the policy-head capacity proposal. It bars further spending "unless a new design first
  establishes, before any fitting, a defensible KL separation between the arms it compares".
- **The separation this card offers is exact and model-free.** On each flip pair, take the target as the verified
  defence within {a, b}.
  - Arm L must use one logit difference d for both positions, so its two-candidate cross-entropy is at least
    −log σ(d) − log σ(−d) ≥ 2 log 2 per pair. That is **at least log 2 ≈ 0.693 nats per position**, whatever its
    weights.
  - Arm G is not so bounded: it can approach 0.
  - The bound needs only the window identity in §3, which is checked exactly, plus the network's ±13 receptive
    field. The field is confirmed empirically at stage 5: the deployed raw logits of a and b must be bitwise equal
    across every pair.
- **Its limits:**
  - It is a separation on the **evaluation target** (verified defences on the pairs), not on the teacher's
    training labels. It shows what L cannot represent, not that G will learn it from these labels.
  - Whether it satisfies #66 is **the user's decision**. I propose that it does, because it is established before
    any fitting and cannot fail through optimisation.
  - The pairs must exist first (§3), so the separation is established at the end of feasibility, not now.

## 5. Measurements (stage 7; one load of the challenger and the two trained arms; no games)

- **Positions:** every flip-pair position (2N) and the 128 controls.
- **Models:** the deployed challenger, arm L and arm G, each evaluated:
  - **raw:** one orientation, the decision basis;
  - **shipped:** mirror-averaged, reported separately and deciding nothing.
- **Pair metrics (raw):**
  - per pair, which of a and b each model prefers in P₁ and P₂;
  - **both-correct**, **both-wrong** and **one-correct** counts;
  - **discordant pairs** (the preference changes across the pair), split into correct-direction and
    wrong-direction.
- **Structural checks:** L and the deployed raw policy must have **zero** discordant pairs, with bitwise-equal a/b
  logits across each pair. Any exception makes the run **VOID**: the receptive-field premise would be false.
- **Descriptive:** each model's rank of the verified defence among all legal moves, in each position.
- **Control metrics (raw):**
  - **hit@16:** some verified defence ranks in the top 16 (the halving candidate set);
  - **top-1 in A**;
  - the mean reciprocal rank of the best A move.

## 6. Frozen interpretation

- **DISTANT_GAIN** iff all three hold:
  1. G has **n_d ≥ 12** discordant pairs;
  2. the exact one-sided binomial P(X ≥ k | n_d, ½) ≤ **0.05**, where k is G's correct-direction discordant count;
  3. G's both-correct count is **≥ 0.20 N**.
  - **Why this test:** L's both-correct count is 0 by construction, so "G beats L" alone would be trivial. The
    sign test asks whether G's changes across pairs go the right way more often than chance, which noise could not
    do.
- **RETAINED** iff on the 128 controls the one-sided 95% bootstrap lower bound (positions resampled; 10,000
  resamples; seed 20261130) is ≥ −0.05 for **both** of:
  - G − L in hit@16;
  - G − deployed in hit@16.
  - Top-1 and the mean reciprocal rank are reported beside them.

| Result | Justifies | Does not justify |
|---|---|---|
| **STOP_INFEASIBLE** (§3) | Recording the yield and where candidates failed; no fitting | A conclusion about context; a larger search without a new card |
| **VOID** (§5 structural check fails) | Recording the defect | Any comparison |
| **DISTANT_GAIN and RETAINED** | A separate match card: G (exported, parity-checked, latency measured) against the deployed Hard, under its own approval | Deployment; a strength claim; claims about twixtbot's other differences |
| **DISTANT_GAIN, not RETAINED** | Recording; a revised recipe only under a new card | A match |
| **No DISTANT_GAIN** | Recording that this addition did not learn distant sensitivity from these labels in 7,500 updates | A claim that whole-board context does not matter (labels, capacity and optimisation are not separated); another dose or recipe without a new card |

## 7. Compute estimate

| Stage | Work | Estimate | Ceiling |
|---|---|---|---|
| 3 pilot | heuristic games, L2/L3 labels, targeted edits (16 CPU workers) | ≤ 1 h | 1 h |
| 4 generation | the same, to 64 pairs and 128 controls | ≤ 6 h | 6 h |
| 6 fit | 2 arms × 7,500 updates; frozen encoder forward on 64 boards per update plus a small backward | about 2,200 s per arm (from H-MX's 5,875 s for a whole-network fit), about 1.2 h total | TERM 14,390 / KILL 14,400 s |
| 6 timing | 200 updates per arm before the full fit | about 2 min | in the fit's ceiling |
| 7 evaluation | (2N + 128) positions × 3 models × 2 orientations | ≤ 10 min | 1,800 s |

The worst case is about 8.5 h of machine time, most of it model-free generation that stops early if infeasible.
The fit and evaluation load models; the generation does not.

## 8. Permissions needed

- **#66:** the user's decision that §4's structural separation satisfies it, and approval of this design.
- **Cached labels, read-only and unchanged:**
  - a **narrow data-reuse exception to #177** (H-TB labels and selection) and **to #205** (H-OP labels and
    selection), for this card's two fits only;
  - a **new exception, since #210's** H-MX exceptions "cover H-MX only" and may not be cited for another recipe;
  - **#206:** none needed. Its left-out 18,021 / 3,130 H-OP positions stay unused.
- **Further training:** #87 ("any further distillation work needs a new written design and the user's approval")
  and #165 ("do not ... train further ... without a new justification, design and the user's approval"). This card
  is that design; it needs the user's approval.
- **The start point:** reading the H-MX challenger file is permitted read-only (#214).
- **Fresh games:** heuristic-player games are model-free and need approval of stages 3 and 4. No benchmark game is
  read.
- **Not engaged:**
  - #47, #57, #62: no search change;
  - #232, #253, #255;
  - #52 and #195: the teacher is not loaded or played.

## 9. Stages, each separately approved

1. **This card** and the §8 decisions.
2. **Model-free build:**
   - the pair constructor and control generator, with the window-identity checker on the product's encoder;
   - the arms (fake-network tests): zero-init reproduction, frozen tensors unchanged, parameter counts, the bound
     on L by construction;
   - the fit driver reusing H-MX's selection with its checks;
   - the evaluation driver and analyser;
   - closed gates and wrappers.
3. **Feasibility pilot** (model-free, ≤ 1 h), with the early stop.
4. **Full generation** (model-free, ≤ 6 h), frozen and committed. §4's separation is then established on the
   frozen pairs.
5. **Reproduction check** (one load): both untrained arms equal the challenger's logits bitwise on every frozen
   position and on 2,048 training rows. The deployed raw a/b logits are bitwise equal across every pair.
6. **The fit:** a timing step, then both arms once each, no retry.
7. **Evaluation and analysis.**

Any match needs its own card and approval.

## 10. Prediction on record (mine, before anything is built; low confidence)

- **Feasibility:** P(≥ 48 flip pairs) about 0.35. Ladder-like refutations that reach 14 cells are uncommon in
  heuristic play, and flips need two such lines.
- **If feasible:**
  - P(DISTANT_GAIN) about 0.25: one pass of teacher labels on ordinary positions may rarely need distant
    information, and the additions start from zero;
  - P(RETAINED | DISTANT_GAIN) about 0.8.
- **Overall:** P(a match card is justified) about 0.07. The most likely outcome is STOP_INFEASIBLE, which costs at
  most about 1-7 h of model-free CPU and no model load.

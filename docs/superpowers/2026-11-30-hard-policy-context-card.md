# DOES WHOLE-BOARD CONTEXT IMPROVE HARD'S MOVE POLICY? — CARD (draft, revision 2)

**Written 2026-11-30; revision 1 the same day, after the user's review of revision 0 (`6ebe3dff…`); revision 2 the
same day, with the user's approval of the F1 tooling and one F1 pilot (revision 1 was `d163237c…`).** Only the F1
tooling and one model-free F1 pilot are approved. The six-hour generation, challenger and teacher loads, cached-label
reuse, fitting, games and push are held. The deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps
running. Each stage in §9 needs its own approval.

**Changes in revision 2** (the user's F1 approval; no threshold, rule or quota changed):

1. **F2's constructed weights differ by pair and by orientation** (§4.2). Each pair, in each orientation, gets its
   own construction; no single weight set is claimed for several pairs or for both orientations.
2. **The pre-update batch loss is a training-stream diagnostic** (§2, §4.3, §5.2, §6). It is not held-out evidence:
   the frozen encoder was trained on these same rows during H-MX. Revision 1 called it held-out; that is withdrawn.
3. **The optional teacher check is a screen on the pilot pairs** (§3.6 F3, §4.3): TEACHER_SCREEN, failing as
   STOP_TEACHER_SCREEN. It says whether the teacher shows the distant sensitivity on these few pairs; it is not
   evidence about what the cached labels contain.
4. **The F1 build decisions** that revision 1 left open are recorded in §3.2.1.

**Changes from revision 0** (the user's four points):

1. **Context isolated.** Both arms now have the same head width (64), the same trainable parameter shapes (17,673
   parameters) and the same initial weights. They differ only in a 0/1 mask that decides what fills one 128-number
   input: the whole board for G, the candidate's own cell for L (§1). Revision 0's widths (64 vs 134) also changed
   local capacity.
2. **#66 is a pre-fit check.** L's lower bound is kept, and is now checked on the actual frozen features. A
   closed-form construction shows that G's actual frozen features separate each verified pair and that G's
   architecture can reverse the two moves' ranking (§4.1-4.2). The evidence that the teacher labels carry a signal G
   can learn is stated separately (§4.3). A priced feasibility step of at most about 1.5 h comes before the 6 h
   generation request (§3.6, §7).
3. **Shipped-prior claim corrected.** Revision 0 said the shipped mirror-averaged policy must also prefer the same
   move across a pair. That is false: the hard limit holds for raw logits only (§5.1). The raw test stays the
   mechanism test, and a separate shipped-level criterion must also pass before a match card (§6).
4. **Reuse is training-only.** H-MX's training-row selection, order, overlap and E1-E3 checks are reused. Its S
   reproduction step, its M1-M6 screens and all validation scoring are left out (§2). The fresh evaluation sampling
   unit is the source game: at most one flip pair or one control per game, and at most one pair per template (§3.5).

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
    raw logit therefore depends only on the encoder's features at that cell, which see **±13 cells** (one 3×3 stem
    and twelve 3×3 convolutions) **plus whatever the non-local connectivity planes (24-29) carry into that window**.
  - Our value head already pools the whole board. The policy path does not.
- **The question:** given the same frozen encoder and the same teacher labels, does a policy addition fed a spatial
  summary of the whole board learn to rank verified defences that depend on distant changes better than an
  identical addition fed only the candidate's own features? It must do so without losing ordinary local tactics.
- **What it does not test:** playing strength (a match follows only under its own card); twixtbot's other
  differences (5×5 kernels, depth, input projections, targets, training scale).

## 1. The two arms (both start from the deployed Hard)

- **Start:** the H-MX challenger `~/twixt-cache/htb-mix/challenger.safetensors` (sha256 `5dafde11…`, state
  `adba50fb…`). That is the MLX state exported as `627c8d774df838a8`, PARITY_PASS in entry 76. It is read-only
  (#214).
- **Frozen in both arms:** the encoder, the value head and the shipped policy head. BatchNorm stays in evaluation
  mode with its running statistics unchanged.
- **Each arm adds a residual term to every legal move's raw logit:** z′(m) = z_shipped(m) + Δ(m).

**One head, two masks.** Write F(c) ∈ ℝ¹²⁸ for the frozen encoder output at cell c (what the shipped policy head
reads), f(m) = F(m), and p(m) = m's (row, col) / 23. Both arms compute, for each legal move m:

- **8-channel map:** κ(c) = ReLU(K·F(c) + k₀), with K 8 × 128 (a 1×1 convolution).
- **The 128-number input:** the board is split into a 4 × 4 grid of 6 × 6 blocks. For block j and channel i,
  s_X(m)[j, i] = the mean of κ(c)[i] over the cells c in block j that lie in the arm's mask M_X(m), or 0 if there are
  none.
- **Head:** Δ(m) = w₂ · ReLU(W₁ [f(m); p(m)] + U s_X(m) + b₁) + b₂, hidden width 64.

| | **Arm L (local control)** | **Arm G (whole-board context)** |
|---|---|---|
| Mask M_X(m) | {m}: the candidate's own cell | every cell of the board |
| What s_X(m) holds | κ(m) in the slot of m's block; zeros elsewhere. A function of f(m) and p(m) only | the 16 block means of κ: a summary of the whole board, the same for every m |
| Trainable tensors | K 8×128, k₀ 8, W₁ 64×130, U 64×128, b₁ 64, w₂ 64, b₂ 1 | the same shapes |
| Trainable parameters | 1,032 + 8,320 + 8,192 + 64 + 64 + 1 = **17,673** | **17,673** |
| Initial weights | K, k₀, W₁, U, b₁ drawn once from seed sha256("hard-policy-context/20261130/init"); **w₂ = 0, b₂ = 0** | **the same tensors, bitwise** |

- **The only difference is the mask.** Width, shapes, initial values, the local path W₁[f; p], the κ map and the
  slot layout are shared. L receives an input of the same shape built only from its own features: the κ map at its
  own cell, in its own block's slot. It has the same local capacity as G, so G's only extra is the content of s.
- **Reproduction:** w₂ = 0 and b₂ = 0 make Δ ≡ 0, so before training each arm's raw logits are **bitwise equal** to
  the challenger's (checked in §9 stage 6). No BatchNorm is added.
- **L's bound holds for every weight setting:** L's Δ(m) is a function of f(m) and p(m) only.
- **Inference cost, estimated** (multiply-accumulates per evaluation; the shipped trunk is about 1.04 G):
  - **L:** per legal move, κ at its cell (1,024), one 64 × 8 slice of U (512), W₁ (8,320) and w₂ (64), about
    9.9 k in all. At 400 legal moves that is about 3.97 M, roughly +0.38%.
  - **G:** κ at all 576 cells (0.59 M) and U·s once (8 k), then W₁ and w₂ per move (8.4 k). At 400 legal moves that
    is about 3.95 M, roughly +0.38%.
  - **Comparison:** the two are within 5% of each other between 300 and 500 legal moves. G pays for the κ map once
    over the whole board; L pays for κ and a slice of U at each candidate. Both gather 128 channels per move instead
    of 2.
  - **Not measured.** Any match card must first measure the real latency of the exported graph. Exporting either
    arm changes the ONNX graph and needs its own export and parity stage.

## 2. Training (identical for both arms; training-only reuse of H-MX's stream)

- **Labels, training rows only:** the 120,000 H-OP training rows and the first 120,000 of the 239,989-row H-TB pool.
  They are selected and ordered by H-MX's `mix_selection` (`scripts/GPU/alphazero/htb_mix.py`), unchanged.
- **Kept checks, all from `htb_mix.py`:**
  - the pinned label records and manifests, read as written;
  - `mix_selection`'s overlap and E1-E3 checks. These read the keys of all four cached sets, validation keys
    included, to refuse overlaps; no validation label is read or scored;
  - the plan check (7,500 batches, no repeated row);
  - the start check, KL(T ‖ reference_MA) ≥ 0.01 on the first 2,048 training rows. Here the reference is the
    challenger, and the check is computed fresh, not compared with a recorded value.
- **Left out:** the S reproduction step (it scores S on both old validation sets), the M1-M6 screens and any other
  scoring of the H-TB or H-OP validation sets (#210). No row is relabelled, and H-OP's left-out positions stay unused
  (#206).
- **Batches:** H-MX's 16 + 16 rows per update in its sha256 order, both orientations of every row.
- **Loss:** policy cross-entropy between each orientation's raw logits and the teacher's mirror-averaged target, as
  in H-MX. There is no value loss (the value head is frozen).
- **Optimiser:** Adam, learning rate 1e-4, defaults read back; gradient clip 1.0; L2 1e-4 on the added parameters
  only.
- **Updates:** **7,500**, exactly one pass (7,500 × 32 = 240,000 rows). The order is identical for both arms, with no
  random draw. Run on the CPU (MLX) with `MLX_ENABLE_TF32=0`.
- **Logged per update:** the batch's loss **before** the update (the pre-update batch loss, a training-stream
  diagnostic, §4.3), the gradient norm, the
  trained-state digest at the end, and a check that every frozen tensor is bitwise unchanged.
- **Evaluation-set overlap:** before the first update, the fit driver checks the frozen evaluation keys (§3) against
  the selected training keys (mirror-canonical). Overlapping evaluation items are dropped and counted before any
  fit result exists. More than 10% overlap stops the fit.
- **Caveat:** the encoder was trained on these same rows during H-MX. The additions fit what the frozen trunk and
  shipped head left over on familiar rows. That is the same for both arms, so it does not bias the comparison, but
  gains on these rows are not held-out results.

## 3. The paired positions (feasibility first; model-free)

### 3.1 Definition of a FLIP PAIR (P₁, P₂) with candidate moves a and b (Hard to move in both)

1. **One edit apart:** P₂ differs from P₁ only by where one defender peg q stands. The record's move for q is x₁ in
   P₁ and x₂ in P₂, so the ply, the side to move and the phase plane are equal. Both records replay legally under
   the product's rules.
2. **Far:** x₁ and x₂ are at Chebyshev distance ≥ 14 from both a and b.
3. **Identical inputs near both candidates:** the 30-plane encoded input is identical between P₁ and P₂ over the
   whole ±13 window around a and the whole ±13 window around b, in **each** orientation the product evaluates
   (identity and mirror). This includes the connectivity planes 24-29 and every global plane. It is checked cell by
   cell with the product's encoder. (§4.1 checks the same premise again on the actual frozen features.)
4. **Verified flip, under the diagnostic's definitions** (card `2026-11-25`, §5; `hdd_solver`; certificates
   re-verified by the independent JS verifier):
   - in P₁, a is a surviving reply (in A) and b loses (in L, with a certificate);
   - in P₂, b is in A and a is in L.
   - Both are judged at the source's class horizon (L2 or L3). A means "not refuted by a covered forcing sequence",
     not "proven best".

### 3.2 The construction (cheap, targeted)

The earlier generator moved random far pegs and found one usable distant pair (#234-#243). This one aims edits at
the forcing lines instead.

1. **Sources:** fresh heuristic games (the diagnostic's player, unchanged; per colour). The pilot uses namespace
   `hard-policy-context/20261130/pilot`, the generation `hard-policy-context/20261130/main`. Take the first L2 and
   the first L3 fixture per game under the diagnostic's admission rules, excluding every diagnostic and one-move-loss
   position by key.
2. **Candidates:** in a source S, take two refuted replies a and b whose certificates contain attacker moves at
   distance ≥ 14 from both a and b, in different far regions: a ladder-like line that runs away from the threat.
   For each, the **breaker cells** are the certificate's far attacker-move cells and their knight neighbours,
   capped at 4 per reply in certificate order.
3. **Edits:** for each far defender peg q (distance ≥ 14 from a and b; at most 3 per source, in record order), build
   P₁ = S with q moved to a breaker cell of a's line and P₂ = S with q moved to a breaker cell of b's line. That gives
   at most 3 × 4 × 4 = 48 candidate pairs per source.
4. **Filters, cheapest first:** replay legality → distance → window identity (exact, from the encoder, both
   orientations) → the four verdicts in 3.1(4), solved only for a and b (not a full partition). Then the independent
   JS re-verification of every certificate used.

#### 3.2.1 F1 build decisions (revision 2; `scripts/GPU/alphazero/hpc_pairs.py`, `tests/hdd/hpc_verify.mjs`)

- **Games:** the diagnostic's heuristic player unchanged (`hdd_generate.choose`), seeded by the first 16 hex digits of
  sha256("hard-policy-context/20261130/pilot/<colour>/game <i>"). Global game g is colour stream red, black, red, …
  (g even: red), index g // 2; the stream's colour is the defender Y whose positions are scanned.
- **Sources:** the diagnostic's per-game scan (`hdd_generate.process_game`) for L2 and L3 only: the first admitted
  fixture of each class (status OK, 1 ≤ |A| ≤ 8, ply ≤ 560), then the diagnostic's selection band, ply 21-560.
  Sources whose key is a diagnostic fixture or pair position, or a one-move-loss control or test case, are skipped.
- **The single (a, b) per source:** candidate replies are refuted replies whose certificate has an attacker cell at
  distance ≥ 14 from the reply itself, ranked by distance to the nearest A move, then cell. (a, b) is the first pair
  (i < j in that ranking) for which both lines have cells ≥ 14 from a and b, those far cells lie in **different far
  regions** (no far cell of a's line within Chebyshev 4 of one of b's: the solver's own reach of a placement on a
  threat), the breaker sets are non-empty and disjoint, and a far defender peg exists. "Certificate order" is depth
  first, replies in cell order, each cell once. Breakers are the far cells and their knight neighbours in that order,
  empty in the source. A source with no such pair is counted by the furthest test any pair passed.
- **Verdicts, cheapest first:** a's source certificate must fail in P₁ and b's in P₂ (a certificate that still holds
  proves the reply still lost); b ∈ L in P₁ and a ∈ L in P₂ (the source certificate if it still holds, otherwise the
  solver); then a ∈ A in P₁ and b ∈ A in P₂ (the solver, `hdd_solver` unchanged, node cap 200,000; a cap is a
  rejection). Neither position may give the defender an immediate win.
- **Encoders:** the cheap window filter uses the Python encoder (`TwixtState.to_tensor`, parity with the product's
  tensor verified in the diagnostic's C4), on the record and its mirror. The network's canonicalisation (a 90°
  rotation for Black to move, with channel permutations) maps ±13 windows to ±13 windows, so identity is unaffected.
- **"Verified" (the F1 count):** a pair passes every Python filter and the independent JS verifier on the product's
  rules and encoder (`server/gameLogic.js`, `server/mirror_inference.js`): replay with the pair differing at exactly
  one defender index; distance; window identity in both orientations; no defender immediate win; both L certificates
  replayed (`certOk`, the diagnostic's JS replay). The JS search also re-derives the two A verdicts, capped at 120 s
  each: a JS refutation rejects the pair; a timeout is flagged and reported, not a rejection. (The diagnostic's JS
  search needed hours for some L3 partitions; one A reply took over 5 minutes in JS against 1.8 s in Python.)
- **Deadline and counting:** games start in index order on 16 workers, none after 3,600 s; work in flight at the
  deadline is discarded. Only the completed prefix of games counts (no game beyond the first unfinished one), so a
  slow game is not dropped selectively. Pairs are then deduplicated by key and template in game order.
- **Development check, disclosed:** while testing, the constructor ran on frozen diagnostic sources (12 L3 and 8 L2).
  None produced a candidate: their refutations are short and local, and replies refuted from far away share one
  line. This informed no parameter; it is why the source-level rejection counts are split.

### 3.3 Fresh ordinary tactical controls

- **Source:** games that yield no pair. Each such game contributes at most one control.
- **Class rule:** games are taken in seed order. Each game is assigned the next class in the cycle L1, L2, L3,
  skipping classes whose quota is full, and contributes its first fixture of that class with a full partition and
  admission (1 ≤ |A| ≤ 8), if it has one.
- **Quotas:** L1 48, L2 40, L3 40 (128), split evenly by colour, with shortfalls recorded.

### 3.4 Deduplication

- Positions are deduplicated by mirror-canonical key across pairs and controls.
- No control may share a key with a pair position.

### 3.5 The evaluation sampling unit

- **The unit is the source game.** A game contributes at most one flip pair (the first verified one, L2 source before
  L3, in §3.2's order) or at most one control, never both.
- **Pairs from the same template:** a pair's template is the sha256 of the encoded ±13 windows around a and b in P₁,
  canonicalised under the four goal-preserving symmetries. That is exactly what a local arm sees of the pair. Only
  the first pair per template is kept, even across games, so no two pairs present the same local problem.
- **Consequences:**
  - The pair sign tests (§6) treat pairs as independent units.
  - The control bootstrap resamples controls, which equals resampling games.
  - Pilot pairs and controls are never evaluated: the generation uses fresh seeds.

### 3.6 The priced feasibility step (before any 6 h request)

- **F1, pilot generation:** model-free, at most 1 h wall on 16 CPU workers. Fewer than **8** verified flip pairs is
  **STOP_INFEASIBLE**. Nothing further runs, and no model is loaded.
- **F2, the #66 pre-fit check on the pilot pairs (§4.1-4.2):** one read-only load of the challenger, no training, at
  most about 10 minutes.
  - Any pair that fails L's premise makes the line **VOID**: the receptive-field premise would be false.
  - Fewer than 8 pairs passing G's construction is **STOP_NOT_SEPARABLE**.
- **F3, the teacher screen on the pilot pairs (optional, §4.3):** only if the narrow #52/#195 exception in §8 is
  granted. At most about 15 minutes. If it fails: **STOP_TEACHER_SCREEN**.
- **Then:** only after F1-F2 (and F3, if granted) pass, I would return to ask for the full generation. That stage
  continues to **64** pairs (32 per Hard colour when available) and 128 controls, or a **6 h** cap. **Fewer than
  48** pairs at the cap is **STOP_INFEASIBLE**, with no partial evaluation.
- **Every rejection is counted by filter step**, so a STOP says where the method failed.

## 4. #66: the pre-fit separation, and the separate question of the labels

**#66** bars further spending "unless a new design first establishes, before any fitting, a defensible KL separation
between the arms it compares". The separation below is on each verified pair's two-candidate target: the verified
defence within {a, b}. It is established on the actual frozen features before any fitting: on the pilot pairs at F2,
then again on every frozen pair at stage 6.

### 4.1 L's lower bound (kept), checked on the actual features

- **The check:** with the challenger loaded read-only, in each orientation:
  - F(a) and F(b) are **bitwise equal** between P₁ and P₂;
  - the deployed raw logits z(a) and z(b) are **bitwise equal** between P₁ and P₂.
- **Consequence:** L's Δ(a) and Δ(b), and so its raw logit difference d = z′(a) − z′(b), are the same in P₁ and P₂
  whatever its weights. Its two-candidate cross-entropy over the pair is −log σ(d) − log σ(−d) ≥ 2 log 2: **at least
  log 2 ≈ 0.693 nats per position**. The same holds for the deployed raw policy.
- **Failure:** any failure is VOID (§3.6). This replaces revision 0's reliance on the receptive-field argument with
  a direct check.

### 4.2 G can separate and reverse: a closed-form construction on G's actual frozen features

For each pair, in each orientation, using the frozen F of both positions (float64 construction, evaluated by the
real arm in float32). **The constructed weights differ by pair and by orientation:** every pair, in each
orientation, gets its own construction, and no single weight set is claimed to reverse several pairs or both
orientations.

1. **Distinguish.** Compute the frozen block means B_P[j, i] (the mean of F(c)[i] over block j) for P₁ and P₂. Take
   (j*, i*) = argmax |B_P₁ − B_P₂|, ties by index. Require δ = B_P₁[j*, i*] − B_P₂[j*, i*] with **|δ| ≥ 1e-3**.
   Float32 rounding of such means is about 1e-7.
2. **Construct G's weights. Everything not named is zero.**
   - **κ channel 0:** K[0, i*] = 1 and k₀[0] = t, where t = 1 − min over all cells of both positions of F(c)[i*].
     The ReLU is then linear on both positions, so s(P)[j*, 0] = B_P[j*, i*] + t.
   - **The pair indicator** σ_P = (s(P)[j*, 0] − s(P₂)[j*, 0]) / δ: equal to 1 at P₁ and 0 at P₂. It is affine in s,
     so it is realised through U's (j*, 0) column and b₁.
   - **Candidate indicators:** x_m = [f(m); p(m)]. Take e(m) = wᵀ(x_m − x_b), with w = (x_a − x_b) / ‖x_a − x_b‖², so
     e(a) = 1 and e(b) = 0; and e′(m) = 1 − e(m). x_a ≠ x_b always, since p(a) ≠ p(b).
   - **Hidden unit 1:** ReLU(e(m) + σ_P − 1). This is 1 for (a, P₁) and 0 for (b, P₁), (a, P₂) and (b, P₂).
   - **Hidden unit 2:** ReLU(e′(m) − σ_P). This is 1 for (b, P₂) and 0 for the other three.
   - **Output:** w₂ = γ on units 1 and 2, b₂ = 0, with γ = |D| + 6, where D = z(a) − z(b) is the deployed raw gap (the
     same in both positions by 4.1).
3. **Verify with the real arm.** Run arm G with these weights and the loaded challenger, in float32:
   - in P₁, z′(a) > z′(b); in P₂, z′(b) > z′(a);
   - the two-candidate cross-entropy is **≤ 0.01 nats per position** (the construction gives about 0.0025).
   - A pair **passes** if this holds in both orientations.
4. **The separation shown:** on every passing pair, L is at least 0.693 nats per position whatever its weights;
   G's architecture on the same frozen features reaches at most 0.01. That is a KL separation of at least about
   0.68 nats per position on the pair target, established before any fitting.
5. **Also reported:** whether the shared *initial* κ (the seeded K, k₀) already gives s(P₁) ≠ s(P₂) (max absolute
   difference ≥ 1e-3), as a descriptive count. The construction does not rely on it.

**Limits:**
- The construction is per pair, with 2 hidden units and 1 κ channel. It shows that G's actual features carry the
  distinction and that its architecture can use it. It does not show that one set of 64 units reverses all pairs at
  once, nor that training on the teacher's labels finds such weights. That is the labels question (§4.3) and the
  fit (§6).
- Whether 4.1-4.2 satisfy #66 is **the user's decision**. I propose that they do: the separation holds for every
  weight setting of L, is shown constructively for G on its actual frozen features, and needs no fitting.

### 4.3 Do the cached teacher labels provide a signal G can learn? (separate evidence)

The construction says G *could* represent the reversal. Whether these labels teach it is separate. Three pieces of
evidence, in order of cost:

1. **A screen on the pilot pairs (pre-fit, optional F3): does the teacher show the distant sensitivity there?**
   - **Why it screens:** the labels are the teacher's mirror-averaged policy. If the teacher does not prefer the
     verified defence on both sides of these flip pairs, imitating it is unlikely to teach G to. Passing says
     nothing about what the cached training labels contain; it only removes one reason to stop.
   - **The check:** evaluate the teacher's mirror-averaged raw policy (entry 65's configuration, no search, no
     games) on the pilot pair positions only.
   - **Rule:** the screen passes (**TEACHER_SCREEN**) iff the teacher is right on both sides of at least **⌈0.25 n⌉** of the n pilot
     pairs, and its correct-direction discordant pairs are at least its wrong-direction ones.
   - **Threshold rationale:** 0.25 is set above DISTANT_GAIN's 0.20 bar, because a student distilled from the
     teacher is unlikely to exceed it here.
   - **Permission:** this loads the teacher, which #52/#195 and #257 forbid, so it needs its own narrow exception.
     If that is declined, the 6 h generation request goes ahead with this risk stated, not checked.
2. **During the fit: the pre-update batch loss, a training-stream diagnostic.**
   - **What it is:** every training row is used once (one pass), and each batch's loss is logged before its own
     update, so the added head has not yet been trained on that batch. It is **not held-out evidence**: the frozen
     encoder was trained on these same rows during H-MX.
   - **The measure:** the paired per-batch difference L − G over the last 2,500 updates (identical batches, identical
     initial weights), with a moving-block bootstrap interval (blocks of 50 updates, 10,000 resamples, seed
     20261130).
   - **What it shows:** a positive interval shows that the labels contain signal that G extracts from the
     whole-board summary and L cannot.
   - **Limits:** it is reported, not decisive. It shows non-local signal of *some* kind (global strategy, for
     example), not the distant-defence kind. The rows are familiar to the encoder (§2 caveat).
3. **The mechanism itself:** the pair evaluation (§5-§6) shows whether what G learned is the distant-defence kind.

**Not proposed:** an exact label-side bound from "local twins" in the cached rows, meaning two rows at equal ply
with identical ±13 windows around two moves but different teacher log-odds. A ±13 window covers most of a 24 × 24
board, and the phase plane forces equal ply, so such twins should be almost absent. Spending on the count is not
worthwhile.

## 5. Measurements (stage 8; one load of the challenger and the two trained arms; no games)

### 5.1 Raw and shipped, and the corrected claim

- **Raw** (one orientation's logits; identity orientation decides, mirror orientation reported): the mechanism
  test. The hard limit of §4.1 applies here. L and the deployed policy cannot change their a/b preference across a
  pair in either raw orientation.
- **Shipped** (mirror-averaged, as `server/mirror_inference.js` computes it):
  π̄(m) = ½ [softmax(z)(m) + softmax(z^mir)(mirror(m))].
  - **Correction to revision 0:** the two softmaxes are normalised separately. A distant edit changes other moves'
    logits, and so each normaliser Z and Z^mir. Hence
    π̄(a) − π̄(b) = ½ [(e^{z_a} − e^{z_b}) / Z + (e^{z^mir_a} − e^{z^mir_b}) / Z^mir].
    Its sign can flip across a pair when the two orientations disagree about a and b, even though both raw rankings
    stay fixed.
  - **Consequence:** L and the deployed policy *can* be right on both sides of a pair under shipped priors.
  - **What follows:** the shipped comparison is a real comparison, not a structural zero. It must be won separately.
  - **Why it matters:** the root halving takes the 16 highest shipped priors as its candidates
    (`server/root_halving.js`).

### 5.2 What is measured

- **Positions:** every flip-pair position (2N) and the 128 controls.
- **Models:** the deployed challenger, arm L and arm G, each scored raw (both orientations) and shipped.
- **Pair metrics, per readout:**
  - per pair, which of a and b each model prefers in P₁ and P₂;
  - **both-correct**, **both-wrong** and **one-correct** counts;
  - **discordant pairs** (the preference changes across the pair), split into correct-direction and
    wrong-direction;
  - the verified defence's rank among all legal moves in each position, and whether it is in the top 16 on both
    sides.
- **Structural checks (raw only):** L and the deployed policy must have **zero** discordant pairs in both raw
  orientations, with bitwise-equal a/b logits across each pair. Any exception makes the run **VOID**. Shipped
  discordance for L and the deployed policy is allowed and reported.
- **Control metrics, raw and shipped:**
  - **hit@16:** some verified defence ranks in the top 16;
  - **top-1 in A**;
  - the mean reciprocal rank of the best A move.
- **Training stream:** the pre-update batch-loss comparison of §4.3(2), labelled a training-stream diagnostic.

## 6. Frozen interpretation

- **DISTANT_GAIN (the mechanism, raw identity orientation)** iff all three hold:
  1. G has **n_d ≥ 12** discordant pairs;
  2. the exact one-sided binomial P(X ≥ k | n_d, ½) ≤ **0.05**, where k is G's correct-direction discordant count;
  3. G's both-correct count is **≥ 0.20 N**.
  - L's raw both-correct count is 0 by construction, so "G beats L" alone would be trivial. The sign test asks
    whether G's changes across pairs go the right way more often than chance.
- **SHIPPED_GAIN (what must survive mirror averaging)** iff, under shipped priors on the flip pairs, for **each**
  comparator X ∈ {L, deployed}:
  - let n₁₀ be the pairs where G is both-correct and X is not, and n₀₁ the reverse;
  - the exact one-sided binomial P(Y ≥ n₁₀ | n₁₀ + n₀₁, ½) ≤ **0.05**;
  - and **n₁₀ − n₀₁ ≥ 0.10 N**.
  - This is a paired McNemar comparison. It is needed because L and the deployed policy are no longer structurally
    zero under shipped priors (§5.1).
- **RETAINED** iff, on the 128 controls, the one-sided 95% bootstrap lower bound (controls resampled, i.e. games;
  10,000 resamples; seed 20261130) is ≥ **−0.05** for all four of:
  - G − L in raw hit@16;
  - G − deployed in raw hit@16;
  - G − L in shipped hit@16;
  - G − deployed in shipped hit@16.
  - Top-1 and the mean reciprocal rank are reported beside them.

| Result | Justifies | Does not justify |
|---|---|---|
| **STOP_INFEASIBLE** (§3.6) | Recording the yield and where candidates failed; no fitting | A conclusion about context; a larger search without a new card |
| **STOP_NOT_SEPARABLE** (§3.6 F2) | Recording that G's frozen features did not separate the pairs | A fit; a different summary without a new card |
| **STOP_TEACHER_SCREEN** (§3.6 F3) | Recording that the teacher does not show the sensitivity on these pilot pairs; no generation | Imitation of these labels for this purpose |
| **VOID** (§4.1 or §5.2 structural check fails) | Recording the defect | Any comparison |
| **DISTANT_GAIN, SHIPPED_GAIN and RETAINED** | A separate match card: G (exported, parity-checked, latency measured) against the deployed Hard, under its own approval | Deployment; a strength claim; claims about twixtbot's other differences |
| **DISTANT_GAIN and RETAINED, not SHIPPED_GAIN** | Recording that the mechanism exists in raw logits but does not survive the shipped averaging | A match; a change to the shipped readout without its own card |
| **DISTANT_GAIN, not RETAINED** | Recording; a revised recipe only under a new card | A match |
| **No DISTANT_GAIN** | Recording that this addition did not learn distant sensitivity from these labels in 7,500 updates; the training-stream diagnostic is reported beside it | A claim that whole-board context does not matter; another dose or recipe without a new card |

## 7. Compute estimate

| Stage | Work | Estimate | Ceiling |
|---|---|---|---|
| F1 pilot | heuristic games, L2/L3 labels, targeted edits (16 CPU workers) | ≤ 1 h | 1 h |
| F2 #66 check | one read-only challenger load; 2 positions × 2 orientations per pilot pair; constructions | ≤ 10 min | 1,800 s |
| F3 teacher screen (optional) | teacher raw policy, mirror-averaged, on the pilot pair positions | ≤ 15 min | 1,800 s |
| **Feasibility step total** | | **about 1.5 h** (1.25 h without F3) | |
| 5 generation | the same as F1 to 64 pairs and 128 controls, fresh seeds | ≤ 6 h | 6 h |
| 6 reproduction + #66 on frozen pairs | one load; bitwise reproduction on every frozen position and 2,048 training rows; 4.1-4.2 on every pair | ≤ 15 min | 1,800 s |
| 7 fit | 2 identical-size arms × 7,500 updates; frozen encoder forward on 64 boards per update plus a small backward | about 2,200 s per arm (from H-MX's 5,875 s for a whole-network fit), about 1.2 h total | TERM 14,390 / KILL 14,400 s |
| 7 timing | 200 updates per arm before the full fit | about 2 min | in the fit's ceiling |
| 8 evaluation | (2N + 128) positions × 3 models × 2 orientations | ≤ 10 min | 1,800 s |

- **Worst case:** about 9 h of machine time.
- **Asked for up front:** only the ~1.5 h feasibility step is requested at first; the 6 h generation comes after it.
- **Model loads:** F2, stage 6 and stage 8 load the challenger (stages 7 and 8 also use the trained arms), and F3
  loads the teacher. F1 and stage 5 load nothing.

## 8. Permissions needed

- **#66:** the user's decision that §4.1-4.2 satisfy it, and approval of this design. The check itself runs at F2
  and again at stage 6.
- **Cached labels, training-only, read-only and unchanged:**
  - a **narrow data-reuse exception to #177** (H-TB labels and selection) and **to #205** (H-OP labels and
    selection), for this card's two fits only;
  - it covers §2's kept checks and training, nothing else: no validation scoring, no S reproduction, no screens;
  - a **new exception, since #210's** H-MX exceptions "cover H-MX only";
  - **#206:** none needed. Its left-out positions stay unused.
- **Further training:** #87 and #165. This card is the new written design; it needs the user's approval.
- **The start point:** the H-MX challenger file, read-only (#214).
- **Fresh games:** heuristic-player games are model-free and need approval of F1 and stage 5. No benchmark game is
  read.
- **Optional F3:** a **narrow #52/#195 exception** to load the teacher (entry 65's configuration) for raw
  mirror-averaged policy evaluation on the pilot pair positions only. No games, no search, no labels written.
- **Not engaged:**
  - #47, #57, #62: no search change;
  - #232, #253, #255.

## 9. Stages, each separately approved

1. **This card** and the §8 decisions.
2. **Model-free build:**
   - the pair constructor and control generator, with the window-identity checker on the product's encoder (both
     orientations) and the game, template and key deduplication;
   - the arms (fake-network tests): one module with the mask as the only arm parameter; equal shapes and initial
     tensors; zero-init reproduction; frozen tensors unchanged; L's Δ invariant to every cell outside m;
   - the §4.1-4.2 checker and constructor (tested on synthetic features, including a pair it must reject);
   - the fit driver reusing `mix_selection` with the §2 omissions enforced (no validation scoring path reachable);
   - the evaluation driver and analyser;
   - closed gates and wrappers.
3. **F1 pilot** (model-free, ≤ 1 h), with the early stop.
4. **F2** (one read-only challenger load) and, if its exception is granted, **F3** (one teacher load). Then return
   for the generation decision.
5. **Full generation** (model-free, ≤ 6 h), frozen and committed.
6. **Reproduction and #66 on the frozen pairs** (one load):
   - both untrained arms equal the challenger's raw logits bitwise on every frozen position and on 2,048 training
     rows;
   - 4.1 on every pair: any failure is VOID;
   - 4.2 on every pair: failing pairs are excluded before fitting and counted. Fewer than 48 remaining is
     STOP_NOT_SEPARABLE.
7. **The fit:** a timing step, then both arms once each, no retry.
8. **Evaluation and analysis.**

Any match needs its own card and approval.

## 10. Prediction on record (mine, before anything is built; low confidence)

- **Feasibility:**
  - P(F1 ≥ 8 pairs) about 0.45;
  - P(≥ 48 at 6 h | F1 passes) about 0.75;
  - P(feasible) about 0.35.
- **F2:**
  - P(4.1 holds) about 0.97;
  - P(4.2 separates | pairs exist) about 0.95. The edit changes frozen features near x₁ and x₂, so block means
    almost always differ.
- **F3, if run:** P(the teacher screen passes) about 0.5.
- **If feasible:**
  - P(DISTANT_GAIN) about 0.25;
  - P(SHIPPED_GAIN | DISTANT_GAIN) about 0.6, since the mirror orientation must agree often enough for the average
    to keep G's order;
  - P(RETAINED | both) about 0.8.
- **Overall:** P(a match card is justified) about 0.04.
- **Most likely outcome:** STOP_INFEASIBLE at F1, costing at most 1 h of model-free CPU and no model load.

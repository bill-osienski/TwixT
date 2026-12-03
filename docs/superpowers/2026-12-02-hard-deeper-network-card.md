# Experiment card: a controlled deeper-network challenger for Hard (draft, revision 0)

**Status:** proposal only, returned for review. Nothing built, generated, labelled, loaded, trained, exported or
played. No gate exists. The deployed Hard (`627c8d774df838a8`) keeps running. Not pushed.

**Planning files** (model-free; no model, game or evidence file read), in
`docs/superpowers/evidence/hard-deeper-network-plan/`:
- `power_deep.py` → `power_deep_output.txt`;
- `price_deep.py` → `price_deep_output.txt`.

## 1. Question, hypothesis and mechanism

**Question.** With the training data, targets, update count and search logic held fixed, does a twelve-block
network continued from deployed Hard play materially stronger, at comparable move time, than the same training
applied to the six-block network, and than deployed Hard itself?

**Arms.**

| Arm | Network | Start | Training | Search at test |
|---|---|---|---|---|
| **H** | deployed Hard, 6 × 128 | — (ONNX `627c8d774df838a8`, as served) | none | `protocolMove`, 200 simulations |
| **C6** (matched control) | 6 × 128 | deployed Hard's MLX state (`5dafde11…`, state `adba50fb…`) | §5 | `protocolMove`, 200 simulations |
| **C12** (challenger) | 12 × 128 | the same state, plus six new blocks that are exactly the identity (§5.2) | §5, identical | `protocolMove`, budget **B** from §7.3 (time-matched) |

**Hypothesis.** Depth, not the extra training, limits how much of the teacher's play the student can absorb. With
identical data and updates, C12 learns more of it than C6, and that shows up as strength at equal move time.

**Why it is plausible (and what it does not rest on).**
- The teacher is **20 residual blocks × 48 filters with 5×5 kernels** (source comparison, 2026-11-03). Its features
  pass through about 40 convolutions; ours pass through 13 (a 3×3 stem plus six blocks of two). Distilling a deep
  teacher into a shallow student is a known capacity limit. Deployed Hard's imitation of the teacher is still
  partial: H-MX's one-time screen recorded top-1 0.659 and KL 0.452 on the previous Hard's self-play positions (entry 73; a recorded
  screen, not a fresh estimate, #214).
- Depth adds nonlinear composition: one more block lets the trunk combine two patterns it already sees. Twelve blocks
  also widen the shared features' view from ±13 to ±25 cells, but this card **does not** rest on whole-board context:
  the context-sensitivity probe was SMALL (#265) and permits no architecture card on its evidence. The
  receptive-field change is a side effect, not the rationale.
- No depth change has ever been tried in this lineage. The policy-head capacity question is unresolved, not answered
  (#66). That was a head-only, frozen-encoder question; this one changes the trunk and is judged by play.
- **Against it:** better imitation has not always meant strength. H-OP improved imitation on Hard's positions and did
  not play stronger (#209). Agreement is not strength (#53). At comparable move time C12 gets only about 104–118
  simulations to the others' 200 (§10.1). Search budget matters a lot in this lineage: search distillation's Stage A (post-closure
  work, 2026-10) scored a mean pair of 0.769 for 1,600 against 400 simulations. That was an older network and plain search, so the figure is
  context, not a transferable size. Depth has to win back roughly halved search.

## 2. Ledger items this card touches, and the permissions it needs

Each permission covers **this card only**: its model-free build, and each run once with its own approval (§13).

1. **#53 (twixtbot as a training source) and #87 (distillation).** The H-OP and H-MX exceptions are spent (#199,
   #210). **Needed:** new narrow #53/#87 exceptions for this card's labelling and fits.
2. **Generation with the deployed Hard's MLX state** (`5dafde11…`), read-only. Nothing there is edited, moved or
   re-saved (#214, #217). The run uses the GPU research path for inference only, with `MLX_ENABLE_TF32=0` (#81).
   Training stays on the CPU because GPU training is unqualified (#82). **Needed:** approval of a 40-game generation
   smoke, then the generation run under a 40 h ceiling (H-OP's precedent, entry 67).
3. **Teacher labelling** with the pinned twixtbot-ui network on the CPU, in H-OP's configuration (mirror-averaged,
   lockstep), of 132,000 rows, once. The teacher plays no game, so **#52 is not needed.**
4. **H-TB rows** (#177, #210). **Needed:** a data-reuse exception to read the **119,989 H-TB training rows H-MX did not
   use** as written. Their manifest is `ec28e768…`, net of E1–E3. The deployed lineage saw them once, in the first
   H-TB fit. No H-TB or H-OP validation row is read or scored (#178, #210, #214).
5. **Exclusions clarification** (#195, #232, #275). Earlier openings are re-derived from their committed generators
   **as exclusion keys only**: evaluation, training, entry 65's, both Hard-vs-teacher benchmarks', and every H-OP,
   H-MX and same-position generation, smoke and match set. No evidence file and no outcome is read. The same-position
   study's 480 boards are used only as training-exclusion keys (board identity only, no other field).
6. **A twelve-block network in research code.** New modules import H-OP and H-MX code read-only (#200, #211). No
   product file changes: `HARD_MODEL_ID`, `server/` and the deployed models stay as they are.
7. **Export and parity** of C6 and C12, under H-MX's procedure (onnxruntime-node 1.23.2; `node_modules` APFS-cloned
   into the launch tree, #215).
8. **Timing calibration** (§7.3): read-only loads of H, C6 and C12 in a separate Node process. No game is played.
9. **Match smoke** (unscored), **M1**, then **M2 only if M1 passes**, then the analysis.

**Not requested:** any product change, deployment or push. The later twixtbot benchmark of a successful candidate is
not requested either (§11); it would need its own card and a new #52/#195 exception.

## 3. Identities (fixed before any work)

| Role | Identity |
|---|---|
| Deployed Hard, MLX (warm start for both arms) | `~/twixt-cache/htb-mix/challenger.safetensors`, sha256 `5dafde11…`, state `adba50fb…` |
| Deployed Hard, product (arm H) | ONNX pair `627c8d774df838a8` in `models/`, through `protocolMove` at 200 simulations |
| Teacher (labels only) | the pinned twixtbot-ui network and CPU configuration of H-OP §6 |
| Research runtime | `.venv`: Python 3.14.10, MLX 0.30.3, NumPy 2.4.1, `MLX_ENABLE_TF32=0`; fits on the CPU |
| Product runtime | Node as pinned for H-MX, onnxruntime-node 1.23.2 |
| Namespace | `hard-deeper/20261202/…` (generation, fit order, init, timing, match) |

## 4. Data: one fresh on-policy round, mixed with retention rows (held fixed for both arms)

- **Fresh on-policy rows.** Deployed Hard's MLX state plays self-play games under H-OP's generation procedure, its
  code imported read-only. Openings are fresh 4-ply openings by H-OP's rule (`hard-deeper/20261202/gen opening <i>`),
  skipping §2.5's sets. Games split 9:1 into training and validation (game i is validation iff i mod 10 = 9).
  Generation stops once both pools reach 138,000 / 13,800 usable positions, at 6,500 games, or at the ceiling. The
  stage selects exactly 120,000 / 12,000 rows by H-OP's rule and labels each with the teacher (§2.3).
- **Retention rows.** The 119,989 H-TB rows H-MX did not use, ordered by sha256(`"hard-deeper/20261202/fit|tb|<key>"`).
  The first 119,984 are used (7,499 × 16).
- **Overlap checks, at launch:** no shared key, direct or mirrored, between any training row and the fresh validation
  rows, E1–E3, or the same-position boards. A non-zero overlap STOPs the stage.
- **Why fresh data:** "continued from deployed Hard" should give both arms something Hard has not fit. The cheaper
  option was reusing H-OP's rows, which Hard already fit once in H-MX. It would save about 24 h but make a gain over H
  less plausible. Not recommended.

## 5. Fit: H-MX's recipe, two passes, both arms identical

### 5.1 Recipe (identical for C6 and C12)

| | Value |
|---|---|
| Batch | 16 fresh + 16 H-TB rows × 2 orientations |
| Order | pass 1 by sha256(`"hard-deeper/20261202/fit/1|…|<key>"`); pass 2 by `…/fit/2|…`; the same for both arms |
| Updates | **14,998** (2 passes × 7,499) |
| Loss | masked CE on both orientations + 1.0 × value MSE + 1e-4 × L2, mean over the batch (H-OP/H-MX) |
| Optimizer | Adam lr 1e-4, a fresh state for each arm; gradient clip 1.0 |
| Device and BatchNorm | MLX CPU, evaluation mode throughout, running statistics frozen (as in H-MX) |

The dose is two passes, as H-OP's fit used. Six of C12's blocks start at zero contribution, so one pass would give
them less room to learn.

### 5.2 C12's initialization: exactly deployed Hard's outputs

- **Placement.** Blocks 0–5 are deployed Hard's, byte for byte. Six new blocks 6–11 are **appended** after them,
  before the heads. Appending keeps every existing parameter name, so the original prefix is checkable bitwise and
  the exporter's block loop is unchanged.
- **A new block** computes y = ReLU(x + BN2(conv2(h))), with h = ReLU(BN1(conv1(x))) (`network.py` `ResBlock`). In
  evaluation mode, BN2(z) = γ2 ⊙ (z − μ2)/√(σ2² + ε) + β2.
  - **γ2 = β2 = 0**, so BN2's output is exactly zero (0 × a finite value is ±0).
  - The block's input x comes out of a ReLU, so x ≥ 0, and therefore y = ReLU(x + 0) = x **exactly**.
  - Every new block is the identity, so C12's logits and value equal deployed Hard's **bitwise**.
- **conv1 and conv2:** MLX's default initialization, seeded from sha256(`"hard-deeper/20261202/init|<block>"`).
  **BN1 γ1 = 1, β1 = 0.**
- **Running statistics:** μ1, σ1, μ2 and σ2 of each new block are computed **once, before update 1**. They are the
  float64 means and variances of conv1's and conv2's outputs over the first 64 batches of pass 1 (training rows only).
  They are then frozen like every other statistic. BatchNorm is evaluation-mode in this recipe, so without this step
  a new block's normalization would be arbitrary once γ2 moves.
- **Check F0 (before update 1).** On all 12,000 fresh validation rows, both orientations, C12's policy logits and value
  must equal C6's **bitwise**. Otherwise the stage is VOID: a build defect, with no retry.

### 5.3 How the added blocks learn from an identity start

- **At update 1, only γ2 and β2 of the new blocks get a gradient.**
  - With incoming gradient g at y, and only cells where x > 0 passing the outer ReLU:
    ∂L/∂β2 = Σ g ⊙ 1[x > 0] and ∂L/∂γ2 = Σ g ⊙ 1[x > 0] ⊙ ẑ2, where ẑ2 is conv2's normalized output.
    Both are non-zero for a generic batch.
  - Every gradient further inside the block (conv2, BN1, conv1) is multiplied by γ2 = 0, so it is exactly zero.
  - The block has no output yet, so the original six blocks and the heads receive the same gradient as C6's do.
  - The two arms are therefore identical except through γ2 and β2 at update 1.
- **Adam takes the branch out of zero quickly.** Adam's step is about lr in size whatever the gradient's scale, so
  update 1 moves each γ2 and β2 entry by about 1e-4.
  - From then on, conv2, BN1 and conv1 receive gradients proportional to γ2.
  - Adam again rescales these to steps of about lr, once their magnitude clears its ε (1e-8).
  - The branch therefore opens within the first hundreds of updates, not thousands. L2 (1e-4) pulls toward zero only
    weakly.
- **Recorded, not assumed.** At every logged update (every 25, as in H-MX) the fit records each new block's mean |γ2|, mean |β2|
  and its branch norm on a fixed probe batch. Screen F1 (§6) requires every new block to have moved.
- **What the start does not do:** it does not copy layers (Net2Net-style). Copying would duplicate existing features;
  starting at zero lets the new blocks learn whatever residual the data rewards.

## 6. Fit screens (once, on the 12,000 fresh validation rows; a stop before any export)

- **F0** (§5.2), before training: bitwise identity, otherwise **VOID**.
- **F1:** every new block's mean |γ2| > 0, and C12's outputs differ from C6's. Otherwise **STOP** (the depth did
  nothing).
- **F2, a gross-regression screen:** KL(T ‖ C12) ≤ 1.05 × KL(T ‖ C6), **and** value MSE(C12) ≤ 1.15 × MSE(C6).
  Otherwise **STOP**.
- **Descriptive only:** top-1 for S (the start), C6 and C12; KL and MSE against S; the |γ2| trajectories. No
  threshold beyond F0–F2 is applied. A lower KL is **not** a strength claim.

## 7. Export, parity and comparable move time

### 7.1 Export and parity

C6 and C12 are exported once each with H-MX's procedure. `export_onnx` takes the block count, so the twelve-block
export runs through the same path. Parity checks:
- Python ORT parity, S2–S4;
- the V3 prior check in Node at onnxruntime-node 1.23.2;
- the two-conv canary first (#186, #187).

A parity failure is VOID for that network.

### 7.2 Inference price (planning, §10.1)

- **Size:** 12 blocks have 1.98× the network's multiply-accumulates (2,059 M against 1,039 M per position) and about
  3.6 M parameters (about 14.4 MB) against 1.9 M (7.5 MB).
- **Move time at 200 simulations:** about 1.17–1.33 s against 0.69 s (the committed repricing). The range comes
  from the network's share of move time, 0.71–0.95, which has not been measured on the Node path.
- **Time-matched budget:** about **104–118 simulations**.

### 7.3 Timing calibration (sets B before any game)

- **Positions:** 64, one per fresh validation game, at a ply drawn by hash from 0–80. These are boards Hard played.
  They are not training rows, and no game is played.
- **What is timed:** H and C6 at 200 simulations; C12 at each budget of the ladder 200, 184, 168, 152, 136, 128, 120,
  112, 104, 96, 88, 80. Every search runs through `protocolMove` in one Node process, two repetitions each, in a fixed
  interleaved order.
- **B** = the largest ladder budget at which C12's mean move time is ≤ H's mean move time at 200 (the median of the
  two repetitions).
  - If no budget ≥ 80 qualifies: **STOP_TOO_SLOW**, and no match is played.
  - `protocolMove` takes `policy.nSims`, so no product file is edited. The build tests root halving at every ladder
    budget with fake inference (16 candidates, rounds and visits recorded).

## 8. The strength test: fresh colour-reversed matches at comparable move time

- **Openings:** 400 fresh 4-ply openings (`hard-deeper/20261202/match opening <i>`) by H-OP's rule. An opening is
  skipped if it matches, directly or reflected:
  - any opening set in §2.5;
  - any generation opening of this card.
- **Pairs:** pair p plays opening p twice: game 0 with C12 as Red, game 1 with C12 as Black. Seeds are
  sha256(`"hard-deeper/20261202/match/<M>/pair <p>/game <g>/ply <k>"`), shared by both players.
- **M1: C12 at B against C6 at 200.** This is the depth question at matched training.
- **M2: C12 at B against H at 200.** This is the product question. It uses the same openings and the same seed rule,
  and it is **played only if M1 passes.**
- **Rule for each match** (H-MX §9, unchanged):
  - **Exact one-sided sign test over decisive pairs at α = 0.05:** W pair wins, L pair losses, m = W + L. The test
    rejects iff P(Binomial(m, ½) ≥ W) ≤ 0.05.
  - **Mean guard:** the mean pair score must be > 0.50.
  - **PASS** iff the test rejects and the guard holds; otherwise **NON_PASS**.
- **What shows that the deeper model beats both: DEEPER_BETTER iff M1 PASS and M2 PASS.**
  - This is an intersection–union test, so P(false DEEPER_BETTER) ≤ 0.05 without correction. Its assumptions are
    H-MX §9's (a)–(d): independent pairs, a fixed design, no top-up, and openings drawn by the frozen rule.
  - Playing M2 only after M1 passes does not raise that bound.
- **Readouts:**

  | Result | Reading |
  |---|---|
  | M1 NON_PASS | **NOT SHOWN:** depth is not shown better than the matched training. M2 is not played. |
  | M1 PASS, M2 NON_PASS | **BEATS CONTROL ONLY:** better than the same training on six blocks, but not shown better than deployed Hard. |
  | Both PASS | **DEEPER_BETTER** |

- **Guards** (H-MX's; any failure is INVALID and unscored):
  - one row per played ply;
  - C12 searches exactly B simulations and the opponent exactly 200, on every move;
  - **comparable time:** C12's total search seconds ÷ the opponent's must lie in [0.90, 1.10];
  - model sha256s and runtime versions are checked before load and recorded;
  - the run is bound to its launch commit and process group, and the gate is restored.
- **Reported, descriptive:** W, L and m with the 95% Clopper–Pearson interval for W/m; the mean pair score with its
  Hoeffding interval; results by colour, draws, game lengths and the time ratio.
- **Smoke:** 2 pairs against each opponent (8 games). It is used for timing only, replay-validated, never read or
  scored.
- **Caps:** each match has an **18 h** ceiling (TERM 64,790 s / KILL 64,800 s; H-MX's precedent). LAUNCH_OK iff 1.5 ×
  the smoke's projection ≤ 64,800 s. A cap stop is VOID: no retry and no partial score.

## 9. The smallest gain worth pursuing, and power

**Target: +100 Elo-equivalent against each opponent**, that is q = P(C12 wins a decisive pair) = **0.760**.
- Under H-MX's planning model (re-derived from its stated calibration: μ 727, s 585) the mean pair score is about
  0.533. The Elo figure is that model's translation, not a measurement (#210).
- **Why +100 and not H-MX's +70:**
  - H-MX's bar was for a same-architecture swap.
  - C12 doubles the network's compute per evaluation, and adopting it would mean a new architecture in the product:
    export, golden stages and latency.
  - A gain that small would also need many such rounds to matter against the twixtbot gap.
  - The planning model does not fit the teacher matchup (it gives Black 0.002 against entry 65's 0.045), so the card
    offers no Elo size for the gap.

**Power** (`power_deep_output.txt`; exact binomial sums; q from the model; decisive rate d held at 0.08 / 0.114 /
0.16, where 0.114 is H-MX's planning input):

| Target | Pairs per match | One match | Both (product) |
|---|---|---|---|
| +100 | 300 | 0.79 / 0.91 / 0.98 | 0.62 / 0.83 / 0.95 |
| **+100** | **400** | **0.89 / 0.97 / 0.995** | **0.80 / 0.94 / 0.99** |
| +70 | 400 | 0.65 / 0.80 / 0.91 | 0.43 / 0.64 / 0.83 |
| +70 | 600 | 0.82 / 0.93 / 0.98 | 0.67 / 0.86 / 0.96 |

- **The card uses 400 pairs per match.**
- At D = 0, false PASS per match is 0.036–0.039 at 400 pairs.
- d at B simulations is unmeasured. A lower decisive rate costs power, as the table shows.

## 10. Price, and the recommendation

### 10.1 Training and inference (`price_deep_output.txt`)

| Stage | Planning time | Paces it rests on |
|---|---|---|
| Generation smoke (40 games) | ~9 min | H-OP smoke, entry 66 |
| Generation | **22.4 h** (25.3 h at entry 67's ×1.13 overrun); ceiling 40 h | H-OP generation, entry 67: 80,669 s, 5,197 games |
| Labelling (132,000 rows) | 1.15 h | entry 68 |
| Fits | C6 **3.3 h**, C12 **6.3 h** (0.78 / 1.51 s per update, 14,998 updates each); ceiling 16 h | H-MX replay, entry 74 (5,875 s / 7,500); C12 scaled by multiply-accumulates |
| Export and parity (two networks) | ~0.25 h | H-MX |
| Timing calibration | ~0.4 h | 0.69 s per ply at 200 simulations (committed repricing) |
| Match smoke | ~5 min | — |
| M1 (400 pairs, 800 games) | **8.2–8.5 h**; ceiling 18 h | H-MX match 36.98 s per game, H-OP 38.3 s |
| M2 (only if M1 passes) | **8.2–8.5 h**; ceiling 18 h | the same |

| Outcome | Total machine time |
|---|---|
| Stopped at the fit screen | **~33 h** |
| M1 NON_PASS (M2 not played) | **42–47 h** |
| Both matches played | **51–55 h** |

- **Product inference** if C12 were adopted at B: about the same move time as today. At 200 simulations it would be
  about 1.7–1.9× slower per move.
- **Memory:** about 2× the model file and activations.

### 10.2 Recommendation

**The test can resolve the target within a realistic budget, so this card does not recommend stopping on cost.**
- Each match resolves +100 with 0.89–0.995 power in 8.2–8.5 h, well inside the 18 h ceiling H-MX used.
- The longest stage, generation, sits inside the 40 h ceiling H-OP used.
- A +70 target would need about 600 pairs per match. That is still affordable, but +70 is below what a 2×-compute
  architecture should have to show.

**The main risk is not cost but a low prior** (§12). C12 must overcome roughly halved search with one round of data.
The user should weigh about 42–55 h of machine time against that. Cheap stops come first: the fit screen at about
33 h, STOP_TOO_SLOW, then M1 before M2.

## 11. What a result would show, and what it would leave open

- **DEEPER_BETTER shows:**
  - At comparable move time, on fresh colour-reversed openings under the protocol, the twelve-block network trained
    on this data wins more decisive pairs than the same training on six blocks. That isolates depth, at this dose and
    on this data.
  - It also wins more than deployed Hard, which is the product-relevant comparison.
  - Under the planning model, a PASS at 400 pairs makes a gain near +100 plausible. The rule itself does not estimate
    the gain's size.
- **It leaves open:**
  - **The twixtbot gap.** Whether C12 narrows it needs the later, separately approved benchmark: a new card, fresh
    openings and a new #52/#195 exception. The spent benchmarks (#232) are not reused.
  - **Why depth helped:** composition or capacity versus the wider view (C12 confounds them), and whether it would
    keep helping at 20 blocks, more data or another width.
  - **Training:** whether more rounds, more data or a different target would compound the gain, or whether C6 would
    catch up with more data.
  - **Search:** how C12 compares at equal simulations (not tested; it would hand C12 about 1.9× the compute), and
    whether a different budget split would do better.
- **NOT SHOWN does not show** that depth cannot help. It says the gain was not shown at this dose, data and matched
  time.
- **BEATS CONTROL ONLY** says depth beat the matched training but the whole update was not shown better than Hard.
  That would argue for more data or rounds before another match, under a new card.

## 12. Prediction on record (before any build; low confidence)

| Quantity | Prediction |
|---|---|
| F2 holds | ~85% |
| C12's validation KL below C6's | ~65% (by ≥ 3%: ~35%) |
| B | ~110 simulations (104–118) |
| M1 PASS | ~12% |
| M2 PASS, given M1 PASS | ~70% |
| **DEEPER_BETTER** | **~8%** |
| Mean pair score in M1 | 0.48–0.52 |

## 13. Steps; each needs the user's approval

1. Review of this card. Then the permissions of §2: the #53/#87 exceptions, the H-TB reuse, the exclusions
   clarification and the generation on the deployed MLX state.
2. **Model-free build:**
   - generation, labelling and fit modules that import H-OP and H-MX code read-only;
   - C12 construction with F0 tested on fixtures;
   - the timing and match drivers, with root halving tested at every ladder budget;
   - the analyser, the gates (all closed), the wrappers and the tests, all with fake evaluators.
3. Generation smoke (40 games, timing and yield).
4. Generation run (ceiling 40 h).
5. Labelling run.
6. Fit stage: C6, then C12, in separate processes; F0–F2; ceiling 16 h.
7. Export and parity.
8. Timing calibration, which sets B or STOP_TOO_SLOW.
9. Match smoke.
10. M1.
11. M2, only on M1 PASS.
12. Analysis, and the ledger entries for each judged stage.

The standing rules apply to every run:
- a clean launch tree with `node_modules` APFS-cloned for Node stages;
- a one-line gate commit;
- the idle gate, with BOINC quit and Unreal closed;
- no automatic retry, and a VOID that is never scored;
- fast-forward only as its own step after a verified closing commit.

## 14. Constraints preserved; what this card does not authorize

- **Closed lines stay closed:**
  - the same-position study (#275), the move-substitution line (#276, #277), the context probe (#265) and the
    policy-head capacity proposal (#66);
  - the spent benchmarks (#195, #232), H-OP (#209) and H-MX (#219).
  
  No evidence of theirs is re-analysed. Recorded paces and H-MX's planning model are used only as cited.
- **Untouched:** the deployed Hard and its files (`5dafde11…`, `627c8d774df838a8`), `HARD_MODEL_ID`, `server/`, and
  the H-OP, H-TB and H-MX files.
- **Not authorized:** any build, load, generation, labelling, training, export or game; any change to the arms, the
  data, the dose, the screens, the ladder, B's rule, the openings, the pair count, the rule or the caps after a
  result; any top-up; an equal-simulation rematch to rescue a NOT SHOWN; any deployment or push.

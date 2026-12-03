# Experiment card: a controlled deeper-network challenger for Hard (draft, revision 1)

**Status:** proposal only, returned for review. Nothing built, generated, labelled, loaded, trained, exported, timed
or played. No gate exists. The deployed Hard (`627c8d774df838a8`) keeps running. Not pushed.

| Revision | sha256 | Change |
|---|---|---|
| 0 | `da5ecb21…` | first draft (commit `d025b37c`) |
| **1** | this file | the user's review (2026-12-02). See the list below. |

**Revision 1 changes:**
1. Two cheap stages, **T** (timing) and **L** (learnability), now come before any fresh self-play.
2. The move-time baseline is corrected (§6.1).
3. A nine-block design is back, with the same matched control, for the case where twelve blocks cost too much search
   budget (§6.3).
4. Power is reported for each match. The joint estimate is bounded, not multiplied, because both matches reuse
   openings (§9).
5. The rule that justifies buying the full data run is stated (§7.4).

**Planning files** (model-free; no model, game or evidence file read), in
`docs/superpowers/evidence/hard-deeper-network-plan/`:
- Revision 0: `power_deep.py`, `price_deep.py` and their outputs, unchanged.
- Revision 1: `power_deep_r1.py`, `price_deep_r1.py` and their outputs. They import revision 0's code read-only.

## 1. Question, hypothesis and mechanism

**Question.** With the training data, targets, update count and search logic held fixed, does a deeper network
continued from deployed Hard play materially stronger at comparable move time than (a) the same training applied to
the six-block network and (b) deployed Hard itself?

**Arms** (d is 12 or 9, chosen by Stage T, §6.3):

| Arm | Network | Start | Training | Search at test |
|---|---|---|---|---|
| **H** | deployed Hard, 6 × 128 | — (ONNX `627c8d774df838a8`, as served) | none | `protocolMove`, 200 simulations |
| **C6** (matched control) | 6 × 128 | deployed Hard's MLX state (`5dafde11…`, state `adba50fb…`) | §8.2 | `protocolMove`, 200 simulations |
| **Cd** (challenger) | d × 128 | the same state plus d − 6 appended identity blocks (§5) | §8.2, identical | `protocolMove`, time-matched budget B_d (§6) |

**Hypothesis.** Depth, not the extra training, limits how much of the teacher's play the student absorbs. With
identical data and updates, Cd learns more of it than C6, and that shows up as strength at equal move time.

**Why it is plausible.**
- The teacher is 20 residual blocks × 48 filters with 5×5 kernels, about 40 convolutions deep against our 13.
- Deployed Hard's imitation is partial: H-MX's one-time screen recorded top-1 0.659 and KL 0.452 on the previous
  Hard's self-play positions (entry 73; a recorded screen, not a fresh estimate, #214).
- No depth change has been tried in this lineage, and capacity is unresolved (#66).

**What it does not rest on.** The context probe (#265) permits no architecture card on its evidence. The wider view
(±19 cells at nine blocks, ±25 at twelve, against ±13) is a side effect, not the rationale.

**Against it.**
- Better imitation has not always meant strength (#209, #53).
- At matched time the challenger gives up search: planning B_12 ≈ 104–118 and B_9 ≈ 136–148, against 200 (§6.2).
  Search budget matters a lot here: search distillation's Stage A scored a mean pair of 0.769 for 1,600 against 400
  simulations (an older network and plain search; context only).

## 2. Ledger items touched, and permissions, by stage

Each permission covers **this card only**, and each run happens once with its own approval.

| Stage | Needs |
|---|---|
| **T** (timing, §6) | Read-only load of the deployed MLX state (`5dafde11…`; nothing edited, moved or re-saved, #214/#217) to build **unplayed timing graphs**. Read-only ONNX loads of `627c8d774df838a8` and the timing graphs in a separate Node process (onnxruntime-node 1.23.2, `node_modules` APFS-cloned, #215). Boards come from fresh **model-free** heuristic games. **No training, no teacher, no game between networks.** |
| **L** (learnability, §7) | New narrow **#53/#87** exceptions (training on teacher labels). A data-reuse exception to read the **119,989 H-TB training rows H-MX did not use** (manifest `ec28e768…`, net of E1–E3; #177/#210) as written. No H-TB or H-OP validation row is read or scored (#178, #210, #214). CPU fits only; GPU training stays unqualified (#82). |
| **Full design** (§8; only if T and L justify it) | The same #53/#87 exceptions and H-TB reuse. Generation by the deployed MLX state on the GPU research path with `MLX_ENABLE_TF32=0` (#81), under a 40 h ceiling (H-OP's precedent). Teacher labelling on the CPU (#52 not needed: no teacher games). An exclusions clarification (#195, #232, #275): earlier openings re-derived from generators as exclusion keys only, and the same-position boards used as training-exclusion keys only. Export and parity, the match smoke, M1, then M2 only if M1 passes, and the analysis. |

**Not requested:** any product change (`HARD_MODEL_ID`, `server/`, models), deployment or push. The later twixtbot
benchmark is not requested either; it would need its own card and a new #52/#195 exception.

## 3. Identities

| Role | Identity |
|---|---|
| Deployed Hard, MLX (warm start; source of the timing graphs) | `~/twixt-cache/htb-mix/challenger.safetensors`, sha256 `5dafde11…`, state `adba50fb…` |
| Deployed Hard, product (arm H) | ONNX pair `627c8d774df838a8` in `models/`, through `protocolMove` at 200 simulations |
| Shipped search path | `server/protocol_move.js` `protocolMove`, root halving and mirror averaging (`server/inference.js`, `server/mirror_inference.js`), imported read-only and never edited. `protocolMove` takes `policy.nSims`. |
| Teacher (labels only) | the pinned twixtbot-ui network and CPU configuration of H-OP §6 |
| Research runtime | `.venv`: Python 3.14.10, MLX 0.30.3, NumPy 2.4.1, `MLX_ENABLE_TF32=0`; fits on the CPU |
| Namespace | `hard-deeper/20261202/…` |

## 4. Exporter and runtime facts that matter for timing

- `export_onnx.py` exports through `torch.onnx.export` with its default settings (constant folding on).
- The product opens the ONNX session with `InferenceSession.create(modelPath)` and default options
  (`server/inference.js:36`), so ONNX Runtime applies its default graph optimizations at load, which can fuse
  BatchNorm into the preceding convolution.
- A block whose BN2 has γ = β = 0 then becomes a convolution with all-zero weights.
- Whether any optimizer simplifies such a block is not established. Stage T therefore times graphs whose added blocks
  carry **representative nonzero weights** (§6.1). The identity graph is timed only as a check.

## 5. The deeper network's start, and how the added blocks learn

- **Placement.** Blocks 0–5 are deployed Hard's, byte for byte. Blocks 6 to d − 1 are appended before the heads, so
  every existing parameter name is unchanged.
- **The new blocks start as the identity.** A new block computes y = ReLU(x + BN2(conv2(h))), with
  h = ReLU(BN1(conv1(x))).
  - With **γ2 = β2 = 0**, BN2's output is exactly zero.
  - x comes out of a ReLU, so y = ReLU(x) = x exactly, and Cd's outputs equal deployed Hard's **bitwise** (check
    L0/F0).
- **Other new parameters:**
  - conv1 and conv2: MLX's default initialization, seeded by sha256(`"hard-deeper/20261202/init|<block>"`).
  - BN1: γ1 = 1, β1 = 0.
  - Running statistics: computed once, before update 1, from the first 64 training batches, then frozen. BatchNorm
    stays in evaluation mode, as in H-MX.
- **How the added blocks learn:**
  - **At update 1, only γ2 and β2 get a gradient:** ∂L/∂β2 = Σ g ⊙ 1[x > 0] and
    ∂L/∂γ2 = Σ g ⊙ 1[x > 0] ⊙ ẑ2. Everything inside the block is multiplied by γ2 = 0, so its gradient is exactly zero.
  - **Then the branch opens.** Adam's step is about lr (1e-4) whatever the gradient's scale, so γ2 leaves zero at
    once. The convolutions then receive gradients proportional to γ2, which Adam rescales to steps of about lr once
    they clear ε (1e-8). The branch opens within hundreds of updates.
  - **This is measured, not assumed.** Each new block's mean |γ2|, mean |β2| and branch norm on a fixed probe batch
    are logged every 25 updates. **Stage L tests it before any data is bought.**

## 6. Stage T: timing through the shipped search path (the cheapest informative next stage)

### 6.1 Corrected baseline

Revision 0 used **0.69 s** as Hard's move time at 200 simulations. **That was wrong.**
- The figure is `generation.per_ply_s` from the same-position study's committed repricing: smoke generation
  seconds divided by plies played in Hard-vs-teacher prefixes.
- It is pooled over **both players' plies**, and the teacher's argmax moves are nearly free. It is not Hard's own
  move time.
- The only recorded per-move figure is entry 65's **1,346 ms per Hard move**, for the previous Hard against the
  teacher, in that benchmark's harness. The deployed Hard's move time on the shipped path has **not been measured on
  fixed boards**.

**What changes:**
- Revision 0's absolute inference figures (12 blocks at "1.17–1.33 s") and its timing-stage cost were about 2× too
  low.
- The time-matched budget B is a ratio and does not depend on the baseline.
- The match prices came from match wall times and are unaffected.

Revision 1 plans with 1.346 s, and Stage T replaces it with a measurement.

### 6.2 What is timed

- **Boards.** 64 boards from fresh **model-free** heuristic games: `hdd_generate`'s heuristic player, imported
  read-only, under namespace `hard-deeper/20261202/timing`. There is one board per game, at a ply drawn by hash,
  32 boards at plies 4–19 (the opening path) and 32 at plies 20–80 (the halving path). **Every graph is timed on the
  same 64 boards.**
- **Graphs**, all exported by the same exporter from the deployed MLX state:
  - **G6:** the 6-block re-export. Its outputs must match `627c8d774df838a8` within H-MX's parity tolerance on the 64
    boards, which shows the timing graphs go through the shipped export path. A mismatch makes the stage **VOID**.
  - **G9 and G12:** the deployed blocks plus 3 or 6 appended blocks with **representative nonzero weights**. Added
    block k copies original block (k − 6) mod 6, conv and BN parameters alike, with its γ2 and β2 multiplied by 0.1.
    The convolutions are dense trained-magnitude tensors that no optimizer can treat as zero, and the outputs stay
    near Hard's, so search trees are of a similar shape.
  - **G12-identity:** the identity start (γ2 = β2 = 0). Its time is **descriptive only**: it checks whether the
    runtime makes identity blocks look cheap. It never sets B.
- **Measurements**, in one Node process through the shipped `protocolMove` and the product's inference objects,
  with a fixed interleaved order and 2 repetitions:
  - H (`627c…`) at 200 simulations: this is the **corrected baseline T6**;
  - G9 and G12 at every ladder budget: 200, 184, 168, 152, 136, 128, 120, 112, 104, 96, 88, 80;
  - for every graph, network-only latency: 50 mirrored evaluations on each board through the same inference object.
- **B_d** = the largest ladder budget at which G_d's mean move time over the 64 boards (median of the two
  repetitions) is ≤ T6.
- **Planning figures** (`price_deep_r1_output.txt`; the network's share of move time is 0.71–0.95, unmeasured on the
  Node path):

  | Depth | Multiply-accumulates (× 6 blocks) | Parameters | Move at 200 simulations | B |
  |---|---|---|---|---|
  | 9 | 1.49× | 2.7 M | 1.81–1.97 s | 136–148 |
  | 12 | 1.98× | 3.6 M | 2.28–2.60 s | 104–118 |

### 6.3 Depth choice and stop rule (fixed now)

**A depth is admissible iff B_d ≥ 120**, so that it keeps at least 60% of the 200-simulation search. This is a
judgment fixed before any timing.

| Timing result | Decision |
|---|---|
| B_12 ≥ 120 | **d = 12** |
| B_12 < 120 and B_9 ≥ 120 | **d = 9**, with the same matched control |
| Neither depth admissible | **STOP_TOO_SLOW.** The line stops: no Stage L, no data, no games. |

- On planning figures, twelve blocks are **not** admissible (104–118) and nine are (136–148). The expected outcome is
  **d = 9**.
- **VOID** (no retry, no decision): a G6 parity mismatch, a failed export, a search that does not run exactly the
  requested budget, or the cap.
- **Cost:** about **1.6 h** (1.4 h of timing plus about 0.25 h to build, export and load), under a **4 h** ceiling.
  Its results are times, never outcomes.

## 7. Stage L: a small paired fit that tests learnability and contribution

### 7.1 Design (C6 and Cd, identical except depth)

- **Start:** both from `5dafde11…`. Cd uses the d chosen in §6.3.
- **Data:** existing labels only; no generation. The 119,989 H-TB rows H-MX left unused are ordered by
  sha256(`"hard-deeper/20261202/pilot|<key>"`). The **first 64,000** are pilot training rows and the **last 8,000**
  are pilot validation rows, never trained in the pilot.
- **Fit:** 2,000 updates of 32 rows × 2 orientations, in one fixed order for both arms. H-MX's loss, Adam lr 1e-4
  with a fresh state per arm, clip 1.0, MLX on the CPU, evaluation-mode BN. The new blocks' running statistics come
  from the first 64 pilot batches.
- Each arm runs in its own fresh process. The pilot's weights are **never exported or played**.

### 7.2 Checks

All checks run on the 8,000 pilot validation rows, both orientations. Bootstraps use 10,000 resamples over rows,
seed `hard-deeper/20261202/pilot-bootstrap`.

| Check | What it requires | On failure |
|---|---|---|
| **L0, identity** | Before update 1, Cd's policy logits and value equal C6's bitwise. | VOID |
| **L1, the added blocks learn** | At update 2,000, every new block has mean \|γ2\| ≥ 0.01 (at Adam's ~1e-4 per step, that is at least ~100 updates' worth of net movement). | STOP |
| **L2, the added blocks contribute** | Ablate them in the trained Cd (γ2 = β2 = 0 in every new block; everything else unchanged). The paired mean KL(T ‖ Cd-ablated) − KL(T ‖ Cd) must be > 0, with a bootstrap 95% lower bound > 0. | STOP |
| **L3, depth helps at matched updates** | The paired mean KL(T ‖ C6) − KL(T ‖ Cd) must be ≥ 1% of KL(T ‖ C6), with a bootstrap 95% lower bound > 0, **and** value MSE(Cd) ≤ 1.05 × MSE(C6). | STOP |

- **Recorded, descriptive:** top-1 for S, C6 and Cd; the |γ2| and |β2| trajectories; how far Cd's and
  Cd-ablated's outputs move from C6's; the measured CPU seconds per update for each depth. The measured times
  replace §8's scaled fit prices.
- **Cost:** about **1.3 h** at d = 9 (C6 26 min, C9 38 min, scoring and setup about 12 min), or 1.5 h at d = 12.
  Ceiling **4 h**.

### 7.3 What L can and cannot show

- **It can show:** the added blocks leave zero (L1), the trained network uses them (L2), and with the same updates
  and data the deeper network imitates the teacher measurably better on held-out rows (L3).
- **It cannot show strength.** Imitation is not strength (#209, #53). L3 is a necessary screen, not evidence of a
  gain in play.

### 7.4 What justifies buying the full data run

**Propose** the full design (§8) for approval only if both hold:
1. Stage T chose an admissible d.
2. L0–L3 all hold.

If they do, the full design is repriced from Stage T's and Stage L's measured times, and sent back for approval
before any generation. **Anything else stops the line before the 22–25 h of self-play is spent.**

## 8. The full design (only after §7.4; unchanged from revision 0 except d, B_d and the power wording)

### 8.1 Data

- **Fresh on-policy rows.** One round of deployed Hard's self-play, by H-OP's procedure, its code imported
  read-only. Fresh 4-ply openings (`hard-deeper/20261202/gen opening <i>`) skip §2's excluded sets. Games split
  9:1 into training and validation. Generation stops at 138,000 / 13,800 usable positions, at 6,500 games, or at the
  40 h ceiling. Exactly 120,000 / 12,000 rows are selected by H-OP's rule and labelled once by the teacher.
- **Retention rows.** The first 119,984 of the 119,989 H-TB rows in a fresh hash order. The pilot's use of them
  (§7) does not touch the full design's validation set, which is fresh.
- **Overlap checks at launch:** fresh validation, E1–E3 and the same-position boards. Any overlap STOPs the stage.

### 8.2 Fit

- **Recipe**, identical for C6 and Cd: 16 + 16 rows × 2 orientations, 2 passes = **14,998 updates**, H-MX's loss and
  Adam, CPU, evaluation-mode BN.
- **Start:** a fresh start from `5dafde11…`. The pilot's arms are not reused.
- **Screens on the fresh validation rows, before export:**
  - **F0:** bitwise identity at the start (else VOID).
  - **F1:** every new block moved (else STOP).
  - **F2:** KL(T ‖ Cd) ≤ 1.05 × KL(T ‖ C6), and value MSE ≤ 1.15 × C6's (else STOP).

### 8.3 Comparable move time in the matches

- Before the match smoke, B_d is re-timed with the **trained** Cd and C6 on Stage T's 64 boards, by §6.2's rule.
- If the re-timed B_d is below 120: **STOP_TOO_SLOW**, and no match is played.
- **Guard during play:** Cd's total search seconds ÷ the opponent's must lie in [0.90, 1.10], else INVALID.

### 8.4 Matches

- **Openings:** 400 fresh 4-ply openings (`hard-deeper/20261202/match opening <i>`). They skip §2's sets and this
  card's generation openings.
- **Pairs:** pair p plays opening p twice, with colours reversed. Per-ply seeds are shared by both players:
  sha256(`"hard-deeper/20261202/match/<M>/pair <p>/game <g>/ply <k>"`).
- **M1:** Cd at B_d against C6 at 200.
- **M2:** Cd at B_d against H at 200, on the **same openings and seed rule**, played **only if M1 passes**.
- **Rule for each match** (H-MX §9): an exact one-sided sign test over decisive pairs at α = 0.05, **plus** a mean
  pair score > 0.50.
- **DEEPER_BETTER iff M1 PASS and M2 PASS.**
  - M1 NON_PASS → **NOT SHOWN**, and M2 is not played.
  - M1 PASS, M2 NON_PASS → **BEATS CONTROL ONLY**.
- **Guards** (as H-MX): one row per ply; exact budgets (B_d and 200); hashes and versions recorded; the run bound to
  its launch commit; the gate restored.
- **Caps:** an 18 h ceiling per match (TERM 64,790 s / KILL 64,800 s). LAUNCH_OK iff 1.5 × the smoke's projection
  fits. A cap stop is VOID, with no retry and no partial score.
- **Game results are the only strength criterion.** No imitation, value or timing figure enters the verdict.

## 9. Smallest gain worth pursuing, and power for each match

**Target: +100 Elo-equivalent against each opponent**, that is q = P(Cd wins a decisive pair) = 0.760.
- This is under H-MX's planning model, re-derived from its stated calibration (μ 727, s 585): a translation, not a
  measurement.
- It is above H-MX's +70 because a deeper network costs 1.5–2× compute per evaluation and changes the product's
  architecture.

**Power for each match on its own** (`power_deep_r1_output.txt`; 400 pairs; exact sums; decisive rate d at 0.08 /
0.114 / 0.16):

| True gain in that match | Power of that match |
|---|---|
| 0 (false PASS) | 0.036 / 0.037 / 0.039 |
| +50 | 0.42 / 0.55 / 0.69 |
| +70 | 0.65 / 0.80 / 0.91 |
| **+100** | **0.89 / 0.97 / 0.995** |
| +130 | 0.98 / 0.997 / 1.00 |

**The joint estimate is qualified, not multiplied.**
- M1 and M2 use the **same openings and seed rule** and the same challenger, so their PASS events can be dependent.
  Revision 0's product of the two powers assumed independence and is **withdrawn**.
- Without any assumption on dependence, max(0, p1 + p2 − 1) ≤ P(both pass) ≤ min(p1, p2):

  | Gain vs C6 (M1) | Gain vs H (M2) | P(both pass), d = 0.08 / 0.114 / 0.16 |
  |---|---|---|
  | +100 | +100 | [0.79, 0.89] / [0.94, 0.97] / [0.99, 0.995] |
  | +100 | +70 | [0.55, 0.65] / [0.77, 0.80] / [0.91, 0.91] |
  | +100 | +50 | [0.31, 0.42] / [0.52, 0.55] / [0.68, 0.69] |

  The gains against C6 and against H need not be equal: C6 may end up stronger or weaker than H. Playing M2 only after
  M1 passes changes none of these figures.
- **The false-claim bound does not need independence.** Each match's exact test is ≤ 0.05, so P(false DEEPER_BETTER)
  ≤ 0.05 by intersection–union, whatever the dependence.
- d at the time-matched budget is unmeasured, and a lower d costs power.

## 10. Price

| Stage | Time | Ceiling | Note |
|---|---|---|---|
| **T** (timing) | **~1.6 h** | 4 h | no training, teacher or games |
| **L** (learnability) | **~1.3 h** (d = 9) / 1.5 h (d = 12) | 4 h | existing labels; nothing exported or played |
| Generation smoke + generation | ~0.15 h + 22.4–25.3 h | 40 h | only after §7.4 |
| Labelling | 1.15 h | — | |
| Fits, 14,998 updates each | 8.0 h (C6 + C9) / 9.5 h (C6 + C12) | — | scaled; L replaces with measured times |
| Export, parity, re-timing, smoke | ~0.6 h | — | |
| M1, then M2 | 8.2–8.5 h each | 18 h each | M2 only after an M1 PASS |

**Totals:**

| If the line ends at… | Machine time |
|---|---|
| Stage T (STOP_TOO_SLOW) | ~1.6 h |
| Stage L | ~3 h |
| Full design, M1 played | 40–44 h (d = 9) / 42–46 h (d = 12), plus T and L |
| Full design, both matches played | 48.5–53 h (d = 9) / 50–54.5 h (d = 12), plus T and L |

**Product inference** at the chosen B_d is about deployed Hard's move time, by construction. At 200 simulations the
nine-block graph would be about 1.35–1.47× slower per move and the twelve-block 1.70–1.93× (planning, from the
corrected 1.35 s baseline).

**Recommendation:**
- **Next, the cheapest informative stage: Stage T** (about 1.6 h, 4 h ceiling). It needs only read-only loads, and
  it settles three things before any training or data:
  - the corrected baseline;
  - whether either depth is affordable in search budget;
  - which depth to carry.
- **Its stop rule:** STOP_TOO_SLOW if neither B_12 nor B_9 reaches 120. VOID on a G6 parity mismatch, a budget
  mismatch, a failed export or the cap.
- **Then Stage L** (about 1.3 h). Only §7.4's result justifies proposing the 40–54 h full design.

## 11. What a result would show, and what it would leave open

- **DEEPER_BETTER shows:**
  - At comparable move time, on fresh colour-reversed openings under the protocol, the deeper network trained on
    this data wins more decisive pairs than the same training on six blocks. That isolates depth, at this dose and
    on this data.
  - It also wins more than deployed Hard.
  - The rule does not estimate the gain's size.
- **It leaves open:**
  - **The twixtbot gap.** That needs the later benchmark: a separate card, fresh openings and a new #52/#195
    exception; the spent benchmarks (#232) are not reused.
  - **Why depth helped:** composition or capacity versus the wider view.
  - **What would follow:** whether more data or rounds compound the gain, or let C6 catch up.
  - **Equal-simulation strength**, which is not tested.
- **NOT SHOWN** does not show that depth cannot help.
- **BEATS CONTROL ONLY** argues for more data before another match, under a new card.
- **A Stage T or L stop** is a cost or learnability finding, not a strength result.

## 12. Prediction on record (before any build; low confidence)

| Quantity | Prediction |
|---|---|
| Stage T chooses | d = 9 ~75%, d = 12 ~15%, STOP_TOO_SLOW ~10% |
| Measured T6 | 1.0–1.6 s per move |
| Stage L: L1 holds | ~95% |
| Stage L: L2 holds | ~85% |
| Stage L: L3 holds | ~40% |
| Stage L: all of L0–L3 | ~35% |
| M1 PASS, given the full design runs | ~15% |
| M2 PASS, given M1 PASS | ~70% |
| **DEEPER_BETTER from here** (including the early stops) | **~4%** |

## 13. Steps; each needs the user's approval

1. Review of this card.
2. Model-free build of Stage T:
   - the timing-graph builder and exporter calls;
   - the G6 parity check;
   - the Node timing driver over `protocolMove`, with root halving fake-tested at every ladder budget;
   - the heuristic board generator wrapper, the gate (closed), the wrapper and the tests.
3. Stage T run.
4. With the #53/#87 exceptions and H-TB reuse: model-free build of Stage L (pilot fit, ablation, bootstrap analyser,
   gate, wrapper, tests with fakes), then the Stage L run.
5. Only if §7.4 holds: a repriced proposal of the full design, its permissions, its build, then each stage in §8.

The standing rules apply to every run:
- a clean launch tree with `node_modules` APFS-cloned for Node stages;
- a one-line gate commit;
- the idle gate, with BOINC quit and Unreal closed;
- no automatic retry, and a VOID that is never scored;
- fast-forward only as its own step after a verified closing commit.

## 14. Constraints preserved; what this card does not authorize

- **Closed lines stay closed:**
  - the same-position study (#275), move substitution (#276, #277), the context probe (#265) and policy-head
    capacity (#66);
  - the spent benchmarks (#195, #232), H-OP (#209) and H-MX (#219).
  
  None of their evidence is re-analysed. Recorded paces and H-MX's planning model are used only as cited.
- **Untouched:** the deployed Hard and its files, `HARD_MODEL_ID`, `server/`, and the H-OP, H-TB and H-MX files.
- **Not authorized:**
  - any build, model load, training, export, timing run or game;
  - changing the ladder, the 120 floor, the depth rule, L0–L3, the pilot rows or dose, the arms, the data, the
    14,998 updates, the screens, the openings, the 400 pairs, the M1-then-M2 order, the sign rule, the +100 target or
    the caps after a result;
  - any top-up;
  - an equal-simulation rematch or a third depth to rescue a stop;
  - any deployment or push.

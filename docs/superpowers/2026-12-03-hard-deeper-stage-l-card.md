# Experiment card: deeper network, Stage L — the matched six- vs nine-block trial fit (draft, revision 0)

**Status:** proposal only, returned for review. Nothing built, loaded, trained or scored. No gate exists. The deployed
Hard (`627c8d774df838a8`) keeps running. Not pushed.

**Place in the line.** This card replaces §7 of the deeper-network card (`docs/superpowers/2026-12-02-hard-deeper-
network-card.md`, revision 1, `8add16d7…`, left unedited because Stage T's code pins it). It also fixes the L2 line
of that card's §8.2 (§4.4 below). Everything else in revision 1 stands.

- **Stage T is closed** (ledger entry 112, #281): DEPTH_9 at B = 136, T6 = 1.353 s. So **d = 9**, and the arms here
  are **C6** and **C9**.
- **Goal, unchanged:** stronger play at comparable move time (C9 at 136 simulations against six blocks at 200), with
  a later, separately approved twixtbot benchmark to measure the gap. Stage L is a cheap screen before buying that
  test. It measures no strength.

**The user's requirements for this card (2026-12-03):**
1. keep L0–L3 and the 2,000-update dose;
2. start both arms from the original checkpoint;
3. say how L2 applies to the added blocks, and how learning is told apart from weight decay;
4. split the pilot rows by source game and bootstrap by game;
5. treat the held-out scores as a learnability screen, because the warm-start lineage has already seen those rows.

**Planning file** (model-free; numpy only; no model, row or evidence file read):
`docs/superpowers/evidence/hard-deeper-network-plan/decay_stage_l.py`, with output `decay_stage_l_output.txt`.

## 1. Question

With identical rows, order, updates and recipe, do three appended identity-start blocks:
- leave zero (L1);
- carry information the trained network uses on held-out rows (L2);
- let the nine-block network fit the teacher measurably better than the six-block network (L3)?

## 2. Arms

| Arm | Network | Start | Fit |
|---|---|---|---|
| **C6** | 6 × 128 | the original checkpoint: deployed Hard's MLX state `~/twixt-cache/htb-mix/challenger.safetensors`, sha256 `5dafde11…`, state `adba50fb…`, loaded read-only on the CPU | §4, its recipe unchanged |
| **C9** | 9 × 128 | **the same checkpoint**, plus blocks 6–8 appended at the identity (revision 1 §5): BN2 γ = β = 0; conv weights MLX-default, seeded by sha256(`"hard-deeper/20261202/init\|<block>"`); conv biases 0; BN1 γ = 1, β = 0 | §4, identical except for §4.2 |

- **Not a start:** Stage T's timing weights (`~/twixt-cache/hard-deeper/timing/`, scaled copies of trained blocks)
  are never loaded here (#281).
- **No other checkpoint** in the lineage is loaded: not the H-TB student `0e1cb621…` and not H-OP's challenger.

## 3. Rows: the split by source game

### 3.1 The pool

- The pool is the **119,989 H-TB training rows H-MX did not use**.
- It is reconstructed, never edited, from three sources:
  - the H-TB selection (`161babe3…`) and the training manifest (`ec28e768…`), read as written;
  - the E1–E3 drop of 11 rows (`htb_onpolicy.Exclusions`);
  - H-MX's own order, `htb_mix.mix_selection`'s `"htb-mix-fit/1|tb|<key>"` hash. The first 120,000 rows in that order
    are H-MX's; the rest are the pool.
- **Checks at build:** the reconstruction must give exactly 119,989 rows, and its H-MX part must match the H-MX fit
  record's `tb.order_sha256` (that one field is read).
- **Not read:** H-TB validation rows (`5d3dcee9…`, #177/#178), H-OP rows (#205/#206), and any other field of an
  H-OP, H-TB or H-MX record.

### 3.2 The split, frozen at build

The split uses the selection's row metadata only (`game_id`, `ply`, `key`), never a label.

- **Validation games:**
  - Order the pool's distinct `game_id`s by sha256(`"hard-deeper/20261202/pilot-game|<game_id>"`).
  - Take whole games in that order until the rows taken reach **8,000**. Every pool row of each chosen game is a
    validation row, so the set holds 8,000 rows plus less than one game more.
  - Planning: the pool averages about 7.7 rows per game (240,000 H-TB rows from 15,590 games, about half left by
    H-MX). That is roughly **1,040 validation games**.
- **Training rows:**
  - Take the pool rows of every other game, ordered by sha256(`"hard-deeper/20261202/pilot|<key>"`).
  - The **first 64,000** are the pilot's training rows, used in that order: 2,000 batches of 32.
  - About 112,000 rows are eligible.
- **Disjoint by construction:** no game has a row on both sides. The build asserts it.
- **Frozen:** the split (`split.json`: game list, row keys, counts, hashes) is committed and pinned before any load.
  The run re-derives it and must get the same bytes.

### 3.3 What "held out" means here (the lineage)

- **Every pilot row has been trained on before.** The first H-TB fit trained on all 240,000 H-TB rows, the pilot's
  training and validation rows among them. Both arms start from that fit's descendant.
- **H-MX** trained the same lineage on the other 120,000 rows, which come from these same games. So almost every
  validation game has sibling rows inside the start's training history.
- **The game split only keeps the pilot fit itself** from seeing a validation game's rows.
- **Consequently:**
  - the held-out scores are a **learnability screen**: do the added blocks open, get used, and let the deeper arm
    re-fit this distribution better under identical updates?
  - they are **not** a measure of generalization to unseen positions;
  - they are **not** comparable with H-MX's screens (#214), and neither arm's absolute KL is a new estimate of
    anything.
- **Why this is still informative:** the comparison is paired and symmetric. Both arms start from the same state with
  the same history and get the same updates, so the history moves both baselines but cannot by itself favour C9.
  - It can shrink the headroom both arms have to improve on these rows.
  - That makes L3 harder to pass, not easier.
- **The full design (revision 1 §8)** keeps its fresh on-policy validation set, the only fresh held-out set in the
  line.

## 4. The fit, and how L2 applies

### 4.1 The recipe, otherwise unchanged

- **Loss:** H-MX's, which is `htb_pilot.Recipe` through `htb_onpolicy.fit` (line for line):
  - policy cross-entropy against the teacher's target;
  - plus 1.0 × value MSE;
  - plus 1e-4 × Σ p².
- **Optimizer:** MLX Adam, lr 1e-4, betas (0.9, 0.999), eps 1e-8, **bias correction off**
  (`htb_pilot.ADAM_DEFAULTS`). Each arm gets a fresh optimizer state.
- **Clipping:** global norm 1.0 (`trainer.clip_grad_norm`).
- **Batches:** 32 rows × 2 orientations.
- **Dose:** **2,000 updates**, one pass over the 64,000 rows in §3.2's order, the same order for both arms.
- **Runtime:** MLX on the CPU with `MLX_ENABLE_TF32=0`, one fresh process per arm. BatchNorm stays in evaluation
  mode; the recipe never moves running statistics.
- **C9's new running statistics** are computed once from the first 64 training batches before update 1, then frozen
  (revision 1 §5).
- **The fit loop:**
  - It is a new module that mirrors `htb_onpolicy.fit` with one change, §4.2.
  - It is needed because `fit` refuses a student whose digest differs from its reference, as C9's does.
  - Before any run, a test shows that the new loop with §4.2 switched off reproduces `htb_onpolicy.fit` bitwise on a
    tiny network.

### 4.2 L2 on the added blocks: none; on everything the arms share: the recipe's, unchanged

**Rule.** The 1e-4 × Σ p² term sums over exactly the parameters of C6's network: deployed Hard's names, in both
arms. C9's added parameters (blocks 6–8: conv1, conv2, their biases, BN1 and BN2 γ and β) carry **no L2 term**.

- **C6's loss is the recipe's, bit for bit.**
- **C9's loss** applies the same L2 to the same shared tensors, and nothing to the added ones.

**Why (`decay_stage_l.py`).** Apply the recipe's L2 to a new block and look at the start:
- The data gradient into conv1, conv2 and BN1 is **exactly zero** while γ2 = β2 = 0.
- The L2 gradient 2e-4 · p is not.
- Adam normalizes the gradient's scale away, and **with bias correction off its early steps are 3.2–6.5 × lr** for a
  steady gradient.
- **The pure-decay path:**
  - halves the new conv weights' norm by update **20** and cuts it to 1.3% by update **100**;
  - leaves 99.7% of the weights below 1e-3 at update 100;
  - holds with the clip scale at 1.0 or at 0.1;
  - moves BN1's γ from 1 to 0.95 by update 100 and to 0.70 by update 2,000.
- **So under the uniform recipe** the random features the branch must open onto are erased within the first 20–100
  updates. That is about when γ2 is first leaving zero.
- **What the pilot would then measure** is that race, a property of coupled L2 under bias-uncorrected Adam, and not
  whether depth helps.
- **The bias is not mutual.** For the trained parameters the arms share, the data gradient dominates, and decay acts
  on them identically in both arms.

**Not chosen: the recipe's L2 on the added blocks too.** That keeps one formula, but it makes a likely STOP a recipe
finding rather than a depth finding. Switching after such a result would be a rescue (#279), so the choice is fixed
now.

**Carried forward.** If the full design is ever proposed, its §8.2 fit uses this same rule: the recipe's L2 on the
shared parameters and none on the added blocks. It would not be re-decided on Stage L's result.

### 4.3 Telling learning from weight decay

With §4.2, **nothing pulls an added parameter except the data**. Any movement in one is learning by construction. The
run checks the construction, and records how the learning divides between gain and features:

1. **Construction check (L0-D, VOID on failure).** Two parts:
   - **After update 1,** every added parameter except γ2 and β2 is bitwise unchanged. Their data gradient is exactly
     zero at the identity and they have no L2 term, and Adam with a zero gradient moves nothing. Under the recipe's
     uniform L2 this check would fail: the decay path moves the conv weights 1.5% at update 1.
   - **At every update,** the L2 term's parameter names equal C6's exactly. A tiny-network test also shows the L2
     gradient on every added tensor is exactly zero.
2. **Decay in the shared parameters** is the same rule on the same tensors in both arms. Recorded per arm:
   - the clip scale, which couples the arms only through the global norm;
   - the shared parameters' norm and displacement every 25 updates.
3. **Where the added blocks' learning sits** (descriptive, recorded every 25 updates for each added block):
   - mean |γ2| and mean |β2|;
   - conv1 and conv2 norm and displacement from initialization;
   - the data-gradient norm of each added tensor;
   - the branch output norm on a fixed probe batch: the first 32 validation rows, read for this norm only.
4. **The learned-feature ablation (L1-F, descriptive, not a gate).** In trained C9, reset each added block's conv1,
   conv2, conv biases and BN1 to their initial values, keeping the trained γ2 and β2.
   - If held-out KL rises (game bootstrap, §5.2), the added convolutions learned features the network uses.
   - If it does not, the added blocks act as learned gains on random features.
   - Either way it is reported. It is not part of the stop rule, and it cannot rescue or veto L0–L3.

## 5. Checks (L0–L3 kept), scores and the game bootstrap

### 5.1 Scores

- Every check scores all validation rows in both orientations, each row's mirror-averaged prediction exactly as
  `htb_pilot.score` computes it, recorded **per row**:
  - KL(T ‖ ·), top-1 agreement and value squared error;
  - the row's `game_id`.
- A test shows the per-row means equal `htb_pilot.score`'s outputs.
- **Scored once each:**
  - S (the start; identical for both arms, L0);
  - C6 and C9 after update 2,000;
  - C9-ablated (L2);
  - C9 with its learned features reset (L1-F);
  - three single-block ablations of C9 (each block's γ2 = β2 = 0; descriptive).

### 5.2 The game bootstrap

- **Unit:** the source game. Each resample draws the G validation games with replacement and keeps all rows of each
  drawn game.
- **Statistic:** the paired difference's row-weighted mean, Σ d / Σ rows over the drawn games' rows (the same
  row-weighted mean the point estimate uses).
- **Resamples:** 10,000. The seed is the first 8 bytes of sha256(`"hard-deeper/20261202/pilot-bootstrap"`), and one
  resample index set is shared by every paired comparison.
- **Lower bound:** the 2.5th percentile, the lower end of the two-sided 95% percentile interval. Revision 1 said only
  "95% lower bound", and this fixes the conservative reading before any data.
- **Expected effect:** rows within a game share a position history, so the interval is wider than revision 1's row
  bootstrap. No design-effect figure is given, because the within-game correlation is unknown until the rows are read.

### 5.3 The checks

| Check | Requirement (unchanged except the bootstrap unit) | On failure |
|---|---|---|
| **L0, identity** | Before update 1, C9's policy logits and value equal C6's bitwise on every validation row and orientation. | VOID |
| **L0-D, construction** (§4.3) | After update 1, the added parameters other than γ2 and β2 are bitwise unchanged; the L2 term's names equal C6's at every update. | VOID |
| **L1, the added blocks learn** | At update 2,000, every added block has mean \|γ2\| ≥ 0.01. Decay cannot produce this: γ2 starts at 0 and has no L2 term, so only the data moves it. Noise can, which is why L2 follows. | STOP (NO_OPENING) |
| **L2, the added blocks contribute** | Paired mean KL(T ‖ C9-ablated) − KL(T ‖ C9) > 0, game-bootstrap lower bound > 0, where C9-ablated has γ2 = β2 = 0 in every added block and everything else as trained. | STOP (NO_CONTRIBUTION) |
| **L3, depth helps at matched updates** | Paired mean KL(T ‖ C6) − KL(T ‖ C9) ≥ 1% of KL(T ‖ C6), game-bootstrap lower bound > 0, and value MSE(C9) ≤ 1.05 × MSE(C6). | STOP (NO_DEPTH_GAIN) |

- **Order:** L0 and L0-D are judged during the fit. L1–L3 are judged only after both arms finish. The first failing
  check names the outcome; all are computed and reported either way.
- **LEARNABLE** iff L0, L0-D and L1–L3 all hold.
- **Recorded, descriptive:**
  - the outcome of L1-F;
  - the single-block ablations;
  - top-1 for S, C6 and C9;
  - the §4.3 trajectories;
  - how far each arm's outputs move from S's;
  - measured CPU seconds per update for each arm, which replace revision 1 §10's scaled fit prices.
- **VOID otherwise:** any of the following voids the run, which is not retried:
  - a non-finite loss;
  - moved running statistics;
  - a split that does not re-derive;
  - a start file whose hash differs;
  - the ceiling.

## 6. What L can and cannot show

- **LEARNABLE shows:** under identical rows and updates, from the same start:
  - the three added blocks opened and the trained network uses them (L1, L2);
  - the nine-block network re-fits the teacher on this lineage's already-seen distribution at least 1% better in KL
    than the six-block network, without losing value accuracy (L3).
- **It does not show:**
  - generalization to unseen positions (§3.3);
  - strength: imitation is not strength (#209, #53);
  - that 136 simulations of C9 beat 200 of C6;
  - anything about the twixtbot gap.
- **A STOP or a VOID shows:** a learnability or integrity finding at this dose and recipe. It does not show that
  depth cannot help.

## 7. What justifies the next step

LEARNABLE (with Stage T's DEPTH_9) is the only result that allows **proposing** the full design. That proposal would
be:
- repriced from Stage T's and Stage L's measured times;
- sent back for approval with its own permissions (revision 1 §2, §13 step 5).

Anything else stops the line before the 22–25 h of self-play.

## 8. Price

| Part | Planning time | Basis |
|---|---|---|
| Rebuild the pool and split from metadata; load the start; C9's running statistics | ~4 min | |
| C6 fit, 2,000 updates | ~26 min | revision 1 §7.2, scaled from H-MX's recorded pace |
| C9 fit, 2,000 updates | ~38 min | revision 1 §7.2 (1.46 × C6; Stage T measured 1.43 × network latency for nine blocks) |
| Scoring 7 networks on ~8,000 rows × 2 orientations | ~18 min | revision 1 priced setup plus 4 scorings at ~12 min, so ~2.5 min per scoring; here 7 |
| Bootstrap, 10,000 game resamples × 6 paired comparisons (L1-F, L2, L3, three single-block) | < 1 min | |
| **Total** | **~1.5 h** | |

- **Ceiling: 4 h** (TERM 14,390 s, KILL 14,400 s), as in revision 1. 1.5 × 1.5 h = 2.25 h fits under it.
- The bookkeeping adds no measurable fit time: per-update norms, the L2 name check, and every-25-update logging.

## 9. Prediction on record (before any build; low confidence)

| Quantity | Prediction |
|---|---|
| L0 and L0-D hold (no VOID) | ~97% |
| L1 holds | ~90% |
| L1-F: resetting the learned features raises held-out KL (descriptive) | ~60% |
| L2 holds | ~75% |
| L3 holds | ~30% |
| **LEARNABLE** | **~25%** |
| DEEPER_BETTER from here (with revision 1's M1 ~15% and M2-given-M1 ~70%) | **~3%** |

- **Why these are lower than revision 1 (L3 ~40%, all ~35%):**
  - The game bootstrap widens L3's interval.
  - The lineage has already fit these rows, which shrinks both arms' headroom.
- **The L2 exemption raises L1–L2** relative to the uniform recipe, under which the decay path makes an early
  collapse plausible.

## 10. Permissions requested, each for this card only

| # | Permission | Scope |
|---|---|---|
| 1 | **Card approval** | This card replaces revision 1 §7 and sets §8.2's L2 rule (§4.2). |
| 2 | **Narrow #53/#87 exceptions** | Two CPU fits on teacher labels (C6 and C9, 2,000 updates each), in one Stage L run, once. No other training. |
| 3 | **H-TB data reuse**, an exception to #177 beyond #210's H-MX-only scope | At build: the selection's row metadata (`game_id`, `ply`, `key`) to freeze the split, and the H-MX fit record's `tb.order_sha256` to check the reconstruction. At run: the 119,989 pool rows' labels, as written and verified against `ec28e768…`. No H-TB validation, H-OP or benchmark row is read or scored (#177, #178, #205, #206, #214, #232). |
| 4 | **Read-only CPU load of `5dafde11…`** | Once per arm, in separate processes. Nothing edited, moved or re-saved (#214). |
| 5 | **Model-free build** (gate `HDN_PILOT_AUTHORIZED = False`) | The pool and split builder with `split.json` frozen, the pilot fit loop (§4.1–4.2), the per-row scorer, the ablations, the game bootstrap, the analyser, the wrapper and the tests. The tests use tiny fake networks, the recipe-equivalence test, the L0-D test, a gate-open fake run, and mutation controls. Recorded in the ledger, then returned. |
| 6 | **The Stage L run**, separately, after the build | A clean launch tree, a one-line gate commit, the idle gate, BOINC quit and Unreal closed, and the wrapper once under 4 h. The pilot weights are written create-only under `~/twixt-cache/hard-deeper/pilot/`; they are never exported, played or reused (the full design starts fresh). |

**Not requested:**
- the GPU (#82), Node or ONNX Runtime;
- the teacher process, generation, labelling or any game;
- #52/#195;
- an export, any product change, deployment or push.

## 11. Constraints preserved

- **Untouched:**
  - Stage T's evidence and decision (#281);
  - revision 1's file;
  - the H-OP, H-TB and H-MX files and records, which are imported or read only as §10 states;
  - `5dafde11…`, `627c…`, `server/` and `HARD_MODEL_ID`.
- **Fixed now, not after any result:**
  - the arms and the start;
  - the pool, split rule and split;
  - the dose and order;
  - the L2 rule;
  - L0–L3 with their thresholds;
  - the bootstrap unit, count, seed and percentile;
  - L1-F's descriptive status;
  - the ceiling.
- **No rescue:**
  - no rerun, extra updates, other rows, a second seed, or the uniform-L2 variant after a STOP;
  - no promotion of L1-F or a single-block ablation to a gate, or of a failed gate to descriptive.
- **The deployed Hard keeps running. Nothing is pushed.**

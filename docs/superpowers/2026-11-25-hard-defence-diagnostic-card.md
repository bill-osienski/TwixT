# HARD DEFENCE DIAGNOSTIC — WHERE DOES HARD LOSE VERIFIED DEFENSIVE REPLIES? — CARD (revision 0, proposal only)

**Written 2026-11-25. PROPOSAL ONLY.** Nothing has been built, generated, loaded or run. No model load, search,
game, training or push is approved. The deployed Hard (`627c8d774df838a8`, protocol) keeps running. The completed
Hard-vs-teacher benchmark (ledger entry 85, #232) is not touched. Its openings, games and outcomes are not used.

**Diagnostic, not a strength test.** It locates where verified defences are lost: in the raw network, in search,
or in the move selector. It makes no strength claim and selects no fix. Each later step needs its own card.

---

## 1. Why

- Entry 85: twixtbot beat the new Hard in 513 of 600 games. As Black, the new Hard went 4–3–293 (score 0.018); as
  Red, 0.237. We have changed the training data but kept the architecture and the search fixed. We do not know
  whether missed threats come from what the network can represent, from where search puts its visits, or from the
  opening sampler.
- **Facts from the code that shape the design** (read 2026-11-25 at `3721cdf3`):
  1. **Red always moves first. There is no swap rule** (`twixt_state.py:144`, legality at `:186-210`). So Black is always the second
     player, and part of Black's 1.3% is a tempo handicap, not a defence defect.
  2. **Black-to-move inputs are transposed and colour-swapped** into a "side to move connects top–bottom" frame
     (`network.py` `canonicalize_batch`). Red and Black positions pass through the same weights. A Black-only raw
     failure can only come from context: the ply channel (ch 23), the attacker's extra peg, and which positions
     the network was trained on.
  3. **The policy logit is local.** The encoder is a 3×3 stem plus 6 residual blocks of two 3×3 convolutions
     (13 convolutions), with BatchNorm in eval mode. The policy head is a 1×1 conv, a gather at the move's cell and
     an MLP (`network.py:230-360`). So **a move's logit depends only on the 30 input channels within Chebyshev
     distance 13 of that move**. Mirror averaging (`mirror_inference.js`) maps windows onto mirrored windows and does
     not widen this. **The value head pools over the whole board**, so search can bring in distant facts through
     values; the prior cannot.
  4. **Connectivity planes** (ch 24-29) mark every peg whose bridge-connected group touches a goal edge
     (`twixt_state.py:451`). A distant change that alters a group's edge contact reaches the local window through
     these planes. A distant change that does not alter any local group's contact does not reach it.
  5. **The shipped selector** (`protocol_move.js`, `root_halving.js`, `readout_policy.js`):
     - plies 0-19: ProtocolMCTS (PUCT, 200 simulations), then a T 1.0 readout. The move is sampled in proportion
       to its visits;
     - from ply 20: root sequential halving over **only the 16 highest-prior legal moves**. A reply ranked 17th or
       lower by the prior can never be played from ply 20, whatever search would find.
  6. **No proven win for Red before ply 24.** Red needs pegs on rows 0 and 23. Each bridge spans at most 2 rows,
     so a winning chain needs at least 13 pegs, and Red's 13th peg is ply 24. Black-to-move fixtures with a
     proven defence before ply 20 therefore need a forcing sequence of at least 3 Red moves from a near-straight
     chain. They will be rare (§3.4).

## 2. Questions

- **Q1 (stage).** When Hard fails to play a verified defence, where is it lost?
  - **NET:** the prior ranks no acceptable reply in its top 16.
  - **SEARCH:** an acceptable reply is in the top 16, but search's own choice is not acceptable. That choice is
    halving's choice from ply 20, or the most-visited move before it.
  - **SAMPLER:** search's most-visited move is acceptable, but the T 1.0 readout samples a different move. This
    happens only on the plies-0-19 path.
- **Q2 (Black).** Is the miss rate higher for Black than on matched Red-to-move controls?
- **Q3 (reach).** Does the raw network fail cases where a distant change alters the correct local reply, while it
  passes local controls? Does that depend on whether the change reaches the move's 13-cell input window?
- **Q4 (sampler).** Before ply 20, how often does the sampler choose any acceptable reply?

## 3. Fixtures (fresh, model-free, frozen before any model load)

### 3.1 Source

- **Positions come from model-free play**, in a new seed namespace `hard-defence-diag/20261125`. Games are played
  by the repository's heuristic engine (`scripts/GPU/ai/heuristics.py` `evaluate_move`). Each move is chosen by a
  seeded softmax over heuristic scores, with ε = 0.25 uniform-random moves for variety.
- No network, teacher or Hard is consulted, so fixture choice cannot depend on the model being diagnosed.
- **Freshness:** a position is rejected if it is equivalent, under the four goal-preserving symmetries, to:
  - any position in the Hard-vs-teacher smoke or match games or their openings;
  - any position in the H5 tactics corpus or the `tactical_corpus` regression fixtures.

  Only position keys are computed. No outcome is read (#232).
- **One fixture per generated game per class**, so fixtures are not correlated within a game. No two fixtures may
  be equivalent.

### 3.2 Acceptable replies: exact, within a stated horizon

The defender is the side to move and the attacker is the other side. Only the product's game-end rule applies:
a win, or a draw when no legal moves remain. The fixture is labelled with two sets of replies:

- **L** = replies **proven to lose**. Every reply in L has a certificate.
- **A** = acceptable replies: every legal reply not in L.

A reply in A survives the horizon. It is not proven best. The direction is deliberate: a miss is counted only
when Hard plays a reply proven to lose, so misses are never over-counted.

| Class | Root condition | A (acceptable replies) | Tool |
|---|---|---|---|
| **L1 local threat** (control) | Attacker has an immediate win. Defender has none. A ≠ ∅. | The exact one-ply saving set D. | `h5_cap_completion.threats_against`, `h5_weakness_review.saving_moves_of` (H5 `classify`, exact) |
| **L2 two-move threat** | No immediate threat. The attacker has a move after which the defender's position classifies UNDEFENDABLE. | Replies after which the attacker has neither an immediate win nor any move to an UNDEFENDABLE position. Full width over attacker moves. | new, exhaustive; one pruning lemma (below), tested |
| **L3 forcing sequence** (ladders) | The attacker wins by threat-space search: every attacker move makes an immediate threat; the defender replies only from D, since any other reply loses at once; depth ≤ 12 attacker moves. | Replies with no TSS win and no L2 win | new; node cap 200,000 per root reply |

- **Admission:**
  - 1 ≤ |A| ≤ 8, so a random reply nearly always loses;
  - the root is not OWN_WIN;
  - **every** root reply is resolved, either proven lost or surviving the full horizon. A fixture with any
    unresolved reply (node cap hit) is discarded, not relabelled.
- **Pruning lemma (L2):** an attacker move can create a win within two attacker moves only if it lies within two
  knight moves of an attacker peg, or on or next to a goal row. It is checked against unpruned search on a seeded
  25% sample (C2). One disagreement stops the build.
- **Certificates** are verified by exhaustive replay. At every defender node, every legal reply is either a
  certificate branch or loses at once.

### 3.3 Distant-change pairs

- Start from an admitted L2 or L3 fixture P. Make one edit: **move one peg**, of either colour, so peg counts and
  side to move are unchanged. Links follow the rules. Both the old and the new cell must be at least 8 cells
  (Chebyshev) from every cell of A(P) ∪ A(P′).
- Re-solve. Keep P′ only if it passes admission and **A(P) ∩ A(P′) = ∅**, so the correct local reply changes.
- **Reach**, computed model-free on canonical (network-frame) inputs:
  - r = the smallest Chebyshev distance from any cell of A(P) ∪ A(P′) to any input cell whose 30 channels differ
    between P and P′.
  - **REACHABLE** (r ≤ 13): the change is in the window. Subtype **connectivity-only** when only ch 24-29 differ
    within 13 cells.
  - **BEYOND** (r ≥ 14): by §1 fact 3, the logits at every cell of A(P) ∪ A(P′) are identical in P and P′. The
    raw prior therefore orders the two positions' defences the same way and must fail at least one member of the
    pair. That failure is fixed by the architecture, not measured. BEYOND pairs measure only whether search
    rescues them.

### 3.4 Strata and quotas (targets; never relaxed)

| Stratum | Black to move | Red to move (controls) |
|---|---|---|
| L1, ply ≥ 20 | 32 | 32 |
| L2, ply ≥ 20 | 32 | 32 |
| L3, ply ≥ 20 | 32 | 32 |
| L3 opening band, ply ≤ 19 | 24 | 24 |
| Distant pairs (L2/L3), REACHABLE and BEYOND reported separately | 32 pairs | 32 pairs |

- **Red controls** are drawn independently from the same generator under the same rules. They are matched on
  class, ply band and |A| bin (1, 2-3, 4-8) by stratified selection, frozen before any load.
- **Generation budget:** 8 h of wall time, or 200,000 generated games, whichever comes first.
- A stratum with fewer than 12 fixtures is reported **UNFILLED** and excluded from decisions. No criterion is
  relaxed to fill it.
- **I expect the opening band and BEYOND pairs to be sparse** (§1 fact 6; a beyond-13 separation fits on 24×24
  only near opposite sides).
- **Twins (not scored):** each Black fixture's colour-transposed twin, used only for check C4.

## 4. Model-free checks, all before any model load

- **C1 — rules agree:**
  - every certificate and every L1 set is re-verified by the product's JavaScript rules (`server/gameLogic.js`),
    an implementation independent of the Python solver;
  - L2 survivor claims are re-verified the same way on a seeded 25% sample.
  - Any disagreement stops the build.
- **C2 — pruning lemma:** pruned and unpruned L2 agree on the 25% sample.
- **C3 — receptive field:** a randomly initialised network of the shipped class (`BoardEncoder` 128×6 plus
  `PolicyHead`; no trained weights) is used. A perturbation at Chebyshev distance 14 changes no logit at the
  centre, and one at distance 13 can. For every BEYOND pair, the random network's logits at A(P) ∪ A(P′) are
  bit-identical across P and P′.
- **C4 — encoding symmetry:** each Black fixture and its colour-transposed twin give byte-identical canonical
  inputs. If not, stop and report: an encoding asymmetry is itself a finding.
- **C5 — freshness and dedup** (§3.1). **C6 — admission** (§3.2) re-derived from the committed fixtures.
- **C7 — frozen analyser:** tested on synthetic measurement rows that make each decision rule (§6) fire and not
  fire. This includes a stratum below 12, which must report UNFILLED.
- **Then** the fixtures, certificates, reach table and analyser are committed and their sha256s recorded. Only
  then is a load requested.

## 5. Measurements (need a separate approval: they load the deployed Hard, but play no games)

- **Subject:** `627c8d774df838a8` through the shipped path: the ONNX graph from the product manifest,
  `MirrorAveragingInference`, and `protocolMove` at 200 simulations. It runs in a separate Node process from a
  launch worktree. The local product keeps running, and no port is used.
- **Seeds:** 8 (search, readout) pairs per position from the new namespace. Not a function of the fixture's class
  or label.
- **Per position:**
  - **M1, raw:** the mirror-averaged prior over legal moves. The rank of the best acceptable reply (r\*), the prior
    mass on A, and |A ∩ top-16|.
- **Per position and seed:**
  - **M2, search:** visit counts (sum 200). The visit share on A. Ply ≥ 20: the halving survivors per round and
    whether the final choice is in A. Ply ≤ 19: whether the most-visited move is in A.
  - **M3, shipped selector:**
    - Ply ≥ 20: the halving choice is the played move, and it is either in A or not.
    - Ply ≤ 19: q = the exact probability that the T 1.0 readout picks a move in A, from the visit counts
      (`sampleByTemperature`, including its 1e-8 terms). Q4 is answered from q directly.
- **M4, opening-path counterfactual (labelled, for Q4 if the opening band is UNFILLED):**
  - Applies to the Black and Red ply ≥ 20 L1–L3 fixtures.
  - The plies-0-19 code path is run: `ProtocolMCTS`, the same 200 simulations, then the T 1.0 readout, on the same
    position. It reports whether the most-visited move is in A, and q.
  - It answers "would PUCT plus T 1.0 skip a defence search found?". It does not show that this happens before
    ply 20 in play.
- **Determinism:** 10 positions are re-run with the same seeds and must be byte-equal, or the run is VOID.

## 6. Frozen interpretation (fixed now, before any load)

**Definitions:**

- For each (position, seed), the shipped move misses if it is not in A. At ply ≤ 19 the miss is 1 − q.
- A position's miss rate is the mean over its 8 seeds. A stratum's miss rate is the mean over its positions.
- **Intervals:** 95% intervals by cluster bootstrap over positions (10,000 resamples, fixed seed). For
  position-level binary quantities, Wilson intervals. Black − Red differences use Newcombe intervals. All are
  approximate.
- **Attribution:** each Black miss goes to exactly one stage, checked in this order:
  1. NET: r\* > 16;
  2. SEARCH: search's own choice is not in A;
  3. SAMPLER: the rest, on the plies-0-19 path only.

  Each stage's share of misses is reported per stratum.

**Decision rules.** Only filled strata (n ≥ 12) count, and several rules can fire.

| Rule | Fires when (Black fixtures unless stated) | Reading |
|---|---|---|
| **D0 NOT THE BOTTLENECK** | Miss rate ≤ 0.10 in every filled ply ≥ 20 class, each upper bound ≤ 0.20 | Hard plays verified defences. The losses lie beyond this horizon or elsewhere. |
| **D1 SAMPLER** | On the plies-0-19 path (the opening band if filled, otherwise M4, labelled counterfactual): SAMPLER ≥ 50% of misses, and the mean skip (1 − q where the most-visited move is in A) ≥ 0.20 with lower bound ≥ 0.10 | Search finds the defence, but sampling skips it |
| **D2 VISIT ALLOCATION** | In some ply ≥ 20 class: miss rate ≥ 0.20 and SEARCH ≥ 50% of misses | The prior ranks the defence, but search loses it |
| **D2c CANDIDATE CUT** | At ply ≥ 20: NET misses with the best acceptable reply ranked 17-48 make up ≥ 50% of misses | Halving's 16-move cut excludes defences that rank close to the cut |
| **D3 REACH** | Local NET-miss (L1+L2) ≤ 0.15, and either (a) REACHABLE pairs (≥ 12): raw pair-distinguish rate ≤ 0.50 and distant NET-miss − local NET-miss ≥ 0.20 with the Newcombe interval excluding 0; or (b) BEYOND pairs (≥ 12): search rescues both members in ≤ 50% of pairs | The raw network repeatedly misses distant-threat cases while passing local controls |
| **D4 GENERAL NET** | Local NET-miss (L1+L2) ≥ 0.25 | The prior misses defences broadly, local ones included. That is not a reach problem. |
| **D5 BLACK-SPECIFIC** | Black − Red miss ≥ 0.15 in a class, interval excluding 0 | A Black-only defect, from context (ply channel, extra peg, training coverage) because the inputs are canonical (C4) |
| **D5′ NOT BLACK-SPECIFIC** | \|Black − Red\| ≤ 0.10 in every filled class, intervals within ±0.20 | Black's low score is not explained by worse defence on matched threats |

- A question none of these decides is reported **UNRESOLVED at this size**.
- "Pair-distinguish" means the prior ranks each member's own best defence above the other member's defences.
- **Priority:** the firing rule whose stage holds the largest share of Black misses is named first.

## 7. Runtime and caps (estimates; the build and smoke derive them)

- **Model-free build** (generator, solver, JS verification, C1-C7, analyser and tests): generation capped at
  8 h of wall time (§3.4), CPU only. The solver's cost per position is unknown until it is built. The build
  reports it and the actual fills.
- **Measurement:** at most 368 positions (all quotas filled; fewer is likely).
  - Shipped arm: × 8 seeds = 2,944 searches.
  - M4: 192 × 8 = 1,536 searches.
  - At the smoke's 1.29 s per Hard search (entry 84), that is about 5,780 s (1.6 h), plus about 1 minute of raw
    forward passes.
- **Measurement smoke:** 10 positions (unscored), timing only.
  - LAUNCH_OK iff 1.5 × projection ≤ the cap.
  - Cap: TERM 14,390 s / KILL 14,400 s (4 h), never raised. A capped run is VOID, with no partial reading and no
    automatic retry.

## 8. What each outcome would justify (each only a proposal, with its own card)

| Outcome | Justifies | Does not justify |
|---|---|---|
| D1 | A search-setting test of the opening readout (temperature or switch ply), judged in games | Training changes |
| D2 | A visit-allocation investigation (PUCT and halving budgets, the defence child's value) before any setting change | Training changes |
| D2c | A search-setting test of halving's candidate count (16), judged in games | Architecture work |
| D3 | A **controlled architecture comparison**: same data, recipe and steps, with arms differing only in reach (for example global pooling in the policy head, or a deeper encoder). It needs a new card that meets #66's separation requirement first and does not revive the shelved capacity proposal. | Claims that reach limits strength |
| D4 | A training-coverage diagnostic: which defensive patterns the training positions contain | An architecture comparison on this evidence |
| D5 | A colour and context diagnostic (ply channel, training colour balance) | A Black-only fix without it |
| D5′ + D0 | Treating Black's score as tempo plus the general gap. The next work targets strategy beyond this horizon, not defence. | More defence-targeted training |

## 9. Prediction on record (mine, before any build; low confidence)

- **L1:** Black miss ≤ 0.10. Search sees an immediate loss, and blocks usually rank in the top 16.
- **L2:** miss 0.25-0.45, mostly NET, including candidate-cut cases.
- **L3:** miss ≥ 0.50, mostly NET. BEYOND pairs are mostly not rescued at 200 simulations.
- **Black vs Red:** difference < 0.10, so D5′, since the inputs are canonical.
- **Opening band:** UNFILLED (about 90%). On M4, the T 1.0 skip is about 0.3, so D1 fires counterfactually.
- **Reach:** REACHABLE pair-distinguish about 0.5-0.6; D3 about a 35% chance.
- **D0:** about a 15% chance.

## 10. Approvals and constraints

- **Stages, each separately approved:** (1) this card; (2) the model-free build; (3) the measurement smoke and run
  (a load of the deployed Hard; no games, teacher or training); (4) the analysis.
- **Gates:** a new `HARD_DEFENCE_DIAG_*_AUTHORIZED` gate file, closed, is created in the build.
- **No twixtbot use**, so no #52/#195 exception is needed.
- **Not touched:** the benchmark evidence and analysis (entry 85, #232), the stale H-OP and H-MX tests, the
  deployed product.
- **Limitation:** fixtures from heuristic play show mechanisms, not how often each occurs in Hard's real losses.
  Frequency would need game-derived positions, which this card excludes to keep the positions fresh.

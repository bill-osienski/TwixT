# DOES THE TEACHER USE DISTANT BOARD INFORMATION THAT HARD'S RAW POLICY CANNOT? — PROBE CARD (revision 1)

**Written 2026-11-30, at the user's request, after the F1 pilot of the whole-board context card stopped at
STOP_INFEASIBLE (ledger Post-closure entry 98, #260). Revision 1 the same day, with the user's approval of the design
and the model-free build (revision 0 was `35ce2132…`).** Only the model-free build and its fake-inference tests are
approved. Feasibility, construction, both model loads and scoring are held. The deployed Hard (`627c8d774df838a8`,
protocol; pids 16291/16299) keeps running. Each stage in §7 needs its own approval.

**Changes in revision 1** (the user's clarifications; the sample size, the margins and the verdict thresholds are
unchanged):

1. **The teacher's readout is the raw `ml` output of the pinned `eval_one` call** (§1): taken directly from
   `ev.eval_one(naf.NetInputs(tb))` on the label path's teacher object, not through `TwixtbotTeacher.evaluate` (which
   softmaxes and reads the value). The position is built by the label path's own replay methods and read through
   `twixtbot_adapter`'s coordinates; the value output is discarded unread. A/B indexing is tested for both colours and
   both orientations with fake logits laid out by twixtbot's own `naf.policy_index_point`. Mirror-averaged rankings stay
   descriptive.
2. **Exactly 200 distant items, 16 unchanged controls and 16 local controls are frozen before scoring** (§2.5).
   **The lockstep wording is resolved:** at most 4 of the 200 distant items (2%) may be dropped at lockstep; 5 or more
   is VOID. **Any control that fails lockstep, or fails its control check, makes the run VOID** (§4). Every lockstep
   check, for every item, both positions and both orientations, finishes, with no network loaded, before either
   network scores anything. The bounds use the actual admitted distant count N (196-200).
3. **Feasibility prices the full construction from all three streams** (§3), JavaScript checks included, and reports
   yield and projected time by stream. A stream that yields no usable item makes the full projection unestablished
   (PROJECTION_NOT_ESTABLISHED), not FEASIBLE.
4. **The teacher exception applies to the scoring stage only** (§7).

**This card does not reopen the context card.** The flip-pair line stays closed (#260): no forced-win certificates,
no solver verdicts, no F2/F3, no six-hour generation, no fit and no match here. The F1 pilot's games are not used.

## 0. The question, and what it isolates

- **The question:** when one distant opponent move changes and nothing near two candidate replies changes, does the
  teacher's preference between the two replies move, while Hard's raw preference cannot?
- **Why Hard's raw preference cannot move** (card 2026-11-30 §0; `scripts/GPU/alphazero/network.py`, `PolicyHead`):
  a move's raw logit is a function of the encoder features at that move's cell. Those features see ±13 cells of the
  30 input planes (one 3×3 stem and twelve 3×3 convolutions). The connectivity planes (24-29) carry non-local
  information into that window, so the window check below covers all 30 planes, connectivity included. If every
  plane is identical within ±13 of A and of B in both positions, Hard's raw logits at A and at B are the same
  function of the same numbers in both positions.
- **The teacher:** twixtbot-ui `83749f23`'s raw network (`six-917000`). Its per-cell policy head sits on 20 blocks of
  5×5 convolutions, a receptive field of ±82, so it can see the whole board.
- **What a positive result establishes:** the two networks respond differently to the same distant change; the
  teacher's preference between nearby candidates depends on distant information in a material share of positions.
- **What it does not establish:** that the teacher's shifts are correct, that using them would improve Hard's play,
  or anything about strength. Those need a later test under its own card.

## 1. Networks and readouts

- **Hard (raw):** the deployed network file `models/627c8d774df838a8/model.onnx` (+ `.data`; manifest sha256s
  `3beaeed1…` / `cf78b17f…`), loaded read-only in a **separate** Node process with the product's runtime
  (onnxruntime-node 1.23.2) and the product's encoder (`TwixtState.toTensorHWC`). The running server is not touched.
  The readout is the ONNX output `policy_logits` at A and B, identity orientation. Each position is evaluated once
  through the product's own `MirrorAveragingInference` over the product's own `AlphaZeroInference`: exactly two ONNX
  runs (the position, then its mirror). A recording wrapper around the session keeps each run's raw logits; the first
  run gives the single-orientation readout, the second the mirrored cells, and the product's averaging gives the
  mirror-averaged priors. Hard's value output is not read. Implemented in `tests/hdd/hcs_hard_score.mjs`.
- **Teacher (raw):** the pinned network (`model/pb`, weights sha256 `1958f847…`, saved model `e0c2b882…`), loaded as
  the H-TB label path loads it (`htb_pilot.TwixtbotTeacher(rt)`, i.e. `NNEvaluater`, rotation off), CPU TensorFlow in
  the pinned teacher venv (Python 3.13.15, TensorFlow 2.21.0, NumPy 2.5.2; checked before anything is imported, as in
  `htb_bench_teacher.env_mismatches`). **The readout is the raw `ml` of `pw, ml = ev.eval_one(naf.NetInputs(tb))`**,
  read at `twixtbot_adapter.policy_index(colour, A)` and `(colour, B)` in the teacher's native frame; in the reflected
  position at the reflected cells. `TwixtbotTeacher.evaluate` is not used (it softmaxes and reads the value); `pw` is
  discarded unread. The twixtbot position is built by the label path's replay methods (`TwixtbotTeacher.new_game`,
  `play`, `divergences`, i.e. `twixtbot_adapter.rc_to_xy` and `state_divergences`). Implemented in
  `scripts/GPU/alphazero/hcs_teacher.py`.
- **The gap**, per network and position: g(P) = logit(A) − logit(B). Within one softmax this equals
  log p(A) − log p(B), whatever the normaliser. **The pair statistic:** Δ = g(P₂) − g(P₁), single orientation.
- **Mirror-averaged readouts (descriptive only, §5):** Hard's as the product computes it (`server/mirror_inference.js`:
  the mean of the two separately normalised softmaxes); the teacher's as the label path computes it (legal softmax
  on the position and on its reflection, averaged). These can change across a pair for both networks, because
  each orientation's normaliser sees the distant change.

## 2. The items (model-free; frozen before any model is loaded)

### 2.1 Sources

- Fresh games from the diagnostic's model-free heuristic player (`hdd_generate.choose`, unchanged), seeded by
  sha256 of `hard-context-sensitivity/<freeze date>/<stream>/<colour>/game <i>`. Three streams: `distant`, `same`,
  `local`. Colours alternate red, black by game index. Namespaces differ from every earlier card's; no F1 pilot game
  or benchmark opening is used.
- **One item per game.** In each game a ply t is drawn (seeded) uniformly from [20, min(120, L − 1)], L the game
  length (games shorter than 21 plies yield nothing). P₀ is the position after t moves; the opponent O is to move;
  D (the side that will choose between A and B) moved last.

### 2.2 The two candidates A and B (no model scores)

- C = empty cells legal for D that lie within Chebyshev 3 of D's last peg or of O's last peg in P₀ and are a knight's
  move from at least one D peg (a cell where D could extend a structure).
- A and B are drawn (seeded) uniformly without replacement from C. If |C| < 2 the game yields nothing.

### 2.3 Distant pairs (stream `distant`, 200 items)

- F = empty cells legal for O at Chebyshev ≥ 14 from both A and B, each a knight's move from at least one O peg (a
  substantive distant move that extends O's structure).
- (x₁, x₂) is drawn (seeded) uniformly from distinct pairs in F. P₁ = P₀ + x₁, P₂ = P₀ + x₂.
- **Every check must pass** (cheapest first; the first failure is counted, and the next draw is tried; up to 20
  (x₁, x₂) draws per (A, B), up to 10 (A, B) draws per game):
  1. **legal:** both moves legal by our rules; neither P₁ nor P₂ is finished; same ply, D to move in both; A and B
     empty and legal for D in both;
  2. **distance:** Chebyshev(xᵢ, A) ≥ 14 and Chebyshev(xᵢ, B) ≥ 14 for i = 1, 2;
  3. **window:** all 30 planes identical (exact float equality) at every cell within ±13 of A and of B, in the
     identity orientation and, under `mirrorBoardHWC`, around the mirrored cells. Computed in Python
     (`TwixtState.to_tensor`) during construction, then re-checked on the product's JS encoder for every frozen item;
     an item the JS check rejects is dropped and counted.
- **Dedup:** by symmetry-canonical state key of P₁ and of P₂ across all items; a repeat is dropped.

### 2.4 Controls

- **Unchanged-position controls** (stream `same`, 16 items): built as §2.3 but with x₂ = x₁, so P₂ = P₁. The two
  positions are evaluated in separate calls at different places in the evaluation order. Both networks must return
  |Δ| ≤ 1e-6. They check determinism and the pairing.
- **Local-change controls** (stream `local`, 16 items): x₁ and x₂ distinct empty cells legal for O within
  Chebyshev 3 of A (neither equal to A or B), drawn seeded; check 1 only. The window differs by construction. Hard's
  |Δ| must exceed 1e-3 on at least 14 of 16: the measurement must see a change where one exists. They also give a
  descriptive scale for both networks' responses to a nearby change.

### 2.5 Freeze

- Each stream takes its first 200 / 16 / 16 successes in game-index order (completed prefix; game cap 2,000 per
  stream). Success means passing the Python checks and the product's JS check; an item the JS check rejects is
  dropped, counted and replaced by later games, so **exactly 200 / 16 / 16 items are frozen**. A stream that reaches
  its game cap first stops the construction (STOP_QUOTA); nothing is frozen. The frozen `items.json` holds every item's move list for P₁ and P₂, A, B, x₁, x₂, the colour, the stream
  and the check record; its sha256, the per-step rejection counts, the scoring code and the analyser are committed
  **before any model is loaded**.
- **Teacher lockstep, before either network scores** (revision 1): the scoring stage starts with a separate process
  that loads twixtbot's runtime modules but not the network, and replays every position of every item, as recorded
  and reflected, into twixtbot's game with the label path's divergence check (`TwixtbotTeacher.divergences`: pegs,
  bridges, side to move, legal-move sets, winner and ply equal), plus D to move, A and B legal, and the reflected
  replay equal to R of the position. Only when every check has finished is the admission decided:
  - **any control (unchanged or local) that fails lockstep: VOID**, and no network is loaded;
  - **distant items: at most 4 of 200 (2%) may be dropped; 5 or more: VOID**, and no network is loaded;
  - otherwise Hard scores the admitted items, then the teacher, in the same seeded order.

## 3. Feasibility check (model-free, before construction)

- A separate namespace (`…/feasibility`), never part of the sample: 40 games of the `distant` stream and 10 games
  each of `same` and `local`, every Python item then checked by the product's JS check exactly as in construction.
- **Reported by stream:** games tried, Python items, JS rejections, usable items, yield (usable items per game),
  rejections by step (per game: no band, no candidates, no far or local cell, legal, distance, window, duplicate;
  and per attempt), Python seconds and JS seconds, and the **projected time to that stream's quota**:
  quota × (the stream's Python + JS wall time) / (its usable items).
- **The full projection** is the sum over the three streams. **If a stream yields no usable item, the full
  projection cannot be established from the pilot**, and the record says so.
- **Verdict:**
  - **FEASIBLE** iff the distant yield is ≥ 0.25 (200 items within 800 games), every stream's projection is
    established, and the full projection is ≤ 30 min;
  - **STOP_INFEASIBLE** if the distant yield is < 0.25, the full projection is > 30 min, or the cap is reached;
  - **PROJECTION_NOT_ESTABLISHED** if neither applies but a stream yielded no usable item.
  Anything but FEASIBLE: no construction, no model load.
- **Cap:** 10 min wall (wrapper ceiling TERM 690 s / KILL 700 s). Expected well under a minute: no solver is involved
  (heuristic games take about 0.2 s each; the window check is milliseconds).

## 4. Measurement and decision rule (fixed now)

- **Margins (in nats, set before any score):**
  - **material shift:** |Δ_T| ≥ log 2 (the odds of A against B change by at least a factor of 2);
  - **reversal:** g(P₁) and g(P₂) have opposite signs and |g(P₁)| ≥ 0.2 and |g(P₂)| ≥ 0.2. Near-ties (either
    |g| < 0.2) never count as reversals; a reversal implies |Δ| ≥ 0.4.
- **Validity (any failure: VOID, no verdict):**
  - **Hard premise:** |Δ_H| ≤ 1e-3 on every distant item (the tolerance allows only for kernel rounding; it is
    small against both margins). A failure means the window argument or the construction is wrong; it is reported
    with the item.
  - **any control that fails** (revision 1): a control dropped at lockstep; an unchanged-position control with
    |Δ| > 1e-6 for either network; the local-change controls failing §2.4's rule (Hard's |Δ| > 1e-3 on at least 14
    of 16, unchanged);
  - more than 4 of the 200 distant items (more than 2%) dropped at lockstep;
  - runtime pins as §1; a missing or non-finite logit.
- **Statistics on the N admitted distant items (196 ≤ N ≤ 200):** S = teacher material shifts, R = teacher reversals.
  The same counts for Hard are reported (expected 0 by construction).
- **Verdict** (one-sided 95% Clopper-Pearson bounds on S/N and R/N, computed on the actual N):
  - **CONTEXT_SIGNAL** iff lower(S/N) ≥ 0.10 **and** lower(R/N) ≥ 0.02. At N = 200: S ≥ 28 and R ≥ 8.
  - **SMALL** iff upper(S/N) < 0.10. At N = 200: S ≤ 12.
  - **UNRESOLVED** otherwise. No top-up, no second sample.
- **What each verdict permits:**
  - CONTEXT_SIGNAL: a separate architecture-fit card may be drafted for review (it would need its own #66 handling,
    reuse permissions and approvals; this card grants none).
  - SMALL or UNRESOLVED: no architecture fit on this evidence; the line stops.
- **Planning** (`docs/superpowers/evidence/hard-context-sensitivity-planning/power.py`, output committed; exact
  binomial; planning approximation stated in its docstring):

  | true share S / R | P(CONTEXT_SIGNAL) at N = 200 | P(SMALL) |
  |---|---:|---:|
  | 0.05 / 0.01 | 0.000 | 0.796 |
  | 0.10 / 0.02 | 0.010 | 0.032 |
  | 0.15 / 0.03 | 0.221 | 0.000 |
  | 0.15 / 0.05 | 0.600 | 0.000 |
  | 0.20 / 0.04 | 0.548 | 0.000 |
  | 0.20 / 0.06 | 0.911 | 0.000 |
  | 0.25 / 0.08 | 0.992 | 0.000 |

  N = 300 changes little (e.g. 0.20 / 0.06: 0.973), so the sample stays at 200.

## 5. Reported alongside the verdict (descriptive, not deciding)

- Distributions of |Δ_T| and |Δ_H| (quantiles), by colour of D and by ply third; the same on local controls, so the
  distant response can be read against a nearby one.
- **Mirror-averaged rankings, separately for each network:** the number of distant items where the mirror-averaged
  order of A and B differs between P₁ and P₂ (with the 0.2-nat tie margin applied to the log ratio), and the
  distribution of the change in the mirror-averaged log ratio. For Hard this is the normaliser effect the context
  card's revision 1 corrected (#258); it is not distant-information use by the raw policy.
- Whether the teacher's top-1 move among our legal moves is A, B or another cell in each position (counts only).
- Timing for each stage; the dropped and deduplicated counts.

## 6. Reading the result

- CONTEXT_SIGNAL: the teacher's relative preference between nearby candidates depends materially on a single distant
  opponent move in at least about 10% of such positions (lower bound), with real reversals; Hard's raw policy is
  blind to the same change by construction. That is a difference in how the networks use context.
- It is not evidence that the teacher's shift is right in a given position, that the shifts are a cause of the
  teacher's results against Hard, or that an architecture change would learn them or improve play.
- SMALL: one distant move rarely moves the teacher's preference by a factor of 2 between nearby candidates. It is not
  evidence that whole-board context never matters (other kinds of distant change, other candidate choices).
- The items are model-free heuristic-game positions and model-free candidates; the teacher's sensitivity on positions
  from strong play may differ.

## 7. Stages, caps and permissions

1. **Card review** (now).
2. **Model-free build and tests:** constructor, JS window re-check, scoring entry points with fake networks, the
   analyser; closed gates for feasibility, construction and scoring (`scripts/GPU/alphazero/hcs_authorization.py`);
   the feasibility wrapper. The construction and scoring wrappers are built with those stages' approvals. Tests include a planted far change that does touch a
   window (rejected), a connectivity-plane change inside the window (rejected), a fake teacher with a known Δ, a fake
   Hard that leaks distant information (premise VOID), and determinism controls.
3. **Feasibility** (§3; model-free; cap 10 min).
4. **Construction and freeze** (§2; model-free; cap 30 min). The frozen items, rejections, scoring code and analyser
   are committed before step 5.
5. **Scoring, once** (cap 15 min wall; TERM 890 s / KILL 900 s): the teacher lockstep for every item with no network
   loaded, the admission (§2.5), then Hard, then the teacher, on the frozen positions in one seeded order (identity
   and reflected orientations; at most 2 × 2 × 232 = 928 ONNX runs and 928 teacher evaluations), then the frozen
   analyser (`scripts/GPU/alphazero/hcs_analyse.py`). Projected about 2 min (the teacher's load about 10 s; label-path
   evaluations about 0.03 s each in entry 65's run).
6. **Report and ledger.**

**Permissions needed:**

- **A narrow #52/#195 exception for the teacher, for the scoring stage only** (revision 1): load the pinned
  twixtbot network (as §1) once, in the scoring stage only, to evaluate exactly the frozen probe positions (at most 928 evaluations, identity and reflected), and use
  twixtbot's game module for the lockstep check on those positions. No games, no search, no anchor use, no labels
  written for training, no other positions, no re-run. #229 and #232 are untouched (the benchmark's games and
  openings are not used).
- **A read-only load of Hard's deployed network file** (`627c8d774df838a8`) in a separate Node process at step 5.
  The deployed server is not stopped, restarted or queried.
- #260 is kept: no F1 pilot game, no flip pair, no certificate, no context-card stage.

## 8. Prediction on record (before anything is built; low confidence)

- Feasible: P about 0.9; distant yield per game about 0.6.
- Hard premise holds on every item: P about 0.95 (max |Δ_H| well under 1e-5).
- Teacher: median |Δ_T| about 0.15 nats; S/N about 0.15 (plausible range 0.05-0.35); R/N about 0.04.
- Verdict: CONTEXT_SIGNAL about 0.40, UNRESOLVED about 0.35, SMALL about 0.20, VOID about 0.05.

## 9. Not to do under this card

Change the margins (log 2, 0.2), the bounds (0.10, 0.02), N, the controls' sizes or tolerances, the candidate or
far-cell rules, the window radius or the ply band after any item or score is seen; score a position not in the
frozen file; top up, rerun or re-score; read the teacher's value output; use the items, scores or positions for
training or as an evaluation set of a fit; treat CONTEXT_SIGNAL as evidence of correctness or strength, or SMALL as
evidence that whole-board context never matters; draft or run an architecture fit, a match or an export without its
own card and approval; stop or restart the deployed Hard; or push.

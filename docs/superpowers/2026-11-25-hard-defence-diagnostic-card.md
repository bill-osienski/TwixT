# HARD DEFENCE DIAGNOSTIC — WHERE DOES HARD LOSE VERIFIED DEFENSIVE REPLIES? — CARD (revision 4)

**Written 2026-11-25. Model-free build APPROVED from revision 1 (`80748ed9`), with the clarifications below.**
Generation, labelling, C1–C7 and the analyser may run (CPU, no trained weights). No model load, search of Hard,
game, training or push is approved. The deployed Hard (`627c8d774df838a8`, protocol) keeps running.
The completed Hard-vs-teacher benchmark (ledger entry 85, #232) is not touched. Its openings, games and outcomes are
not used.

**Diagnostic, not a strength test.** It locates where verified defences are lost: the raw network, the shipped
priors, search, or the move selector. It makes no strength claim and selects no fix. Each later step needs its own
card.

**Revision 1 (the user's review, 2026-11-25).** Revision 0 was `a1bcb92f` (commit `0147d029`). Changes:

1. **Raw logits are separated from the shipped priors.**
   - The 13-cell limit applies to each candidate's raw logit in a single network evaluation.
   - The product averages two softmax distributions, one per orientation. Each softmax is normalised over the
     whole board, so changes elsewhere can change the averaged ranking.
   - Both orientations' raw logits and the shipped priors are now recorded separately.
   - The claim that a BEYOND pair guarantees a shipped-prior miss, or can measure only search rescue, is
     withdrawn.
   - Every pair is replay-checked from the empty board. A pair that fails is labelled SYNTHETIC and reported
     separately.
2. **Attribution follows the actual search path.**
   - From ply 20: the defence is checked against the actual first halving round, and the round where it drops out
     is recorded.
   - Before ply 20, and in M4: PUCT has no top-16 cutoff. The visit leader and the sampler's exact probability
     separate search failures from sampler failures. M4 stays explicitly counterfactual.
3. **Fixture labels are verified before any miss rate is trusted.**
   - L2's pruning rule now has a proof (Lemma 1). An independent implementation re-derives every accepted
     fixture's full reply partition.
   - The 25% unpruned comparison is kept only as a regression check.
   - Surviving L3 replies are described by the forcing sequences the solver covers.
   - Uncertainty keeps both members of a distant pair together.
4. **Conclusions are narrowed.**
   - Red's earliest possible completed win is ply 24, but a forced sequence can begin earlier.
   - A Black–Red difference identifies a disparity on these fixtures, not its cause.
   - Broad network misses do not isolate training data as the cause.
   - Low miss rates clear only the tactics tested.

**Revision 2 (the user's build approval, 2026-11-25; recorded before any generation).** Revision 1 was `8fe3fcd5`
(commit `80748ed9`).

*The user's clarifications:*

1. **C4 twin.** The synthetic Red twin maps every peg and link by the shipped 90° clockwise rotation
   (r, c) → (c, 23 − r) and swaps colours. Red is to move, and the original ply is preserved. C4 checks the canonical
   inputs and the mapped move coordinates against that transform (§4).
2. **Solver order.** At every attacker node the solver checks terminal states, then immediate attacker wins, and
   only then applies Lemma 1, whose premise is that no immediate attacker win exists (§3.2). The independent
   JavaScript verification of every accepted reply partition is kept.
3. **D3b, PUCT misses, empty strata.**
   - D3b's "hits both members" uses the same eight seed pairs on each member of a pair (§6).
   - A PUCT LEADER miss records whether the defence was ever visited (§6).
   - An empty set of filled strata yields UNFILLED, never a D0 or D5′ clearance (§6).

*Corrections found while reading the code for the build:*

4. **Fact 2 was wrong.** Black-to-move inputs are rotated 90° clockwise, (r, c) → (c, 23 − r), and colour-swapped
   (`network.py:113-120`; the same rotation is ported into the ONNX graph by `export_onnx.py`
   `OnnxAlphaZero._canonicalize_board`). They are not transposed.
5. **Fact 7 understated the opening band: it cannot be filled.**
   - Every F12 attacker move must leave an immediate win, so the attacker must be one peg from a 13-peg chain.
   - Red's 12th peg is at ply 22, so no Black-to-move fixture of any class exists before ply 21 (L1: before ply 23).
   - Black's 12th peg is at ply 23, so no Red-to-move fixture exists before ply 22.
   - So the opening band (ply ≤ 19) is **UNFILLED by construction**, and D1 can be read only on M4
     (COUNTERFACTUAL). The generator still scans those plies; the build reports the zero.
6. **Ply cap.** The product also draws at ply 600 (`gameLogic.js` `MAX_PLIES`). Fixtures are admitted only at
   ply ≤ 560, so no labelled line (at most 24 further plies) reaches the cap.
7. **Build parameters the card left open**, fixed here before generation (§3.1, §3.4):
   - generator temperature;
   - ply bands for matching;
   - the selection order;
   - the pair search budget.

*Revision 2 addendum (measured on trial games at indices ≥ 1,000,000, outside the production range; recorded
before generation).*

8. **Pair prefilter and budget.**
   - The prefilter now compares, for every peg within 7 cells of A(P), its component's goal contact in P and in
     P′. This is the card's rule; the first implementation also counted changes in how those pegs were grouped.
   - The 12 labelled edits are spread across moved pegs, at most 2 per peg, still in record-index-then-cell order.
   - On 48 trial fixtures, none of 448 labelled edits gave a disjoint A(P′): 380 left A overlapping and 66 removed
     the threat. **Distant pairs are therefore expected to be UNFILLED**, which would leave D3 and D3b unanswered
     at this size.
9. **Wall deadline.** A game whose pair search is cut short by the 8 h deadline ends the prefix. That game and all
   later ones are excluded, so the deadline can never alter a recorded game.
10. **Solver speed.** These are exact reductions, all tested against the reference rules
    (`tests/test_hdd_solver.py`):
    - A new winning move must lie on, or link to, a component touching each goal its own component lacks.
    - Components are cached per colour.
    - When L3 is already taken in a game, the 12-move search is skipped for later positions; this leaves the first
      L1 and L2 positions unchanged.

**Revision 3 (the user's decision, 2026-11-27; recorded before the six are run).** Revision 2 was `af259cc5…`
(commit `4d5e92ed`). Two C2-JS runs, each capped at 4 h (ledger entries 86 and 87), verified 188 of the 194 record
ids with 0 disagreements. The six still unverified are all L3: `black/game 244/L3`, `black/game 28/L3`,
`black/game 462/L3`, `black/game 85/L3`, `red/game 570/L3` and `red/game 77/L3`.

11. **Finish C2 on exactly these six, with no wall cap.**
    - For these six only, the 4 h C2-JS cap (§7, §10) is replaced: the run goes to completion.
    - The frozen fixtures, labels and certificates, and the 188 completed results, are not touched.
    - The solver's logic and the acceptance criteria are unchanged. A record is verified iff its JS replay matches
      the stored pegs and links, the JS class equals the stored class, the JS partition (L, A) equals the stored
      one, and every certificate in L replays (`hdd_verify.mjs` `verifyItem`).
12. **Resumable checkpoints at completed root replies** (`tests/hdd/hdd_verify_resume.mjs`).
    - The verifier `tests/hdd/hdd_verify.mjs` keeps its `3e7d4fcb` bytes plus one appended line exporting `Search`,
      `certOk`, `HORIZON` and `OTHER`. The driver imports the verifier's own functions.
    - Each record runs as one `meta` unit (replay and class, as `verifyItem`) and a set of workers that claim its
      legal root replies one at a time (an exclusive claim file per reply). Each reply is decided exactly as
      `partition()` decides it, and, if it is in the stored L, its certificate is replayed exactly as `verifyItem`
      replays it. One fsynced checkpoint line is written per completed reply.
    - `Search` is exact: its transposition tables and killer moves change only the move order and the node count,
      never a reply's verdict. So a resumed worker, which starts a fresh `Search`, decides each reply the same way.
      Only the reported node count and seconds can differ from an uninterrupted single-process run.
    - A record's result is assembled only when every legal root reply has exactly one checkpointed verdict (or
      agreeing duplicates) and the meta unit is done. A line from another verifier sha is refused.
    - Tests (`tests/test_hdd_c2js_finish.py`), on records the committed runs already verified, into temporary
      directories: an uninterrupted single worker reproduces the committed result, node count included; workers
      SIGKILLed mid-run, with a torn line appended, then resumed, give the same partition and certificate verdict;
      so do repeated stop-and-resume with a fresh `Search` before every reply.
13. **Monitoring and stops.**
    - Shared queue of 12 Node processes (heap limit 4,096 MB; a worker drops its `Search` between replies above
      1,536 MB of heap). Meta units first, then eight workers per record, round-robin over the records. A worker
      exits when its record has no unclaimed reply left, freeing its slot for another record.
    - Progress (replies decided per record, the slowest reply) and resource use (per-process CPU time and RSS,
      system free memory) are written every 60 s.
    - The run stops on any of these, killing running jobs and starting nothing new, with the checkpoints kept:
      - **DISAGREEMENT**: a checkpointed verdict differs from the stored label, or a certificate fails;
      - **CRASH**: a job exits non-zero;
      - **STALL**: a live job's CPU time does not advance for 10 minutes;
      - **MEMORY**: system free memory below 10%.
    - A stop is reported to the user and is not retried automatically. Resuming from the checkpoints after a stop
      needs the user's approval. A disagreement stops the build (§4 C2).
14. **Completion.**
    - Create-only evidence: `checks/c2js_final.json` (this run) and `checks/c2js_combined_final.json`.
    - The three runs together must cover all 194 record ids exactly once, with no disagreement. Only then is C2
      complete.
    - The measurement (§5) still needs its own approval. §6 is unchanged, and L3 stays a full stratum.

**Revision 4 (the user's measurement-tooling approval, 2026-11-27; recorded before any load).** Revision 3 was
`147f0416…` (commit `47a13ed9`). C2 is complete (ledger entry 88: 194 of 194 ids, each exactly once, no
disagreement). The user approved building the measurement driver, its timing calculation and its launch wrappers from
`f070417b`, tested on fake inference, with both gates kept closed. The fixtures, labels, certificates, analyser and
§6 decision rules are unchanged; the full L1–L3 diagnostic stays; M4 stays COUNTERFACTUAL. The details below are fixed
before any model is loaded (driver `tests/hdd/hdd_measure.mjs`).

15. **Verified before any weights load** (any miss refuses, and nothing is loaded):
    - the stage's gate is open, and `--kill-s` is this card's ceiling;
    - this card (revision 4) and the frozen analyser `hdd_analyse.py`, by sha256;
    - `fixtures.json`, `certificates.json.gz`, the three C2-JS run records and `c2js_combined_final.json`, by
      sha256, each committed and unchanged at HEAD;
    - coverage, **recomputed** from the three run records: every one of the 194 ids verified exactly once (replay,
      partition and certificates), and that set equal to the fixtures' 194 ids;
    - every position replays from the empty board to its stored pegs, links, side to move and ply;
    - the deployed Hard pin: `HARD_MODEL_ID` is `627c8d774df838a8`; the product resolver validates its manifest and
      both artifact files; the manifest, graph and weights hash to the values pinned in the driver (the graph and
      weights hashes are entry 84's); onnxruntime-node is 1.23.2.
    - Only then is the model loaded, as the product loads it: `AlphaZeroInference` with `assertSessionContract`,
      wrapped in `MirrorAveragingInference`.
16. **Positions and arms.**
    - The 194 records: the 192 stratum fixtures, then both members of the one distant pair, in fixture order.
    - M1 and the shipped arm (8 seed pairs) run on all 194: 1,552 searches. Every position is at ply ≥ 54, so the
      shipped arm is always root halving.
    - M4 runs on the 192 stratum fixtures (§5 M4; §7's 192 × 8): 1,536 searches. The pair's members are not stratum
      fixtures.
17. **Seeds.** Seed pair s (s = 0–7): search = the first 12 hex digits and readout = the next 12 of
    sha256(`hard-defence-diag/measure/20261127/seed <s>`). The same eight pairs are used at every position and in
    both arms, so they are not a function of a fixture's class, label or id, and D3b's same-seeds rule holds.
18. **M4's code path.** `ProtocolMCTS` (200 simulations, c_puct 1.5, search stream), then `sampleByTemperature` at
    T 1.0 on the readout stream: exactly `protocolMove`'s plies-0–19 branch, run at these ply ≥ 20 positions.
    - q = the sum over A of P(i), where P(i) is the length of the interval of r ∈ [0, 1) that the readout's
      cumulative loop assigns to move i, computed in doubles with the same logs, exps and `pySum`. The last move also
      takes every r above the final cumulative sum.
    - The realised readout sample is recorded as the choice (D3b's hit).
19. **M1.**
    - For each orientation, the base inference gives the raw logits (`evaluateRaw`) and the softmax (`evaluate`). The
      mirror's values are mapped back to the original cells by index.
    - The shipped prior comes from `MirrorAveragingInference.evaluate`. Each prior, and the value, must equal the
      float32 mean of the two orientations' values.
    - A failed check, or any non-finite logit, prior or value, makes the stage VOID.
20. **Determinism (§5).**
    - The 10 positions are the first 10 of the 192 stratum fixtures by sha256(`…/determinism/<id>`).
    - After the main pass they are re-run on a freshly loaded session from the same verified artifact, with the same
      seeds: M1 and all 8 seeds of both arms, which is 160 searches.
    - Every repeated row must be byte-equal to the first, excluding its seconds. If not, the run is VOID.
21. **Smoke (§7): 10 positions, timing only.**
    - The positions are the first 10 of the 192 stratum fixtures by sha256(`…/smoke/<id>`).
    - Each runs M1, 8 shipped searches and 8 M4 searches, 160 searches in all, exactly as in the run.
    - Its record holds timing only (startup, load, and per-measurement seconds). No move, round, visit count, logit,
      prior, q or choice is written or reported.
    - Ceiling: TERM 3,590 s, KILL 3,600 s. A capped smoke is VOID and is not retried.
22. **Pricing.**
    - P = startup + load + (194 + 10) · t_M1 + (1,552 + 80) · t_shipped + (1,536 + 80) · t_M4. The t's are the
      smoke's means, and the counts are derived from `fixtures.json`.
    - LAUNCH_OK iff 1.5 · P ≤ 14,400 s. The run's cap is unchanged: TERM 14,390 s, KILL 14,400 s, never raised.
    - Before the smoke, at entry 84's 1.29 s per Hard search: 3,248 searches is about 4,190 s, and 1.5 × that is about
      6,285 s (M1 and startup excluded). This supersedes §7's 368-position estimate.
23. **Launch wrappers.**
    - Each is derived from the Hard-vs-teacher benchmark's reviewed wrapper (spec
      `tests/hdd_measure_wrapper_spec.py`), with exact-once substitutions. The derivation keeps the one-line
      gate-open commit, the idle gate, the BOINC check, the Unreal refusal, the ONNX Runtime shutdown test, the
      onnxruntime-node pin, the process-group supervisor, `outer.json` and gate restoration.
    - There is no teacher.
    - **The local product keeps running** (§5). The wrappers do not refuse on it and never stop it. They record its
      processes before the launch and after it.
    - The run's wrapper also requires the committed smoke evidence, and `timing.json` must re-derive byte-equal and
      say LAUNCH_OK.
24. **Outputs.**
    - The run writes `rows.jsonl` in the analyser's row format, plus `determinism.json` and `record.json`.
      Progress lines carry counts and seconds only.
    - Nothing is analysed or reported by outcome until stage 4 (the analysis) is approved.
    - §6 is unchanged, L3 stays a full stratum, and M4 is COUNTERFACTUAL everywhere.

---

## 1. Why

- **Entry 85.** twixtbot beat the new Hard in 513 of 600 games. As Black, Hard went 4–3–293 (score 0.018); as
  Red, it scored 0.237.
- **What we don't know.** We changed the training data and kept the architecture and the search fixed. We don't
  know whether missed threats come from what the network represents, how search allocates visits, or the opening
  sampler.
- **Code facts that shape the design** (read 2026-11-25 at `3721cdf3`):
  1. **Red always moves first, and there is no swap rule** (`twixt_state.py:144`; legality `:186-210`). Black is
     always the second player.
  2. **Black-to-move inputs are rotated 90° clockwise, (r, c) → (c, 23 − r), and colour-swapped** into a "side to
     move connects top–bottom" frame (`network.py` `canonicalize_batch`, ported into the ONNX graph). Red and Black
     positions go through the same weights. *(Revision 2: revision 1 said "transposed", which was wrong.)*
  3. **In one network evaluation, a move's raw logit is local.** The encoder is a 3×3 stem plus 6 residual blocks of
     two 3×3 convolutions: 13 convolutions, with BatchNorm in eval mode. The policy head is a 1×1 conv, a gather at
     the move's cell, and an MLP (`network.py:230-360`).
     - So **each candidate's raw logit depends only on the 30 input channels within Chebyshev distance 13 of that
       candidate**, in that evaluation's input frame.
     - The value head pools over the whole board.
  4. **The shipped prior is not local** (`mirror_inference.js`). It averages two softmax distributions in float32:
     one over the board and one over its left–right mirror, mapped back.
     - Each softmax is normalised over all legal moves, so a change anywhere can shift either normaliser.
     - The averaged order of two candidates can then change, even when both candidates' raw logits are unchanged
       in both evaluations.
  5. **Connectivity planes** (channels 24-29) mark every peg whose bridge-connected group touches a goal edge
     (`twixt_state.py:451`). A distant change that alters a nearby group's edge contact reaches a candidate's
     window through them.
  6. **The shipped selector** (`protocol_move.js`, `root_halving.js`, `readout_policy.js`):
     - **plies 0-19:** ProtocolMCTS (PUCT, 200 simulations, no candidate cutoff), then a T 1.0 readout. A move is
       sampled with probability proportional to its visits (`sampleByTemperature`, with 1e-8 added to each count).
     - **from ply 20:** root sequential halving. Its first round holds only the 16 highest-shipped-prior legal moves
       (ties by (row, col)). Survivors are halved each round, and the top-ranked final survivor is played.
  7. **Red's earliest possible completed win is ply 24** (0-based: Red's 13th peg). Red needs pegs on rows 0 and 23,
     and a bridge spans at most 2 rows, so a winning chain needs at least 13 pegs.
     - A forced sequence can begin earlier.
     - A Black-to-move fixture before ply 20 needs a proven forcing sequence that starts at or before ply 19 and
       completes at ply 24 or later: at least 3 Red moves. Such fixtures will be rare (§3.4).
     - *(Revision 2: under this card's label families they are impossible, not rare. Each F12 attacker move must
       leave an immediate win, so Red's first threat comes with its 12th peg, at ply 22. Black-to-move fixtures
       therefore start at ply 21 (L1 at ply 23), and Red-to-move fixtures at ply 22. Quieter forced wins can begin
       earlier, but this card does not label them.)*

## 2. Questions

- **Q1 (where it is lost).** When Hard fails to play a verified defence, where is it lost on the path it actually
  uses?
  - From ply 20: **CUT** (not in the first halving round) or **ELIM-k** (eliminated entering round k, or at the
    final ranking).
  - Before ply 20: **LEADER** (the visit leader is not acceptable) or **SAMPLER** (the leader is acceptable, but the
    readout samples another move).
  - The raw logits and shipped priors are reported beside each case.
- **Q2 (colour disparity).** On matched fixtures, is Black's miss rate different from Red's?
- **Q3 (reach).** When a distant change alters the correct local reply, does the raw network rank each position's
  own defence correctly? Does this depend on whether the change enters the candidate's 13-cell window? Do the
  shipped priors and search recover what the raw network misses?
- **Q4 (sampler).** Before ply 20, how likely is the sampler to choose any acceptable defence?

## 3. Fixtures (fresh, model-free, frozen before any model load)

### 3.1 Source and replay

- **Generator.** Model-free play by the repository's heuristic engine (`scripts/GPU/ai/heuristics.py`
  `evaluate_move`), with a seeded softmax over heuristic scores and ε = 0.25 uniform moves. Seed namespace
  `hard-defence-diag/20261125`. No network, teacher or Hard is consulted.
  - *Revision 2 parameters.* Every legal move is scored with `evaluate_move`, through an adapter to its `GameState`.
    With probability ε = 0.25 a uniform legal move is played; otherwise a move is sampled from softmax(score / 50).
  - Each game has its own `random.Random`, seeded by the first 16 hex digits of
    sha256(`hard-defence-diag/20261125/<defender colour>/game <i>`).
  - Games stop at a win, when no legal move remains, or at ply 400.
  - Black-fixture games and Red-control games are separate seed streams, so the controls are drawn independently.
    A game yields fixtures only when its designated defender colour is to move.
- **Records.** Every fixture keeps its move record from the empty board. C1 replays it under both rule engines.
- **Freshness.** A position is rejected if it is equivalent, under the four goal-preserving symmetries, to a
  position in the Hard-vs-teacher smoke or match games or their openings, the H5 tactics corpus, or
  `tactical_corpus`. Only position keys are computed; no outcome is read (#232).
- **One fixture per generated game per class**, and no two fixtures may be equivalent.

### 3.2 Labels: an exact partition of the legal replies, within a stated horizon

The defender is the side to move; the attacker is the other side. Only the product's game-end rule applies: a win,
or a draw when no legal moves remain.

Each fixture partitions its legal replies into two sets:

- **L**, proven to lose: each reply has a certificate.
- **A**, the rest, which survive the class's horizon.

A reply in A is not proven best. Misses count only replies in L, so they are never over-counted.

- **L1 (local control, exact).** The attacker has an immediate win; the defender has none.
  - A is the exact saving set D (H5 `classify`, via `h5_cap_completion.threats_against` and
    `h5_weakness_review.saving_moves_of`).
  - Every reply outside D loses at once.
- **L2 (two attacker moves, exact).** There is no immediate threat, but some attacker move leaves the defender in
  an UNDEFENDABLE position: the attacker has an immediate win, the defender has no saving move, and the defender has
  no immediate win.
  - A is the set of replies after which the attacker has no immediate win and no move to an UNDEFENDABLE position.
  - This is computed over all attacker moves allowed by Lemma 1.
- **L3 (forcing family F12).** The attacker wins by a sequence in **F12**: up to 12 attacker moves, each leaving
  the defender facing an immediate win (class DEFEND_* or UNDEFENDABLE, never OWN_WIN).
  - At each step, every reply in the defender's exact saving set D is followed. Replies outside D lose at once,
    exactly.
  - The attacker's threat moves are enumerated exhaustively over the Lemma 1 set.
  - **A surviving L3 reply** is one after which the attacker has no immediate win, no L2 win, and no win in F12.
    It may still lose to quieter, non-forcing play, or to a sequence longer than 12. It is "not refuted by any
    covered forcing sequence", nothing more.
- **Admission:**
  - 1 ≤ |A| ≤ 8;
  - the root is not OWN_WIN;
  - every root reply is resolved. A fixture with any reply whose F12 search hits the node cap (200,000) is
    discarded, not relabelled.
  - *(Revision 2)* ply ≤ 560, so that the product's draw at ply 600 cannot affect any label.
- **Class of a root (revision 2, stated exactly).** Let X be the attacker and flip(R) be R with X to move.
  - L1: X has an immediate win in flip(R).
  - L2: not L1, and X wins flip(R) within one F12 move.
  - L3: neither, and X wins flip(R) within F12.
  - Each class partitions its replies at its own horizon: L1 at 0 attacker moves (an immediate win only), L2 at 1,
    and L3 at 12.
- **Search order at every attacker node (revision 2, the user's clarification).**
  1. Terminal: a winner (the defender's last move) or no legal move means no attacker win. The ply-600 draw is
     also checked.
  2. An immediate attacker win means the defender's last reply lost.
  3. Horizon exhausted means no win within the horizon.
  4. Only then are Lemma 1's moves enumerated. The lemma's premise, that there is no immediate attacker win,
     holds there by step 2.
  - Two exact reductions are used:
    - A new attacker win after move a needs a winning component that contains a, by Lemma 1's proof.
    - A defender move saves only if it lies within Chebyshev distance 4 of every threat: the move must occupy the
      threat cell, or its new links must cross one of the threat move's links.
  - The JavaScript re-derivation (C2) does not use the second reduction: it scans every legal defender move.

**Lemma 1 (L2 and F12 attacker moves).**

Notation:
- the position has the attacker to move and no immediate attacker win;
- P is the attacker's pegs;
- N(x) is the knight-move neighbours of x, and N(P) = ∪ N(p);
- G is the attacker's two goal rows.

Claim: if an attacker move a creates an immediate attacker win, then a ∈ N(P) ∪ (G ∩ N(N(P))).

*Proof.* Let b be a winning move after a, and C the winning group after a and b.

Links form only from the peg just placed, and links from one peg never cross each other. Suppose a ∉ N(P). Then a
has no link before b is placed, so it blocks none of b's links.

- **If a ∉ C:** C consists of pegs of P, b, and links that would form identically without a. So b was already an
  immediate win, which is a contradiction.
- **If a ∈ C:** a's only possible link is to b, so a is a leaf of C. C − {a} is connected and contains b's other
  links. If a were not on a goal row, C − {a} would still span both goal rows and b would already have won, again a
  contradiction. So a ∈ G and b ∈ N(a).
- Also, C ⊄ {a, b}, since two pegs cannot span 24 rows. So b links to P, b ∈ N(P), and a ∈ G ∩ N(N(P)). ∎

**Consequence.** Every attacker move outside the Lemma 1 set leaves the attacker with no immediate win. Such a move
cannot create a DEFEND_* or UNDEFENDABLE position. Skipping these moves therefore loses no L2 win or F12 step.

### 3.3 Distant-change pairs

- **Construction.**
  1. Start from an admitted L2 or L3 fixture P.
  2. Edit its move record: replace the move that placed one peg, of either colour, with another cell. Peg counts
     and side to move are unchanged.
  3. Replay the edited record from the empty board under both rule engines. The result is P′.
  4. Both the old and the new cell must be at least 8 cells (Chebyshev) from every cell of A(P) ∪ A(P′).
  5. Keep P′ only if it passes admission and **A(P) ∩ A(P′) = ∅**.
- **Labels.**
  - **LEGAL:** both records replay legally from the empty board, and each replay reproduces the stored pegs and
    links exactly.
  - **SYNTHETIC:** the edit was made directly on the board (the moved peg's links rebuilt as if placed last)
    because the edited record does not replay. SYNTHETIC pairs are reported separately and never enter a decision.
  - *(Revision 2)* The build only moves a peg to a cell that is empty in P and legal for that peg's colour. Such a
    cell is empty throughout the record, so every edited record replays, and the build constructs no SYNTHETIC
    pairs. C1 still replays both records of every pair under both engines, and a failure stops the build.
- **Pair search (revision 2 budget).**
  - Pairs are sought in every admitted L2 or L3 fixture P, in game order.
  - Every edit meeting the distance rule is replayed. An edit passes the prefilter only if it changes the goal
    contact of some component, of either colour, that has a peg within 7 cells of A(P).
  - At most 12 passing edits per P are fully labelled (at most 2 per moved peg, addendum item 8), in a fixed order:
    record index, then (row, col). The first
    P′ that is admitted as L2 or L3 (under its own class) with A(P) ∩ A(P′) = ∅ forms P's pair.
  - At most one pair per P. The prefilter only chooses which candidates to label; every label is exact as in §3.2.
- **Reach**, computed model-free in each orientation's network input frame (the original and the left–right
  mirror):
  - r = the smallest Chebyshev distance from any cell of A(P) ∪ A(P′) to any input cell whose 30 channels differ
    between P and P′.
  - Both frames are isometries of the board, so the two values must agree (C3).
  - **REACHABLE** (r ≤ 13). Subtype **connectivity-only** when only channels 24-29 differ within 13 cells.
  - **BEYOND** (r ≥ 14).
- **What BEYOND fixes.** In each single evaluation, the raw logits at every cell of A(P) ∪ A(P′) are identical in
  P and P′. So each orientation's raw logit order among those cells is the same in both members.
  - It does **not** fix the shipped priors, which average two softmaxes with different normalisers (§1 fact 4).
  - Nor does it fix what search does.
  - The shipped-prior ranking and the selector's choice on BEYOND pairs are measured, not assumed.

### 3.4 Strata and quotas (targets; never relaxed)

| Stratum | Black to move | Red to move (controls) |
|---|---|---|
| L1, ply ≥ 20 | 32 | 32 |
| L2, ply ≥ 20 | 32 | 32 |
| L3, ply ≥ 20 | 32 | 32 |
| L3 opening band, ply ≤ 19 | 24 | 24 |
| Distant pairs (L2/L3), LEGAL; REACHABLE and BEYOND reported separately | 32 pairs | 32 pairs |

- **Red controls** are drawn independently from the same generator under the same rules. They are matched on class,
  ply band and |A| bin (1, 2-3, 4-8) by stratified selection, frozen before any load.
- **Budget.** Generation and labelling stop at 8 h wall or 200,000 generated games. A stratum with fewer than 12
  fixtures (or pairs) is **UNFILLED** and excluded from decisions.
- **Expected sparse:** the opening band (§1 fact 7) and BEYOND pairs, since a separation of 14+ cells fits on a 24×24
  board only near opposite sides.
- **Twins (not scored):** each Black fixture's colour-transposed twin. Twins are not replayable (the turn parity
  differs) and are used only for C4.
  - *(Revision 2)* The twin is the synthetic Red twin of revision 2 item 1: every peg and link mapped by
    (r, c) → (c, 23 − r), colours swapped, Red to move, and the original ply kept. It is not a transpose.
- **Revision 2 selection rules, fixed before generation:**
  - **Opening band:** UNFILLED by construction (revision 2 item 5). It does not count towards the stopping rule.
  - **Ply bands** for matching: 21–39, 40–59 and 60–560.
  - **Pool.** Workers process games in index order. Only the longest completed prefix of game indices counts, so
    the pool does not depend on timing. In each game the first admitted position of each class is the fixture.
  - **Black selection:** the first 32 fixtures per class in game order, and the first 32 LEGAL pairs.
  - **Red selection:**
    - For each Black fixture in game order, take the earliest unused Red fixture in the same (class, ply band,
      |A| bin) cell.
    - An unmatched Black fixture stays in the Black stratum, and the Red shortfall is reported.
    - Red pairs are the first 32 LEGAL Red pairs.
  - **Stopping rule.** Stop when the prefix fills every Black quota and every Red match, or at 8 h, or at 200,000
    games, whichever comes first. A capped stratum below 12 is UNFILLED.

## 4. Model-free checks, all before any model load

- **C1, replay and rules.** Every fixture record, and both records of every pair, replays from the empty board
  under the Python rules (`twixt_state.py`) and the product's JavaScript rules (`server/gameLogic.js`), giving the
  stored pegs and links. Any mismatch stops the build; for a pair, it relabels the pair SYNTHETIC per §3.3.
- **C2, labels.**
  - **Full partition, every accepted fixture.** An independent JavaScript implementation re-derives the full
    partition (L, A) of every accepted fixture: L1 exactly, L2 and F12 using Lemma 1.
  - **Certificates.** Every certificate in L is replayed. At each defender node, every legal reply is either a
    certificate branch or loses at once.
  - **Lemma regression.** On a seeded 25% sample of L2 replies, unpruned search must agree with the pruned search.
    This catches implementation errors; the proof, not this sample, is what licenses the pruning.
  - **Lemma property test.** On random positions, every attacker move that creates an immediate win lies in the
    Lemma 1 set.
  - Any disagreement stops the build.
- **C3, receptive field and reach.**
  - A randomly initialised network of the shipped class (`BoardEncoder` 128×6 plus `PolicyHead`; no trained
    weights) is used.
  - A perturbation at Chebyshev distance 14 changes no raw logit at the centre; one at distance 13 can.
  - For every BEYOND pair, the random network's raw logits at A(P) ∪ A(P′) are bit-identical across P and P′ in
    both orientations.
  - r agrees across the two orientation frames.
- **C4, encoding symmetry.** Each Black fixture and its twin give byte-identical canonical inputs. If not, stop and
  report.
  - *(Revision 2)* The twin is built by the 90° clockwise mapping (r, c) → (c, 23 − r) with colours swapped, Red
    to move, and the original ply kept.
  - **Inputs.** For every Black fixture:
    - The raw input is encoded from the Python `to_tensor` and from the product's JavaScript `toTensorHWC`, and the
      two must agree.
    - The fixture's canonical input must be byte-identical to the twin's under both canonicalisers: `network.py`
      `canonicalize_batch` at active size 24, and `export_onnx.py` `_canonicalize_board`. No weights are loaded.
  - **Moves.** The canonicaliser's move coordinates for every legal fixture move must equal (c, 23 − r), and the
    mapped set must equal the twin's legal moves. Any failure stops the build.
- **C5, freshness and dedup** (§3.1). **C6, admission**, re-derived from the committed fixtures.
- **C7, frozen analyser.** It is tested on synthetic measurement rows that make each rule in §6 fire and not fire.
  The rows include a stratum below 12 (UNFILLED), pairs resampled as single units, and a SYNTHETIC pair excluded
  from decisions.
- **Then commit.** The fixtures, records, partitions, certificates, reach table and analyser are committed with
  their sha256s. Only then is a load requested.

## 5. Measurements (need separate approval: they load the deployed Hard; no games)

- **Subject:** `627c8d774df838a8` through the shipped path: the product manifest's ONNX graph,
  `MirrorAveragingInference`, and `protocolMove` at 200 simulations. It runs in a separate Node process from a
  launch worktree. The local product keeps running and no port is used.
- **Seeds:** 8 (search, readout) pairs per position from the new namespace, not a function of the fixture's class
  or label.
- **M1, network (per position):**
  - the **raw logits** for every legal move, in both orientations, from the base inference;
  - each orientation's softmax;
  - the **shipped prior** from `MirrorAveragingInference`, checked to equal the float32 mean of the two
    softmaxes.
  - Reported for each:
    - the rank of the best acceptable reply, in each orientation's raw-logit order and in shipped-prior order;
    - the prior mass on A;
    - |A ∩ top-16| in each order.
- **M2, search (per position and seed):**
  - **Ply ≥ 20 (halving):** from `rounds`, the actual survivors entering each round, recorded as:
    - whether any acceptable reply is in round 1;
    - the round in which the last acceptable reply drops out;
    - whether one reaches the final ranking;
    - the final choice.
  - **Ply ≤ 19 (PUCT):**
    - the visit counts (summing to 200);
    - the visit leader (most visits; ties reported, broken by (row, col));
    - the visits on A;
    - whether any acceptable reply is unvisited;
    - *(revision 2)* whether any acceptable reply was ever visited (visits on A > 0).
- **M3, shipped selector (per position and seed):**
  - **Ply ≥ 20:** the halving choice is played; it is either in A or not.
  - **Ply ≤ 19:** q = the exact probability that the T 1.0 readout chooses a move in A, computed from the visit
    counts with `sampleByTemperature`'s formula (including the 1e-8 terms). The expected miss is 1 − q.
- **M4, opening-path counterfactual (labelled COUNTERFACTUAL everywhere, never pooled with M3):**
  - Applied to the Black and Red ply ≥ 20 L1–L3 fixtures.
  - Runs the plies-0-19 code path at the same position: `ProtocolMCTS`, 200 simulations, then the T 1.0 readout.
  - Records the visit leader and q.
  - It shows what PUCT plus T 1.0 would do at these positions. It does not show what happens before ply 20 in play.
- **Determinism:** 10 positions re-run with the same seeds must be byte-equal, or the run is VOID.

## 6. Frozen interpretation (fixed now, before any load)

**Miss.** For each (position, seed), a miss means the selector's move is not in A:
- from ply 20, the halving choice is not in A;
- before ply 20 (and in M4), the expected miss is 1 − q.

A stratum's rate is the mean over positions of the per-position mean over its 8 seeds.

**Attribution (each Black miss to exactly one stage, on the path actually used):**

| Path | Stage | Condition |
|---|---|---|
| Halving (ply ≥ 20) | **CUT** | No acceptable reply in the actual round 1 |
| | **ELIM-k** | In round 1; the last acceptable reply eliminated entering round k, or at the final ranking (k = final) |
| PUCT (ply ≤ 19; M4 counterfactual) | **LEADER** | The visit leader is not in A (expected miss 1 − q) |
| | **SAMPLER** | The leader is in A, but the readout may still choose outside A (expected miss 1 − q) |

- *(Revision 2)* Every LEADER miss is split into **LEADER-VISITED** (some acceptable reply received a visit) and
  **LEADER-UNVISITED** (no acceptable reply received one), and both shares are reported.
- Raw-logit ranks (each orientation) and shipped-prior ranks are reported beside every stage.
- For CUT, this shows whether either orientation alone had a defence in its top 16.

**Raw-network measures (M1; one evaluation per orientation):**

- **Raw miss** in an orientation: no acceptable reply in that orientation's raw-logit top 16. A position's raw miss
  is the mean over its two orientations. The 16 matches halving's cut for comparability; it is not a cutoff on the
  PUCT path.
- **Raw pair-distinguish** in an orientation: in P, the best raw logit over A(P) exceeds the best over A(P′), and in
  P′ the reverse. A pair's score is the mean over its two orientations.
  - For BEYOND pairs, this is 0 by construction, since each orientation's raw logits at those cells are identical
    across the pair (C3).
  - For BEYOND pairs only the **shipped** measures are informative: shipped-prior distinguish (the same test on
    shipped priors) and selector hits on both members.

**Uncertainty.**
- 95% intervals by cluster bootstrap: 10,000 resamples with a fixed seed.
- The cluster is the fixture, and a **distant pair is one cluster** (both members kept together).
- A Black − Red difference resamples clusters within each colour independently.
- All intervals are approximate.

**Decision rules.** Only filled strata (n ≥ 12 clusters) and LEGAL pairs count. Several rules can fire.

| Rule | Fires when (Black fixtures unless stated) | Reading (and its limit) |
|---|---|---|
| **D0 TESTED TACTICS CLEARED** | Miss ≤ 0.10 in every filled ply ≥ 20 class, each upper bound ≤ 0.20 | Hard plays verified defences on the tactics tested (L1, L2, F12 at these strata). Other defensive weaknesses remain open, and the losses are not explained. |
| **D1 SAMPLER** | On the PUCT path (the opening band if filled, otherwise M4, labelled COUNTERFACTUAL): SAMPLER ≥ 50% of expected misses, and the mean of 1 − q where the leader is in A ≥ 0.20 with lower bound ≥ 0.10 | Search leads with the defence, but sampling skips it. On M4 this holds counterfactually only. |
| **D2 SEARCH** | In some ply ≥ 20 class: miss ≥ 0.20 and ELIM ≥ 50% of misses (the drop-out rounds reported). On the PUCT path: LEADER ≥ 50% of expected misses, reported with the defence's shipped-prior rank and visits. | The defence enters search and is lost there |
| **D2c CUT** | At ply ≥ 20: CUT ≥ 50% of misses | Halving's first round excludes the defence. The shipped-prior and raw ranks show how far outside the cut it was. |
| **D3 RAW REACH** | Local raw miss (L1+L2) ≤ 0.15, and (a) REACHABLE LEGAL pairs (≥ 12): raw pair-distinguish ≤ 0.50 and distant raw miss − local raw miss ≥ 0.20, interval excluding 0 | The raw network repeatedly misses distant-change cases whose information is in its window, while passing local controls |
| **D3b BEYOND UNRECOVERED** | BEYOND LEGAL pairs (≥ 12): the selector hits both members in ≤ 50% of pairs, with local controls passing as in D3 | Information outside every raw window is not recovered by the shipped priors or search at 200 simulations |
| **D4 BROAD RAW MISS** | Local raw miss (L1+L2) ≥ 0.25 | The raw network misses local defences broadly. The cause is not isolated: training data, capacity, targets and the input features all remain open. |
| **D5 DISPARITY** | Black − Red miss ≥ 0.15 in a class, interval excluding 0 | A colour disparity on these matched fixtures. Its cause is not identified. |
| **D5′ NO DISPARITY** | \|Black − Red\| ≤ 0.10 in every filled class, intervals within ±0.20 | No disparity on these fixtures. Black's game score is not explained by this test either way. |

- *(Revision 2)* **Hits both members (D3b).**
  - Each member of a pair runs with the same eight (search, readout) seed pairs, indexed s = 0–7.
  - hit(X, s) = 1 when the move the shipped selector actually returns on member X with seed pair s is in A(X). On
    the PUCT path this is the realised readout sample, not q.
  - A pair's hit-both rate is the mean over s of hit(P, s) · hit(P′, s).
  - D3b's statistic is the mean hit-both rate over BEYOND LEGAL pairs. It fires at ≤ 0.50.
- *(Revision 2)* **Empty sets never clear.**
  - D0 needs at least one filled Black ply ≥ 20 class, and it names the classes it covers.
  - D5′ needs at least one class filled in both colours.
  - With no such class, the rule's result is **UNFILLED**, not a clearance. Every rule ranging over "every filled
    class" is evaluated the same way.
- A question no rule decides is reported **UNRESOLVED at this size**.
- **Priority:** the firing rule whose stage holds the largest share of Black misses is named first.

## 7. Runtime and caps (estimates; the build and smoke derive them)

- **Model-free build:** CPU only, in parallel workers.
  - **Generation and labelling:** capped at 8 h wall. A full L2/F12 partition is estimated at about 2 minutes per
    accepted fixture in Python, so roughly 200 accepted fixtures is about 6–7 CPU-hours, spread across workers.
  - **Independent JavaScript re-derivation (C2):** capped at 4 h wall.
  - The build reports the measured costs and the fills.
- **Measurement:** at most 368 positions.
  - Shipped arm: × 8 seeds = 2,944 searches.
  - M4: 192 × 8 = 1,536 searches.
  - At 1.29 s per Hard search (entry 84): about 5,780 s (1.6 h). The raw logits for both orientations take about
    a minute.
- **Measurement smoke:** 10 unscored positions. LAUNCH_OK iff 1.5 × projection ≤ the cap.
- **Measurement cap:** TERM 14,390 s / KILL 14,400 s (4 h), never raised. A capped run is VOID, with no partial
  reading and no automatic retry.

## 8. What each outcome would justify (each only a proposal, with its own card)

| Outcome | Justifies | Does not justify |
|---|---|---|
| D1 | A search-setting test of the opening readout (temperature or switch ply), judged in games | Training changes. Treating an M4-only finding as observed opening play. |
| D2 | A visit-allocation investigation (halving budgets, the defence child's values, PUCT exploration) before any setting change | Training changes |
| D2c | A search-setting test of halving's candidate count, judged in games | Architecture work |
| D3 / D3b | A **controlled architecture comparison**: same data, recipe and steps, with arms differing only in reach (for example global pooling in the policy head, or a deeper encoder). It needs a new card that first meets #66's separation requirement. | A claim that reach limits playing strength |
| D4 | A diagnostic that separates the candidate causes of broad raw misses (training coverage, capacity, targets, features) | Concluding that training data is the cause. An architecture comparison on this evidence. |
| D5 | A diagnostic of the disparity's cause (ply channel, the attacker's extra peg, training colour balance) | A Black-only fix |
| D0 (with D5′) | Recording that the tested tactics are cleared. The next design must look at other defensive patterns, longer horizons, or non-tactical play. | Concluding that Hard's defence is sound, or that Black's score is due to tempo |

## 9. Prediction on record (mine, before any build; low confidence)

Revision 0's predictions, restated in revision 1's terms; no data has been seen.

- **L1:** Black miss ≤ 0.10.
- **L2:** miss 0.25–0.45. **L3:** miss ≥ 0.50.
  - Both mostly **CUT**. Where CUT happens, at least one orientation's raw top 16 holds a defence in under a third of
    cases.
- **Black vs Red:** |difference| < 0.10 (D5′).
- **Opening band:** UNFILLED (about 90%). On M4, the counterfactual 1 − q given an acceptable leader is about 0.3, so
  D1 fires counterfactually.
- **REACHABLE pairs:** raw pair-distinguish about 0.5–0.6. D3 about a 35% chance.
- **BEYOND pairs:** probably UNFILLED. If filled, D3b likely.
- **D0:** about a 15% chance.

## 10. Approvals and constraints

- **Stages, each separately approved:**
  1. this card;
  2. the model-free build (generation, labelling, C1–C7, the analyser);
  3. the measurement smoke and run (a load of the deployed Hard; no games, teacher or training);
  4. the analysis.
- *(Revision 2)* Stage 2 was approved on 2026-11-25. Its caps are unchanged: 8 h wall for generation and labelling,
  and 4 h wall for the independent JavaScript verification. A capped stage reports what completed and is not
  retried automatically.
  - After the build, the report states which strata filled and which questions (Q1–Q4, rules D0–D5′) they can
    answer. It does so **before** any measurement run is requested.
  - The fixtures, certificates, analyser, tests and the ledger record are committed.
- **Gates:** a new `HARD_DEFENCE_DIAG_*_AUTHORIZED` gate file, closed, created in the build.
- **No twixtbot use**, so no #52/#195 exception is needed.
- **Not touched:** the benchmark evidence and analysis (entry 85, #232), the stale H-OP and H-MX tests, the deployed
  product.
- **Limitation:** fixtures from heuristic play show mechanisms on the tested tactics. They don't show how often each
  arises in Hard's real losses, which would need game-derived positions; this card excludes those to keep the
  fixtures fresh.

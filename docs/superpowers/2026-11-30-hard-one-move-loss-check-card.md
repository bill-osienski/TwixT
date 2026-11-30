# HARD ONE-MOVE-LOSS CHECK ON THE FINAL CHOICE — CARD (draft, revision 0)

**Written 2026-11-30. PROPOSAL ONLY: nothing is built, generated, loaded, searched or played under this card.** The
deployed Hard (`627c8d774df838a8`, protocol; pids 16291/16299) keeps running. Model loads, games, training,
deployment and push are held. Each stage below needs its own approval. **#62 needs a narrow exception before any
build (§7).**

**Follows** the Hard defence diagnostic (entries 88-91) and the D2 trace (entries 92-95). The shipped
200-simulation Hard misses 11 of the 64 L1 fixtures at ply ≥ 20, at all 8 seeds of each. At those positions the
opponent threatens an immediate win, a saving move exists, and Hard plays a move that loses at once:
- **5 are ELIM:** a verified defence was among the initial top 16 and was eliminated by halving. These are the five
  named in entry 95.
- **6 are below the cut:** every verified defence has a shipped prior rank of 33-143, so all 16 initial candidates
  lose at once.

## 1. The rule (frozen)

**One change only.** The shipped model, mirror-averaged inference, 200-simulation `RootSequentialHalvingMCTS`, its
constants, ranking, allocation and budget are unchanged. Nothing is evaluated by the network beyond the shipped
search. A check runs **after** the search has returned, on its result.

**Scope.** Hard's halving path (ply ≥ 20), where the move played is the search's `choice`. Plies 0-19 (the opening
readout) are untouched. No immediate win exists there: Red's 12th peg comes at ply 22, so the earliest L1 position
is at ply 23 (diagnostic card, revision 4).

**Definitions.** All are exact, through the product's own rules (`GameState.applyMove`, `_checkWin`, `MAX_PLIES`
600, `legalMoves`), never the network.
- **wins(m):** Hard's placement m completes Hard's connection.
- **loses-in-one(m):** after Hard plays m, the position is not terminal (no Hard win, no draw at ply 600, a legal
  move exists), and the opponent has a placement that completes its connection. The scan is exact over all the
  opponent's legal placements. The build cross-checks it against the naive scan.
- **safe(m):** not loses-in-one(m).
- **P, the search's preference order over the initial top 16:** `lastRounds` read from the last round back to the
  first. Each round's moves are taken in that round's listed (rank) order, and each move only once. All of it comes
  from the search's own record, with no recomputation.
- **R, the rest of the legal moves:** in the root's shipped prior order (descending prior, ties by (row, col), the
  shipped tie rule). The priors are those the search's own root expansion computed.

**Steps**, with c the search's choice:

1. **c wins at once:** play c. An immediate win for Hard is never replaced.
2. **safe(c):** play c. No intervention.
3. **Otherwise c loses at once.** Take the first move that qualifies, in this order:
   1. **an immediate win for Hard** (wins(m)), first in P, then in R. It ends the game, so it avoids the loss;
   2. **the first safe move in P**, skipping c;
   3. **if every move in P loses at once,** the first safe move in R;
   4. **if no legal move is safe (UNDEFENDABLE),** play c. There is no verified alternative, and this is recorded.
4. **Reporting.** The played move's value and visits are reported as the shipped `protocolMove` does: its actual
   visit count, and a null value at 0 visits. A record is added: `{fired, original: c, step, scanned}`. Here step
   is one of WIN_KEPT, SAFE, REPLACED_WIN, REPLACED_P, REPLACED_R or UNDEFENDABLE, and scanned is the number of
   moves examined.

**Consequences, stated so the build can test them:**

- **The check can only fire when the opponent already threatens an immediate win before c.** A placement only
  removes cells and blocks links for the other side, so it cannot create a winning placement for the other side.
  The build tests this property on every legal move of all 192 diagnostic fixtures.
  - In a position with no opponent threat, the check never fires. Its only cost there is one scan.
- **When the check fires, the played move is safe, unless no safe move exists.** At an L1 position the safe set is
  exactly the fixture's saving set A (diagnostic card §5: A is the exact saving set D, and every reply outside D
  loses at once).
- **What the check does not do.**
  - It looks one opponent move ahead only, so the alternative may lose in two (L2) or to a forcing sequence (L3).
  - It does not take a missed immediate win when c is safe. It intervenes only when c loses at once.
  - It does not change the search.

**Prior evidence that it will rarely fire in games** (it bears on any later match). The closed H5 tactics
diagnostic (`1ec87ac5`) found its DEFEND rule M1 acting at 2 of 55 corpus positions. The closed tactical-candidate
evaluation (card `2026-10-05`, closed at `cb2ae987`) ran a 32-pair pilot in which M1 never acted (f = 0). Both
used the old 400-simulation search, not shipped Hard. They are the reason §5 measures the firing rate before any
match is sized.

## 2. Regression cases: the known L1 failures (committed rows; seed pair 0)

The predicted moves below are derived now, model-free, from the committed measurement rows:
- c, `rounds` and the shipped priors (`hard-defence-diag-measure/rows.jsonl`, seed 0, identical across all 8
  seeds);
- the fixtures' saving sets (`hard-defence-diag-build/fixtures.json`).

| Position | Ply | c (loses at once) | Rule's move | Step | Position in P or R |
|---|---|---|---|---|---|
| black/game 34/L1 (ELIM) | 119 | 22,8 | 18,10 | REPLACED_P | P 5 |
| black/game 95/L1 (ELIM) | 225 | 9,23 | 15,9 | REPLACED_P | P 5 |
| red/game 123/L1 (ELIM) | 126 | 14,22 | 14,21 | REPLACED_P | P 3 |
| red/game 137/L1 (ELIM) | 122 | 21,21 | 19,21 | REPLACED_P | P 9 |
| red/game 33/L1 (ELIM) | 84 | 13,9 | 17,10 | REPLACED_P | P 4 |
| black/game 71/L1 | 225 | 17,23 | 7,7 | REPLACED_R | prior rank 33 |
| black/game 75/L1 | 165 | 11,10 | 13,10 | REPLACED_R | prior rank 58 |
| black/game 93/L1 | 155 | 16,18 | 15,14 | REPLACED_R | prior rank 34 |
| black/game 101/L1 | 127 | 9,7 | 7,9 | REPLACED_R | prior rank 47 |
| red/game 26/L1 | 166 | 13,10 | 12,9 | REPLACED_R | prior rank 55 |
| red/game 99/L1 | 208 | 5,15 | 11,11 | REPLACED_R | prior rank 143 |

- **The five ELIM positions are the regression cases you named.** The six below-the-cut positions are the
  committed cases of "every move in the initial top 16 loses at once" (step 3.3), so they test that path.
- **Pass:** at all 11, the check fires, plays exactly the move in the table, and that move is in A. Two runs are
  required:
  - **model-free:** the stage-2 build, on the committed outputs;
  - **live:** the stage-3 run, after the search is re-run and reproduces its committed row: choice, root visit map
    and round survivors, or VOID.
- **Committed non-firing positions (model-free, stage 2):** the check must fire at exactly these 11 of the 192
  fixtures at seed 0.
  - At the 53 L1 hits, c is in A and therefore safe.
  - At L2 and L3 there is no immediate opponent threat, so the check cannot fire.
  - These positions are not fresh controls; they come from the diagnostic.

## 3. Fresh controls for unwanted changes

**Generation.** Model-free, frozen before any model load, with a new namespace `hard-one-move-loss/20261130`.
- **Generator:** the diagnostic's heuristic-play fixture generator, unchanged.
- **Exclusion:** positions equivalent to any diagnostic fixture or D2-trace position are excluded by digest.
- **Admission:** Hard to move, 23 ≤ ply ≤ 560.
- **Labels:** exact, by the rules scan.
- **Shortfalls** are recorded, never substituted.

| Class | Definition | Quota | Unwanted change, if any |
|---|---|---|---|
| **Q, quiet** | neither side has an immediate win | 48 (24 per colour) | any change of move |
| **T, threat** | the opponent has an immediate win, Hard has none, and a saving move exists (fresh L1-type) | 64 (32 per colour) | any change where c is safe |
| **W, own win** | Hard has an immediate win (with or without an opponent threat) | 24 | any change where c wins |
| **U, undefendable** | the opponent has an immediate win, no move saves, and Hard has no win | 24 | any change of move |

- **Pass:** zero unwanted changes across all 160 controls. Every fired change must land on the move the §1 order
  gives, and that move must be safe.
- **Also checked at every control:** the search fingerprint and result are the same with the check on and off. The
  check runs after the search and reads only.
- **Reported, not judged:**
  - the firing count among the T positions where c loses at once. This is the out-of-sample analogue of the 11
    (the L1 rate in the diagnostic was 11 / 64);
  - how often c is not Hard's immediate win at W positions (the check is silent there when c is safe);
  - the step counts.

## 4. Extra move time (measured before any match is proposed)

- **Measured** in the run (stage 3), in a separate Node process from a launch tree, with the product running, as in
  entries 90 and 94:
  - **search:** each position's search time;
  - **check:** the check alone, repeated 20 times per position (it is deterministic and model-free).
- **Reported:**
  - the added time on **non-firing** moves (median, p95, max) and on **firing** moves (median, max), each also as a
    percentage of the measured search time;
  - the six REPLACED_R positions separately, because they scan up to 143 moves.
- **Bar for proposing a strength match** (fixed now):
  - non-firing p95 ≤ 20 ms;
  - firing max ≤ 500 ms;
  - against a measured search of about 1.2 s (entry 90: 1.202 s).
  - If the bar is missed, no match is proposed. A faster implementation would need its own approval and a
    re-measure.

## 5. How often it would fire in real games (optional, needs a #232 permission)

The match could be underpowered if the check rarely fires (§1 prior evidence). The spent Hard-vs-teacher benchmark
(#232) holds 600 games played by `627c8d774df838a8` itself. A **model-free** count over its recorded positions
would size any match without playing a game:
- For each Hard move at ply ≥ 20: did the opponent threaten an immediate win, did Hard's recorded move lose at
  once, and did a safe move exist?
- **Read:** positions and Hard's recorded moves only.
- **Not read:** outcomes, scores, betting wealth or analysis. Nothing is re-scored. The count is not pooled with
  anything and makes no strength claim.

#232 forbids choosing a hypothesis from that match's per-game outcomes and testing it on the same games. This count
reads no outcome and tests nothing, but it reuses the spent match's records, so it runs **only with your explicit
permission**. I recommend it. Without it, a match card would have to size from the controls' T-class rate, which
says nothing about how often threats arise in play.

## 6. What would justify proposing a strength match (fixed now)

**All of the following:**
- 11 of 11 regression cases pass, both model-free and live;
- zero unwanted changes on the 160 fresh controls and on the committed non-firing fixtures;
- every determinism repeat is byte-equal;
- the §4 time bar is met.

**Then:**
- **If the §5 count is permitted:** a match card sized from its firing rate, games-judged, Hard plus check against
  shipped Hard, with fresh openings, its own pass rule, its own cap and its own approval. If that rate implies a
  match beyond a 24 h cap, no match is proposed, and the rate is recorded.
- **Otherwise:** a match card that says plainly it is sized without a firing rate.

**Never from this card:** a deployment, a change to `server/protocol_move.js`, or a strength claim.

## 7. Approvals

**#62 (needed before any build).**
- **What #62 says:** it closes the stopped root-halving configuration and forbids rescuing it by changing, among
  other things, "the final decision rule". It also says "any other root-allocation idea needs its own
  justification, a new exception and its own authorization".
- **Why it applies here:** this check changes which move the halving search's result plays. That is the final
  decision rule of the halving code the shipped Hard runs, even though Hard reached production through later
  approvals (#105 and after).
- **The exception needed:** an explicit, narrow exception from you, recorded in the ledger, covering **only** a
  post-search, rules-exact one-move-loss check on Hard's final choice as frozen in §1.
  - The halving search, its candidate count, `c_visit`, `c_scale`, the (q + 1)/2 mapping, start ply, tie rules,
    ranking, allocation and budget stay unchanged.
  - No other change to the final decision is included.
  - The exception would not cover a deployment or a match. Each needs its own approval.

**Not needed:**
- **#47:** nothing below the root changes;
- **#40-#45 and #57:** no first-play value changes;
- **#232:** only for the optional §5 count.

**Stages, each separately approved:**
1. **This card,** plus the #62 exception decision.
2. **Model-free build.** Nothing in it loads a model. It covers:
   - the rule as a test-only pure function, `tests/hdd/hdd_oneloss.mjs`, taking the position, the search result
     and the root priors;
   - exactness tests against the naive scan;
   - the monotonicity test on all 192 fixtures;
   - the rule applied to the committed rows (§2 table, 11 of 192 firing);
   - hand-built cases for every step, including WIN_KEPT, REPLACED_WIN, REPLACED_R and UNDEFENDABLE, plus the
     ply-600 draw and terminal edges;
   - the fresh control generation and freeze (§3);
   - the driver, a closed gate `HARD_ONELOSS_RUN_AUTHORIZED`, a wrapper derived from the D2 run wrapper (TERM
     1,790 / KILL 1,800), and the analyser.
   - **Mutation controls caught:** a check that consumes a search-stream draw; one that ignores the ply-600 draw;
     one that replaces a winning c; one that orders P by prior instead of rounds; and one that stops at the top 16
     when all 16 lose.
3. **The run:** about 171 searches, the 11 regression positions and 160 controls, plus timing. It loads the
   deployed Hard model in a separate process, with no games.
4. **The analysis.**
5. **The optional §5 count** (with the #232 permission).

**Runtime estimate for stage 3** (from entry 90's measured 1.202 s per shipped 200-simulation search):
- searches: 171 × 1.202 s = 206 s;
- check repeats: at most about 35 s, assuming at most 10 ms per repeat;
- determinism repeat of 8 positions in a fresh session: about 10 s;
- startup and load: about 1 s.
- **Total:** P is about 250 s, and 1.5 P about 380 s.
- No separate smoke; the ceiling is TERM 1,790 / KILL 1,800 s. A capped, VOID or partial run is not analysed and
  not retried.
- **Stage 2's model-free fixture generation** is timed in the build. The diagnostic's generator ran on CPU; its
  cost for 160 fresh positions is unmeasured here.

**Not touched:**
- the diagnostic's and D2 trace's evidence, analysers and cards (#233-#250);
- the held below-root card;
- the benchmark (#232), except the optional §5 read;
- H-OP, H-TB and H-MX research files and evidence;
- the shipped search and server code;
- the deployed product, which keeps running.

## 8. Prediction on record (mine, before any build)

- **Regression:**
  - the model-free regression passes 11 of 11 with the table's moves (high confidence: the table is derived from
    the same rows);
  - the live regression reproduces and passes 11 of 11.
- **Controls:**
  - zero unwanted changes (high confidence; Q cannot fire by construction);
  - T-class firing about 10-20% (diagnostic L1 rate 17%);
  - U unchanged.
- **Time:**
  - non-firing median about 1-3 ms and p95 under 10 ms;
  - firing max about 100-300 ms (at REPLACED_R);
  - the bar is met with probability about 0.8.
- **§5, if permitted:** the check would fire in a minority of games, low confidence. If it is under about 1 in 10
  games, a match able to detect a realistic effect would likely exceed a 24 h cap.

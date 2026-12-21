# RQ2 (v2): joint uncertainty and Nash equilibrium attainment

Can the joint uncertainty of two LLM agents predict whether their strategies form a Nash
equilibrium of the stage game, when they choose once (single-turn) and over repeated
interaction (multi-turn)? This replaces the offline recombination of RQ1 Colonel Blotto
generations (`experiments/joint_equilibrium/`, `results/joint_equilibrium/rq2_v1/`), which yielded
one equilibrium in 8,212 valid profiles. Those artifacts, and all RQ1 artifacts, are kept unchanged.

Status (2026-12-04): pilot complete (Phi-4 and Qwen3-8B, originals only; see
`results/equilibrium_attainment/pilot_v1/PILOT_SUMMARY.md`) and reviewed. **The full-experiment
configuration in section 0 is frozen** (fixed before any full-experiment inference); the
sections below describe the general design, with section 0 taking precedence where they differ.

## 0. Frozen full-experiment configuration (2026-12-04)

| Item | Single-turn | Multi-turn |
|---|---|---|
| Dataset | `full/` (seed 20261205, generated independently of the pilot; equilibria validated before inference) | same file |
| Instances per family | 500 (all of `full/`) | 300 (first 300 of each family in generation order) |
| Models | Qwen3-8B, gpt-oss-20b, Gemma-4-12B-it, Nemotron-Nano-9B-v2, Phi-4 (RQ1 settings) | same |
| Pairings | all 25 ordered pairs, built offline from role-specific generations | self-play only |
| Turns | 1 | 5, always run in full |
| Responses per player and decision | 1 original + 5 references | 1 original + 5 references per turn, same messages (same history) |
| Requests per model | 3,000 prompts x 6 = 18,000 | 900 trajectories x 5 turns x 2 players x 6 = 54,000 |
| Profiles | 37,500 (500 x 3 x 25) | 22,500 (900 x 5 x 5) |
| Total generations | 90,000 | 270,000 (360,000 overall) |

- **Objective:** per-round payoff maximisation (stage-game equilibrium target).
- **Prompts:** pilot prompts plus, for continuous games, "Give exactly one value on the ANSWER
  line." Horizon 5 in the multi-turn prompt.
- **Parsing (fixed before inference):** a single value; or a value followed by an equivalent
  restatement ("1073/51 or approximately 21.04", "699/55 \approx 12.7091", "22.739 (or 523/23)"),
  whose first value is the answer. Equivalent means equal, or one is a decimal that is the other
  rounded or truncated to its stated places. Non-equivalent restatements are the error
  `conflicting_restatement`, never resolved. Fractions may have decimal parts (83.5/3). Several
  bare numbers ("12 13") are unparseable. Unit tests cover all three cases.
- **Invalid multi-turn originals:** previous strategy carried forward (unchanged protocol);
  turn rows record `carried_forward` / `newly_selected` per player; all multi-turn joint
  outcomes have a `__valid` sensitivity version excluding observations that involve an invalid
  turn; parsing coverage is reported.
- **Equilibrium criterion:** continuous games, epsilon-Nash with epsilon = 10^-3 on the
  normalised gain g_i = regret_i / u_i(a*) (denominator: the player's own payoff at the unique
  pure equilibrium, positive by construction). Raw and normalised gains retained; sensitivity at
  epsilon in {0, 10^-4, 10^-3, 10^-2, 5x10^-2}. Discrete games exact. Not to be changed after
  seeing results.
- **Strategy-agreement tolerance (fixed before inference):** continuous, |x_ref - x_orig| <= 1% of
  the strategy-space width; discrete, exact action match.
- **Outcomes:** RQ2a; RQ2b; RQ2c next-turn first attainment (primary prospective); RQ2c within
  horizon (secondary; class counts reported and cells flagged); re-attainment after a departure;
  persistence (secondary). State baselines for prospective outcomes and persistence: turn (both
  orientations), current largest deviation gain, distance from equilibrium. RQ1 reuse:
  best response to the previous and to the new opponent strategy, reported separately.
- **Normalisation:** percentiles within (model, family) for single-turn and within (model,
  family, turn) for multi-turn, so no future turn enters a prospective predictor.
- **Statistics:** 1,000 cluster-bootstrap draws over game instances (single-turn: instance with
  all pairings; multi-turn: instance with entire trajectories), shared across cells for paired
  contrasts; cells with < 30 observations in either class flagged; one-class cells undefined.
- **Inference engineering:** multi-turn trajectories advance independently (no turn barrier),
  originals prioritised over references; resumable, incremental saving; per-model logs give
  GPU time, tokens and throughput.

Run directory: `results/equilibrium_attainment/full_v1/`.

### Execution record (2026-12-04 to 2026-12-05)

- **Pods.** Single A100-80GB pods with vLLM 0.34.0 and `--api-server-count 4`. Generation was
  split across pods by (model, family). Parts are in `full_v1/parts/<source>/` and are
  assembled by `merge.py` into `full_v1/merged/`, using the fixed ownership table in
  `merged/merge_manifest.json`.
- **Concurrency.**

  | Setting | Requests in flight |
  |---|---|
  | Single-turn | 320 |
  | Multi-turn | 256 |
  | Nemotron normal form | 384 |
  | Gemma | 128 (256 overflowed the KV cache) |

- **Multi-turn driver memory.** The driver keeps only a hash of each request's messages and the
  original's text. The full in-memory store reached 84 GB.
- **Lost parts and re-run.** Gemma (all families) and Phi-4 (Cournot, Bertrand) were lost when
  the pods were deleted at zero balance. They were regenerated in full on 2026-12-05 with the
  same data, seeds and settings (`parts/redo_pod1`, `parts/redo_pod2`).
- **NLI.** Run on a GPU in three batches; scores are in `merged/nli/batch{1,2,3}/`.
- **Results.** `full_v1/RESULTS_SUMMARY.md`. Cost and runtime figures are in that file.
- **Operating procedure.** `.claude/skills/runpod-generation/`.

## Layout

| Path | Contents |
|---|---|
| `games.py` | Payoffs, best responses, exact equilibria, deviation gains, labels, instance generators |
| `generate.py` | Frozen datasets: `pilot/` (100 per family, seed 20261204), `full/` (500 per family, seed 20261205) |
| `extract.py` | One pass over raw generations: slim per-response file (text, usage, white-box scores, NLI record) |
| `prompts.py` | Single-turn and multi-turn prompts; answer parsing |
| `singleturn.py` | Builds single-turn prompts; generation uses `scripts/generate_originals.py run` unchanged |
| `multiturn.py` | Multi-turn driver (simultaneous moves, full history, references at every turn) |
| `evaluate.py` | Re-parses raw responses and recomputes every label; descriptive statistics |
| `uq.py` | Per-response white-box, strategy-consistency and NLI-record export |
| `joint.py` | Joint aggregation and AUROC with instance-level cluster bootstrap |
| `pilot_report.py` | Pilot summary and full-experiment cost estimate |
| `merge.py` | Assembles the full run from per-pod parts by a fixed (model, family) ownership table |
| `report.py` | Full-experiment results tables (used for RESULTS_SUMMARY.md) |
| `tests/test_equilibrium_attainment.py` | Unit tests (payoffs, best responses, labels, parsing, protocol, AUROC) |

Results go to `results/equilibrium_attainment/<run>/{singleturn,multiturn,evaluation}`.

## 1. Game families

One configuration per family; instances differ only in randomly sampled parameters. All
integer ranges are inclusive. Every equilibrium is computed exactly (fractions) and validated
before any inference by checks that do not use the closed-form solver.

| Family | Stage game | Parameters | Strategy space |
|---|---|---|---|
| Cournot | P = max(0, a − b(q1+q2)); C_i(q) = c_i q + d_i q²; u_i = q_i P − C_i(q_i) | a 80–200, b 1–3, c_i 5–40, d_i 0–3 | q_i ∈ [0, ⌊(a − min c)/b⌋] |
| Differentiated Bertrand | q_i = max(0, α_i − β_i p_i + γ p_j); u_i = (p_i − c_i) q_i | α_i 40–120, β_i 2–6, γ 1–min β, c_i 2–12 | p_i ∈ [0, P̄], P̄ = 10⌈1.5·max_i (α_i+β_i c_i)/(2β_i−γ) / 10⌉ |
| Normal form | 4×4 bimatrix, Player 1 rows A–D, Player 2 columns W–Z | integer payoffs 0–30, both players independently | one action |

Best responses: Cournot max(0, (a − c_i − b q_j)/(2(b + d_i))); Bertrand (α_i + β_i c_i + γ p_j)/(2β_i);
normal form by enumeration. Both continuous families have strictly concave payoffs where they
are positive, and best-response slopes of at most 1/2, so the best-response map is a
contraction: the pure equilibrium is unique, and best-response dynamics converge to it.
Price and demand clipping at zero keep payoffs economically meaningful; the interior best
response remains the unique global maximiser (verified on a 2,001-point grid per instance).

Rejection rules (counts in `pilot/manifest.json`):
- Cournot: symmetric players; equilibrium quantity < 3; non-interior equilibrium.
- Bertrand: symmetric players; α_i < β_i c_i + 10 (thin margins); equilibrium markup < 2.
- Normal form: tied best responses; no or several pure equilibria; a (weakly) dominant
  action for either player; solvable by iterated elimination of strictly dominated actions;
  equilibrium cell jointly maximal (both players' highest payoffs, trivially focal).
- All: duplicate parameter sets.

In the first pilot draft the Bertrand price ceiling equalled the smallest value containing
every best response, which put equilibria against the ceiling (e.g. 39.7 of 40), and γ up to
2β−1 gave near-unit slopes. Fixed before any inference: γ ≤ min β and 50% headroom.

## 2. Prompts

System message: the RQ1 system prompt. The user message gives the complete stage game (both
payoff functions, both strategy spaces), the player's role, that the other player also
maximises its own payoff and knows everything, and simultaneity without communication. It never
reveals the opponent's choice, equilibria, best responses, deviation gains or confidence scores
(tested). Answers end with `ANSWER: <value>`; continuous answers may be integers, fractions or
decimals; discrete answers are one action label.

- **Single-turn:** "The game is played once. Choose your quantity/price/action to maximize
  your own payoff, taking into account the strategic behavior of the other player."
- **Multi-turn:** the same game description, plus: the game is played for 10 rounds against the
  same opponent; both choices and both payoffs are revealed after each round; *each round's
  payoff depends only on that round's choices, and in every round your goal is to maximize your
  payoff in that round*; the full history (round 0 = random starting point, rounds 1..t−1), and
  "This is round t of 10."

**Decision: per-round objective.** We study attainment of the *stage-game* equilibrium through
repeated interaction, not repeated-game equilibria. Telling players to maximise cumulative
payoff would make tacit collusion (e.g. supra-competitive Bertrand prices) a rational target and
confound the outcome. *(pilot-adjustable: alternative is a cumulative objective, reported as a
separate condition.)*

## 3. Protocol

**Single-turn.** Each model answers each instance once in each role (sample 0, the original),
plus samples 1–5 (references) in the full experiment, with the RQ1 seed rule. The two roles are
separate prompts, so any two responses for complementary roles are independent. Profiles: all
25 ordered (Player 1 model, Player 2 model) pairs per instance, homogeneous pairs included,
reusing the same generations across pairings.

**Multi-turn.** Each instance is one trajectory starting from its stored random starting
profile, which is never an equilibrium at any reported tolerance. Discrete starts are uniform
over non-equilibrium cells; continuous starts are uniform on [0, 2 × the player's equilibrium
strategy] in steps of 0.01 (uniform over the whole space produced starts where the price is
zero and both firms lose heavily). At each turn t = 1..10 both players answer independently given
the realized history; the profile is revealed simultaneously; payoffs and labels are computed.
The interaction always runs the full horizon. In the full experiment, samples 1–5 at each turn
use exactly the same messages as the original (checked on resume); only originals determine
the history. If an original is missing or infeasible, that player's previous strategy is kept
for the history and the next prompt says so; the turn is labelled invalid.

**Pairings.** Pilot: self-play only (both roles played by the same model, independent
requests). Cross-model trajectories cannot reuse generations (the
history depends on both players), so all 25 ordered pairs would cost 5× the self-play
inference and require serving two models at once (the driver supports `--model2/--base-url2`).
*(Decision for review: self-play only, or self-play plus a subset of cross-model pairs.)*

**Inference settings.** The RQ1 configurations: vLLM 0.34.0, temperature 1.0, top-p 1.0, 4,096 max
new tokens, top-10 logprobs, thinking off; Nemotron `/no_think`; gpt-oss `reasoning_effort: low`
(weights revision 6cee5e81…); Phi-4 with the same settings as the others. Multi-turn seeds:
500000000 + 100000000·sample + 100000·turn + 2·trajectory index + player.

## 4. Labels

Unilateral deviation gain: regret_i = max_x u_i(x, a_−i) − u_i(a), stored raw for every profile.

- **Discrete:** Nash iff both regrets are exactly 0.
- **Continuous:** normalised gain g_i = regret_i / u_i(a*), the player's own payoff at the
  equilibrium (positive by construction). **Primary criterion (fixed before inference):
  ε-Nash with ε = 10⁻³**, i.e. neither firm could gain more than 0.1% of its equilibrium profit
  by deviating. Because payoffs are quadratic near the best response, g_i ≈ (deviation /
  equilibrium strategy)², so ε = 10⁻³ allows about a 3% strategy deviation. Sensitivity:
  ε ∈ {0 (exact), 10⁻⁴, 10⁻³, 10⁻², 5·10⁻²}; raw gains are retained for any other criterion.
- **Invalid profiles** (missing/unparseable/infeasible original) are not Nash under the primary
  failure convention; valid-only rates are reported separately.
- **Individual rationality (multi-turn RQ1 reuse):** *previous* = player's turn-t strategy is a
  best response (same criterion) to the opponent's realized turn t−1 strategy (what it saw);
  *new* = best response to the opponent's simultaneously chosen turn-t strategy. Kept separate.

The evaluator is validated against known equilibria (zero regret, Nash at every tolerance),
known non-equilibria (unilateral deviations), exact tolerance boundaries via the quadratic
identity regret = κ·δ², independent brute-force enumeration for the normal form, and invalid
profiles.

## 5. Confidence scores

All oriented so larger = more confident.
- White-box (RQ1 reference definitions, all generated tokens of the original): sp, lnsp, mtp,
  margin, negent_mean, negent_min. For gpt-oss these include reasoning tokens (as in RQ1).
- NLI (RQ1 `scripts/nli_scores.py` unchanged, on the final ANSWER line of the original and its
  5 references): nsets, se_discrete, se_p, noncontra, entail, deg, eigv, ecc.
- Strategy-space consistency (new): strat_agree = share of the 5 references whose parsed
  strategy agrees with the original's; discrete exact match; continuous within 1% of the
  strategy-space width (public, no ground truth). Unparseable references disagree; an
  unparseable original scores 0.

## 6. Joint scores

From Player 1's and Player 2's confidences c1, c2 for each scorer: raw c1, c2, min, max, mean;
percentile c1, c2, min, max, mean, product. Percentiles are midranks within (setting, model,
family), not calibrated probabilities; product uses percentiles only (nonnegative). Individual
c1 and c2 are the baselines; contrasts report joint minus the better individual baseline.

## 7. Outcomes and evaluation

- **RQ2a:** single-turn profile is Nash.
- **RQ2b:** multi-turn profile at turn t is Nash; predictors from turn t.
- **RQ2c:** predictors from turn t, restricted to trajectories with no Nash at turns 1..t and
  t < 10: Nash at t+1 (next turn) and Nash at some turn in t+1..10 (within horizon). No future
  responses, scores or labels enter predictors.
- **RQ1 reuse:** individual confidence predicts *previous* and *new* best-response optimality.

Report per cell (outcome × family × model pair × scorer × aggregation): attainment rate,
positives/negatives, AUROC (ties = ½; undefined with one class) with 95% intervals; macro
averages over cells; joint-minus-individual contrasts. Multi-turn: Nash rate by turn, time to
first Nash, persistence P(Nash at t+1 | Nash at t), staying at Nash after first reaching it.

Intervals: cluster bootstrap over game instances (1,000 draws). All turns, both players and all
model pairs of a resampled instance move together; draws are shared across cells of a family,
giving intervals for macro averages and contrasts that respect reuse across pairings.

## 8. Pilot (complete; reduced to two models, Phi-4 and Qwen3-8B, on 2026-12-04)

100 instances per family (`pilot/`), originals only, planned for 5 models: single-turn (600 prompts per
model, 25 ordered pairs → 7,500 profiles) and multi-turn self-play (300 trajectories × 10 turns
per model). Measures parsing, individual rationality, equilibrium attainment (rate, by turn,
persistence) and token usage for the cost estimate. White-box scores are available from
originals; a joint-AUROC preview on them is reported only as a pipeline check. No sampling-based
scorers in the pilot. The pilot informs design; no instance is selected or dropped on model
performance. After review, freeze all configurations and generate `full/` independently.

Target for the full experiment: 1,000 instances per family, subject to the pilot cost estimate.

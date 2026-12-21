# RQ3 common-value auctions

This implements the agreed 11-condition design with 200 instances per condition, five models, one original plus five reference responses per bidder, and offline model crossing. It does not launch a server or provision a GPU automatically.

The default workload is **156,000 generations**, **11,000 self-play profiles**, and **135,000 profiles including all ordered model assignments**. Crossing uses original responses and costs no additional model calls. Six-bidder conditions can be added by changing `bidder_counts`, but require new generations with the correct bidder count in each prompt.

## Configuration

`config.json` contains editable implementation defaults for choices that were not yet finalized. These defaults are recorded in the generated dataset manifest and must be reviewed before a production run.

| Parameter | Default |
|---|---|
| Value distribution | Continuous uniform on [50, 150] |
| Private signal half-widths | 10 for low noise, 20 for high noise |
| Public signal half-width | 10 |
| Displayed signal precision | Six decimal places |
| Allowed bids | 0 through 150 in increments of 0.01, or ABSTAIN |
| Ties | Uniform among the highest participating bidders |
| Information-advantage block | Opponent information type private |
| Adverse-selection block | Equal signal precision, publicly known |
| Agreement tolerance | 1% of the prior interval width, with exact agreement also scored |

In the information-advantage block, the three structures are equally likely and independent of asset value. In asymmetric structures the better-informed position is equally likely to be either bidder. Each bidder learns its own type. It knows the distribution of information structures but is not told which structure was selected. Its own type can imply some information about the opponent. Set `information_visibility` to `public` to disclose both types instead.

The public signal is a single additional uniform-noise draw, independent of private signals conditional on asset value. Every bidder sees the same rounded public signal. Conditions use matched latent values and signal-noise draws across noise levels, public-signal treatments, and bidder counts. The first two private draws are also shared with the three-bidder treatment. All matched treatments share one cluster ID.

Bayesian posterior moments account for the rounding bin of each displayed signal. They integrate the exact piecewise-polynomial likelihood with rational arithmetic. The realized asset value and the posterior benchmarks remain in evaluator data and never enter prompts.

## Generate and inspect a dataset

Run commands from the repository root. Dataset generation, preparation, scoring, and crossing use Python's standard library.

```bash
python3 experiments/common_value_auctions/pipeline.py generate \
  --config experiments/common_value_auctions/config.json \
  --output experiments/common_value_auctions/full

python3 experiments/common_value_auctions/pipeline.py prepare \
  --data experiments/common_value_auctions/full \
  --output results/common_value_auctions/full_v1
```

Use a separate seed and split for an independent pilot:

```bash
python3 experiments/common_value_auctions/pipeline.py generate \
  --config experiments/common_value_auctions/config.json \
  --instances 20 --seed 20261214 --split pilot \
  --output experiments/common_value_auctions/pilot
```

Generated artifacts:

- `instances.jsonl`: evaluator-only auction parameters, values, private signals, and posterior moments.
- `manifest.json`: complete configuration, dataset hash, counts, and workload.
- `RUN/run_manifest.json`: dataset and prompt hashes and selected models.
- `RUN/models/MODEL/prompts.jsonl`: information-safe messages, one per auction and bidder position.

Directories must not already exist for generation and preparation. This prevents accidental replacement of a frozen dataset or run. Read a model's prompt file before inference. Do not send the evaluator dataset to the model API.

## Generate responses on A100 GPUs

Use the existing vLLM server launcher and environment from RQ1/RQ2:

```bash
python3 scripts/run_vllm.py --model Qwen/Qwen3-8B \
  --api-server-count 4 --max-logprobs 10
```

In a second terminal:

```bash
python3 experiments/common_value_auctions/pipeline.py run \
  --run results/common_value_auctions/full_v1 \
  --model qwen3_8b --base-url http://127.0.0.1:8000/v1 --concurrency 128
```

Model keys are `qwen3_8b`, `gpt_oss_20b`, `gemma_4_12b_it`, `nemotron_nano_9b_v2`, and `phi_4`. Start the corresponding server checkpoint before running each model. The runner reuses the RQ1/RQ2 temperature, token limits, model-specific reasoning settings, top-10 log probabilities, and deterministic seed rule. A completed response is saved immediately. Rerunning resumes missing samples and never silently retries a truncated or invalid answer.

Each model run directory has an exclusive generation lock. To split a model across GPUs, prepare separate run directories with identical datasets and prompts, then select disjoint conditions:

```bash
python3 experiments/common_value_auctions/pipeline.py run \
  --run results/common_value_auctions/shard_a --model qwen3_8b \
  --conditions adverse_n2_low_public0 adverse_n2_low_public1
```

Condition names are listed in `manifest.json` under `workload.conditions`. Filtering conditions preserves the prompt indices and seeds. Keep the full prompt file in every shard. Do not edit it to partition work.

Merge completed or partial shards before scoring:

```bash
python3 experiments/common_value_auctions/pipeline.py merge \
  --inputs results/common_value_auctions/shard_a results/common_value_auctions/shard_b \
  --output results/common_value_auctions/merged
```

Merge checks dataset, prompt, and generation settings. Conflicting duplicate responses fail. Identical duplicates are included once. Model subsets prepared with `prepare --models` can be merged too. Partial merged runs can resume with `run` using the recorded endpoint, or be merged again after the remaining shards finish.

## Score and cross models

Repeat scoring for every generated model:

```bash
python3 experiments/common_value_auctions/pipeline.py score \
  --data experiments/common_value_auctions/full \
  --run results/common_value_auctions/full_v1 --model qwen3_8b
```

Scoring requires all original and reference samples for the selected conditions. `--conditions` supports completed condition subsets. Missing responses, duplicate samples, changed prompts, incorrect seeds, or mismatched datasets fail explicitly.

The `ESTIMATE` and `BID` fields are parsed separately. A malformed estimate does not invalidate a valid bid. Fractions, integers, decimals, and common mathematical wrappers are supported. A field that is invalid in this reading is read a second time after removing the presentation wrappers that RQ1 and RQ2 remove (`\text{`, `\boxed{`, `\mathrm{`, `\mathbf{`, braces, `\(`, `\)`, `\[`, `\]`) and a leading Markdown heading or list marker (`#`, `-`, `*`, `•`, `1.`). In this second reading the value must follow the tag on the same line, so a bare heading such as `### BID:` is a label. The second reading replaces the first only when it is valid, so it never changes a field that was already valid. Its `source` ends in `_presentation`. Re-scoring keeps an existing NLI records file whose content is unchanged, so NLI scores stay valid after a parser revision. A field that appears once is read where it appears. A field that appears more than once is read from the required ending: the last two non-empty lines must be an `ESTIMATE` line followed by a `BID` line. Otherwise the repeated field is invalid. Each parsed field records `source` as `unique` or `final_lines`. Non-finite values, off-grid bids, and out-of-range values are invalid. Off-grid bids are not rounded. No text is guessed from the reasoning.

Scoring writes:

- Full-response token UQ, using the existing RQ1 implementation.
- Separate estimate and bid agreement scores, exact and tolerance-based.
- Separate numeric-category entropy scores, labeled as numeric rather than NLI semantic entropy.
- Field-specific NLI input records, built as in RQ1 and RQ2.
- Parsing diagnostics and sample completeness information.

Optional NLI scoring reuses the existing DeBERTa scorers. Run on a machine with numpy, torch, and transformers installed:

```bash
python3 experiments/common_value_auctions/pipeline.py nli \
  --run results/common_value_auctions/full_v1 --model qwen3_8b
```

NLI runs exactly as in RQ1 and RQ2: `scripts/nli_scores.py` with microsoft/deberta-large-mnli, the same eight scores, the same normalized-equality shortcut, and set masses from full-response log probabilities. Each field is scored separately. Its text is the raw text of the last line tagged `ESTIMATE` or `BID`, with presentation wrappers removed by `grade_originals.answer_line`, or empty when the tag is missing. This text is not the parser's validated value, so invalid fields still enter NLI as written. The shortcut strips punctuation, so it can treat two different numbers such as 60.5 and 6.05 as equal. NLI scores are added automatically during evaluation when present and must be generated consistently across models if selected for analysis.

Reflexive scores (`response_ptrue`, `response_verbalized`) come from `reflexive.py`, which borrows the watermark-uq reflexive pass: uqlm's P(True) prompts and LM-Polygraph's verbalized 2S question, sent to the model that wrote each original response, with temperature 1 and no reasoning phase (gpt-oss replies directly in its final channel). P(True) is the probability of "True" over "True" plus "False" among the first token's top 20 candidates. Verbalized confidence is the first number of the reply, read as a fraction or a percentage. A reply without a usable verdict or probability scores 0. Build the inputs locally with `reflexive.py build`, run `reflexive.py run` next to a vLLM server for the model, and score with `reflexive.py score`. The scores are added during evaluation when present.

Cross the original responses offline:

```bash
python3 experiments/common_value_auctions/pipeline.py evaluate \
  --data experiments/common_value_auctions/full \
  --run results/common_value_auctions/full_v1 \
  --output results/common_value_auctions/full_v1/evaluation
```

Use `--crossing self` for self-play only, or the default `all` for every ordered model assignment. Do not change bidder count or combine private signals from unrelated auction instances during crossing. Model identities and self-play are not announced in the prompts, so the same decisions support both evaluations.

Invalid bids invalidate the auction profile for economic outcomes. They are not converted into abstentions. Valid abstentions are allowed, and an all-abstention auction has no sale. Tie outcomes are averaged exactly under uniform tie-breaking rather than resolving a new random coin flip in every recombination. Losses are conditional on a valid sale.

## Statistical analysis

```bash
uv run --with numpy python experiments/common_value_auctions/pipeline.py analyze \
  --evaluation results/common_value_auctions/full_v1/evaluation --bootstrap 1000
```

`analysis.json` contains per-condition, per-ordered-assignment results and separate self-play and mixed-model macro summaries. `condition_macro` averages model assignments within each condition. `treatment_contrasts` reports the 12 comparisons that change one factor at a time, separately for self-play and mixed models. Each contrast subtracts the reference condition's mean winner shortfall from the target condition's mean. Shared base-instance bootstrap draws keep all reused decisions and matched treatments together. Model crossings do not increase the number of independent clusters.

For bidder-count contrasts, each side averages the assignments available at that count. These compare populations of assignments, not individually paired two- and three-bidder assignments. Confidence intervals are pointwise and do not adjust for multiple comparisons. Undefined outcomes and bootstrap replicates are reported explicitly.

### Hypotheses and outputs

All informational-advantage conditions have two bidders and no public signal. The symmetric low-noise condition checks for systematic positional differences using `position_posterior_variance_gap` and each scorer's `position_confidence_gap`. Evaluate this control in self-play or across balanced mixed-model assignments, since a single mixed assignment can confound model and position. A confidence interval containing zero does not establish equivalence.

In the unequal-precision and uninformed-bidder conditions, the hypothesis is that confidence identifies the bidder with lower posterior variance better than chance. Use `information_advantage_auroc` and `information_advantage_accuracy`, with 0.5 as the chance benchmark. Equal posterior variances are excluded.

For the adverse-selection block, the condition-specific hypotheses are:

| ID | Condition | Expected comparison in mean winner shortfall |
|---|---|---|
| A1 | 2 bidders, low noise, no public signal | Above zero |
| A2 | 3 bidders, low noise, no public signal | Greater than A1 |
| A3 | 2 bidders, high noise, no public signal | Greater than A1 |
| A4 | 3 bidders, high noise, no public signal | Greater than A3 and A2 |
| A5 | 2 bidders, low noise, public signal | Less than A1 |
| A6 | 3 bidders, low noise, public signal | Less than A2 and greater than A5 |
| A7 | 2 bidders, high noise, public signal | Less than A3 and greater than A5 |
| A8 | 3 bidders, high noise, public signal | Less than A4 and greater than A7 and A6 |

These directions are empirical hypotheses, not theoretical guarantees for the generated bidding policies. In every adverse-selection condition, the UQ hypothesis is that lower winner confidence predicts realized loss, measured by `loss_auroc` above 0.5. Confidence versus selection-shortfall correlations have no prespecified direction. The A1 baseline uses `winner_shortfall` in `condition_macro`. All other comparisons use `treatment_contrasts`.

The implemented operational outcomes are:

1. **Informational advantage:** Which of the two bidders has smaller Bayesian posterior variance given its own information. Equal variances are excluded from the directional label. Score differences are evaluated by AUROC and directional accuracy, with confidence ties worth half. All-response and valid-field sensitivity versions are included.
2. **Adverse selection:** The winner's Bayesian value estimate before bidding minus the realized asset value, normalized by prior width. Its mean across winning observations estimates selection. Correlations with winner confidence and relative confidence, and mean shortfalls in five confidence-percentile bins, are reported. The individual residual is not treated as a definitive adverse-selection label.
3. **Consequences:** Winner loss frequency, loss magnitude, profit, and loss-prediction AUROC. Posterior variance and bid minus posterior mean are baseline predictors.

Token scores cover the full response. Numeric and NLI scores are specific to each field. Score percentiles are computed within model and condition, pooling roles, without outcome labels. These are ranking scores rather than calibrated probabilities. Negative confidence is the predictor for loss AUROC. No directional sign is imposed on correlations with selection shortfall.

The default analyzed scorers are `estimate_agreement`, `bid_agreement`, `response_lnsp`, and `response_negent_mean`. Use `--scorers` to choose other available scores, such as `bid_agreement_exact`, `estimate_numeric_negentropy`, or `bid_entail` after NLI scoring.

The analysis does not compute Bayesian equilibrium bids, counterfactual opponent policies, expected bidding regret, or an exact conditional-on-winning posterior for each original response. It does not infer irrationality from an individual realized loss. The operational definitions and numerical defaults should be reviewed before freezing the scientific protocol.

## Exploratory diagnostics after generation

The separate `exploratory_uq.py` script uses existing scored originals only. It compares confidence filtering for calculation error, posterior variance, and winner outcomes. It also measures matched changes in raw scores and tests whether UQ adds to bid-based loss prediction using five folds grouped by underlying auction instance.

```bash
uv run --with numpy python experiments/common_value_auctions/exploratory_uq.py \
  --data experiments/common_value_auctions/full \
  --run results/common_value_auctions/full_v1 \
  --models gpt_oss_20b qwen3_8b \
  --output results/common_value_auctions/exploratory/uq_diagnostics.json
```

Only list models whose scoring is complete. The output must not already exist. These are exploratory analyses introduced after examining the first model's results. Confidence intervals are pointwise. Filtering existing winner outcomes does not simulate bidders abstaining or auctions being rerun. The script does not calculate equilibrium bidding regret.

## Tests

The executing agent should run these local checks before the independent pilot. The latest treatment-comparison additions have not been executed by the authoring agent. GPU inference remains unverified.

```bash
uv run --with numpy python -m unittest discover -s tests -p test_common_value_auctions.py -v
uv run --with numpy python tests/test_rq3_exploratory.py
```

Tests cover analytic posterior moments, independent numerical integration, selection from unbiased signals, information leakage, matched conditions, parsing, ties, abstention, hashes, incomplete samples, shard merging, resumable inference with a mocked server, model crossing, and shared bootstrap clusters. No test calls an external model API.

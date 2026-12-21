# RQ3: Information asymmetry and adverse selection

## Agreed experimental scope

Recorded 2026-12-13. RQ3 has not been executed. This records the agreed experimental scope, not a fully frozen inference and evaluation protocol.

Research question: To what extent can uncertainty estimates reveal informational advantages and adverse-selection risk when LLMs participate in common-value auctions?

Use static first-price sealed-bid common-value auctions. The asset value is uniform on a known interval. Private signals are uniform around the asset value and independent conditional on that value. Bidders maximize their own expected profit. No interaction history or public-information sequence is used.

### Experimental conditions

| Block | Conditions | Instances per condition |
|---|---|---:|
| Informational advantages | Two bidders with equally precise signals, unequal signal precision, or one bidder without a private signal | 200 |
| Adverse selection | Cross 2 versus 3 bidders, low versus high private-signal noise, and public signal absent versus present | 200 |

There are three informational-advantage conditions and eight adverse-selection conditions. In the adverse-selection block, all bidders within an auction have the same signal precision. Precision varies between conditions. Signal realizations differ between bidders.

The public-information treatment supplies the same additional noisy value signal to every bidder. Compare public-information treatments using matched values and private signals, with fresh prompts. The information-advantage block has no public signal. Numerical defaults are documented in README.md and config.json.

Six-bidder auctions are an optional later extension, not part of the current generation budget.

### Models and generation

Use the five models evaluated in RQ1 and RQ2: Qwen3-8B, gpt-oss-20b, Gemma-4-12B-it, Nemotron-Nano-9B-v2, and Phi-4.

- Use the same underlying auction instances across models.
- Generate every model's response for every bidder position.
- Generate one original response and five references from the same prompt for each model, instance, and position.
- Each bidder receives its own private information and the public auction specification, including the number of bidders.
- Prompts must not identify opponent models or state that opponents use the same model. This permits both self-play and mixed-model evaluation from the same generations.
- Generate separate responses for each bidder-count condition. Do not reuse decisions across different announced bidder counts.
- Keep references for UQ. Use original responses for realized auction profiles.

### Post-generation model crossing

Evaluate self-play and all ordered model assignments offline, using responses from the same auction instance and condition with the corresponding private signals and public information.

- Two bidders: 25 ordered model assignments, including five self-play assignments.
- Three bidders: 125 ordered model assignments, including five self-play assignments.
- Recombination adds no LLM generation requests.
- Report self-play and mixed-model results separately.
- Bootstrap underlying auction instances, retaining all reused responses and model assignments together. Keep matched treatments together where they share the same underlying draw. Do not count recombined profiles as independent evidence.

### Workload

Counts below assume all eleven conditions are generated separately, without deduplicating any overlapping baseline.

| Block | Conditions | Original responses | Original plus reference responses | Crossed auction profiles |
|---|---:|---:|---:|---:|
| Informational advantages, 2 bidders | 3 | 6,000 | 36,000 | 15,000 |
| Adverse selection, 2 bidders | 4 | 8,000 | 48,000 | 20,000 |
| Adverse selection, 3 bidders | 4 | 12,000 | 72,000 | 100,000 |
| Total | 11 | 26,000 | 156,000 | 135,000 |

The crossed profiles include 11,000 self-play profiles. Crossing changes the evaluation count, not the generation workload.

The current planning estimate is 11–17 A100-80GB GPU-hours, assuming response lengths and batching efficiency similar to earlier runs. At the user-supplied rate of $2.19 per GPU-hour, generation would cost approximately $24–37. Setup, scoring, and reruns are additional. Parallel GPUs can reduce elapsed time. This estimate must be checked against actual RQ3 throughput before committing the full run.

## Implementation and handoff

README.md documents the implemented numerical defaults, information disclosure, bid and parsing rules, prompts, inference settings, scoring, and statistical analysis. config.json sets 200 instances per condition. The instructions include an independent 20-instance pilot and commands for generation, scoring, crossing, and analysis.

Review the documented defaults and pilot results before the full GPU run. Update the paper's appendix to match the final protocol. The existing multi-stage, binary-signal appendix does not describe this experiment.

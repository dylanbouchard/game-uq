# strategic_uq

Single-decision strategic games against a **fully specified opponent**, so every LLM answer
gets an exact regret. Instances are randomized (no memorizable textbook answers) and each
game has difficulty presets whose parameters you can override per run. Pure stdlib, Python 3.9+.

```bash
# count calls and show one prompt per cell, no API use
PYTHONPATH=src python3 -m strategic_uq.run --config configs/pilot.json --plan --show-prompts
# run (resumes automatically if interrupted; failed calls are retried on re-run)
PYTHONPATH=src python3 -m strategic_uq.run --config configs/pilot.json --env-file ../cost-optimization/.env
# override top-level keys without editing the file
PYTHONPATH=src python3 -m strategic_uq.run --config configs/pilot.json --set n_samples=10 --set run_name='"pilot10"'
# re-summarize
PYTHONPATH=src python3 -m strategic_uq.summarize results/pilot/decisions.jsonl --opt-tol 0.01
# tests (no API)
python3 tests/test_strategic_uq.py
```

## Games

| game | decision | what makes it hard | exact solver |
|---|---|---|---|
| `matrix` | one action label | 2-3 players, many actions, near-uniform opponent mixes, distractor payoffs | enumerate expected payoffs |
| `blotto` | troop allocation | many fields/troops, opponent mixes over allocations, unequal field values | dynamic program (payoff is separable by field) |
| `first_price` | bid | many rivals, mixture or discrete rival bid distributions | grid over cents |
| `second_price` | bid | nothing: truthful bidding is dominant (easy control) | bid = value |
| `cournot` | quantity | nonlinear demand, quadratic cost, capacity, several rivals with random quantities | 1-D search |
| `stackelberg` | quantity (leader) | follower is a mix of profit-maximizing types (own costs) and fixed-quantity types | nested 1-D search |

Presets: `matrix`/`blotto`/`first_price`/`second_price` have 1-5, `cournot`/`stackelberg` have 1-4.
Every parameter and preset is listed in each game's `DEFAULTS` / `PRESETS` (`src/strategic_uq/games/*.py`).

## Config

```jsonc
{
  "run_name": "pilot", "output_dir": "results", "seed": 0, "concurrency": 8,
  "n_instances": 20,            // per cell; identical instances across models (seeded)
  "n_samples": 5,               // answers per (instance, model): for sampling-based UQ
  "verbalized_confidence": true,// ask for "CONFIDENCE: 0-100" after the answer
  "save_reasoning": false,      // also store hidden reasoning text (large)
  "model_defaults": {"temperature": 0.7, "max_tokens": 16000, "no_think": true, "logprobs": 1},
  "models": ["Qwen/Qwen3.5-9B",
             {"name": "zai-org/GLM-5.3-Flash", "label": "glm", "extra": {"reasoning_effort": "low"}}],
  "games": [
    {"game": "matrix", "sweep": {"difficulty": [1, 3, 5]}},          // one cell per level
    {"game": "first_price", "difficulty": 4,
     "params": {"n_bidders": 8, "value": [40, 90]},                  // override preset values
     "n_samples": 10, "models": ["glm"]},                            // per-cell overrides
    {"game": "matrix", "label": "size", "sweep": {"n_actions": [2, 4, 8]}}  // sweep any param
  ]
}
```

Parameter values: a number/string is fixed; `[lo, hi]` is drawn per instance (integers if
both ends are ints); `{"choice": [...]}` picks one; `{"value": [a, b]}` passes a literal list.
Model fields: `name`, `label`, `temperature`, `max_tokens`, `top_p`, `no_think`, `logprobs`
(top-k), `extra` (merged into the request body). `mock:best` / `mock:random` / `mock:noisy`
run offline for pipeline checks.

## Outputs (`results/<run_name>/`)

- `instances.jsonl`: state, prompt, best action, best and baseline expected payoff
- `decisions.jsonl`: one row per answer: parsed action, `valid`, `truncated`, `regret`,
  `norm_regret`, `confidence`, answer-line token logprobs (with top-k), usage, cost
- `errors.jsonl`, `summary.csv`, `config.json`

`norm_regret = (best EV - chosen EV) / (best EV - baseline EV)`. Baseline is the worst
action for `matrix`/`blotto` and the outside option (quantity 0 / bid 0) for continuous games,
where it reads as "share of attainable profit lost" (> 1 = losing money). An answer without an
`ANSWER:` line is invalid; nothing is guessed from the reasoning.

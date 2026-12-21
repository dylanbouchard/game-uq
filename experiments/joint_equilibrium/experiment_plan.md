# RQ2: offline reuse of RQ1 generations

Evaluate whether existing confidence scores predict pure-strategy Nash equilibrium
attainment after recombining saved, single-turn actions. No new LLM or NLI inference.
The implemented protocol and results are in
`results/joint_equilibrium/rq2_v1/RQ2_summary.md`; regenerate with
`uv run --with numpy python scripts/evaluate_rq2.py`.

Only Colonel Blotto supplies two compatible player roles and both utilities in the
existing prompts: equal budgets, common battlefield values, and symmetric split ties.
The other four scored families lack a second player's specified utility or compatible
strategy representation. In particular, a two-product price vector is one firm's
joint choice, and Cournot's aggregate other-firm output does not specify one opponent's
cost. Those families are excluded, rather than silently assuming symmetry or inventing
opponent objectives. The generated eligibility table also records the three unscored
RQ1 families. Consequently no continuous-equilibrium tolerance analysis is applicable.

Pair every distinct model's original response with the other model's original on the
same frozen instance (six cells). Symmetric role reversal is not duplicated. For each
model also pair original sample 0 with independent sample 1 (four auxiliary cells).
Never pair a generation with itself. Homogeneous NLI confidence excludes the paired
response from its references; both agents use samples 2–5. This uses only existing
cached NLI probabilities. Homogeneous and cross-model summaries remain separate.

Recompute both best responses by exhaustive enumeration of all 1,001 feasible
allocations. Compare doubled integer payoffs exactly, accepting all optimal ties.
Store maximizing deviations and each unilateral deviation gain. Invalid profiles
have a separate validity flag and no intrinsic equilibrium label; evaluate both the
all-profile failure convention and valid-only population.

Evaluate all RQ1 scores with min/max/mean and individual-player baselines on raw and
within-model/game percentile scales; product is only defined on percentile scores.
Percentiles are empirical midranks, computed separately by protocol/sample because
homogeneous NLI uses a different reference set. They are not calibrated probabilities.
Use 1,000 stratified bootstrap draws for cell AUROCs and paired cell comparisons.
Macro intervals and contrasts jointly resample shared instance IDs across pairs.
Report undefined single-class results, rare-class warnings, effective bootstrap
replicates, parsing coverage, and high-confidence non-equilibrium profiles.

This protocol measures equilibrium of recombined strategies, not actual interaction
or attempts to attain equilibrium. Agents selected actions against the scripted
opponent allocation. Sparse equilibrium profiles may prevent useful discrimination
analysis even when best-response correctness was frequent in RQ1.

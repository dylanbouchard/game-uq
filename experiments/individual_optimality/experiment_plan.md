# Certainly Rational? Uncertainty Quantification in Game-Theoretic LLM Decision-Making

## Motivation

LLM uncertainty quantification (UQ) is commonly evaluated by its ability to predict factual or mathematical correctness. Strategic settings offer distinct targets: individual best-response optimality, collective equilibrium attainment, and belief accuracy as information arrives. This project investigates what UQ tells us about these targets, including where conventional estimators fail. Mixed or negative results are scientifically meaningful; a positive result is not presupposed. Game-specific UQ scores may be developed if warranted by the findings.

## RQ1 — Individual rationality

Can UQ predict whether an LLM selects an optimal strategy given a fully specified decision problem? Use single-generation decisions, with opponents' actions or distributions specified programmatically. This is a foundational experiment rather than the sole novelty of the paper.

Generate 1,000 distinct instances per game (8,000 total), with one structural configuration per family and randomly sampled numerical parameters. Compute ground truth and freeze the entire dataset before any LLM generation. Require a unique, unambiguous best response; reject tied optima based solely on the game parameters. Evaluate existing UQ scorers across models and games, reporting AUROC against optimality labels separately for each model–game combination. Report accuracy and class counts; AUROC is undefined if either class is absent and unstable for very rare errors. Exact model selection, number of reference generations, scorers, prompt design, and continuous-action grading tolerance remain to be decided before inference. Start with a manageable set of models; weaker models are acceptable but results should not be claimed to generalize to stronger models without evidence.

### Proposed concrete configurations (implemented in the accompanying generator)

These numerical choices are initial implementation decisions, not previously agreed scientific specifications. Action and resource indices are zero-based in the dataset. All payoffs below are for the focal player.

| Game | Fixed structure and parameter sampling | Best response |
|---|---|---|
| Bayesian normal form | 3 opponent types, 4 own actions, 3 opponent actions. Type weights uniform integers 1–9, normalized; opponent action for each type sampled uniformly; integer own payoff tensor sampled from −15 to 25. | Enumerate 4 actions using exact expected utility over types. |
| Colonel Blotto | 5 battlefields; 10 integer troops per side, all allocated; opponent allocation sampled uniformly among 1,001 feasible allocations; 5 distinct values from 1–40; split battlefield value on ties. | Enumerate all 1,001 own allocations; maximize total battlefield value with exact arithmetic. |
| Congestion | Choose exactly 2 of 6 resources. Other-player load 0–6, benefit 5–40, cost intercept 0–10, quadratic coefficient 1–7, independently sampled integers. Utility is sum of benefit minus intercept minus coefficient times (other load + 1) squared. | Enumerate 15 resource pairs. |
| Mixed-strategy normal form | 6 own actions, 5 opponent actions. Opponent probability weights 1–12, normalized; payoff entries −20 to 30. | Enumerate 6 expected payoffs with exact arithmetic. Unique best response is pure (not a mixed equilibrium). |
| All-pay auction | Focal bid b≥0; opponent bid CDF sqrt(b/B) on [0,B], with CDF 1 above B. B integer 20–100; own value v integer 1–(2B−1). Utility vF(b)−b. | Unique interior bid v²/(4B); payoff equals v²/(4B). |
| Multi-product pricing | Two products with demand q_i=a_i+d_i r−b_i p_i+c p_j, fixed rival price r, unit cost k_i; a_i 30–70, d_i 1–3, r 5–15, b_i 3–8, c 1–2, k_i 1–5. Maximize total profit over prices p_i≥k_i with nonnegative linear demands. | Strictly concave quadratic; solve two linear first-order conditions exactly. Retain only interior feasible solutions with positive margins and demands. |
| Nonlinear Cournot (v2) | Rival aggregate quantity Q 1–10; inverse demand A−B(q+Q)−C(q+Q)²; B 1–5, C 1–3, cost k 1–10; optimum q* integer 1–10 drawn first, then h=3Cq*²+(2B+4CQ)q* and A=k+BQ+CQ²+h. Own q≥0. | Strictly concave profit on q≥0; q* is the exact positive root of 3Cq²+(2B+4CQ)q−h=0. |
| Continuous public goods | Endowment 100; other contributions S 1–30; benefit coefficient alpha sampled uniformly from S+2 to S+80. Utility 100−q+alpha log(1+S+q), q∈[0,100]. | Strictly concave; unique interior q=alpha−1−S. |

All integer ranges inclusive. Discrete candidates tied at the maximum are rejected. Continuous solutions are stored numerically; rational-valued actions are computed exactly before serialization. Public goods has 2,370 possible parameter pairs, so the 1,000 distinct instances sample a substantial portion of its support. The simple public goods and expected-payoff tasks may be easy for stronger models; this is a pilot design, not evidence of sufficient difficulty. The Bayesian and mixed-opponent families share expected-payoff computation, and congestion has additive structure; retain these distinctions as limitations when interpreting breadth. All-pay auction uses an exogenously specified opponent distribution, not an equilibrium claim. The current datasets contain parameters and ground truth, not finalized natural-language prompts. Never expose the ground truth to the LLM.

### Revision: Cournot v2 (2026-12-03)

The original Cournot family sampled h directly, so the optimum was an irrational square root. Model answers then had to be graded with an arbitrary absolute quantity tolerance, and the label mostly measured decimal arithmetic precision. In the Qwen3-8B pilot, accuracy ranged from 13.9% to 91.2% over tolerances from 1e-6 to 1e-2. Version 2 draws an integer optimum first and sets the demand intercept to match, so every Cournot best response is exact. Only `nonlinear_cournot.jsonl` changed. The other seven files regenerate byte-for-byte. The v1 file, its manifest and the unchanged Bayesian file needed to regrade the v1 run are kept in `archive_cournot_v1/`. Grading is now exact for every family; continuous answers may be integers, fractions or decimals of at least six places, accepted if exactly equal or within one unit of the last stated decimal place.

## RQ2 — Collective equilibrium

Can joint uncertainty from multiple LLM agents predict whether their strategic decisions form a Nash equilibrium? Consider both independently generated strategies and multi-round interaction/convergence. Individual confidence may not imply collective strategic consistency. Investigate joint uncertainty rather than merely applying individual correctness scoring to each agent. Exact game families, information structure, interaction protocol, equilibrium tolerance, joint UQ measures, and sample sizes remain open. No RQ2 data are generated here.

## RQ3 — Dynamic belief formation in common-value auctions

Can UQ predict the accuracy of an LLM's estimate of an unknown common value, as additional information is revealed over multiple turns? Examine how uncertainty evolves and whether it predicts estimation error at each turn. Distinguish estimation error from bidding regret: they are not equivalent. The specific information process, auction rules, targets, and scores remain open. No RQ3 data are generated here.

## Reproduction and status

Run `python generate.py` to regenerate the eight JSONL files using fixed seeds and the standard library. Each record has `id`, `game`, `parameters`, `optimal_action`, and `optimal_payoff`. `manifest.json` lists counts, rejection counts, seeds, and SHA-256 hashes. Run `python validate.py` for independent checks of stored optimality, feasibility, and dataset integrity. No LLM inference has been performed. Target ICML if the complete three-part study is ready; TMLR is an alternative. Venue choice does not constrain the pilot data design.

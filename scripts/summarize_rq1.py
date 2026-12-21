#!/usr/bin/env python3
"""Write the RQ1 summary: accuracy per model x game and AUROC of every UQ scorer.

Reads results/individual_optimality/auroc_v1/<model>/{whitebox/whitebox_auroc.json,nli/auroc.json}
for every model in MODELS that has both files, and writes results/individual_optimality/RQ1_summary.md.

  python3 scripts/summarize_rq1.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'results' / 'individual_optimality'
A = ROOT / 'auroc_v1'
MODELS = [('qwen3_8b', 'Qwen3-8B'), ('gpt_oss_20b', 'gpt-oss-20b'), ('gemma_4_12b_it', 'Gemma-4-12B-it'),
          ('nemotron_nano_9b_v2', 'Nemotron-Nano-9B-v2'), ('phi_4', 'Phi-4')]
GAMES = [('bayesian_normal_form', 'Bayesian normal form'), ('colonel_blotto', 'Colonel Blotto'),
         ('all_pay_auction', 'All-pay auction'), ('multi_product_pricing', 'Multi-product pricing'),
         ('nonlinear_cournot', 'Nonlinear Cournot v2')]
WB = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min']
NLI = ['nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc']
DESC = {
    'sp': 'sequence probability (sum of token logprobs)',
    'lnsp': 'length-normalised sequence probability (mean token logprob)',
    'mtp': 'minimum token probability',
    'margin': 'mean top-1 minus top-2 token probability',
    'negent_mean': 'mean top-10 token negentropy',
    'negent_min': 'minimum top-10 token negentropy',
    'nsets': 'minus number of semantic sets',
    'se_discrete': 'minus discrete semantic entropy',
    'se_p': 'minus semantic entropy weighted by length-normalised sequence probability',
    'noncontra': 'mean bidirectional 1 - P(contradiction), original vs samples',
    'entail': 'mean bidirectional P(entailment), original vs samples',
    'deg': 'degree (LM-Polygraph Deg) of the entailment graph',
    'eigv': 'minus sum of Laplacian eigenvalues (EigV)',
    'ecc': 'minus eccentricity (Ecc)',
}


def load():
    data = {}
    for key, name in MODELS:
        wb, nl = A / key / 'whitebox' / 'whitebox_auroc.json', A / key / 'nli' / 'auroc.json'
        if not (wb.exists() and nl.exists()):
            continue
        w, n = json.loads(wb.read_text())['games'], json.loads(nl.read_text())['games']
        data[name] = {}
        for g, _ in GAMES:
            assert w[g]['accuracy'] == n[g]['accuracy'] and w[g]['n'] == n[g]['n'], (key, g)
            data[name][g] = {'n': w[g]['n'], 'pos': w[g]['best_responses'], 'acc': w[g]['accuracy'],
                             'auroc': {**w[g]['auroc'], **n[g]['auroc']}}
    return data


def fmt(cell, ci=True):
    a = cell['auroc']
    if a is None:
        return 'n/a'
    return f"{a:.3f} [{cell['ci95'][0]:.2f}, {cell['ci95'][1]:.2f}]" if ci else f'{a:.3f}'


def main():
    data = load()
    models = list(data)
    out = ['# RQ1 summary: best-response accuracy and UQ AUROC', '',
           f"Models: {', '.join(models)}. Five games, 1,000 prompts each. Each model answered every prompt",
           'once as the original (sample 0) and five more times (samples 1-5), at temperature 1.0 with',
           'distinct seeds. Accuracy and AUROC are for the originals; samples feed the NLI scorers.', '',
           '**Correctness:** the original plays an exact best response (discrete actions match exactly;',
           'continuous answers equal the exact rational optimum, or a decimal with at least six places',
           'within one unit of its last place). Unparseable or invalid answers count as incorrect.', '',
           '**AUROC:** positive class = correct; all scores are oriented as confidences. 95% intervals',
           'come from a stratified bootstrap (1,000 resamples). `neg` is the number of incorrect',
           'originals: with few negatives, intervals are wide.', '',
           '## Accuracy', '',
           '| Game | ' + ' | '.join(models) + ' |', '|---|' + '---:|' * len(models)]
    for g, gname in GAMES:
        out.append(f'| {gname} | ' + ' | '.join(
            f"{data[m][g]['acc'] * 100:.1f}% ({data[m][g]['pos']}/{data[m][g]['n']})" for m in models) + ' |')
    out.append('| **Mean** | ' + ' | '.join(
        f"**{sum(data[m][g]['acc'] for g, _ in GAMES) / len(GAMES) * 100:.1f}%**" for m in models) + ' |')

    out += ['', '## Mean AUROC across the five games', '',
            'Unweighted mean of the per-game AUROCs (a quick ranking; see the per-game tables for intervals).', '',
            '| Scorer | Type | ' + ' | '.join(models) + ' |', '|---|---|' + '---:|' * len(models)]
    for s in WB + NLI:
        cells = []
        for m in models:
            vals = [data[m][g]['auroc'][s]['auroc'] for g, _ in GAMES]
            cells.append(f'{sum(vals) / len(vals):.3f}' if None not in vals else 'n/a')
        out.append(f"| {s} | {'white-box' if s in WB else 'NLI'} | " + ' | '.join(cells) + ' |')

    out += ['', '## AUROC by game', '',
            'Best scorer per model in bold.', '']
    for g, gname in GAMES:
        out += [f'### {gname}', '',
                '| | ' + ' | '.join(models) + ' |', '|---|' + '---:|' * len(models),
                '| Accuracy | ' + ' | '.join(f"{data[m][g]['acc']:.3f}" for m in models) + ' |',
                '| neg | ' + ' | '.join(str(data[m][g]['n'] - data[m][g]['pos']) for m in models) + ' |']
        best = {m: max(WB + NLI, key=lambda s: data[m][g]['auroc'][s]['auroc'] or 0) for m in models}
        for s in WB + NLI:
            out.append(f'| {s} | ' + ' | '.join(
                f"**{fmt(data[m][g]['auroc'][s])}**" if best[m] == s else fmt(data[m][g]['auroc'][s])
                for m in models) + ' |')
        out.append('')

    out += ['## Scorers', '',
            'White-box scorers use the token logprobs of the original response over every generated token',
            '(reference definitions, `scripts/whitebox_auroc.py`). NLI scorers compare the final ANSWER line',
            'of the original and its five samples with microsoft/deberta-large-mnli (`scripts/nli_scores.py`).', '',
            '| Scorer | Definition |', '|---|---|'] + [f'| {s} | {DESC[s]} |' for s in WB + NLI]
    out += ['', '## Caveats', '',
            '- gpt-oss-20b always reasons (`reasoning_effort: low`); its token logprobs include the reasoning',
            '  channel and harmony control tokens, so its white-box scores cover reasoning plus answer.',
            '- Nemotron-Nano-9B-v2 (`/no_think`) gets 10/1,000 pricing answers right; AUROCs on that game rest',
            '  on 10 positives.',
            '- Gemma-4-12B-it and gpt-oss-20b have 20-31 incorrect originals on several games; those AUROCs',
            '  have wide intervals.',
            '- Answers that state the tag inline rather than at the start of a line (e.g. "... is',
            '  **ANSWER: [0, 5, 2, 0, 3]**.") are currently graded as missing the tag. This affects Phi-4 most:',
            '  65 of its 1,000 Blotto originals (plus one all-pay and one Cournot) tag the answer only inline.', '',
            'Sources: per-model `auroc_v1/<model>/` (json with intervals), grades in `<model>_v1/grades_sample0/`',
            'and `auroc_v1/grades/` (Qwen). Regenerate with `python3 scripts/summarize_rq1.py`.']
    (ROOT / 'RQ1_summary.md').write_text('\n'.join(out) + '\n')
    print(f"wrote {ROOT / 'RQ1_summary.md'} for {', '.join(models)}")


if __name__ == '__main__':
    main()

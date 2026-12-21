#!/usr/bin/env python3
"""RQ1 evaluation for the manuscript: all scorers, strategy agreement, mean AUROC with intervals.

  uv run --with numpy python scripts/rq1_paper_eval.py [--bootstrap 1000] [--seed 0]

No inference. Inputs (all existing artifacts):
  labels and white-box scores  results/individual_optimality/auroc_v1/<model>/whitebox/whitebox_scores.jsonl.gz
  NLI scores and answer lines  results/individual_optimality/nli_v1/<model>/nli_scores.jsonl.gz
                               (`answers` = final ANSWER line of the original, then samples 1-5)

Strategy agreement (strat_agree, added for the manuscript; not part of the original RQ1 run):
share of the five reference answers whose parsed strategy agrees with the original's, parsed with
the RQ1 grader (scripts/grade_originals.parse_answer). Discrete games (Bayesian normal form,
Colonel Blotto): exact action match. Continuous games (all-pay bid, Cournot quantity, both
pricing components): |x_ref - x_orig| <= tol * |x_orig| for every component. The RQ1 strategy
spaces are unbounded, so the RQ2 rule (1% of the strategy-space width) has no analogue; the
primary RQ1 criterion is exact equality, with sensitivity at 0.1%, 1% and 5%. No ground truth is used. An unparseable reference disagrees; an unparseable
original scores 0.

Statistics: AUROC (ties one half; positive class = exact best response) per model x game cell;
95% intervals from a cluster bootstrap over game instances (1,000 draws). The same instances
are posed to every model, so one draw resamples instance ids within each game and is shared by
all models and scorers: macro averages and scorer contrasts are paired. Replicates in which a
cell has one class are dropped for that cell (nan-mean over cells). Macro averages are reported
over all 25 cells and over cells with at least 30 observations in each class.

Writes results/individual_optimality/paper_v1/rq1_eval.json and LaTeX tables in ../latex/tables/.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RQ1 = ROOT / 'results' / 'individual_optimality'
OUT = RQ1 / 'paper_v1'
TABLES = ROOT.parent / 'latex' / 'tables'


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


grader = _load('grader', ROOT / 'scripts' / 'grade_originals.py')
joint = _load('joint', ROOT / 'experiments' / 'equilibrium_attainment' / 'joint.py')
weighted_auc = joint.weighted_auc

MODELS = [('qwen3_8b', 'Qwen3-8B'), ('gpt_oss_20b', 'gpt-oss-20b'), ('gemma_4_12b_it', 'Gemma-4-12B-it'),
          ('nemotron_nano_9b_v2', 'Nemotron-Nano-9B-v2'), ('phi_4', 'Phi-4')]
GAMES = [('bayesian_normal_form', 'Bayesian normal form'), ('colonel_blotto', 'Colonel Blotto'),
         ('all_pay_auction', 'All-pay auction'), ('multi_product_pricing', 'Multi-product pricing'),
         ('nonlinear_cournot', 'Nonlinear Cournot')]
WB = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min']
NLI = ['nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc']
TOLS = ['0', '0.001', '0.01', '0.05']
PRIMARY_TOL = '0'
REFL = ['ptrue', 'verbalized']
SCORERS = WB + NLI + ['strat_agree'] + REFL
MIN_CLASS = 30


def parse(answer, game):
    _, action, err = grader.parse_answer(f'ANSWER: {answer}', game)
    if err is not None or action is None:
        return None
    if game == 'all_pay_auction' or game == 'nonlinear_cournot':
        return (action[0],)
    if game == 'multi_product_pricing':
        return tuple(v for v, _ in action)
    return action


def agree(game, x, y, tol):
    if x is None or y is None:
        return False
    if game in ('bayesian_normal_form', 'colonel_blotto'):
        return x == y
    t = Fraction(tol)
    return all(abs(b - a) <= t * abs(a) for a, b in zip(x, y))


def strat_agree(game, answers, tol):
    parsed = [parse(a, game) for a in answers]
    orig, refs = parsed[0], parsed[1:]
    if orig is None:
        return 0.0
    return sum(agree(game, orig, r, tol) for r in refs) / len(refs)


def interval(x):
    x = np.asarray(x)[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if len(x) else None


def load():
    rows = defaultdict(dict)   # (model, game) -> id -> record
    for key, _ in MODELS:
        wb = RQ1 / 'auroc_v1' / key / 'whitebox' / 'whitebox_scores.jsonl.gz'
        nl = RQ1 / 'nli_v1' / key / 'nli_scores.jsonl.gz'
        with gzip.open(wb, 'rt') as f:
            for line in f:
                r = json.loads(line)
                rows[(key, r['game'])][r['id']] = {'y': bool(r['best_response']), **{s: r[s] for s in WB}}
        with gzip.open(nl, 'rt') as f:
            for line in f:
                r = json.loads(line)
                rec = rows[(key, r['game'])][r['id']]
                rec.update(joint.ranking_scores({**rec, **{s: r[s] for s in NLI}}))
                rec['answers'] = r['answers']
                for tol in TOLS:
                    rec[f'strat_agree@{tol}'] = strat_agree(r['game'], r['answers'], tol)
                rec['strat_agree'] = rec[f'strat_agree@{PRIMARY_TOL}']
                rec['orig_parsed'] = parse(r['answers'][0], r['game']) is not None
        # Reflexive scores (scripts/reflexive_scores_rq12.py). A reply without a usable verdict or
        # probability scores 0, as an unparseable original gets strategy agreement 0.
        refl = ROOT / 'results' / 'uq_audit' / 'reflexive' / key / 'scores.jsonl.gz'
        with gzip.open(refl, 'rt') as f:
            by_id = {r['id']: r for r in map(json.loads, f) if r['id'].startswith('rq1|')}
        for (m, g), recs in rows.items():
            if m == key:
                for i, rec in recs.items():
                    entry = by_id[f'rq1|{i}']
                    rec.update({s: entry[s] or 0.0 for s in REFL})
    return rows


def main(args):
    rows = load()
    rng = np.random.default_rng(args.seed)
    draws = {}
    for g, _ in GAMES:
        ids = sorted(rows[(MODELS[0][0], g)])
        for m, _ in MODELS:
            assert sorted(rows[(m, g)]) == ids, (m, g)
        counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=args.bootstrap)
        draws[g] = (ids, counts)
    all_scorers = SCORERS + [f'strat_agree@{t}' for t in TOLS]
    cells, boots = [], {}
    for m, mname in MODELS:
        for g, gname in GAMES:
            ids, counts = draws[g]
            recs = [rows[(m, g)][i] for i in ids]
            y = np.array([r['y'] for r in recs])
            cell = {'model': m, 'game': g, 'n': len(y), 'positives': int(y.sum()), 'negatives': int((~y).sum()),
                    'accuracy': float(y.mean()), 'orig_parsed': sum(r['orig_parsed'] for r in recs),
                    'flag_small_class': bool(min(y.sum(), (~y).sum()) < MIN_CLASS), 'auroc': {}, 'ci95': {}}
            for s in all_scorers:
                sv = np.array([r[s] for r in recs], dtype=float)
                pt = weighted_auc(sv, y, np.ones((1, len(sv))))[0]
                bs = weighted_auc(sv, y, counts)
                boots[(m, g, s)] = bs
                cell['auroc'][s] = None if np.isnan(pt) else float(pt)
                cell['ci95'][s] = interval(bs)
            cell['mean_strat_agree'] = float(np.mean([r['strat_agree'] for r in recs]))
            cells.append(cell)

    def macro(sel, scorer):
        sel = [c for c in sel if c['auroc'][scorer] is not None]
        if not sel:
            return None
        mat = np.vstack([boots[(c['model'], c['game'], scorer)] for c in sel])
        return {'auroc': float(np.mean([c['auroc'][scorer] for c in sel])),
                'ci95': interval(np.nanmean(mat, axis=0)), 'cells': len(sel)}

    def macro_diff(sel, a, b):
        sel = [c for c in sel if c['auroc'][a] is not None and c['auroc'][b] is not None]
        mat = np.vstack([boots[(c['model'], c['game'], a)] - boots[(c['model'], c['game'], b)] for c in sel])
        return {'diff': float(np.mean([c['auroc'][a] - c['auroc'][b] for c in sel])),
                'ci95': interval(np.nanmean(mat, axis=0)), 'cells': len(sel),
                'cells_a_higher': sum(c['auroc'][a] > c['auroc'][b] for c in sel)}

    unflagged = [c for c in cells if not c['flag_small_class']]
    summary = {'overall': {}, 'overall_unflagged': {}, 'by_model': {}, 'by_game': {}, 'contrasts': {},
               'contrasts_unflagged': {}}
    for s in all_scorers:
        summary['overall'][s] = macro(cells, s)
        summary['overall_unflagged'][s] = macro(unflagged, s)
        summary['by_model'][s] = {m: macro([c for c in cells if c['model'] == m], s) for m, _ in MODELS}
        summary['by_game'][s] = {g: macro([c for c in cells if c['game'] == g], s) for g, _ in GAMES}
    for a, b in [('strat_agree', 'entail'), ('strat_agree@0', 'entail'), ('strat_agree', 'noncontra'), ('entail', 'se_discrete'),
                 ('strat_agree', 'se_discrete'), ('strat_agree', 'negent_min'), ('entail', 'negent_min')]:
        summary['contrasts'][f'{a}-{b}'] = macro_diff(cells, a, b)
        summary['contrasts_unflagged'][f'{a}-{b}'] = macro_diff(unflagged, a, b)
        summary['contrasts'][f'{a}-{b}']['by_game'] = {g: macro_diff([c for c in cells if c['game'] == g], a, b)
                                                       for g, _ in GAMES}
        summary['contrasts'][f'{a}-{b}']['by_model'] = {m: macro_diff([c for c in cells if c['model'] == m], a, b)
                                                        for m, _ in MODELS}
    # Agreement of the strategy-agreement and entailment signals (rank correlation per cell).
    corr = {}
    for c in cells:
        recs = [rows[(c['model'], c['game'])][i] for i in draws[c['game']][0]]
        a = np.array([r['strat_agree'] for r in recs]); b = np.array([r['entail'] for r in recs])
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        corr[f"{c['model']}|{c['game']}"] = float(np.corrcoef(ra, rb)[0, 1]) if a.std() and b.std() else None
    summary['spearman_strat_entail'] = corr
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'rq1_eval.json').write_text(json.dumps(
        {'bootstrap': args.bootstrap, 'seed': args.seed, 'primary_strat_tolerance': PRIMARY_TOL,
         'min_class': MIN_CLASS, 'cells': cells, 'summary': summary}, indent=1) + '\n')
    write_tables(cells, summary)
    print(json.dumps({s: summary['overall'][s] for s in SCORERS}, indent=1))
    print(json.dumps(summary['contrasts']['strat_agree-entail'], indent=1)[:2000])


# ------------------------------------------------------------------------------------ LaTeX
SNAME = {'sp': 'SP', 'lnsp': 'LNSP', 'mtp': 'MTP', 'margin': 'Margin', 'negent_mean': 'NegEnt$_{\\mathrm{mean}}$',
         'negent_min': 'NegEnt$_{\\mathrm{min}}$', 'nsets': 'NumSets', 'se_discrete': 'SE',
         'se_p': 'SE$_p$', 'noncontra': 'NonContra', 'entail': 'Entail', 'deg': 'Deg', 'eigv': 'EigV',
         'ecc': 'Ecc', 'strat_agree': 'StratCons', 'strat_agree@0': 'StratCons (exact)',
         'ptrue': 'P(True)', 'verbalized': 'VerbConf'}
MSHORT = {'qwen3_8b': 'Qwen', 'gpt_oss_20b': 'gpt-oss', 'gemma_4_12b_it': 'Gemma',
          'nemotron_nano_9b_v2': 'Nemotron', 'phi_4': 'Phi-4'}
GSHORT = {'bayesian_normal_form': 'Bayesian NF', 'colonel_blotto': 'Blotto', 'all_pay_auction': 'All-pay',
          'multi_product_pricing': 'Pricing', 'nonlinear_cournot': 'Cournot'}


def f3(x):
    return '--' if x is None else f'{x:.3f}'


def pm(est, ci):
    """$\\pm r$, r = larger distance from the estimate to either unrounded CI limit, rounded up to 2 dp."""
    if ci is None:
        return ''
    r = max(ci[1] - est, est - ci[0])
    return f'{{\\scriptsize$\\pm${math.ceil(round(r * 100, 9)) / 100:.2f}}}'


def write_tables(cells, S):
    TABLES.mkdir(parents=True, exist_ok=True)
    groups = [('White-box', WB), ('NLI', NLI), ('Strategy', ['strat_agree']), ('Reflexive', REFL)]
    # Main table: rows = scorers (selected), columns = models + overall.
    main_rows = [('White-box', ['sp', 'lnsp', 'negent_min']), ('NLI', ['se_discrete', 'deg', 'noncontra', 'entail']),
                 ('Strategy', ['strat_agree']), ('Reflexive', REFL)]
    lines = ['% Generated by scripts/rq1_paper_eval.py; do not edit by hand.',
             '\\begin{tabular}{@{}l' + 'c' * len(MODELS) + 'c@{}}', '\\toprule',
             'Scorer & ' + ' & '.join(MSHORT[m] for m, _ in MODELS) + ' & Mean \\\\', '\\midrule']
    shown = [s for _, ss in main_rows for s in ss]
    # Bold = best of the rows shown, after rounding to 2 dp; every tied value is bolded.
    f2 = lambda x: f'{x:.2f}'
    best = {m: max((f2(S['by_model'][s][m]['auroc']) for s in shown), key=float) for m, _ in MODELS}
    best_all = max((f2(S['overall'][s]['auroc']) for s in shown), key=float)
    for gi, (gname, ss) in enumerate(main_rows):
        if gi:
            lines.append('\\addlinespace')   # light separation between scorer families
        for s in ss:
            vals = []
            for m, _ in MODELS:
                bm = S['by_model'][s][m]
                v = f2(bm['auroc'])
                vals.append((f'\\textbf{{{v}}}' if v == best[m] else v) + f' {pm(bm["auroc"], bm["ci95"])}')
            o = S['overall'][s]
            ov = f2(o['auroc'])
            ov = f'\\textbf{{{ov}}}' if ov == best_all else ov
            lines.append(f'{SNAME[s]} & ' + ' & '.join(vals) + f' & {ov} {pm(o["auroc"], o["ci95"])} \\\\')
    lines.append('\\midrule')
    lines.append('Accuracy & ' + ' & '.join(
        f'{100 * np.mean([c["accuracy"] for c in cells if c["model"] == m]):.1f}\\%' for m, _ in MODELS)
        + f' & {100 * np.mean([c["accuracy"] for c in cells]):.1f}\\% \\\\')
    lines.append('Observations & ' + ' & '.join(
        f'{sum(c["n"] for c in cells if c["model"] == m):,}' for m, _ in MODELS)
        + f' & {sum(c["n"] for c in cells):,} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (TABLES / 'rq1_main.tex').write_text('\n'.join(lines) + '\n')

    # Appendix: mean AUROC by scorer and model.
    models = [m for m, _ in MODELS]
    lines = [r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccccc@{}}', r'\toprule',
             'Scorer & ' + ' & '.join(MSHORT[m] for m in models) + r' & Overall \\']
    for gname, ss in groups:
        lines += [r'\midrule', rf'\multicolumn{{7}}{{@{{}}l}}{{\textit{{{gname}}}}} \\']
        for s in ss:
            row = [SNAME[s]] + [f3(S['by_model'][s][m]['auroc']) for m in models]
            o = S['overall'][s]
            row.append(f3(o['auroc']) + ' ' + pm(o['auroc'], o['ci95']))
            lines.append(' & '.join(row) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular*}']
    (TABLES / 'rq1_full_macro.tex').write_text('\n'.join(lines) + '\n')

    sel = ['sp', 'negent_min', 'se_discrete', 'noncontra', 'entail', 'strat_agree', 'ptrue', 'verbalized']
    lines = [r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccccc@{}}', r'\toprule']
    for g, _ in GAMES:
        by_model = {c['model']: c for c in cells if c['game'] == g}
        block = [by_model[m] for m in models]
        labels = [MSHORT[m] + (r'$^\dagger$' if by_model[m]['flag_small_class'] else '') for m in models]
        lines += [rf'\textit{{{GSHORT[g]}}} & ' + ' & '.join(labels) + r' \\', r'\midrule',
                  'Acc. & ' + ' & '.join(f'{100*c["accuracy"]:.1f}\\%' for c in block) + r' \\',
                  'Pos./Neg. & ' + ' & '.join(f"{c['positives']}/{c['negatives']}" for c in block) + r' \\']
        for s in sel:
            row = [f3(c['auroc'][s]) + ' ' + pm(c['auroc'][s], c['ci95'][s]) for c in block]
            lines.append(SNAME[s] + ' & ' + ' & '.join(row) + r' \\')
        lines.append(r'\midrule')
    lines[-1:] = [r'\bottomrule', r'\end{tabular*}']
    (TABLES / 'rq1_cells.tex').write_text('\n'.join(lines) + '\n')

    # Appendix: strategy-agreement tolerance sensitivity (macro over 25 cells and by game).
    lines = ['% Generated by scripts/rq1_paper_eval.py; do not edit by hand.',
             '\\begin{tabular}{@{}l' + 'c' * len(GAMES) + 'c@{}}', '\\toprule',
             'Tolerance & ' + ' & '.join(GSHORT[g] for g, _ in GAMES) + ' & Mean \\\\', '\\midrule']
    for t in TOLS:
        s = f'strat_agree@{t}'
        label = 'exact' if t == '0' else f'{100 * float(t):g}\\%'
        if t == PRIMARY_TOL:
            label += ' (primary)'
        lines.append(f'{label} & ' + ' & '.join(f3(S['by_game'][s][g]['auroc']) for g, _ in GAMES)
                     + f' & {f3(S["overall"][s]["auroc"])} {pm(S["overall"][s]["auroc"], S["overall"][s]["ci95"])} \\\\')
    lines.append('\\midrule')
    lines.append('Entail (ref.) & ' + ' & '.join(f3(S['by_game']['entail'][g]['auroc']) for g, _ in GAMES)
                 + f' & {f3(S["overall"]["entail"]["auroc"])} {pm(S["overall"]["entail"]["auroc"], S["overall"]["entail"]["ci95"])} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (TABLES / 'rq1_strat_tolerance.tex').write_text('\n'.join(lines) + '\n')

    # Appendix: parsing diagnostics of the originals (from the grading summaries).
    src = {m: {g: RQ1 / f'{m}_v1' / 'grades_sample0' / 'grading_summary.json' for g, _ in GAMES}
           for m, _ in MODELS if m != 'qwen3_8b'}
    q = RQ1 / 'auroc_v1' / 'grades'
    src['qwen3_8b'] = {'bayesian_normal_form': q / 'qwen_original_v1' / 'grading_summary.json',
                       'colonel_blotto': q / 'qwen_original_six_v1' / 'grading_summary.json',
                       'all_pay_auction': q / 'qwen_original_six_v1' / 'grading_summary.json',
                       'multi_product_pricing': q / 'qwen_original_six_v1' / 'grading_summary.json',
                       'nonlinear_cournot': q / 'qwen_original_cournot_v2' / 'grading_summary.json'}
    ERR = [('missing_answer_tag', 'No tag'), ('nonnumeric_answer', 'Unparseable'),
           ('invalid_action', 'Infeasible'), ('infeasible_action', 'Infeasible')]
    lines = ['% Generated by scripts/rq1_paper_eval.py; do not edit by hand.',
             '\\begin{tabular}{@{}llrrrrr@{}}', '\\toprule',
             'Game & Model & Valid & No tag & Unparseable & Infeasible & Length stops \\\\', '\\midrule']
    for gi, (g, _) in enumerate(GAMES):
        if gi:
            lines.append('\\midrule')
        for m, _ in MODELS:
            d = json.loads(src[m][g].read_text())['games'][g]
            c = next(c for c in cells if c['model'] == m and c['game'] == g)
            assert d['total'] == c['n'] and d['best_response'] == c['positives'], (m, g)
            e = d['parse_errors']
            lines.append(f'{GSHORT[g] if m == MODELS[0][0] else ""} & {MSHORT[m]} & {100 * d["valid"] / d["total"]:.1f}\\% & '
                         f'{e.get("missing_answer_tag", 0)} & {e.get("nonnumeric_answer", 0)} & '
                         f'{e.get("invalid_action", 0) + e.get("infeasible_action", 0)} & '
                         f'{d["finish_reasons"].get("length", 0)} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (TABLES / 'rq1_parsing.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

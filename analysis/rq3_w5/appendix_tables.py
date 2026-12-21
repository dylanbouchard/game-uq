"""Appendix E tables for the RQ3 follow-up analyses, from cached scores and the run.py pipeline.

Run from the repository root:
    uv run --with numpy --with pandas python analysis/rq3_w5/appendix_tables.py

Reuses run.build, run.a2 and run.a5 (same tolerances and draw-level bootstrap). Writes
appendix_E_additions.tex, appendix_tables.json (every tabulated value) and prints checks.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402
from analysis import weighted_auc  # noqa: E402

EXTRA = {'SE': 'se', 'NonContra': 'noncontra', 'NegEnt_mean': 'negent', 'VerbConf': 'verbconf'}
run.SCORERS = {'StratCons': 'sc_0', 'Entail': 'entail', 'NonContra': 'noncontra', 'SE': 'se',
               'LNSP': 'lnsp', 'Margin': 'margin', 'NegEnt_mean': 'negent', 'P(True)': 'ptrue',
               'VerbConf': 'verbconf'}
LATEX = {'NegEnt_mean': r'NegEnt$_{\mathrm{mean}}$'}
MODELS = [('qwen3_8b', 'Qwen3-8B'), ('gpt_oss_20b', 'gpt-oss-20b'), ('gemma_4_12b_it', 'Gemma-4-12B-it'),
          ('nemotron_nano_9b_v2', 'Nemotron-Nano-9B-v2'), ('phi_4', 'Phi-4')]
TYPES = [('uninformed', 'Uninformed'), ('informed_eps10', r'$\varepsilon=10$'),
         ('informed_eps20', r'$\varepsilon=20$'), ('informed_public', 'Public signal')]
DAG = r'$^\dagger$'
OUT = {}


def f3(x):
    return '--' if x is None or not np.isfinite(x) else f'{x:.3f}'


def pct(x):
    return f'{100 * x:.1f}'


def signed(x, d=2):
    return f'{x:+.{d}f}'.replace('-', '$-$')


def pm(x, lo, hi):
    radius = np.ceil(round(100 * max(x - lo, hi - x), 9)) / 100
    return r'{\tiny$\pm$' + f'{radius:.2f}' + '}'


def add_scores(d, scores, games, models):
    """Attach SE, NonContra, NegEnt_mean, VerbConf and the parse error in build's row order."""
    cols = {c: [] for c in ('se', 'noncontra', 'negent', 'verbconf', 'err')}
    for model in models:
        for g in games:
            for i in range(g['bidders']):
                r = scores[model, g['id'], i]
                s = r['scores']
                cols['se'].append(s['estimate_se_discrete'])
                cols['noncontra'].append(s['estimate_noncontra'])
                cols['negent'].append(s['response_negent_mean'])
                cols['verbconf'].append(s['response_verbalized'])
                cols['err'].append(r['parsed']['estimate']['error'])
    for c, v in cols.items():
        d[c] = v
    assert (d.valid == d.err.isna()).all()
    return d


# --- Step 0 ------------------------------------------------------------------------------------
def step0(d):
    rows = {}
    for it, _ in TYPES:
        z = d[d.itype == it]
        v = z[z.valid]
        rows[it] = dict(n=len(z), valid=len(v), correct=int(z['correct_0.01'].sum()),
                        acc_all=z['correct_0.01'].mean(), acc_valid=v['correct_0.01'].mean())
    OUT['step0'] = rows
    return rows


# --- E.a ---------------------------------------------------------------------------------------
def table_a(d):
    cells = {}
    lines = []
    for key, name in MODELS + [(None, 'Pooled')]:
        z = d if key is None else d[d.model == key]
        row = [name]
        for it, _ in TYPES:
            v = z[(z.itype == it) & z.valid]
            acc = v['correct_0.01'].mean()
            cells[(name, it)] = dict(acc=acc, valid=len(v))
            row.append(f'{pct(acc)} {{\\scriptsize({len(v):,})}}')
        inv = int((~z.valid).sum())
        cells[(name, 'invalid')] = inv
        row.append(f'{inv:,}')
        lines.append(' & '.join(row) + r' \\')
        if key == MODELS[-1][0]:
            lines.append(r'\midrule')
    OUT['E.a'] = {f'{k[0]}|{k[1]}': v for k, v in cells.items()}
    head = ' & '.join(['Model'] + [t for _, t in TYPES] + ['Invalid']) + r' \\'
    return env(
        'tab:rq3-accuracy', 'lrrrrr', head, lines,
        r'Estimate accuracy by model and information type. Each cell gives the percentage of valid '
        r'original estimates within $\tau=0.01$ of the posterior mean of $V$, with the number of valid '
        r'estimates in parentheses. The last column counts invalid estimates over all information types, '
        r'which we exclude from the denominator.', wide=True)


# --- E.b and E.c ---------------------------------------------------------------------------------
def table_b(d):
    cells, mac = run.a2(d, valid_only=True)
    _, mac_all = run.a2(d, valid_only=False)
    OUT['E.b_cells'] = cells.to_dict('records')

    def get(m, it, kind, name):
        r = m[(m.itype == it) & (m.cells == kind)]
        return r.iloc[0][name] if len(r) and name in r and pd.notna(r.iloc[0].get(name)) else np.nan

    OUT['E.b_check_all_originals'] = dict(
        all=get(mac_all, 'all', 'both_classes', 'StratCons'),
        unflagged=get(mac_all, 'all', 'unflagged', 'StratCons'))
    ncell = {it: (int(get(mac, it, 'both_classes', 'n_cells')) if pd.notna(get(mac, it, 'both_classes', 'n_cells')) else 0,
                  int(get(mac, it, 'unflagged', 'n_cells')) if pd.notna(get(mac, it, 'unflagged', 'n_cells')) else 0)
             for it, _ in TYPES + [('all', '')]}
    OUT['E.b_ncells'] = ncell
    types = TYPES[1:]
    lines, vals = [], {}
    for name in run.SCORERS:
        row = [LATEX.get(name, name)]
        for it, _ in types:
            x = get(mac, it, 'both_classes', name)
            vals[(name, it)] = x
            row.append(f3(x))
        for kind in ('both_classes', 'unflagged'):
            x, lo, hi = (get(mac, 'all', kind, name + s) for s in ('', '_lo', '_hi'))
            vals[(name, kind)] = (x, lo, hi)
            if kind == 'both_classes':
                row.append(f'{f3(x)} {pm(x, lo, hi)}')
        lines.append(' & '.join(row) + r' \\')
    OUT['E.b'] = {f'{k[0]}|{k[1]}': v for k, v in vals.items()}
    head = (' & ' + ' & '.join(t for _, t in types) + r' & Overall \\')
    tex = env(
        'tab:rq3-within-auroc', 'lcccc', head, lines,
        r'Mean AUROC for predicting a correct estimate ($\tau=0.01$) within each information type, '
        r'averaged over model--condition combinations with both classes. We use valid original '
        r'estimates only. '
        r'$\pm$ as in Table~\ref{tab:rq1}. '
        r'Uninformed bidders are included in the overall mean but omitted from the breakdown by '
        r'information type because of their near-perfect estimate accuracy.',
        wide=True)
    return tex, cells


def table_c(d):
    v = d[d.valid]
    lines, vals = [], {}
    for key, name in MODELS:
        row = [name]
        for it, _ in TYPES:
            z = v[(v.model == key) & (v.itype == it)]
            y = z['correct_0.01'].values.astype(bool)
            pos, neg = int(y.sum()), int((~y).sum())
            auc = weighted_auc(z.sc_0.values, y, run.W[:1, z.k.values])[0] if pos and neg else np.nan
            vals[(name, it)] = dict(auc=auc, pos=pos, n=len(z))
            flag = DAG if pos and neg and min(pos, neg) < 30 else ''
            row.append(f'{f3(auc)}{flag} {{\\scriptsize({pos:,}/{len(z):,})}}')
        lines.append(' & '.join(row) + r' \\')
    OUT['E.c'] = {f'{k[0]}|{k[1]}': x for k, x in vals.items()}
    head = ' & '.join(['Model'] + [t for _, t in TYPES]) + r' \\'
    return env(
        'tab:rq3-within-auroc-model', 'lcccc', head, lines,
        r'AUROC of StratCons (exact agreement) for predicting a correct estimate ($\tau=0.01$) by model '
        r'and information type, pooling conditions, with (correct/valid estimates). We use valid original '
        r'estimates only. ' + DAG + r' marks small classes (Appendix~\ref{app:bootstrap}), and -- marks a cell '
        r'with one class.', wide=True)


# --- E.d ---------------------------------------------------------------------------------------
def table_d(d):
    blk = d[d.condition.isin(run.COND) & (d.itype != 'uninformed') & d.valid]
    lines, vals = [], {}
    for eps, name in (('10', r'$\varepsilon=10$'), ('20', r'$\varepsilon=20$'), (None, 'Pooled')):
        z = blk if eps is None else blk[blk.eps == eps]
        i, t = z[z.stratum == 'interior'], z[z.stratum == 'truncated']
        r = dict(valid=len(z), n_int=len(i), n_trunc=len(t), share=len(t) / len(z),
                 sc_int=i.sc_0.mean(), sc_trunc=t.sc_0.mean(), acc_int=i['correct_0.01'].mean(),
                 acc_trunc=t['correct_0.01'].mean(), copy_x=t['h_X_0.01'].mean())
        vals[name] = r
        if eps is None:
            lines.append(r'\midrule')
        lines.append(' & '.join([name, f'{r["valid"]:,}', pct(r['share']), f3(r['sc_int']), f3(r['sc_trunc']),
                                 pct(r['acc_int']), pct(r['acc_trunc']), pct(r['copy_x'])]) + r' \\')
    OUT['E.d'] = vals
    head = (r' & & & \multicolumn{2}{c}{StratCons} & \multicolumn{2}{c}{Accuracy (\%)} & \\'
            '\n' r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}' '\n'
            r'Signal & Valid & Trunc.\ (\%) & Interior & Trunc. & Interior & Trunc. & Copy (\%) \\')
    return env(
        'tab:rq3-truncation', 'lrrcccrr', head, lines,
        r'Self-consistency and accuracy of informed bidders by prior truncation in the unequal-precision '
        r'and one-uninformed conditions. A signal is truncated when its interval extends beyond the prior '
        r'support $[50,150]$. We report mean StratCons (exact agreement), accuracy at $\tau=0.01$, and '
        r'the percentage of truncated estimates within 0.01 of the private signal, all over valid '
        r'original estimates.', wide=True)


# --- E.e ---------------------------------------------------------------------------------------
def table_e(d):
    v = d[d.valid]
    groups = [('Uninformed', v[v.itype == 'uninformed']),
              ('Private, interior', v[(v.itype != 'uninformed') & ~v.public & (v.stratum == 'interior')]),
              ('Private, truncated', v[(v.itype != 'uninformed') & ~v.public & (v.stratum == 'truncated')])]
    for geo, label in (('Q_in_P', r'Public, $Q\subset P$'), ('partial', 'Public, partial overlap'),
                       ('P_in_Q', r'Public, $P\subset Q$')):
        z = v[v.public & (v.pubgeo == geo)]
        if len(z):
            groups.append((label, z))
    w = run.matched_public(d)
    nested = w[(w.interior_x == True) & ((w.Y_y - w.X_x).abs() + 10 <= w.eps_x.astype(float))]  # noqa: E712
    assert len(nested) == 1445
    for s, label in (('_x', 'Nested, public absent'), ('_y', 'Nested, public present')):
        z = nested[[c for c in nested.columns if c.endswith(s)]].copy()
        z.columns = [c[:-2] for c in z.columns]
        groups.append((label, z))
    lines, vals = [], {}
    for label, z in groups:
        c = z[z['correct_0.01'].astype(bool)]
        r = dict(valid=len(z), acc=z['correct_0.01'].mean(), sc0=z.sc_0.mean(), sc01=z['sc_0.01'].mean(),
                 sc0_c=c.sc_0.mean(), sc01_c=c['sc_0.01'].mean(), n_correct=len(c),
                 copy_y=z['h_Y_0.01'].mean() if z.public.any() else None)
        vals[label] = r
        if label.startswith('Nested, public absent'):
            lines.append(r'\midrule')
        lines.append(' & '.join([label, f'{r["valid"]:,}', pct(r['acc']), f3(r['sc0']), f3(r['sc01']),
                                 f3(r['sc0_c']), f3(r['sc01_c']),
                                 '--' if r['copy_y'] is None else pct(r['copy_y'])]) + r' \\')
    OUT['E.e'] = vals
    head = (r' & & & \multicolumn{2}{c}{All valid} & \multicolumn{2}{c}{Correct only} & \\'
            '\n' r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}' '\n'
            r'Information & Valid & Acc.\ (\%) & Exact & 0.01 & Exact & 0.01 & Copy $Y$ (\%) \\')
    return env(
        'tab:rq3-correct-only', 'lrrccccr', head, lines,
        r'Mean StratCons at exact agreement and at tolerance 0.01 over all valid original estimates and over '
        r'correct estimates only ($\tau=0.01$). $P$ and $Q$ denote the private and public signal intervals. '
        r'The nested rows are the 1,445 matched observations whose private interval lies within the prior '
        r'support and contains the public interval. No observation has $P\subset Q$. Copy $Y$ gives the percentage of valid estimates within '
        r'0.01 of the public signal.', wide=True)


# --- E.f ---------------------------------------------------------------------------------------
def table_f(d, games, models):
    agg, skipped, _, _ = run.a5(d, games, models)
    g = agg[agg.grouping == 'cgroup'].set_index('group')
    # Exclusion reasons per auction, from the parse error of each invalid bidder.
    look = {(r.model, r.condition, r.k, r.player): r.err for r in d.itertuples()}
    reasons = {}
    for game in games:
        grp = run.cond_group(game['name'])
        for assignment in run.core.assignments(models, game['bidders']):
            errs = {look[m, game['name'], game['index'], i] for i, m in enumerate(assignment)} - {None}
            errs = {e for e in errs if isinstance(e, str)}
            if not errs:
                continue
            kind = ('missing estimate' if errs == {'missing_tag'} else
                    'out-of-bounds estimate' if errs == {'out_of_bounds'} else 'other')
            reasons.setdefault(grp, {}).setdefault(kind, 0)
            reasons[grp][kind] += 1
            if kind == 'other':
                reasons[grp].setdefault('other detail', {})
                key = '+'.join(sorted(errs))
                reasons[grp]['other detail'][key] = reasons[grp]['other detail'].get(key, 0) + 1
    OUT['E.f_exclusions'] = reasons
    for grp, n in skipped.items():
        assert sum(v for k, v in reasons[grp].items() if k != 'other detail') == n
    methods = ['equal', 'weighted_sc', 'weighted_sc_0.01', 'weighted_sc_1', 'most_informed', 'least_informed']
    rows = [('one_uninformed', 'One uninformed'), ('unequal_precision', 'Unequal precision'),
            ('symmetric', 'Symmetric')]
    lines, vals = [], {}
    for tag, panel in (('V', r'\textit{A. Error with respect to realized $V$}'),
                       ('mu', r'\textit{B. Error with respect to the posterior mean given all signals}')):
        lines.append(r'\multicolumn{10}{@{}l}{' + panel + r'} \\')
        for key, name in rows:
            r = g.loc[key]
            cells = [f'{r[f"MAE_{tag}_{m}"]:.2f}' if pd.notna(r.get(f'MAE_{tag}_{m}')) else '--' for m in methods]
            diff = (r[f'weighted_sc-equal_{tag}'], r[f'weighted_sc-equal_{tag}_lo'], r[f'weighted_sc-equal_{tag}_hi'])
            vals[(tag, name)] = dict(zip(methods, [r.get(f'MAE_{tag}_{m}') for m in methods]),
                                     diff=diff, used=int(r.auctions), excluded=int(skipped[key]))
            lines.append(' & '.join([name] + cells + [
                signed(diff[0]) + r' {\scriptsize[' + f'{signed(diff[1])}, {signed(diff[2])}' + ']}',
                f'{int(r.auctions):,}', f'{int(skipped[key]):,}']) + r' \\')
        if tag == 'V':
            lines.append(r'\midrule')
    OUT['E.f'] = {f'{k[0]}|{k[1]}': v for k, v in vals.items()}
    OUT['E.f_weight_share_least'] = {k: g.loc[k, 'least_weight_share_0'] for k in ('one_uninformed', 'unequal_precision')}
    head = (r' & & \multicolumn{3}{c}{StratCons weights} & \multicolumn{2}{c}{Single bidder} & & & \\'
            '\n' r'\cmidrule(lr){3-5}\cmidrule(lr){6-7}' '\n'
            r'Condition & Equal & Exact & 0.01 & 1.00 & Most & Least & Exact $-$ Equal & Used & Excl. \\')
    return env(
        'tab:rq3-weighting', 'lcccccccrr', head, lines,
        r'Mean absolute error of pooled value estimates by condition group. Columns give the equal-weight '
        r'mean, means weighted by StratCons at exact agreement and at tolerances 0.01 and 1.00, and the '
        r'estimates of the most and least informed bidder alone, followed by the paired difference between '
        r'exact-StratCons and equal weighting with its 95\% draw-level bootstrap interval. We use auctions '
        r'in which every bidder gives a valid estimate and report the number used and excluded.', wide=True)


# -----------------------------------------------------------------------------------------------
def env(label, cols, head, lines, caption, wide=False):
    star = '*' if wide else ''
    width = r'\textwidth' if wide else r'\columnwidth'
    return '\n'.join([
        rf'\begin{{table{star}}}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3pt}',
        rf'\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}', r'\toprule', head, r'\midrule',
        *lines, r'\bottomrule', r'\end{tabular*}', rf'\caption{{{caption}}}', rf'\label{{{label}}}',
        rf'\end{{table{star}}}', ''])


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


if __name__ == '__main__':
    cfg, games, scores, models, d, notes, _ = run.build()
    d = add_scores(d, scores, games, models)
    step0(d)
    tb, _ = table_b(d)
    tex = [table_a(d), tb, table_c(d), table_d(d), table_e(d), table_f(d, games, models)]
    (run.OUT / 'appendix_E_additions.tex').write_text('\n'.join(tex))
    (run.OUT / 'appendix_tables.json').write_text(json.dumps(jsonable(OUT), indent=1))
    print(json.dumps(jsonable({k: OUT[k] for k in ('step0', 'E.b_check_all_originals', 'E.b_ncells',
                                                   'E.d', 'E.f_exclusions')}), indent=1))

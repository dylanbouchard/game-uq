"""RQ3 adverse selection in the eight symmetric-information auction conditions.

Run from the repository root (one command, no model calls, deterministic given seed 0):

  uv run --with numpy python analysis/rq3_symmetric/run.py

Reads only stored data: experiments/common_value_auctions/full (evaluator instances) and
results/common_value_auctions/full_v1 (scored originals, NLI and reflexive scores).
Step 1 reproduces published Appendix E numbers and exits with status 1 if any differs.
Writes into analysis/rq3_symmetric/: results.csv, winners_by_group.csv, base_rates.csv,
invalid_rates.csv, table_symmetric_winners.tex, details.json.
"""
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[3] / 'analysis' / 'rq3_symmetric'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'experiments' / 'common_value_auctions'))
sys.path.insert(0, str(ROOT / 'experiments' / 'equilibrium_attainment'))
import core  # noqa: E402
import pipeline  # noqa: E402
from joint import weighted_auc, MIN_CLASS  # noqa: E402

DATA = ROOT / 'experiments' / 'common_value_auctions' / 'full'
RUN = ROOT / 'results' / 'common_value_auctions' / 'full_v1'
SYMMETRIC = [f'adverse_n{n}_{e}_public{p}' for n in (2, 3) for e in ('low', 'high') for p in (0, 1)]
HALF = {'low': 10, 'high': 20}
N_DRAWS, N_BOOT, SEED = 200, 1000, 0
# Bootstrap weights exactly as scripts/rq3_appendix_checks.py and scripts/rq3_disparity_table.py:
# row 0 is the full sample, rows 1..1000 multinomial resamples of the 200 draws (seed 0).
W = np.vstack([np.ones(N_DRAWS),
               np.random.default_rng(SEED).multinomial(N_DRAWS, np.ones(N_DRAWS) / N_DRAWS, size=N_BOOT)])
STRAT = 'estimate_agreement_exact'
SCORERS = {'StratCons': STRAT, 'Entail': 'estimate_entail', 'NonContra': 'estimate_noncontra',
           'LNSP': 'response_lnsp', 'PTrue': 'response_ptrue', 'VerbConf': 'response_verbalized'}
OUTCOMES = ('realized_overpay', 'exante_overbid')


def ci(v):
    v = np.asarray(v, dtype=float)
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(lo), float(hi), int(np.isnan(v[1:]).sum())


def ratio(draw, w, y):
    """Weighted rate per bootstrap replicate, aggregating observations by draw."""
    num = W @ np.bincount(draw, weights=w * y, minlength=N_DRAWS)
    den = W @ np.bincount(draw, weights=w, minlength=N_DRAWS)
    return np.divide(num, den, out=np.full(len(W), np.nan), where=den > 0)


# ----------------------------------------------------------------------------- Step 1
def reproduce():
    checks = []

    def check(name, got, want, fmt):
        ok = fmt.format(got) == want
        checks.append({'check': name, 'reproduced': fmt.format(got), 'reported': want, 'match': ok})

    cfg, _, inst, sc = pipeline.load_scores(RUN, DATA, ['information_uninformed'] + SYMMETRIC)
    models = sorted({k[0] for k in sc})
    rows = {r['id']: r for r in inst}
    # E.1: uninformed bidders' valid estimates equal to the prior mean.
    eq = tot = 0
    for (m, iid, p), r in sc.items():
        g = rows[iid]
        if g['name'] == 'information_uninformed' and g['signals'][p] is None and r['parsed']['estimate']['valid']:
            tot += 1
            eq += F(r['parsed']['estimate']['value']) == 100
    check('E.1 uninformed estimates equal to 100 (%)', 100 * eq / tot, '98.9', '{:.1f}')
    # E.1 / Table 30: matched public0/public1 pairs.
    byname = {(g['name'], g['index']): g for g in inst}
    pairs = []
    for (m, iid, p), r in sc.items():
        g = rows[iid]
        if g['name'] not in SYMMETRIC or not g['name'].endswith('public0'):
            continue
        h = byname[g['name'][:-1] + '1', g['index']]
        t = sc[m, h['id'], p]
        assert g['value'] == h['value'] and g['signals'] == h['signals']
        if r['parsed']['estimate']['valid'] and t['parsed']['estimate']['valid']:
            pairs.append([r['scores'][STRAT], t['scores'][STRAT],
                          float(F(g['posteriors'][p]['variance'])) ** .5,
                          float(F(h['posteriors'][p]['variance'])) ** .5])
    pairs = np.array(pairs)
    check('Table 30 valid pairs', len(pairs), '9,637', '{:,}')
    check('E.1 mean posterior SD, private only', pairs[:, 2].mean(), '7.75', '{:.2f}')
    check('E.1 mean posterior SD, with public', pairs[:, 3].mean(), '4.11', '{:.2f}')
    check('Table 30 pooled StratCons, private only', pairs[:, 0].mean(), '0.701', '{:.3f}')
    check('Table 30 pooled StratCons, both signals', pairs[:, 1].mean(), '0.496', '{:.3f}')
    # E.2 / Table 31 through the same winner machinery used below.
    obs = []
    for g in inst:
        if g['name'] != 'information_uninformed':
            continue
        for a in core.assignments(models, 2):
            pl = [sc[m, g['id'], i] for i, m in enumerate(a)]
            win = winners(g, pl, cfg)
            if win is None:
                continue
            u = g['signals'].index(None)
            s = [r['scores'][STRAT] for r in pl]
            for j, w, bid in win:
                obs.append([g['index'], w, np.sign(s[j] - s[1 - j]), j == u, bid > F(g['value']),
                            bid > F(g['posteriors'][j]['mean']), float(F(g['value']) - bid)])
    obs = np.array(obs, dtype=float)
    check('E.2 auctions', obs[:, 1].sum(), '4,739', '{:,.0f}')
    for grp, want in ((1, '68.4'), (-1, '35.9')):
        z = obs[obs[:, 2] == grp]
        check(f'Table 31 overpaid, {"higher" if grp > 0 else "lower"} (%)',
              100 * np.average(z[:, 4], weights=z[:, 1]), want, '{:.1f}')
    return checks, obs, models


def winners(g, players, cfg):
    """E.2 validity and winners. Returns [(position, tie weight, winning bid)] or None."""
    if not all(r['parsed']['estimate']['valid'] for r in players):
        return None
    prof = pipeline.profile(g, players, cfg)
    if not prof['valid'] or not prof['sale']:
        return None
    bid = F(max(F(r['parsed']['bid']['value']) for r in players if not r['parsed']['bid']['abstain']))
    return [(i, w, bid) for i, w in enumerate(prof['winner_weights']) if w > 0]


# ----------------------------------------------------------------------------- Step 4 helpers
def midpoint_mean(g, j):
    """Midpoint of [50,150] ∩ [x-ε,x+ε] ∩ [y-10,y+10]; widened by 5e-7 per signal if empty."""
    def interval(pad):
        lo, hi = F(g['prior'][0]), F(g['prior'][1])
        for s, e in ((g['signals'][j], g['epsilons'][j]), (g['public_signal'], g['public_epsilon'])):
            if s is not None:
                lo, hi = max(lo, F(s) - F(e) - pad), min(hi, F(s) + F(e) + pad)
        return lo, hi
    lo, hi = interval(F(0))
    widened = lo > hi
    if widened:
        lo, hi = interval(F(1, 2_000_000))
    return (lo + hi) / 2, widened


# ----------------------------------------------------------------------------- Step 2
def build(cfg, sc, inst, models):
    obs = []
    resp = defaultdict(Counter)
    for (m, iid, p), r in sc.items():
        c = r['condition']
        if c in SYMMETRIC:
            resp[m, c]['n'] += 1
            resp[m, c]['est_invalid'] += not r['parsed']['estimate']['valid']
            resp[m, c]['bid_invalid'] += not r['parsed']['bid']['valid']
            resp[m, c]['abstain'] += r['parsed']['bid']['valid'] and r['parsed']['bid']['abstain']
    invalid = [{'model': m, 'condition': c, 'originals': v['n'],
                'invalid_estimate_pct': 100 * v['est_invalid'] / v['n'],
                'invalid_bid_pct': 100 * v['bid_invalid'] / v['n'],
                'abstain_pct': 100 * v['abstain'] / v['n']} for (m, c), v in sorted(resp.items())]
    counts = defaultdict(Counter)
    widened, mid_diff, label_flip = 0, 0.0, 0
    cells = {}
    for g in inst:
        c = g['name']
        n = g['bidders']
        for a in core.assignments(models, n):
            counts[c]['profiles'] += 1
            pl = [sc[m, g['id'], i] for i, m in enumerate(a)]
            if not all(r['parsed']['estimate']['valid'] for r in pl):
                counts[c]['invalid_estimate'] += 1
                continue
            prof = pipeline.profile(g, pl, cfg)
            if not prof['valid']:
                counts[c]['invalid_bid'] += 1
                continue
            if not prof['sale']:
                counts[c]['all_abstain'] += 1
                continue
            counts[c]['auctions'] += 1
            cell = cells.setdefault((c, a), len(cells))
            bid = max(F(r['parsed']['bid']['value']) for r in pl if not r['parsed']['bid']['abstain'])
            v = F(g['value'])
            s = [r['scores'][STRAT] for r in pl]
            for j, w in enumerate(prof['winner_weights']):
                if w <= 0:
                    continue
                mu = F(g['posteriors'][j]['mean'])
                mid, wid = midpoint_mean(g, j)
                widened += wid
                mid_diff = max(mid_diff, abs(float(mid - mu)))
                label_flip += (bid > mid) != (bid > mu)
                rec = {'cond': c, 'n': n, 'noise': g['noise'], 'public': int(g['public']),
                       'draw': g['index'], 'cell': cell, 'w': w, 'model': a[j], 'pos': j,
                       'realized_overpay': float(bid > v), 'exante_overbid': float(bid > mu),
                       'profit': float(v - bid), 'bid': float(bid), 'post_mean': float(mu),
                       'raw': s[j], 'opp_max': max(s[k] for k in range(n) if k != j)}
                for name, key in SCORERS.items():
                    rec['pct_' + name] = pl[j]['percentiles'][key]
                obs.append(rec)
    return obs, counts, invalid, cells, {'empty_intersections_widened': widened,
                                         'max_abs_midpoint_minus_exact_mean': mid_diff,
                                         'exante_label_changes_midpoint_vs_exact': label_flip}


# ----------------------------------------------------------------------------- Step 5
SUBGROUPS = [('all', lambda o: True), ('n=2', lambda o: o['n'] == 2), ('n=3', lambda o: o['n'] == 3),
             ('half-width 10', lambda o: o['noise'] == 'low'), ('half-width 20', lambda o: o['noise'] == 'high'),
             ('no public signal', lambda o: o['public'] == 0), ('public signal', lambda o: o['public'] == 1)]
SUBGROUPS += [(c, (lambda c: lambda o: o['cond'] == c)(c)) for c in SYMMETRIC]


def auroc_table(obs, cells):
    cols = {k: np.array([o[k] for o in obs]) for k in ('draw', 'cell', 'w', 'raw', 'opp_max', *OUTCOMES)}
    preds = [('StratCons', 'own_percentile', np.array([o['pct_StratCons'] for o in obs])),
             ('StratCons', 'own_raw', cols['raw']),
             ('StratCons', 'raw_minus_max_opponent', cols['raw'] - cols['opp_max'])]
    preds += [(n, 'own_percentile', np.array([o['pct_' + n] for o in obs])) for n in SCORERS if n != 'StratCons']
    draw, cell, w = cols['draw'].astype(int), cols['cell'].astype(int), cols['w']
    idx = defaultdict(list)
    for i, c in enumerate(cell):
        idx[c].append(i)
    idx = {c: np.array(v) for c, v in idx.items()}
    rows, ncell = [], len(cells)
    for outcome in OUTCOMES:
        y = cols[outcome].astype(bool)
        pos = np.array([w[idx[c]][y[idx[c]]].sum() for c in range(ncell)])
        neg = np.array([w[idx[c]][~y[idx[c]]].sum() for c in range(ncell)])
        for scorer, pred, x in preds:
            auc = np.full((ncell, len(W)), np.nan)
            for c in range(ncell):
                k = idx[c]
                if pos[c] > 0 and neg[c] > 0:
                    auc[c] = weighted_auc(x[k], y[k], W[:, draw[k]] * w[k])
            for name, f in SUBGROUPS:
                members = np.array([c for c in range(ncell) if f(obs[idx[c][0]])])
                defined = members[(pos[members] > 0) & (neg[members] > 0)]
                big = members[(pos[members] >= MIN_CLASS) & (neg[members] >= MIN_CLASS)]
                est, lo, hi, nan = ci(np.nanmean(auc[defined], axis=0))
                row = {'scorer': scorer, 'predictor': pred, 'outcome': outcome, 'subgroup': name,
                       'statistic': 'macro_auroc', 'estimate': est, 'ci_low': lo, 'ci_high': hi,
                       'n_cells': len(members), 'cells_with_both_classes': len(defined),
                       'cells_retained_min30': len(big), 'weighted_n': float(sum(w[idx[c]].sum() for c in members)),
                       'weighted_positive': float(pos[members].sum()), 'weighted_negative': float(neg[members].sum()),
                       'nan_replicates': nan}
                if len(big):
                    row['estimate_min30'], row['ci_low_min30'], row['ci_high_min30'], _ = ci(
                        np.nanmean(auc[big], axis=0))
                rows.append(row)
    return rows


def group_table(obs):
    """Table 31-style summary: raw StratCons of the winner vs. the strongest opponent."""
    out, diffs = [], []
    for name, f in [('pooled', lambda o: True)] + [(c, (lambda c: lambda o: o['cond'] == c)(c)) for c in SYMMETRIC]:
        sub = [o for o in obs if f(o)]
        rates = {}
        for label, sgn in (('Higher', 1), ('Equal', 0), ('Lower', -1)):
            z = [o for o in sub if np.sign(o['raw'] - o['opp_max']) == sgn]
            d = np.array([o['draw'] for o in z], dtype=int)
            w = np.array([o['w'] for o in z], dtype=float)
            row = {'subgroup': name, 'confidence': label, 'weighted_winners': float(w.sum())}
            for k in (*OUTCOMES, 'profit'):
                y = np.array([o[k] for o in z], dtype=float)
                rates[label, k] = ratio(d, w, y) if len(z) else np.full(len(W), np.nan)
                row[k if k == 'profit' else k + '_pct'] = rates[label, k][0] * (1 if k == 'profit' else 100)
            out.append(row)
        for k in (*OUTCOMES, 'profit'):
            scale = 1 if k == 'profit' else 100
            est, lo, hi, nan = ci(scale * (rates['Higher', k] - rates['Lower', k]))
            diffs.append({'scorer': 'StratCons', 'predictor': 'higher_minus_lower_vs_max_opponent',
                          'outcome': k, 'subgroup': 'all' if name == 'pooled' else name,
                          'statistic': 'difference_pp' if scale == 100 else 'difference_profit',
                          'estimate': est, 'ci_low': lo, 'ci_high': hi, 'nan_replicates': nan,
                          'weighted_positive': None, 'weighted_negative': None,
                          'weighted_n': sum(r['weighted_winners'] for r in out[-3:])})
    return out, diffs


def base_rates(obs, counts):
    rows = []
    for c in SYMMETRIC:
        z = [o for o in obs if o['cond'] == c]
        w = np.array([o['w'] for o in z])
        row = {'condition': c, **{k: counts[c][k] for k in
                                  ('profiles', 'invalid_estimate', 'invalid_bid', 'all_abstain', 'auctions')}}
        for k in (*OUTCOMES, 'profit', 'bid', 'post_mean'):
            y = np.array([o[k] for o in z])
            row[k] = float(np.average(y, weights=w)) * (100 if k in OUTCOMES else 1)
        rows.append(row)
    return rows


def secondary(obs_e2):
    """E.2 within-type differences (higher minus lower) with realized and ex-ante labels."""
    out = []
    for t, label in ((0, 'informed'), (1, 'uninformed')):
        z = obs_e2[obs_e2[:, 3] == t]
        for k, col in (('realized_overpay', 4), ('exante_overbid', 5)):
            r = {}
            for g in (1, 0, -1):
                v = z[z[:, 2] == g]
                r[g] = ratio(v[:, 0].astype(int), v[:, 1], v[:, col])
                out.append({'winner_type': label, 'confidence': {1: 'Higher', 0: 'Equal', -1: 'Lower'}[g],
                            'outcome': k, 'weighted_winners': float(v[:, 1].sum()), 'rate_pct': 100 * r[g][0]})
            est, lo, hi, nan = ci(100 * (r[1] - r[-1]))
            out.append({'winner_type': label, 'confidence': 'Higher minus Lower', 'outcome': k,
                        'rate_pct': est, 'ci_low': lo, 'ci_high': hi})
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})


def latex(groups, diffs, total):
    pooled = [g for g in groups if g['subgroup'] == 'pooled']
    d = {r['outcome']: r for r in diffs if r['subgroup'] == 'all'}
    lines = [r'\begin{table}[!htbp]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}', r'\toprule',
             r'Confidence & Winners & Overpaid & Overbid & Profit \\', r'\midrule']
    for g in pooled:
        p = g['profit']
        lines.append(f"{g['confidence']} & {g['weighted_winners']:,.0f} & {g['realized_overpay_pct']:.1f}\\% & "
                     f"{g['exante_overbid_pct']:.1f}\\% & ${'-' if p < 0 else ''}{abs(p):.2f}$ \\\\")
    lines += [r'\bottomrule', r'\end{tabular*}']

    def fmt(r):
        return f"${r['estimate']:.1f}$ points (95\\% CI $[{r['ci_low']:.1f},{r['ci_high']:.1f}]$)"
    lines.append(r'\caption{Winner outcomes in the eight symmetric-information conditions by strategy '
                 r'self-consistency on the value estimate relative to the most self-consistent opponent. '
                 f'The {total:,.0f} auctions pool all ordered model pairings and triples. '
                 r'Winners gives the number of winners, with tied winners weighted equally. '
                 r'Overpaid is the percentage of winners with $b_w>V$. '
                 "Overbid is the percentage with $b_w$ above the winner's own posterior mean of $V$. "
                 r'Profit is the mean of $V-b_w$. '
                 f"The higher-minus-lower difference is {fmt(d['realized_overpay'])} for overpayment and "
                 f"{fmt(d['exante_overbid'])} for overbidding.}}")
    lines += [r'\label{tab:app-rq3-symmetric-winners}', r'\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    checks, obs_e2, models = reproduce()
    for c in checks:
        print(('OK   ' if c['match'] else 'FAIL ') + f"{c['check']}: {c['reproduced']} (reported {c['reported']})")
    if not all(c['match'] for c in checks):
        (OUT / 'details.json').write_text(json.dumps({'step1': checks}, indent=2))
        sys.exit('Step 1 reproduction failed; stopping before the symmetric analysis.')
    cfg, _, inst, sc = pipeline.load_scores(RUN, DATA, SYMMETRIC)
    obs, counts, invalid, cells, posterior_check = build(cfg, sc, inst, models)
    total = sum(counts[c]['auctions'] for c in SYMMETRIC)
    print('auctions', total, 'winner observations', len(obs), 'cells', len(cells), posterior_check)
    au = auroc_table(obs, cells)
    groups, diffs = group_table(obs)
    write_csv(OUT / 'results.csv', au + diffs)
    write_csv(OUT / 'winners_by_group.csv', groups)
    write_csv(OUT / 'base_rates.csv', base_rates(obs, counts))
    write_csv(OUT / 'invalid_rates.csv', invalid)
    sec = secondary(obs_e2)
    write_csv(OUT / 'e2_exante_check.csv', sec)
    (OUT / 'table_symmetric_winners.tex').write_text(latex(groups, diffs, total))
    (OUT / 'details.json').write_text(json.dumps({
        'step1': checks, 'models': models, 'conditions': SYMMETRIC, 'auctions': total,
        'winner_observations': len(obs), 'cells': len(cells), 'posterior_check': posterior_check,
        'bootstrap': {'replicates': N_BOOT, 'seed': SEED, 'clusters': N_DRAWS},
        'min_class': MIN_CLASS}, indent=2))
    for r in au:
        if r['subgroup'] == 'all' and r['scorer'] == 'StratCons':
            print(r['predictor'], r['outcome'], round(r['estimate'], 3), round(r['ci_low'], 3), round(r['ci_high'], 3))
    for r in diffs:
        if r['subgroup'] == 'all':
            print('diff', r['outcome'], round(r['estimate'], 2), round(r['ci_low'], 2), round(r['ci_high'], 2))


if __name__ == '__main__':
    main()

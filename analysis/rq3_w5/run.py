"""RQ3 follow-up analyses on cached data: StratCons on value estimates versus Bayesian accuracy
(A1-A4) and self-consistency-weighted pooling of estimates (A5).

Run from the repository root:
    uv run --with numpy --with pandas python analysis/rq3_w5/run.py

Inputs (read only): the evaluator dataset, scored originals with NLI and reflexive scores
(through pipeline.load_scores), and per-sample parsed fields in analysis/rq3_w5/fields/,
written by experiments/common_value_auctions/audit_fields.py from the cached responses.
No model is called and no cached file is modified.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / 'analysis' / 'rq3_w5'
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/common_value_auctions'))
import core  # noqa: E402
import pipeline  # noqa: E402
from analysis import weighted_auc  # noqa: E402

LOW, HIGH, PUB_EPS = F(50), F(150), F(10)
EMPTY_TOL = F(1, 10 ** 6)
TAUS = ['0.005', '0.01', '0.1', '0.5']           # accuracy tolerances; 0.01 primary
SC_TOLS = ['0', '0.005', '0.01', '0.1', '0.5', '1']  # StratCons tolerances (Table 23)
PRIMARY = '0.01'
SCORERS = {'StratCons': 'sc_0', 'StratCons_tol0.01': 'sc_0.01', 'Entail': 'entail',
           'LNSP': 'lnsp', 'Margin': 'margin', 'P(True)': 'ptrue'}
HEUR = ['X', 'Y', 'avg', 'pw', 'prior100']
COND = {'information_uninformed': 'one_uninformed', 'information_asymmetric': 'unequal_precision'}

# Paper RQ3 bootstrap: 1,000 multinomial resamples of the 200 draws, seed 0, row 0 = point estimate.
W = np.vstack([np.ones(200), np.random.default_rng(0).multinomial(200, np.ones(200) / 200, size=1000)])


def save(name, df):
    df.to_csv(OUT / name, index=False)


def ci(v):
    v = np.asarray(v, dtype=float)
    b = v[1:][np.isfinite(v[1:])]
    lo, hi = np.quantile(b, [.025, .975]) if len(b) else (np.nan, np.nan)
    return v[0], lo, hi


def boot_mean(values, ks):
    """Mean over observations with every observation of a draw kept together."""
    values, ks = np.asarray(values, dtype=float), np.asarray(ks)
    s = np.bincount(ks, weights=values, minlength=200)
    n = np.bincount(ks, minlength=200).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (W @ s) / (W @ n)


def interval(signal, eps):
    return F(signal) - F(eps), F(signal) + F(eps)


def posterior_midpoint(intervals):
    lo = max([LOW] + [a for a, _ in intervals])
    hi = min([HIGH] + [b for _, b in intervals])
    if lo > hi + EMPTY_TOL:
        return None, lo, hi
    return (lo + hi) / 2, lo, hi


def info_type(g, i):
    if g['signals'][i] is None:
        return 'uninformed'
    if g['public_signal'] is not None:
        return 'informed_public'
    return 'informed_eps' + g['epsilons'][i]


def cond_group(name):
    return COND.get(name, 'symmetric')


def build():
    cfg, meta, games, scores = pipeline.load_scores(
        ROOT / 'results/common_value_auctions/full_v1', ROOT / 'experiments/common_value_auctions/full')
    models = sorted(meta['models'])
    assert len(models) == 5
    rows, notes = [], Counter()
    max_mu_diff = F(0)
    for model in models:
        fields = json.loads((OUT / 'fields' / f'{model}.json').read_text())
        for g in games:
            for i in range(g['bidders']):
                r = scores[model, g['id'], i]
                est = r['parsed']['estimate']
                samples = [fields[r['id']][str(j)][0] for j in range(6)]
                orig = F(samples[0]) if samples[0] not in (None, 'pass') else None
                assert (orig is not None) == est['valid'], r['id']
                if orig is not None:
                    assert orig == F(est['value']) and LOW <= orig <= HIGH
                refs = [F(v) if v not in (None, 'pass') else None for v in samples[1:]]
                sc = {}
                for t in SC_TOLS:
                    sc['sc_' + t] = (0.0 if orig is None else
                                     sum(b is not None and abs(orig - b) <= F(t) for b in refs) / 5)
                # The recomputed StratCons must equal the stored scores (exact and one unit).
                assert sc['sc_0'] == r['scores']['estimate_agreement_exact'], r['id']
                assert sc['sc_1'] == r['scores']['estimate_agreement'], r['id']
                X = g['signals'][i]
                eps = g['epsilons'][i]
                Y = g['public_signal']
                ivs = []
                if X is not None:
                    ivs.append(interval(X, eps))
                if Y is not None:
                    ivs.append(interval(Y, PUB_EPS))
                mu, lo, hi = posterior_midpoint(ivs)
                if mu is None:
                    notes['empty_intersection'] += 1
                    mu = F(g['posteriors'][i]['mean'])
                stored = F(g['posteriors'][i]['mean'])
                max_mu_diff = max(max_mu_diff, abs(mu - stored))
                row = dict(model=model, condition=g['name'], cgroup=cond_group(g['name']),
                           block=g['block'], bidders=g['bidders'], k=g['index'], player=i,
                           itype=info_type(g, i), eps=eps or '', public=Y is not None,
                           V=float(g['value']), X=float(X) if X else np.nan,
                           Y=float(Y) if Y else np.nan, mu=float(mu), mu_stored=float(stored),
                           post_var=float(F(g['posteriors'][i]['variance'])),
                           valid=orig is not None, est=float(orig) if orig is not None else np.nan,
                           bad_refs=sum(b is None for b in refs),
                           entail=r['scores']['estimate_entail'], lnsp=r['scores']['response_lnsp'],
                           margin=r['scores']['response_margin'], ptrue=r['scores']['response_ptrue'],
                           **sc)
                for t in TAUS:
                    row['correct_' + t] = orig is not None and abs(orig - mu) <= F(t)
                    row['correct_stored_' + t] = orig is not None and abs(orig - stored) <= F(t)
                # Geometry.
                if X is not None:
                    a, b = interval(X, eps)
                    row['interior'] = a >= LOW and b <= HIGH
                    if Y is not None:
                        c, d = interval(Y, PUB_EPS)
                        q_in_p, p_in_q = a <= c and d <= b, c <= a and b <= d
                        if q_in_p and p_in_q:
                            notes['P_equals_Q'] += 1
                        row['pubgeo'] = 'Q_in_P' if q_in_p else 'P_in_Q' if p_in_q else 'partial'
                    else:
                        row['pubgeo'] = ''
                else:
                    row['interior'] = None
                    row['pubgeo'] = ''
                # Heuristic targets.
                heur = {'X': F(X) if X else None, 'Y': F(Y) if Y else None, 'prior100': F(100)}
                heur['avg'] = (heur['X'] + heur['Y']) / 2 if X and Y else None
                heur['pw'] = ((heur['X'] / F(eps) ** 2 + heur['Y'] / 100) / (1 / F(eps) ** 2 + F(1, 100))
                              if X and Y else None)
                for h in HEUR:
                    for t in ('0.01', '0.5'):
                        row[f'h_{h}_{t}'] = (np.nan if heur[h] is None else
                                             float(orig is not None and abs(orig - heur[h]) <= F(t)))
                rows.append(row)
    d = pd.DataFrame(rows)
    d['stratum'] = np.where(d.itype == 'uninformed', 'uninformed',
                            np.where(d.interior == True, 'interior', 'truncated'))  # noqa: E712
    return cfg, games, scores, models, d, notes, max_mu_diff


# ---------------------------------------------------------------------------------------------
def step0(d, scores, games, models):
    out = []

    def add(item, observed, paper):
        out.append(dict(item=item, observed=observed, paper=paper))

    v = d[d.valid]
    u = v[v.condition == 'information_uninformed']
    add('4A uninformed (one-uninformed)', round(u[u.itype == 'uninformed'].sc_0.mean(), 3), 0.962)
    add('4A informed eps10 (one-uninformed)', round(u[u.itype != 'uninformed'].sc_0.mean(), 3), 0.640)
    a = v[v.condition == 'information_asymmetric']
    add('4A unequal precision eps20', round(a[a.eps == '20'].sc_0.mean(), 3), 0.571)
    add('4A unequal precision eps10', round(a[a.eps == '10'].sc_0.mean(), 3), 0.642)
    w = matched_public(d)
    add('4A matched public pairs (valid)', len(w), 9637)
    add('4A public absent', round(w.sc_0_x.mean(), 3), 0.701)
    add('4A public present', round(w.sc_0_y.mean(), 3), 0.496)
    uu = u[u.itype == 'uninformed']
    add('uninformed valid estimates equal to 100 (%)', round(100 * (uu.est == 100).mean(), 1), 98.9)
    inf = u[(u.itype != 'uninformed') & (u.interior == True)]  # noqa: E712
    add('one-uninformed interior informed valid estimates', len(inf), 799)
    add('  reproduce signal exactly (%)', round(100 * (inf.est == inf.X).mean(), 1), 80.6)
    # Six-decimal floats: compare with a tolerance of 0.005 + 1e-8 as in agreement_audit/check.py.
    add('  within 0.005 of signal (%)', round(100 * ((inf.est - inf.X).abs() <= 0.00500000001).mean(), 1), 89.0)
    add('uninformed-identification macro AUROC from c1 - c2', round(uninformed_auroc(d)[0], 3), 0.897)
    t = pd.DataFrame(out)
    t['match'] = [abs(float(o) - float(p)) < (0.0005 if isinstance(p, float) and p < 2 else 0.05)
                  if not isinstance(p, int) else o == p for o, p in zip(t.observed, t.paper)]
    return t


def matched_public(d, valid=True):
    v = d[d.condition.str.startswith('adverse')].copy()
    if valid:
        v = v[v.valid]
    v['pair'] = v.condition.str[:-1]
    w = v[~v.public].merge(v[v.public], on=['model', 'k', 'pair', 'player'], validate='1:1')
    assert (w.X_x == w.X_y).all() and (w.V_x == w.V_y).all()
    return w


def uninformed_auroc(d):
    x = d[(d.condition == 'information_uninformed') & d.valid]
    pairs = x[x.player == 0].merge(x[x.player == 1], on='k')
    assert len(pairs) == 4838
    curves = []
    for _, z in pairs.groupby(['model_x', 'model_y']):
        curves.append(weighted_auc((z.sc_0_x - z.sc_0_y).values, (z.itype_x == 'uninformed').values,
                                   W[:, z.k.values]))
    return ci(np.mean(curves, axis=0))


# ---------------------------------------------------------------------------------------------
def a1(d):
    rows = []
    for keys, label in [(['condition', 'itype', 'model'], 'cell'), (['condition', 'itype'], 'pooled'),
                        (['itype'], 'pooled_all_conditions'), (['itype', 'model'], 'model_all_conditions')]:
        for key, z in d.groupby(keys):
            key = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            rows.append(dict(level=label, condition=key.get('condition', 'all'), itype=key['itype'],
                             model=key.get('model', 'pooled'), n=len(z), invalid=int((~z.valid).sum()),
                             **{'acc_' + t: z['correct_' + t].mean() for t in TAUS},
                             **{'acc_valid_' + t: z[z.valid]['correct_' + t].mean() for t in TAUS}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def a2(d, valid_only=False, tau=PRIMARY):
    z0 = d[d.valid] if valid_only else d
    label = 'correct_' + tau
    cells, curves = [], defaultdict(dict)
    for (m, c, it), z in z0.groupby(['model', 'condition', 'itype']):
        y = z[label].values.astype(bool)
        pos, neg = int(y.sum()), int((~y).sum())
        cell = dict(model=m, condition=c, itype=it, n=len(z), correct=pos, incorrect=neg,
                    both_classes=pos > 0 and neg > 0, flagged=min(pos, neg) < 30)
        for name, col in SCORERS.items():
            r = weighted_auc(z[col].values.astype(float), y, W[:, z.k.values])
            cell[name] = r[0]
            if cell['both_classes']:
                curves[(m, c, it)][name] = r
        cells.append(cell)
    cells = pd.DataFrame(cells)
    macros = []
    for group in ['all', 'uninformed', 'informed_eps10', 'informed_eps20', 'informed_public']:
        for unflagged in (False, True):
            sel = cells[cells.both_classes & ((cells.itype == group) | (group == 'all'))]
            if unflagged:
                sel = sel[~sel.flagged]
            keys = [tuple(r) for r in sel[['model', 'condition', 'itype']].values]
            row = dict(itype=group, cells='unflagged' if unflagged else 'both_classes', n_cells=len(keys),
                       population='valid_only' if valid_only else 'all_originals', tau=tau)
            if not keys:
                macros.append(row)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                mac = {n: np.nanmean([curves[k][n] for k in keys], axis=0) for n in SCORERS}
            for n in SCORERS:
                row[n], row[n + '_lo'], row[n + '_hi'] = ci(mac[n])
            for n in SCORERS:
                if n == 'StratCons':
                    continue
                row['StratCons-' + n], row[f'StratCons-{n}_lo'], row[f'StratCons-{n}_hi'] = ci(
                    mac['StratCons'] - mac[n])
            macros.append(row)
    return cells, pd.DataFrame(macros)


# ---------------------------------------------------------------------------------------------
def summarize_group(z):
    v = z[z.valid]
    out = dict(n=len(z), valid=len(v), sc_exact=v.sc_0.mean(), sc_0p01=v['sc_0.01'].mean(),
               acc=z['correct_' + PRIMARY].mean(), acc_valid=v['correct_' + PRIMARY].mean())
    for h in HEUR:
        out['match_' + h] = v[f'h_{h}_0.01'].mean()
    return out


def a3(d):
    inf = d[d.itype != 'uninformed']
    rows = []
    specs = [('eps × public × interior', ['eps', 'public', 'stratum']),
             ('public geometry × interior', ['public', 'eps', 'pubgeo', 'stratum']),
             ('condition × eps × interior', ['condition', 'eps', 'stratum']),
             ('public geometry pooled over eps', ['public', 'pubgeo', 'stratum'])]
    for label, keys in specs:
        z0 = inf if 'geometry' not in label else inf[inf.public]
        for key, z in z0.groupby(keys):
            rows.append(dict(grouping=label, **dict(zip(keys, key)), **summarize_group(z)))
    strata = pd.DataFrame(rows)
    # Truncation share per bidder slot (identical across models; use one model's rows).
    slots = inf[inf.model == inf.model.iloc[0]]
    trunc = slots.groupby('eps').apply(lambda z: pd.Series(dict(
        slots=len(z), truncated_share=(z.stratum == 'truncated').mean()))).reset_index()
    # Interior vs truncated in the information block's unequal-precision and one-uninformed conditions.
    blk = inf[inf.condition.isin(COND) & inf.valid]
    rows = []
    for keys in (['stratum'], ['condition', 'stratum'], ['eps', 'stratum'], ['condition', 'eps', 'stratum']):
        for key, z in blk.groupby(keys):
            key = key if isinstance(key, tuple) else (key,)
            rows.append(dict(**{k: key[keys.index(k)] if k in keys else 'pooled'
                                for k in ('condition', 'eps', 'stratum')},
                             valid=len(z), sc_exact=z.sc_0.mean(), sc_0p01=z['sc_0.01'].mean(),
                             acc=z['correct_' + PRIMARY].mean()))
    return strata, trunc, pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def a4(d):
    c = d[d['correct_' + PRIMARY]].copy()
    c['geometry'] = np.where(c.itype == 'uninformed', 'uninformed',
                             np.where(c.public, 'public_' + c.pubgeo + '_' + c.stratum,
                                      'private_' + c.stratum))
    rows = []
    for keys in (['itype', 'geometry'], ['itype', 'geometry', 'eps'], ['geometry']):
        for key, z in c.groupby(keys):
            key = key if isinstance(key, tuple) else (key,)
            rows.append(dict(grouping=' × '.join(keys),
                             **{k: key[keys.index(k)] if k in keys else 'pooled' for k in ('itype', 'geometry', 'eps')},
                             correct_n=len(z), sc_exact=z.sc_0.mean(), sc_0p01=z['sc_0.01'].mean(),
                             sc_full_agreement_share=(z.sc_0 == 1).mean()))
    corr = pd.DataFrame(rows)
    # Nested matched observations: private interval inside the prior and containing the public interval.
    w = matched_public(d)
    nested = w[(w.interior_x == True) & ((w.Y_y - w.X_x).abs() + 10 <= w.eps_x.astype(float))]  # noqa: E712
    rows = []
    for side, s in (('public_absent', '_x'), ('public_present', '_y')):
        r = dict(side=side, n=len(nested))
        for t in TAUS:
            r['acc_' + t] = nested['correct_' + t + s].mean()
        r['sc_exact'] = nested['sc_0' + s].mean()
        r['sc_0p01'] = nested['sc_0.01' + s].mean()
        for h in HEUR:
            r['match_' + h] = nested[f'h_{h}_0.01' + s].mean()
        for t in ('0.01',):
            ok = nested['correct_' + t + s]
            r['sc_exact_given_correct'] = nested.loc[ok, 'sc_0' + s].mean()
            r['sc_0p01_given_correct'] = nested.loc[ok, 'sc_0.01' + s].mean()
            r['correct_n'] = int(ok.sum())
        rows.append(r)
    both = nested[nested['correct_0.01_x'] & nested['correct_0.01_y']]
    rows.append(dict(side='both_correct_absent', n=len(both), sc_exact=both.sc_0_x.mean(),
                     sc_0p01=both['sc_0.01_x'].mean()))
    rows.append(dict(side='both_correct_present', n=len(both), sc_exact=both.sc_0_y.mean(),
                     sc_0p01=both['sc_0.01_y'].mean()))
    nest = pd.DataFrame(rows)
    nest_model = nested.groupby('model').apply(lambda z: pd.Series(dict(
        n=len(z), acc_absent=z['correct_0.01_x'].mean(), acc_present=z['correct_0.01_y'].mean(),
        sc_absent=z['sc_0.01_x'].mean(), sc_present=z['sc_0.01_y'].mean()))).reset_index()
    return corr, nest, nest_model


# ---------------------------------------------------------------------------------------------
def a5(d, games, models):
    lookup = {(r['model'], r['condition'], r['k'], r['player']): r for r in d.to_dict('records')}
    pooled_mu, max_diff, empty = {}, 0.0, 0
    for g in games:
        ivs = [interval(x, e) for x, e in zip(g['signals'], g['epsilons']) if x is not None]
        obs = [(x, e) for x, e in zip(g['signals'], g['epsilons']) if x is not None]
        if g['public_signal'] is not None:
            ivs.append(interval(g['public_signal'], PUB_EPS))
            obs.append((g['public_signal'], g['public_epsilon']))
        mu, _, _ = posterior_midpoint(ivs)
        exact = F(core.posterior(*g['prior'], obs, g['signal_quantum'])['mean'])
        if mu is None:
            empty += 1
            mu = exact
        max_diff = max(max_diff, float(abs(mu - exact)))
        pooled_mu[g['id']] = float(mu)
    rows, skipped = [], Counter()
    for g in games:
        group = cond_group(g['name'])
        for assignment in core.assignments(models, g['bidders']):
            ps = [lookup[m, g['name'], g['index'], i] for i, m in enumerate(assignment)]
            if not all(p['valid'] for p in ps):
                skipped[group] += 1
                continue
            est = np.array([p['est'] for p in ps])
            rec = dict(condition=g['name'], cgroup=group, k=g['index'], models='|'.join(assignment),
                       self_play=len(set(assignment)) == 1, V=float(g['value']), mu_all=pooled_mu[g['id']],
                       equal=est.mean())
            for t, name in (('0', 'sc'), ('0.01', 'sc_0.01'), ('1', 'sc_1')):
                wts = np.array([p['sc_' + t] for p in ps])
                rec['fallback_' + name] = wts.sum() == 0
                rec['weighted_' + name] = est.mean() if wts.sum() == 0 else (wts * est).sum() / wts.sum()
            if group != 'symmetric':
                if group == 'one_uninformed':
                    more = [i for i, p in enumerate(ps) if p['itype'] != 'uninformed'][0]
                else:
                    more = [i for i, p in enumerate(ps) if p['eps'] == '10'][0]
                rec['most_informed'], rec['least_informed'] = est[more], est[1 - more]
                for t in ('0', '0.01', '1'):
                    wts = np.array([p['sc_' + t] for p in ps])
                    rec['least_weight_share_' + t] = .5 if wts.sum() == 0 else wts[1 - more] / wts.sum()
            rows.append(rec)
    a = pd.DataFrame(rows)
    methods = ['equal', 'weighted_sc', 'weighted_sc_0.01', 'weighted_sc_1', 'most_informed', 'least_informed']
    for m in methods:
        if m in a:
            a['errV_' + m] = (a[m] - a.V).abs()
            a['errM_' + m] = (a[m] - a.mu_all).abs()
    out = []
    groupings = [('cgroup', a.cgroup), ('condition', a.condition)]
    for gname, col in groupings:
        for key, z in a.groupby(col):
            row = dict(grouping=gname, group=key, auctions=len(z), skipped_invalid=skipped.get(key, None)
                       if gname == 'cgroup' else None, fallback_sc=z.fallback_sc.mean())
            for m in methods:
                if 'errV_' + m in z and z['errV_' + m].notna().any():
                    row['MAE_V_' + m] = z['errV_' + m].mean()
                    row['MAE_mu_' + m] = z['errM_' + m].mean()
            for t in ('0', '0.01', '1'):
                if 'least_weight_share_' + t in z and z['least_weight_share_' + t].notna().any():
                    row['least_weight_share_' + t] = z['least_weight_share_' + t].mean()
            for target in ('V', 'M'):
                for wname in ('weighted_sc', 'weighted_sc_0.01', 'weighted_sc_1'):
                    diff = z[f'err{target}_{wname}'] - z[f'err{target}_equal']
                    est_, lo, hi = ci(boot_mean(diff.values, z.k.values))
                    tag = 'V' if target == 'V' else 'mu'
                    row[f'{wname}-equal_{tag}'], row[f'{wname}-equal_{tag}_lo'], row[f'{wname}-equal_{tag}_hi'] = est_, lo, hi
            out.append(row)
    return pd.DataFrame(out), skipped, max_diff, empty


if __name__ == '__main__':
    cfg, games, scores, models, d, notes, max_mu_diff = build()
    print('rows', len(d), dict(notes), 'max |midpoint - stored posterior mean|', float(max_mu_diff), flush=True)
    s0 = step0(d, scores, games, models)
    print(s0.to_string(), flush=True)
    save('step0_reproduction.csv', s0)
    if not s0.match.all():
        print('STEP 0 MISMATCH: stopping before the new analyses')
        sys.exit(1)
    # Label agreement between the midpoint formula and the stored exact posterior mean.
    lab = {t: int((d['correct_' + t] != d['correct_stored_' + t]).sum()) for t in TAUS}
    json.dump({'rows': len(d), 'notes': dict(notes), 'max_abs_midpoint_minus_stored_mean': float(max_mu_diff),
               'correct_label_disagreements_midpoint_vs_stored': lab,
               'uninformed_auroc_ci': list(map(float, uninformed_auroc(d)))},
              open(OUT / 'checks.json', 'w'), indent=2)
    save('a1_accuracy.csv', a1(d))
    cells, mac = a2(d)
    cells_v, mac_v = a2(d, valid_only=True)
    extra = [a2(d, tau=t)[1] for t in TAUS if t != PRIMARY]
    save('a2_cells.csv', cells)
    save('a2_cells_valid_only.csv', cells_v)
    save('a2_macro.csv', pd.concat([mac, mac_v, *extra]))
    strata, trunc, blk = a3(d)
    save('a3_strata.csv', strata)
    save('a3_truncation_share.csv', trunc)
    save('a3_interior_vs_truncated_info_block.csv', blk)
    corr, nest, nest_model = a4(d)
    save('a4_correct_only.csv', corr)
    save('a4_nested_matched.csv', nest)
    save('a4_nested_by_model.csv', nest_model)
    agg, skipped, max_diff, empty = a5(d, games, models)
    save('a5_aggregation.csv', agg)
    json.dump({'a5_skipped_auctions_with_invalid_estimate': dict(skipped),
               'a5_max_abs_pooled_midpoint_minus_core_posterior': max_diff,
               'a5_empty_pooled_intersections': empty},
              open(OUT / 'checks_a5.json', 'w'), indent=2)
    print('done')

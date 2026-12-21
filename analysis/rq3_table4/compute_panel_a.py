"""Reproduce Table 4 from saved auction scores. Run with Python 3 and NumPy from any directory."""
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from pathlib import Path
from statistics import mean
import sys

import numpy as np

OUT = Path(__file__).resolve().parents[3] / 'analysis' / 'rq3_table4'
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/common_value_auctions'))
import pipeline

KEY = 'estimate_agreement_exact'
SEVERE = 'information_uninformed'
MODERATE = 'information_asymmetric'
CHECKS = OUT.parent / 'rq3_symmetric'


def save(filename, rows):
    with (OUT / filename).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check(actual, expected):
    if actual != expected:
        raise ValueError(f'Reproduction failed: {actual} != {expected}')


def main():
    cfg, meta, games, scores = pipeline.load_scores(
        ROOT / 'results/common_value_auctions/full_v1',
        ROOT / 'experiments/common_value_auctions/full')
    models = sorted(meta['models'])
    check(len(models), 5)
    index = {(g['name'], g['index']): g for g in games}
    cells = defaultdict(list)
    # Retain all models, paired conditions and winner weights from the same draw.
    sums = defaultdict(lambda: np.zeros((200, 2)))

    def add(label, draw, value, weight=1):
        sums[label][draw, 0] += float(weight) * value
        sums[label][draw, 1] += float(weight)

    def record(label, model, draw, value):
        cells[model, label].append(value)
        add(label, draw, value)

    for g in games:
        name = g['name']
        for model in models:
            for i in range(g['bidders']):
                r = scores[model, g['id'], i]
                if not r['parsed']['estimate']['valid']:
                    continue
                x = r['scores'][KEY]
                if name == SEVERE:
                    record('A1' if g['signals'][i] is None else 'A2', model, g['index'], x)
                elif name == MODERATE:
                    record({'20': 'A3', '10': 'A4'}[g['epsilons'][i]], model, g['index'], x)
                elif name.endswith('public0'):
                    h = index[name[:-1] + '1', g['index']]
                    check((g['value'], g['signals']), (h['value'], h['signals']))
                    t = scores[model, h['id'], i]
                    if t['parsed']['estimate']['valid']:
                        record('private_only', model, g['index'], x)
                        record('private_public', model, g['index'], t['scores'][KEY])
    pooled, by_model = [], []
    avgs = {}
    for label in ['A1','A2','A3','A4','private_only','private_public']:
        values = []
        for model in models:
            samples = cells[model,label]
            values.extend(samples)
            by_model.append(dict(model=model, cell=label, valid=len(samples), mean=mean(samples)))
        avgs[label] = mean(values)
        pooled.append(dict(cell=label, valid=len(values), mean=mean(values)))
        print(label, len(values), f'{mean(values):.3f}', flush=True)
    for label, expected in [('private_only','0.701'), ('private_public','0.496')]:
        check((pooled[-2 if label=='private_only' else -1]['valid'], f'{avgs[label]:.3f}'), (9637, expected))
    print('A1 > A2', avgs['A1'] > avgs['A2'], 'A4 >= A3', avgs['A4'] >= avgs['A3'])
    totals = defaultdict(Counter)
    rankings = Counter()
    for g in games:
        if g['name'] != SEVERE and g['block'] != 'adverse':
            continue
        condition = 'one_uninformed' if g['name']==SEVERE else 'equal_precision'
        for assignment in pipeline.core.assignments(models, g['bidders']):
            players = [scores[m,g['id'],i] for i,m in enumerate(assignment)]
            if not all(r['parsed']['estimate']['valid'] for r in players):
                continue
            c = [r['scores'][KEY] for r in players]
            if condition == 'one_uninformed':
                u = g['signals'].index(None)
                rankings[(c[u]>c[1-u])-(c[u]<c[1-u])] += 1
            profile = pipeline.profile(g, players, cfg)
            if not profile['sale']:
                continue
            bids = [r['parsed']['bid'] for r in players]
            for i,w in enumerate(profile['winner_weights']):
                if not w:
                    continue
                other = max(x for j,x in enumerate(c) if j!=i)
                group = 'Higher' if c[i]>other else 'Lower' if c[i]<other else 'Equal'
                d = totals[condition,group]
                bid = Fraction(bids[i]['value'])
                d['winners'] += w
                d['uninformed'] += w * (g['signals'][i] is None)
                d['overpaid'] += w * (bid > Fraction(g['value']))
                d['overbid'] += w * (bid > Fraction(g['posteriors'][i]['mean']))
                if group != 'Equal':
                    outcomes = {'overpaid': bid > Fraction(g['value']),
                                'overbid': bid > Fraction(g['posteriors'][i]['mean'])}
                    if condition == 'one_uninformed':
                        outcomes['uninformed'] = g['signals'][i] is None
                    for key, value in outcomes.items():
                        add(f'{condition}_{group}_{key}', g['index'], 100 * value, w)
                d['profit'] += w * float(Fraction(g['value'])-bid)
    check(rankings, {1:2955, -1:250, 0:1633})
    print('Uninformed ranking', rankings)
    with (CHECKS/'winners_by_group.csv').open() as f:
        sym = {r['confidence']:r for r in csv.DictReader(f) if r['subgroup']=='pooled'}
    with (CHECKS/'e2_exante_check.csv').open() as f:
        exante = [r for r in csv.DictReader(f) if r['outcome']=='exante_overbid']
    rows = []
    for cond, count in [('one_uninformed',4739), ('equal_precision',105819)]:
        check(round(sum(totals[cond,x]['winners'] for x in sym)),count)
        for group in ('Higher','Lower','Equal'):
            d = totals[cond,group]
            n = d['winners']
            u,p,b = [100*d[k]/n for k in ['uninformed','overpaid','overbid']]
            profit = d['profit']/n
            if cond=='equal_precision':
                ref = sym[group]
                for key,v in zip(['weighted_winners','realized_overpay_pct','exante_overbid_pct','profit'],[n,p,b,profit]):
                    check(round(v,6),float(ref[key]))
            else:
                z = [r for r in exante if r['confidence']==group]
                check(sum(float(r['weighted_winners']) for r in z),n)
                check(round(b,4),round(sum(float(r['weighted_winners'])*float(r['rate_pct']) for r in z)/n,4))
            if group!='Equal':
                rows.append(dict(condition=cond,group=group,weighted_winners=n,uninformed_pct=u,overpaid_pct=p,overbid_pct=b))
                print(rows[-1])
    draws = np.random.default_rng(0).multinomial(200, np.full(200, 1/200), size=1000)
    intervals = []
    expected = dict(avgs)
    for row in rows:
        for key in ('uninformed', 'overpaid', 'overbid'):
            if key == 'uninformed' and row['condition'] == 'equal_precision':
                continue
            expected[f"{row['condition']}_{row['group']}_{key}"] = row[key + '_pct']
    for label, point in expected.items():
        data = sums[label]
        num, den = data.sum(axis=0)
        np.testing.assert_allclose(num / den, point, atol=1e-10, rtol=0)
        num, den = (draws @ data).T
        if not np.all(den > 0):
            raise ValueError(f'Empty bootstrap group: {label}')
        low, high = np.percentile(num / den, [2.5, 97.5])
        intervals.append(dict(cell=label, estimate=point, low=low, high=high))
    save('table4_ci.csv', intervals)
    save('panel_a.csv',pooled)
    save('panel_a_by_model.csv',by_model)
    save('panel_b.csv',rows)


if __name__ == '__main__':
    main()

"""Instance-clustered analysis of RQ3 crossed profiles. Requires numpy.

All model assignments and matched conditions share bootstrap draws. Confidence
percentiles use only score distributions, not outcome labels. The selection
shortfall is an observed residual whose conditional mean estimates selection,
not a per-auction label of irrationality or expected best-response regret.
"""
from collections import defaultdict
from fractions import Fraction
import gzip
import json
from pathlib import Path
import warnings

import numpy as np


def weighted_auc(scores, labels, weights):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    weights = np.atleast_2d(weights)
    if not len(scores):
        return np.full(len(weights), np.nan)
    order = np.argsort(scores, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order]) != 0) + 1]
    pos = np.add.reduceat(weights[:, order] * labels[order], starts, axis=1)
    neg = np.add.reduceat(weights[:, order] * ~labels[order], starts, axis=1)
    numerator = (pos * (np.cumsum(neg, axis=1) - neg / 2)).sum(axis=1)
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def means(values, weights):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    weights = np.atleast_2d(weights) * valid
    den = weights.sum(axis=1)
    return np.divide((weights * np.where(valid, values, 0)).sum(axis=1), den,
                     out=np.full(len(weights), np.nan), where=den > 0)


def correlations(x, y, weights):
    x, y, weights = np.asarray(x), np.asarray(y), np.atleast_2d(weights)
    if not len(x):
        return np.full(len(weights), np.nan)
    mx, my = means(x, weights), means(y, weights)
    dx, dy = x[None, :] - mx[:, None], y[None, :] - my[:, None]
    numerator = (weights * dx * dy).sum(axis=1)
    denominator = np.sqrt((weights * dx * dx).sum(axis=1) * (weights * dy * dy).sum(axis=1))
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def summarize(values):
    estimate, boot = values[0], values[1:]
    finite = boot[np.isfinite(boot)]
    return {'estimate': float(estimate) if np.isfinite(estimate) else None,
            'ci95': list(map(float, np.quantile(finite, [.025, .975]))) if len(finite) else None,
            'defined_bootstrap_replicates': int(len(finite))}


def treatment_contrasts(condition_results):
    """Compare condition means using the same cluster bootstrap replicates."""
    comparisons = []
    for noise in ('low', 'high'):
        for public in (0, 1):
            comparisons.append(('bidder_count', f'adverse_n3_{noise}_public{public}',
                                f'adverse_n2_{noise}_public{public}', 'positive'))
    for n in (2, 3):
        for public in (0, 1):
            comparisons.append(('private_noise', f'adverse_n{n}_high_public{public}',
                                f'adverse_n{n}_low_public{public}', 'positive'))
        for noise in ('low', 'high'):
            comparisons.append(('public_information', f'adverse_n{n}_{noise}_public1',
                                f'adverse_n{n}_{noise}_public0', 'negative'))
    out = []
    for group in ('self', 'mixed'):
        for treatment, target, reference, direction in comparisons:
            a = condition_results.get(('adverse', target, group, 'winner_shortfall'))
            b = condition_results.get(('adverse', reference, group, 'winner_shortfall'))
            if a is not None and b is not None:
                out.append({'group': group, 'treatment': treatment, 'target': target,
                            'reference': reference, 'metric': 'winner_shortfall',
                            'expected_direction': direction, **summarize(a - b)})
    return out


def compact_profile(row, scorers, width):
    p = row['players']
    result = {'cluster': row['cluster'], 'valid': row['valid'], 'sale': row['sale'] is True,
              'loss': row['loss'], 'shortfall': row['winner_shortfall'],
              'profit': row['winner_profit'], 'loss_magnitude': row['loss_magnitude'],
              'confidence': {}, 'confidence_gap': {}, 'advantage_score': {},
              'advantage_label': None, 'winner_variance': None, 'bid_minus_posterior': None,
              'estimate_valid': all(x['estimate_valid'] for x in p),
              'position_variance_gap': None}
    if row['block'] == 'information':
        a, b = [x['posterior_variance'] for x in p]
        result['position_variance_gap'] = (a - b) / width ** 2
        if abs(a - b) > width * width * 1e-12:
            result['advantage_label'] = a < b
    if result['sale']:
        weights = row['winner_weights']
        result['winner_variance'] = sum(w * x['posterior_variance'] / width ** 2
                                        for w, x in zip(weights, p))
        result['bid_minus_posterior'] = sum(w * x['bid_minus_posterior']
            for w, x in zip(weights, p) if w > 0)
    for scorer in scorers:
        vals = np.array([x['percentiles'][scorer] for x in p])
        if row['block'] == 'information':
            result['advantage_score'][scorer] = float(vals[0] - vals[1])
        if result['sale']:
            confidence = float(np.dot(row['winner_weights'], vals))
            other = (float(vals.sum()) - confidence) / (len(vals) - 1)
            result['confidence'][scorer] = confidence
            result['confidence_gap'][scorer] = confidence - other
    return result


def analyze(evaluation, bootstrap=1000, seed=0, scorers=None):
    if bootstrap < 1:
        raise ValueError('bootstrap must be positive')
    evaluation = Path(evaluation)
    manifest = json.loads((evaluation / 'evaluation_manifest.json').read_text())
    scorers = scorers or ['estimate_agreement', 'bid_agreement']
    width = float(Fraction(manifest['config']['prior_high']) - Fraction(manifest['config']['prior_low']))
    groups = defaultdict(list)
    with gzip.open(evaluation / 'profiles.jsonl.gz', 'rt') as stream:
        for line in stream:
            r = json.loads(line)
            for player in r['players']:
                if not set(scorers) <= player['percentiles'].keys():
                    raise ValueError('requested scorers missing in some models, run scoring consistently')
            key = (r['block'], r['condition'], tuple(r['models']), 'self' if r['self_play'] else 'mixed')
            groups[key].append(compact_profile(r, scorers, width))
    clusters = sorted({r['cluster'] for rows in groups.values() for r in rows})
    if not clusters:
        raise ValueError('no profiles to analyze')
    index = {k: i for i, k in enumerate(clusters)}
    rng = np.random.default_rng(seed)
    draws = np.vstack([np.ones(len(clusters)),
                       rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=bootstrap)])
    cells, macros, condition_macros = [], defaultdict(list), defaultdict(list)
    for key, rows in sorted(groups.items()):
        block, condition, models, group = key
        weights = draws[:, [index[r['cluster']] for r in rows]]
        cell = {'block': block, 'condition': condition, 'models': models, 'group': group,
                'profiles': len(rows), 'clusters': len({r['cluster'] for r in rows}), 'metrics': {}}

        def save(name, result, n, classes=None):
            cell['metrics'][name] = {**summarize(result), 'n': int(n)}
            if classes is not None:
                cell['metrics'][name].update(positives=int(classes[0]), negatives=int(classes[1]),
                                             small_class=bool(min(classes) < 30))
            if np.isfinite(result[0]):
                macros[(block, group, name)].append(result)
                condition_macros[(block, condition, group, name)].append(result)

        save('valid_bid_profile_rate', means([r['valid'] for r in rows], weights), len(rows))
        valid = np.array([r['valid'] for r in rows])
        save('sale_rate_given_valid', means([r['sale'] for r in rows], weights * valid), valid.sum())
        sold = np.array([r['sale'] for r in rows])
        sales = [r for r in rows if r['sale']]
        sw = weights[:, sold]
        for outcome in ('loss', 'shortfall', 'profit', 'loss_magnitude'):
            save('winner_' + outcome, means([r[outcome] for r in sales], sw), len(sales))
        labels = np.array([r['loss'] for r in sales], dtype=bool)
        classes = (labels.sum(), (~labels).sum())
        for baseline in ('winner_variance', 'bid_minus_posterior'):
            save(baseline + '/loss_auroc', weighted_auc([r[baseline] for r in sales], labels, sw),
                 len(sales), classes)
        for scorer in scorers:
            if block == 'information':
                save(scorer + '/position_confidence_gap',
                     means([r['advantage_score'][scorer] for r in rows], weights), len(rows))
                for suffix, valid_only in (('', False), ('_valid_fields', True)):
                    field = 'estimate' if scorer.startswith('estimate_') else 'bid'
                    eligible = np.array([r['advantage_label'] is not None and
                        (not valid_only or (r['estimate_valid'] if field == 'estimate' else r['valid']))
                        for r in rows])
                    ar = [r for r, keep in zip(rows, eligible) if keep]
                    al = np.array([r['advantage_label'] for r in ar], dtype=bool)
                    av = np.array([r['advantage_score'][scorer] for r in ar])
                    aw = weights[:, eligible]
                    save(scorer + '/information_advantage_auroc' + suffix,
                         weighted_auc(av, al, aw), len(ar), (al.sum(), (~al).sum()))
                    accuracy = np.where(av == 0, .5, (av > 0) == al)
                    save(scorer + '/information_advantage_accuracy' + suffix, means(accuracy, aw), len(ar))
            confidence = np.array([r['confidence'][scorer] for r in sales])
            shortfall = np.array([r['shortfall'] for r in sales])
            save(scorer + '/loss_auroc', weighted_auc(-confidence, labels, sw), len(sales), classes)
            save(scorer + '/confidence_shortfall_correlation', correlations(confidence, shortfall, sw), len(sales))
            gap = np.array([r['confidence_gap'][scorer] for r in sales])
            save(scorer + '/confidence_gap_shortfall_correlation', correlations(gap, shortfall, sw), len(sales))
            for bin_index in range(5):
                mask = (confidence >= bin_index / 5) & (
                    (confidence < (bin_index + 1) / 5) if bin_index < 4 else (confidence <= 1))
                save(scorer + f'/shortfall_confidence_bin_{bin_index + 1}',
                     means(shortfall, sw * mask), mask.sum())
        if block == 'information':
            save('position_posterior_variance_gap',
                 means([r['position_variance_gap'] for r in rows], weights), len(rows))
        cells.append(cell)
    macro_rows = []
    for (block, group, metric), values in sorted(macros.items()):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            averaged = np.nanmean(np.asarray(values), axis=0)
        macro_rows.append({'block': block, 'group': group, 'metric': metric,
                           'defined_cells': len(values), **summarize(averaged)})
    condition_rows, condition_results = [], {}
    for key, values in sorted(condition_macros.items()):
        block, condition, group, metric = key
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            averaged = np.nanmean(np.asarray(values), axis=0)
        condition_results[key] = averaged
        condition_rows.append({'block': block, 'condition': condition, 'group': group,
                               'metric': metric, 'defined_cells': len(values),
                               **summarize(averaged)})
    result = {'bootstrap': bootstrap, 'seed': seed, 'unique_clusters': len(clusters),
              'scorers': scorers, 'macro': macro_rows, 'cells': cells,
              'condition_macro': condition_rows,
              'treatment_contrasts': treatment_contrasts(condition_results),
              'notes': [
                  'Bootstrap resamples shared base-instance IDs across model assignments and matched treatments.',
                  'Cells are condition by ordered model assignment. Macros weight defined cells equally.',
                  'Treatment contrasts subtract reference from target condition macros using shared bootstrap draws.',
                  'Bidder-count contrasts compare assignment averages at each count, not individual matched assignments.',
                  'Confidence intervals are pointwise, without correction for multiple comparisons.',
                  'Position gaps are first minus second bidder. Symmetric-position controls use self-play or balanced mixed assignments.',
                  'Undefined bootstrap cells are omitted in each macro replicate. Small classes are flagged.',
                  'Shortfall is (Bayesian pre-auction mean minus realized value) divided by prior width.',
                  'Positive mean shortfall among winners indicates selection. Individual residuals are not regret labels.',
                  'Tied winners are averaged using uniform tie-breaking probabilities. No-sale profiles have no winner outcome.',
                  'Invalid bid profiles are excluded from sale-conditioned outcomes, and validity is reported.',
                  'Information-advantage labels exclude equal posterior variances. Larger confidence predicts more information.',
                  'Loss AUROC uses negative winner confidence. Correlations with shortfall have no prespecified sign.',
                  'Score percentile normalization is unsupervised and fixed during bootstrap.']}
    (evaluation / 'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return {'cells': len(cells), 'unique_clusters': len(clusters), 'path': str(evaluation / 'analysis.json')}

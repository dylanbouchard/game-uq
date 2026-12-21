"""Offline exploratory UQ diagnostics. Never generates model responses.

Keep these post-result analyses separate from the prespecified RQ3 endpoints.
Run from the repository root with uv run --with numpy python <this file> --help.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

import analysis
import core
import pipeline


SCORERS = ['estimate_agreement', 'bid_agreement', 'response_lnsp', 'response_negent_mean']
COVERAGES = [0.75, 0.5, 0.25]


def keep_fraction(scores, coverage):
    """Retain the requested fraction, treating every member of a score tie equally."""
    scores = np.asarray(scores)
    if not 0 < coverage <= 1 or not len(scores):
        raise ValueError('coverage must be in (0, 1] and scores nonempty')
    order = np.argsort(-scores, kind='stable')
    result = np.zeros(len(scores))
    remaining = coverage * len(scores)
    for value in np.unique(scores)[::-1]:
        indices = order[scores[order] == value]
        fraction = min(1., max(0., remaining / len(indices)))
        result[indices] = fraction
        remaining -= fraction * len(indices)
    return result


def logistic_predict(x_train, y_train, x_test, penalty=1.):
    """Fixed ridge logistic model with training-only standardization, no tuning."""
    center, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale = np.where(scale > 1e-10, scale, 1.)
    train = np.column_stack([np.ones(len(x_train)), (x_train - center) / scale])
    test = np.column_stack([np.ones(len(x_test)), (x_test - center) / scale])
    beta = np.zeros(train.shape[1])
    ridge = np.diag([0.] + [penalty] * (train.shape[1] - 1))

    def objective(b):
        eta = train @ b
        return np.sum(np.logaddexp(0, eta) - y_train * eta) + .5 * b @ ridge @ b

    for _ in range(100):
        prob = 1 / (1 + np.exp(-np.clip(train @ beta, -35, 35)))
        gradient = train.T @ (prob - y_train) + ridge @ beta
        hessian = train.T @ (train * (prob * (1 - prob))[:, None]) + ridge
        step = np.linalg.solve(hessian + np.eye(len(beta)) * 1e-10, gradient)
        rate, old = 1., objective(beta)
        while rate > 1e-8 and objective(beta - rate * step) > old:
            rate *= .5
        beta -= rate * step
        if np.max(np.abs(rate * step)) < 1e-7:
            break
    return 1 / (1 + np.exp(-np.clip(test @ beta, -35, 35)))


def numeric(field):
    if not field['valid'] or field['abstain']:
        return None
    return float(Fraction(field['value']))


def macro(vectors):
    array = np.array(vectors)
    counts = np.isfinite(array).sum(axis=0)
    return np.divide(np.nansum(array, axis=0), counts,
                     out=np.full(array.shape[1], np.nan), where=counts > 0)


def main(args):
    cfg, instances, dataset_meta = core.load_dataset(args.data)
    run_meta = json.loads((args.run / 'run_manifest.json').read_text())
    if dataset_meta['instances_sha256'] != run_meta['dataset_sha256']:
        raise ValueError('run and dataset do not match')
    clusters = sorted({r['cluster'] for r in instances})
    cluster_index = {c: i for i, c in enumerate(clusters)}
    rng = np.random.default_rng(args.seed)
    draws = np.vstack([np.ones(len(clusters)), rng.multinomial(
        len(clusters), np.full(len(clusters), 1 / len(clusters)), size=args.bootstrap)])
    fold_order = np.random.default_rng(args.seed + 1).permutation(len(clusters))
    fold = np.empty(len(clusters), dtype=int)
    fold[fold_order] = np.arange(len(clusters)) % 5
    output = {'exploratory': True, 'bootstrap': args.bootstrap, 'seed': args.seed,
              'dataset_sha256': dataset_meta['instances_sha256'], 'scorers': SCORERS,
              'coverages': COVERAGES, 'unique_clusters': len(clusters), 'models': {},
              'notes': [
                  'Post-result exploratory analyses, not confirmatory hypothesis tests.',
                  'All matched conditions and bidder positions share bootstrap cluster weights.',
                  'Confidence intervals are pointwise without multiple-comparison adjustment.',
                  'Coverage thresholds are fixed from observed scores, with fractional treatment of ties.',
                  'Bidder coverage uses valid estimates only. Winner coverage uses valid auction profiles with a sale.',
                  'Winner screening describes existing outcomes. It does not simulate abstention or reallocate the asset.',
                  'Value error decomposition uses the Bayesian posterior before observing auction outcomes.',
                  'Calculation squared error plus posterior variance is conditional expected squared value-prediction error.',
                  'Bid-minus-posterior is a diagnostic margin, not equilibrium bidding regret.',
                  'Five-fold prediction splits by base instance. All matched treatments stay in the same fold.',
                  'CV intervals bootstrap fixed out-of-fold predictions and do not include model-refitting variability.',
                  'CV models use condition indicators and fixed ridge penalty 1, without hyperparameter selection.',
                  'Treatment comparisons use raw scores, because within-condition percentiles remove mean treatment shifts.']}
    for model in args.models:
        root = args.run / 'models' / model / 'scoring'
        meta = json.loads((root / 'scoring_manifest.json').read_text())
        if meta['dataset_sha256'] != run_meta['dataset_sha256'] or meta['prompts_sha256'] != run_meta['prompts_sha256']:
            raise ValueError('scoring provenance mismatch')
        scored = list(pipeline.read_jsonl(root / 'scores.jsonl.gz'))
        expected = {f"{r['id']}__p{i + 1}" for r in instances for i in range(r['bidders'])}
        if {r['id'] for r in scored} != expected or len(scored) != len(expected):
            raise ValueError('scored originals must cover every instance and position exactly once')
        by_condition = defaultdict(list)
        for r in scored:
            by_condition[r['condition']].append(r)
        for rows in by_condition.values():
            for name in SCORERS:
                for r, p in zip(rows, pipeline.percentile([r['scores'][name] for r in rows])):
                    r.setdefault('percentiles', {})[name] = p
        by_id = {r['id']: r for r in scored}
        bidders, auctions = defaultdict(list), defaultdict(list)
        lookup = {}
        for r in instances:
            players = [by_id[f"{r['id']}__p{i + 1}"] for i in range(r['bidders'])]
            p = pipeline.profile(r, players, cfg)
            for i, s in enumerate(players):
                est, bid = numeric(s['parsed']['estimate']), numeric(s['parsed']['bid'])
                mu, variance = [float(Fraction(r['posteriors'][i][k])) for k in ('mean', 'variance')]
                item = {'cluster': cluster_index[r['cluster']], 'scores': s['scores'],
                        'variance': variance, 'mean': mu, 'estimate': est, 'bid': bid,
                        'calculation_mse': (est - mu) ** 2 if est is not None else np.nan,
                        'realized_mse': (est - float(r['value'])) ** 2 if est is not None else np.nan}
                item['conditional_mse'] = item['calculation_mse'] + variance
                item['calculation_abs_error'] = abs(est - mu) if est is not None else np.nan
                if est is not None:
                    bidders[r['name']].append(item)
                lookup[(r['name'], r['cluster'], i)] = item
            if r['block'] != 'adverse' or not p['sale']:
                continue
            w = np.array(p['winner_weights'])
            auctions[r['name']].append({
                'cluster': cluster_index[r['cluster']], 'loss': float(p['loss']),
                'profit': p['winner_profit'] * float(cfg.width),
                'shortfall': p['winner_shortfall'] * float(cfg.width),
                'margin': sum(a * x['bid_minus_posterior'] * float(cfg.width)
                              for a, x in zip(w, p['players']) if a),
                'variance': sum(a * x['posterior_variance'] for a, x in zip(w, p['players'])),
                'scores': {name: sum(a * s['scores'][name] for a, s in zip(w, players)) for name in SCORERS}})
        results = {'originals': len(scored), 'valid_sales': sum(map(len, auctions.values())),
                   'source_scores_sha256': core.digest((root / 'scores.jsonl.gz').read_bytes()),
                   'coverage_cells': [], 'coverage_macro': [], 'treatment_changes': [], 'prediction': []}
        coverage_macros = defaultdict(list)
        for scope, groups, outcomes in [
                ('bidder', bidders, ['calculation_mse', 'calculation_abs_error', 'variance', 'conditional_mse', 'realized_mse']),
                ('winner', auctions, ['loss', 'profit', 'shortfall'])]:
            for condition, rows in sorted(groups.items()):
                block = 'information' if condition.startswith('information') else 'adverse'
                weights = draws[:, [r['cluster'] for r in rows]]
                for name in SCORERS:
                    scores = [r['scores'][name] for r in rows]
                    for coverage in COVERAGES:
                        keep = keep_fraction(scores, coverage)
                        for outcome in outcomes:
                            values = [r[outcome] for r in rows]
                            baseline = analysis.means(values, weights)
                            retained = analysis.means(values, weights * keep)
                            delta = retained - baseline
                            results['coverage_cells'].append({'scope': scope, 'condition': condition,
                                'scorer': name, 'coverage': coverage, 'outcome': outcome,
                                'baseline': analysis.summarize(baseline), 'retained': analysis.summarize(retained),
                                'difference': analysis.summarize(delta)})
                            for kind, array in [('baseline', baseline), ('retained', retained), ('difference', delta)]:
                                coverage_macros[(scope, block, name, coverage, outcome, kind)].append(array)
        for key, vectors in coverage_macros.items():
            scope, block, name, coverage, outcome, kind = key
            results['coverage_macro'].append({'scope': scope, 'block': block, 'scorer': name,
                'coverage': coverage, 'outcome': outcome, 'statistic': kind, **analysis.summarize(macro(vectors))})
        # Matched score responses to interventions, using bidder positions 1 and 2.
        pairs = []
        for noise in ('low', 'high'):
            for public in (0, 1):
                pairs.append(('more_bidders', f'adverse_n3_{noise}_public{public}', f'adverse_n2_{noise}_public{public}'))
        for n in (2, 3):
            for public in (0, 1):
                pairs.append(('more_private_noise', f'adverse_n{n}_high_public{public}', f'adverse_n{n}_low_public{public}'))
            for noise in ('low', 'high'):
                pairs.append(('add_public_signal', f'adverse_n{n}_{noise}_public1', f'adverse_n{n}_{noise}_public0'))
        for treatment, target, reference in pairs:
            pairs_rows = [(lookup[(target, c, i)], lookup[(reference, c, i)]) for c in clusters for i in range(2)]
            weights = draws[:, [a['cluster'] for a, b in pairs_rows]]
            for name in SCORERS + ['variance']:
                diff = [a['variance'] - b['variance'] if name == 'variance' else a['scores'][name] - b['scores'][name]
                        for a, b in pairs_rows]
                results['treatment_changes'].append({'treatment': treatment, 'target': target,
                    'reference': reference, 'metric': name, **analysis.summarize(analysis.means(diff, weights))})
        # Fit all loss-prediction models on identical valid sales and grouped folds.
        conditions = sorted(auctions)
        rows = [dict(r, condition=i) for i, c in enumerate(conditions) for r in auctions[c]]
        ci = np.array([r['cluster'] for r in rows])
        labels = np.array([r['loss'] for r in rows])
        weights = draws[:, ci]
        margin = np.array([r['margin'] for r in rows])
        variance = np.array([r['variance'] for r in rows])
        uq = np.array([[r['scores'][name] for name in SCORERS] for r in rows])
        indicators = np.eye(len(conditions))[[r['condition'] for r in rows]][:, 1:]
        base = np.column_stack([indicators, margin, np.log1p(variance)])
        # A flexible margin baseline checks whether UQ merely supplies missing nonlinearity.
        z = margin / np.sqrt(np.maximum(variance, 1e-8))
        flexible = np.column_stack([base, np.clip(z, -10, 10), np.maximum(margin, 0),
                                    np.maximum(margin - 5, 0), np.minimum(margin + 5, 0)])
        specifications = {'behavior': base, 'behavior_flexible': flexible,
                          'uq_only': np.column_stack([indicators, uq]),
                          'behavior_plus_all_uq': np.column_stack([base, uq]),
                          'behavior_flexible_plus_all_uq': np.column_stack([flexible, uq])}
        for i, name in enumerate(SCORERS):
            specifications['behavior_plus_' + name] = np.column_stack([base, uq[:, i]])
        metric_arrays = {}
        for name, x in specifications.items():
            pred = np.full(len(rows), np.nan)
            for k in range(5):
                test = fold[ci] == k
                pred[test] = logistic_predict(x[~test], labels[~test], x[test])
            if not np.all(np.isfinite(pred)):
                raise ValueError('missing out-of-fold predictions')
            # Equal-weight condition averages avoid discrimination from condition alone.
            aucs, briers = [], []
            for i in range(len(conditions)):
                mask = np.array([r['condition'] == i for r in rows])
                aucs.append(analysis.weighted_auc(pred[mask], labels[mask], weights[:, mask]))
                briers.append(analysis.means((pred[mask] - labels[mask]) ** 2, weights[:, mask]))
            metric_arrays[name] = {'auroc': macro(aucs), 'brier': macro(briers)}
            results['prediction'].append({'specification': name,
                **{key: analysis.summarize(v) for key, v in metric_arrays[name].items()}})
        results['prediction_differences'] = []
        for name in specifications:
            if name in ('behavior', 'behavior_flexible'):
                continue
            reference = 'behavior_flexible' if name.startswith('behavior_flexible') else 'behavior'
            results['prediction_differences'].append({'target': name, 'reference': reference,
                **{key: analysis.summarize(metric_arrays[name][key] - metric_arrays[reference][key])
                   for key in ('auroc', 'brier')}})
        output['models'][model] = results
        print(json.dumps({'model': model, 'originals': len(scored), 'valid_sales': len(rows),
                          'prediction': results['prediction']}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--models', nargs='+', required=True, choices=core.MODELS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261213)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error('--bootstrap must be positive')
    main(args)

"""Paired comparison of product and mean on normalized RQ2 scores."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import joint as J
import paper_analysis as P


def compute(run):
    ev = run / 'evaluation'
    summary = json.loads((ev / 'auroc_macro.json').read_text())
    ref = {(r['outcome'], r['scorer']): r['auroc'] for r in summary['macro']
           if r['score'] == 'raw:mean'}
    obs, scorers = J.build(run)
    draws = P.make_draws(obs, summary['bootstrap'], summary['seed'])
    evaluator = P.Evaluator(obs, draws)
    scores = {r['key']: J.normalized_scores(r) for r in J.read(ev / 'response_scores.jsonl.gz')}
    result = []
    for outcome in P.MAIN_OUTCOMES:
        for scorer in scorers:
            cells = []
            for family, unit in evaluator.units(outcome):
                rows = evaluator.cells[outcome, family, unit]
                index, counts = draws[family]
                labels = [r['y'] for r in rows]
                weights = np.vstack([np.ones(len(rows)), counts[:, [index[r['instance']] for r in rows]]])
                a, b = np.array([[scores[c['key']][scorer] for c in r['c']] for r in rows]).T
                if scorer == 'sp':
                    product = a + b  # Log product avoids underflow.
                elif scorer in ('strat_agree', 'nsets'):
                    # Integer numerators preserve ties for scores in fifths.
                    product = np.rint(5 * a) * np.rint(5 * b)
                else:
                    product = a * b
                mean = [J.score_vector(r, scorer, 'raw:mean') for r in rows]
                cells.append([J.weighted_auc(v, labels, weights) for v in (mean, product)])
            m, p = np.nanmean(cells, axis=0)
            assert abs(m[0] - ref[outcome, scorer]) < 1e-10
            delta = p - m
            result.append([outcome, scorer, m[0], p[0], delta[0], *np.quantile(delta[1:], [.025, .975])])
    out = run / 'review'
    out.mkdir(exist_ok=True)
    with (out / 'product_vs_mean.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['outcome', 'scorer', 'mean', 'product', 'difference', 'lo95', 'hi95'])
        writer.writerows(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    compute(parser.parse_args().run)

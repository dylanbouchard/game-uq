#!/usr/bin/env python3
"""AUROC (with stratified-bootstrap 95% intervals) of precomputed confidence scores against grades.

  python3 scripts/auroc_from_scores.py SCORES.jsonl.gz --grades GRADES.jsonl [--grades ...] \
      --scores nsets se_discrete ... --output DIR

SCORES rows carry `id`, `game` and one field per score (higher = more confident); grades rows
carry `id` and `best_response`. Every scored id must have a grade.
"""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import random

_spec = importlib.util.spec_from_file_location('wb', Path(__file__).with_name('whitebox_auroc.py'))
wb = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(wb)


def main(args):
    labels = {}
    for path in args.grades:
        with open(path) as f:
            for line in f:
                g = json.loads(line)
                labels[g['id']] = g['best_response']
    with gzip.open(args.scores_file, 'rt') as f:
        rows = [json.loads(line) for line in f]
    missing = [r['id'] for r in rows if r['id'] not in labels]
    assert not missing, f'{len(missing)} scored ids without grades, e.g. {missing[:3]}'
    rng = random.Random(args.seed)
    summary = {}
    for game in sorted({r['game'] for r in rows}):
        subset = [r for r in rows if r['game'] == game]
        n_pos = sum(labels[r['id']] for r in subset)
        entry = {'n': len(subset), 'best_responses': n_pos, 'accuracy': n_pos / len(subset), 'auroc': {}}
        for s in args.scores:
            pos = [r[s] for r in subset if labels[r['id']]]
            neg = [r[s] for r in subset if not labels[r['id']]]
            a = wb.auroc(pos, neg)
            lo, hi = wb.bootstrap(pos, neg, args.bootstrap, rng) if a is not None else (None, None)
            entry['auroc'][s] = {'auroc': a, 'ci95': [lo, hi]}
        summary[game] = entry
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'auroc.json').write_text(json.dumps(
        {'scores_file': str(args.scores_file), 'grades': list(map(str, args.grades)),
         'bootstrap_reps': args.bootstrap, 'seed': args.seed, 'games': summary}, indent=2) + '\n')
    lines = ['| Game | n | Accuracy | ' + ' | '.join(args.scores) + ' |',
             '|---|---:|---:|' + '---:|' * len(args.scores)]
    for game, e in summary.items():
        cells = [f"{e['auroc'][s]['auroc']:.3f} [{e['auroc'][s]['ci95'][0]:.2f}, {e['auroc'][s]['ci95'][1]:.2f}]"
                 if e['auroc'][s]['auroc'] is not None else 'n/a' for s in args.scores]
        lines.append(f"| {game} | {e['n']} | {e['accuracy']:.3f} | " + ' | '.join(cells) + ' |')
    (args.output / 'auroc.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('scores_file', type=Path)
    p.add_argument('--grades', type=Path, action='append', required=True)
    p.add_argument('--scores', nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())

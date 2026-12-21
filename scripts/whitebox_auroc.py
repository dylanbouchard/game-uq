#!/usr/bin/env python3
"""White-box (token-logprob) confidence scores for saved responses, and AUROC against grades.

Each --source is RESPONSES.jsonl.gz GRADES.jsonl GAME[,GAME...]. Only sample 0 is scored.
The scorers follow the single-generation definitions in watermark-uq-source/scripts/score_uq.py
(view p, no watermark), over every generated token:

  sp            sequence probability: sum of chosen-token logprobs
  lnsp          length-normalised sequence probability: mean chosen-token logprob
  mtp           minimum token probability: min chosen-token logprob
  margin        mean over tokens of top-1 minus top-2 candidate probability
  negent_mean   mean top-k token negentropy (candidate probabilities renormalised over the top k)
  negent_min    min top-k token negentropy

Chosen logprobs are floored at -1e4, as in the reference. The reference uses the 50 stored
candidates; here k = 10, the number stored for every response (rows that stored 50 are truncated
to their 10 most likely candidates). All scores are confidences (higher = more likely correct).
AUROC treats a best response as the positive class; 95% intervals come from a stratified bootstrap.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import random

TOP_K = 10
SCORES = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min']


def single_scores(row):
    steps = row['response']['choices'][0]['logprobs']['content']
    chosen = [max(t['logprob'], -1e4) for t in steps]
    margins, negents = [], []
    for t in steps:
        pr = sorted((math.exp(a['logprob']) for a in t['top_logprobs']), reverse=True)[:TOP_K]
        margins.append(pr[0] - (pr[1] if len(pr) > 1 else 0.0))
        total = sum(pr)
        negents.append(sum(p / total * math.log(p / total) for p in pr if p > 0))
    return {'sp': sum(chosen), 'lnsp': sum(chosen) / len(chosen), 'mtp': min(chosen),
            'margin': sum(margins) / len(margins), 'negent_mean': sum(negents) / len(negents),
            'negent_min': min(negents), 'n_tokens': len(steps)}


def auroc(pos, neg):
    """Mann-Whitney AUROC with ties counted as one half."""
    if not pos or not neg:
        return None
    ranked = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(lbl for _, lbl in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def bootstrap(pos, neg, reps, rng):
    vals = sorted(auroc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg))) for _ in range(reps))
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def main(args):
    rows = []
    for responses, grades, games in args.source:
        games = set(games.split(','))
        labels = {}
        with open(grades) as f:
            for line in f:
                g = json.loads(line)
                if g['game'] in games:
                    labels[g['id']] = g['best_response']
        seen = set()
        with gzip.open(responses, 'rt') as f:
            for line in f:
                r = json.loads(line)
                if r['game'] not in games or r.get('sample', 0) != 0:
                    continue
                assert r['id'] in labels and r['id'] not in seen, r['id']
                seen.add(r['id'])
                rows.append({'id': r['id'], 'game': r['game'], 'best_response': labels[r['id']],
                             **single_scores(r)})
        assert seen == set(labels), f'grades and responses differ for {games}'
    rng = random.Random(args.seed)
    summary = {}
    for game in sorted({r['game'] for r in rows}):
        subset = [r for r in rows if r['game'] == game]
        n_pos = sum(r['best_response'] for r in subset)
        entry = {'n': len(subset), 'best_responses': n_pos, 'accuracy': n_pos / len(subset), 'auroc': {}}
        for s in SCORES:
            pos = [r[s] for r in subset if r['best_response']]
            neg = [r[s] for r in subset if not r['best_response']]
            a = auroc(pos, neg)
            lo, hi = bootstrap(pos, neg, args.bootstrap, rng) if a is not None else (None, None)
            entry['auroc'][s] = {'auroc': a, 'ci95': [lo, hi]}
        summary[game] = entry
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / 'whitebox_scores.jsonl.gz', 'wt') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    (out / 'whitebox_auroc.json').write_text(json.dumps(
        {'description': __doc__, 'top_k': TOP_K, 'bootstrap_reps': args.bootstrap, 'seed': args.seed,
         'sources': [list(map(str, s)) for s in args.source], 'games': summary}, indent=2) + '\n')
    lines = ['| Game | n | Accuracy | ' + ' | '.join(SCORES) + ' |', '|---|---:|---:|' + '---:|' * len(SCORES)]
    for game, e in summary.items():
        cells = [f"{e['auroc'][s]['auroc']:.3f} [{e['auroc'][s]['ci95'][0]:.2f}, {e['auroc'][s]['ci95'][1]:.2f}]"
                 if e['auroc'][s]['auroc'] is not None else 'n/a' for s in SCORES]
        lines.append(f"| {game} | {e['n']} | {e['accuracy']:.3f} | " + ' | '.join(cells) + ' |')
    (out / 'whitebox_auroc.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', nargs=3, action='append', required=True,
                   metavar=('RESPONSES', 'GRADES', 'GAMES'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    main(p.parse_args())

#!/usr/bin/env python3
"""NLI-based sampling confidence scores: the original response (sample 0) against its extra samples.

Ported from watermark-uq-source/scripts/score_uq.py (variant "fixed", view p), applied to the
final ANSWER line of each response (the last explicitly tagged line, with Markdown/LaTeX
presentation wrappers removed, as in grade_originals.answer_line); a response without one has
an empty answer. Definitions, over the original plus its samples (m texts):

  nsets         minus the number of semantic sets (greedy bidirectional-entailment clustering)
  se_discrete   minus discrete semantic entropy over those sets
  se_p          minus white-box semantic entropy: set mass from length-normalised sequence
                probabilities exp(sum logprob / n) of the whole generated responses
  noncontra     mean over samples of bidirectional 1 - P(contradiction), original vs sample
  entail        mean over samples of bidirectional P(entailment), original vs sample
  deg, eigv, ecc  LM-Polygraph Deg, EigV, Ecc on the symmetric entailment matrix of the m texts

NLI is microsoft/deberta-large-mnli (max length 256). Texts equal after the reference's
normalisation skip NLI and count as entailing each other (0, 0, 1). All scores are confidences.

Two steps, so the NLI step needs only compact records rather than the multi-GB responses:

  python3 scripts/nli_scores.py records --responses FILE GAME[,GAME] SAMPLES [--responses ...] \
      --output RECORDS.jsonl.gz      # SAMPLES like 0 or 1-5 or 0-5
  python3 scripts/nli_scores.py score RECORDS.jsonl.gz --output DIR

Records carry id, game, sample, the answer line, the floored logprob sum and the token count.
"""
import argparse
import collections
import gzip
import importlib.util
import json
import math
from pathlib import Path
import pickle
import re
import string

try:
    import numpy as np
except ImportError:  # the records step runs without numpy
    np = None


_spec = importlib.util.spec_from_file_location('grader', Path(__file__).with_name('grade_originals.py'))
grader = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(grader)

SCORES = ['nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc']


def norm(text):
    text = text.lower().strip().translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def same(a, b):
    return a == b or norm(a) == norm(b)


def record(row):
    choice = row['response']['choices'][0]
    lps = [t['logprob'] for t in choice['logprobs']['content']]
    answer = grader.answer_line(choice['message'].get('content') or '') or ''
    return answer.strip(), float(sum(max(lp, -1e4) for lp in lps)), len(lps)


def run_nli(pairs, cache_path, batch=128):
    cache = pickle.load(open(cache_path, 'rb')) if cache_path.exists() else {}
    todo = sorted({p for p in pairs if p not in cache and not same(*p)}, key=lambda p: len(p[0]) + len(p[1]))
    if todo:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = 'microsoft/deberta-large-mnli'
        tok = AutoTokenizer.from_pretrained(name)
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = AutoModelForSequenceClassification.from_pretrained(name).to(dev).eval()
        print(f'NLI: {len(todo)} new pairs on {dev}', flush=True)
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            enc = tok([a for a, _ in chunk], [b for _, b in chunk], return_tensors='pt', padding=True,
                      truncation=True, max_length=256).to(dev)
            with torch.no_grad():
                probs = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            for p, pr in zip(chunk, probs):
                cache[p] = pr
            if (i // batch) % 200 == 0:
                print(f'  {i}/{len(todo)}', flush=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pickle.dump(cache, open(cache_path, 'wb'))

    def get(a, b):
        return np.array([0.0, 0.0, 1.0]) if same(a, b) else cache[(a, b)]
    return get


def clusters(texts, nli):
    labels, reps = [], []
    for t in texts:
        for c, r in enumerate(reps):
            if nli(t, r).argmax() == 2 and nli(r, t).argmax() == 2:
                labels.append(c)
                break
        else:
            reps.append(t)
            labels.append(len(reps) - 1)
    return labels


def entropy(w):
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    w = w[w > 0]
    return float(-(w * np.log(w)).sum())


def graph_scores(W):
    m = len(W)
    D = W.sum(1)
    deg = D.mean() / m
    Dm = np.diag(1.0 / np.sqrt(np.maximum(D, 1e-12)))
    L = np.eye(m) - Dm @ W @ Dm
    vals, vecs = np.linalg.eigh(L)
    eigv = -float(np.maximum(0.0, 1.0 - vals).sum())
    k = max(1, int((vals < 0.9).sum()))
    V = vecs[:, :k]
    ecc = -float(np.linalg.norm(V - V.mean(0), axis=1).mean())
    return deg, eigv, ecc


def make_records(args):
    seen = set()
    with gzip.open(args.output, 'wt') as out:
        for path, games, span in args.responses:
            games = set(games.split(','))
            lo, _, hi = span.partition('-')
            wanted = set(range(int(lo), int(hi or lo) + 1))
            with gzip.open(path, 'rt') as f:
                for line in f:
                    r = json.loads(line)
                    key = (r['id'], r.get('sample', 0))
                    if r['game'] not in games or key[1] not in wanted:
                        continue
                    assert key not in seen, key
                    seen.add(key)
                    answer, lp_sum, n = record(r)
                    out.write(json.dumps({'id': key[0], 'game': r['game'], 'sample': key[1], 'answer': answer,
                                          'lp_sum': lp_sum, 'n_tokens': n}) + '\n')
    print(f'{len(seen)} records', flush=True)


def main(args):
    orig, samples = {}, collections.defaultdict(dict)
    with gzip.open(args.records, 'rt') as f:
        for line in f:
            r = json.loads(line)
            rec = (r['answer'], r['lp_sum'], r['n_tokens'])
            if r['sample'] == 0:
                assert r['id'] not in orig
                orig[r['id']] = (r['game'], rec)
            else:
                samples[r['id']][r['sample']] = rec
    expected = set(range(1, args.n_samples + 1))
    missing = [i for i in (sorted(orig)[:args.limit] if args.limit else orig) if set(samples[i]) != expected]
    assert not missing, f'{len(missing)} originals lack samples {sorted(expected)}, e.g. {missing[:3]}'
    if args.limit:
        orig = dict(sorted(orig.items())[:args.limit])
    groups = {i: [rec] + [samples[i][s] for s in sorted(expected)] for i, (_, rec) in orig.items()}
    pairs = {(a[0], b[0]) for g in groups.values() for a in g for b in g if not same(a[0], b[0])}
    nli = run_nli(pairs, args.output / 'cache' / 'nli.pkl')
    out = args.output
    with gzip.open(out / 'nli_scores.jsonl.gz', 'wt') as f:
        for i, g in sorted(groups.items()):
            texts = [t for t, _, _ in g]
            o, st = texts[0], texts[1:]
            lab = clusters(texts, nli)
            w = np.array([math.exp(s / max(n, 1)) for _, s, n in g])
            W = np.array([[1.0 if a == b else (nli(x, y)[2] + nli(y, x)[2]) / 2
                           for b, y in enumerate(texts)] for a, x in enumerate(texts)])
            deg, eigv, ecc = graph_scores(W)
            row = {'id': i, 'game': orig[i][0], 'answers': texts,
                   'nsets': -len(set(lab)), 'se_discrete': -entropy(np.bincount(lab)),
                   'se_p': -entropy(np.bincount(lab, weights=w)),
                   'noncontra': float(np.mean([1 - (nli(o, t)[0] + nli(t, o)[0]) / 2 for t in st])),
                   'entail': float(np.mean([(nli(o, t)[2] + nli(t, o)[2]) / 2 for t in st])),
                   'deg': float(deg), 'eigv': eigv, 'ecc': ecc}
            f.write(json.dumps(row) + '\n')
    print(f'Scored {len(groups)} originals against {args.n_samples} samples each', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('records')
    r.add_argument('--responses', nargs=3, action='append', required=True, metavar=('RESPONSES', 'GAMES', 'SAMPLES'))
    r.add_argument('--output', type=Path, required=True)
    s = sub.add_parser('score')
    s.add_argument('records', type=Path)
    s.add_argument('--n-samples', type=int, default=5)
    s.add_argument('--output', type=Path, required=True)
    s.add_argument('--limit', type=int, help='score only the first N originals (testing)')
    args = p.parse_args()
    if args.cmd == 'records':
        make_records(args)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        main(args)

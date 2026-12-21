#!/usr/bin/env python3
"""RQ1 sensitivity: token-probability scorers over the final answer value instead of the full response.

  uv run --with numpy python scripts/rq1_answer_tokens.py [--extract] [--bootstrap 1000] [--seed 0]

--extract reads the original responses listed in each model's whitebox_auroc.json (`sources`) and
caches per-token summaries (token, chosen logprob floored at -1e4, top-1 minus top-2 probability,
top-10 negentropy) for sample 0 in results/individual_optimality/answer_tokens_v1/tokens/.

Answer span: in the concatenated generated-token text, the last ANSWER/ANWER tag followed by a
colon. The value runs from the first character after the colon (skipping spaces, a closing brace and
asterisks) to the end of that line or the first special token, dropping trailing whitespace, $, \\,
*, periods and unbalanced closing brackets. Tokens overlapping the value are scored with the six
white-box scorers of scripts/whitebox_auroc.py. The span must parse (RQ1 grader) to the action the
grader reads from the full response. An original without a valid answer receives the lowest
confidence on every answer-token scorer, as it receives zero strategy self-consistency.

Statistics follow scripts/rq1_paper_eval.py (same AUROC, same seeded cluster bootstrap draws).
Writes answer_tokens_v1/answer_tokens.json and ../latex/tables/rq1_answer_tokens.tex.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import re

import numpy as np

import rq1_paper_eval as q

OUT = q.RQ1 / 'answer_tokens_v1'
CACHE = OUT / 'tokens'
WB = q.WB
TAG = re.compile(r'(?i)(?:ANSWER|ANWER)[ \t*`]*[:：]')
SPECIAL = re.compile(r'^(?:<\|[^<>]*\|>|<SPECIAL_\d+>|<turn\|>|<end_of_turn>|</s>|<eos>)$')
PAIRS = {'}': '{', ')': '(', ']': '['}
LOW = -1e9
GAMES = {g for g, _ in q.GAMES}


def extract_job(arg):
    model, i, (resp, _grades, games) = arg
    games = set(games.split(',')) & GAMES
    n = 0
    with gzip.open(q.ROOT / resp, 'rt') as f, gzip.open(CACHE / f'{model}__{i}.jsonl.gz', 'wt', compresslevel=1) as h:
        for line in f:
            r = json.loads(line)
            if r['game'] not in games or r.get('sample', 0) != 0:
                continue
            ch = r['response']['choices'][0]
            toks = []
            for t in ch['logprobs']['content']:
                pr = sorted((math.exp(a['logprob']) for a in t['top_logprobs']), reverse=True)[:10]
                tot = sum(pr)
                neg = sum(p / tot * math.log(p / tot) for p in pr if p > 0)
                toks.append([t['token'], max(t['logprob'], -1e4), pr[0] - (pr[1] if len(pr) > 1 else 0.0), neg])
            h.write(json.dumps({'id': r['id'], 'game': r['game'], 'model': model,
                                'content': ch['message'].get('content'), 'tokens': toks}) + '\n')
            n += 1
    return model, i, n


def extract():
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m, _ in q.MODELS:
        src = json.loads((q.RQ1 / 'auroc_v1' / m / 'whitebox' / 'whitebox_auroc.json').read_text())['sources']
        jobs += [(m, i, s) for i, s in enumerate(src)]
    with ProcessPoolExecutor(len(jobs)) as pool:
        for res in pool.map(extract_job, jobs):
            print(*res, flush=True)


def agg(ts):
    lp = [t[1] for t in ts]; mg = [t[2] for t in ts]; ng = [t[3] for t in ts]
    return {'sp': sum(lp), 'lnsp': sum(lp) / len(lp), 'mtp': min(lp), 'margin': sum(mg) / len(mg),
            'negent_mean': sum(ng) / len(ng), 'negent_min': min(ng)}


def span(tokens):
    text = ''.join(t[0] for t in tokens)
    offs = [0]
    for t in tokens:
        offs.append(offs[-1] + len(t[0]))
    ms = list(TAG.finditer(text))
    if not ms:
        return None, None
    s = ms[-1].end()
    nl = text.find('\n', s)
    e = len(text) if nl < 0 else nl
    for k in range(max(bisect_right(offs, s) - 1, 0), len(tokens)):
        if offs[k] >= e:
            break
        if offs[k] >= s and SPECIAL.match(tokens[k][0]):
            e = offs[k]
            break
    while s < e and text[s] in ' \t}*':
        s += 1
    while e > s:
        c = text[e - 1]
        if c in ' \t$\\*.\r' or (c in PAIRS and text[s:e].count(c) > text[s:e].count(PAIRS[c])):
            e -= 1
        else:
            break
    if e <= s:
        return None, None
    return tokens[bisect_right(offs, s) - 1:bisect_left(offs, e)], text[s:e]


def load():
    wb = {}
    for m, _ in q.MODELS:
        with gzip.open(q.RQ1 / 'auroc_v1' / m / 'whitebox' / 'whitebox_scores.jsonl.gz', 'rt') as f:
            for line in f:
                r = json.loads(line)
                wb[(m, r['id'])] = r
    rows, stats = defaultdict(dict), Counter()
    for path in sorted(CACHE.glob('*.jsonl.gz')):
        for line in gzip.open(path, 'rt'):
            r = json.loads(line)
            m, g, k = r['model'], r['game'], r['id']
            full = wb.pop((m, k))
            assert abs(sum(t[1] for t in r['tokens']) - full['sp']) < 1e-6 * max(1, abs(full['sp']))
            action = q.grader.parse_answer(r['content'] or '', g)[1]
            ts, val = span(r['tokens'])
            ok = bool(ts) and action is not None and q.grader.parse_answer('ANSWER: ' + val, g)[1] == action
            stats['valid'] += action is not None
            stats['span_matches_grader'] += ok
            stats['answer_tokens'] += len(ts) if ok else 0
            a = agg(ts) if ok else {s: LOW for s in WB}
            rows[(m, g)][k] = {'y': bool(full['best_response']), 'ok': ok, **{s: full[s] for s in WB},
                               **{'ans_' + s: v for s, v in a.items()}}
    assert not wb, 'missing cached responses'
    return rows, stats


def evaluate(rows, scorers, keep_fn, bootstrap, seed):
    rng = np.random.default_rng(seed)
    cells, boots = [], {}
    for g, _ in q.GAMES:
        ids = sorted(rows[(q.MODELS[0][0], g)])
        counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=bootstrap)
        for m, _ in q.MODELS:
            recs = [rows[(m, g)][i] for i in ids]
            keep = np.array([keep_fn(r) for r in recs])
            y = np.array([r['y'] for r in recs])[keep]
            c = {'model': m, 'game': g, 'auroc': {}}
            for s in scorers:
                sv = np.array([r[s] for r in recs], dtype=float)[keep]
                pt = q.weighted_auc(sv, y, np.ones((1, len(sv))))[0]
                boots[(m, g, s)] = q.weighted_auc(sv, y, counts[:, keep])
                c['auroc'][s] = None if np.isnan(pt) else float(pt)
            cells.append(c)

    def macro(sel, s):
        sel = [c for c in sel if c['auroc'][s] is not None]
        mat = np.vstack([boots[(c['model'], c['game'], s)] for c in sel])
        return {'auroc': float(np.mean([c['auroc'][s] for c in sel])), 'ci95': q.interval(np.nanmean(mat, axis=0))}

    def diff(a, b):
        sel = [c for c in cells if c['auroc'][a] is not None and c['auroc'][b] is not None]
        mat = np.vstack([boots[(c['model'], c['game'], a)] - boots[(c['model'], c['game'], b)] for c in sel])
        return {'diff': float(np.mean([c['auroc'][a] - c['auroc'][b] for c in sel])),
                'ci95': q.interval(np.nanmean(mat, axis=0))}

    return {'overall': {s: macro(cells, s) for s in scorers},
            'by_game': {s: {g: macro([c for c in cells if c['game'] == g], s) for g, _ in q.GAMES} for s in scorers},
            'by_model': {s: {m: macro([c for c in cells if c['model'] == m], s) for m, _ in q.MODELS} for s in scorers},
            'answer_minus_full': {s: diff('ans_' + s, s) for s in WB}}


def write_table(S):
    lines = ['% Generated by scripts/rq1_answer_tokens.py; do not edit by hand.',
             '\\begin{tabular}{@{}l' + 'c' * len(q.GAMES) + 'c@{}}', '\\toprule',
             'Scorer & ' + ' & '.join(q.GSHORT[g] for g, _ in q.GAMES) + ' & Mean \\\\']
    for title, prefix in [('Full response', ''), ('Answer tokens', 'ans_')]:
        lines += ['\\midrule', f'\\multicolumn{{{len(q.GAMES) + 2}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\']
        for s in WB:
            o = S['overall'][prefix + s]
            lines.append(f'{q.SNAME[s]} & ' + ' & '.join(q.f3(S['by_game'][prefix + s][g]['auroc']) for g, _ in q.GAMES)
                         + f' & {q.f3(o["auroc"])} {q.pm(o["auroc"], o["ci95"])} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (q.TABLES / 'rq1_answer_tokens.tex').write_text('\n'.join(lines) + '\n')


def main(args):
    if args.extract:
        extract()
    rows, stats = load()
    print(dict(stats))
    scorers = WB + ['ans_' + s for s in WB]
    S = evaluate(rows, scorers, lambda r: True, args.bootstrap, args.seed)
    S_valid = evaluate(rows, scorers, lambda r: r['ok'], args.bootstrap, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'answer_tokens.json').write_text(json.dumps(
        {'description': __doc__, 'bootstrap': args.bootstrap, 'seed': args.seed, 'stats': dict(stats),
         'all_originals': S, 'valid_answers_only': S_valid}, indent=1) + '\n')
    write_table(S)
    for label, R in [('all', S), ('valid only', S_valid)]:
        print(label, {s: round(R['overall'][s]['auroc'], 3) for s in scorers})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--extract', action='store_true')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

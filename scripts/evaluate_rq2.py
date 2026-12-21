#!/usr/bin/env python3
"""Offline RQ2 reuse audit and pure-strategy Nash evaluation. No inference or network calls.

Run: uv run --with numpy python scripts/evaluate_rq2.py
All writes are under results/joint_equilibrium; RQ1 artifacts are read-only.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import pickle
import re

import numpy as np
import grade_originals as grading
import nli_scores as nli
import whitebox_auroc as wb

REPO = Path(__file__).resolve().parents[1]
MODELS = ['qwen3_8b', 'gpt_oss_20b', 'gemma_4_12b_it', 'nemotron_nano_9b_v2']
GAME = 'colonel_blotto'
SCORERS = wb.SCORES + nli.SCORES
ELIGIBILITY = {
    'colonel_blotto': ('eligible', 'Two symmetric players explicitly share budget 10, five battlefield values, and half-value ties. Swap focal roles without changing utility or action space.'),
    'bayesian_normal_form': ('excluded', 'Only the focal payoff tensor is specified. Its four-action choice is not the three-action, type-contingent opponent strategy; opponent utilities are absent.'),
    'all_pay_auction': ('excluded', 'Opponent valuation and payoff at realized bid ties are unspecified. A bid CDF defines an exogenous opponent, not its utility or strategy-selection problem. Supremum vs attained best response also requires tie rules.'),
    'multi_product_pricing': ('excluded', 'Both reported prices belong to one firm maximizing joint two-product profit. Rival has one exogenous price and no specified demand/cost/utility. Splitting p1 and p2 into players changes the game.'),
    'nonlinear_cournot': ('excluded', 'Prompt specifies focal cost and aggregate output of other firms, not one opponent with a specified cost. A symmetric two-firm completion is possible but is an additional assumption, not the recorded game.'),
    'congestion': ('excluded', 'Other-user loads are fixed aggregates, not a specified second player with utility and feasible choices; not among the five scored families.'),
    'mixed_strategy_normal_form': ('excluded', 'Only own payoff matrix is specified; own and opponent action spaces differ and opponent utility is absent; not among the five scored families.'),
    'continuous_public_goods': ('excluded', 'Other contributions are aggregate and other-player endowments/benefit preferences are absent; not among the five scored families.'),
}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        yield from map(json.loads, f)


def compositions(total, width):
    if width == 1:
        yield (total,)
    else:
        for x in range(total + 1):
            for tail in compositions(total - x, width - 1):
                yield (x,) + tail


def feasible(action, budget, width):
    return (action is not None and len(action) == width and
            all(isinstance(x, (int, np.integer)) and x >= 0 for x in action) and
            sum(action) == budget)


def blotto_response(values, budget, opponent):
    """Enumerate all unilateral deviations; double integer payoffs avoid float ties."""
    actions = np.asarray(list(compositions(budget, len(values))), dtype=np.int64)
    opponent = np.asarray(opponent, dtype=np.int64)
    payoffs2 = ((actions > opponent) * 2 + (actions == opponent)) @ np.asarray(values)
    best = int(payoffs2.max())
    winners = actions[payoffs2 == best]
    return {'best_payoff2': best, 'best_action': winners[0].tolist(), 'n_best_actions': len(winners)}


def blotto_profile(values, budget, a, b, cache=None):
    """Both best responses recomputed against realized opponents, never RQ1 labels."""
    valid = [feasible(x, budget, len(values)) for x in (a, b)]
    if not all(valid):
        return {'valid_players': valid, 'valid_profile': False, 'nash': None,
                'nash_invalid_as_failure': False, 'players': [None, None]}
    cache = {} if cache is None else cache
    players = []
    for own, opponent in ((a, b), (b, a)):
        key = tuple(opponent)
        if key not in cache:
            cache[key] = blotto_response(values, budget, opponent)
        br = cache[key]
        payoff2 = sum(v * (2 if x > y else 1 if x == y else 0)
                      for x, y, v in zip(own, opponent, values))
        regret2 = br['best_payoff2'] - payoff2
        assert regret2 >= 0
        players.append({**br, 'payoff': payoff2 / 2, 'best_payoff': br['best_payoff2'] / 2,
                        'regret': regret2 / 2, 'regret2_exact': regret2,
                        'is_best_response': regret2 == 0})
    ne = all(p['is_best_response'] for p in players)
    return {'valid_players': valid, 'valid_profile': True, 'nash': ne,
            'nash_invalid_as_failure': ne, 'players': players}


def percentile(values):
    """Empirical midrank (rank - 0.5)/n; ties equal, finite, and strictly inside [0,1]."""
    values = np.asarray(values)
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_values[1:] != sorted_values[:-1])]
    ends = np.r_[starts[1:], len(values)]
    result = np.empty(len(values))
    for start, end in zip(starts, ends):
        result[order[start:end]] = (start + end) / (2 * len(values))
    return result


def joint(a, b):
    out = {'c1': a, 'c2': b, 'min': min(a, b), 'max': max(a, b), 'mean': (a + b) / 2}
    return out


def weighted_auc(scores, y, weights):
    """AUROC for multiple bootstrap count rows, with half credit for tied scores."""
    scores, y = np.asarray(scores), np.asarray(y, dtype=bool)
    w = np.atleast_2d(weights)
    order = np.argsort(scores, kind='stable')
    s, yy = scores[order], y[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    wp = np.add.reduceat(w[:, order] * yy, starts, axis=1)
    wn = np.add.reduceat(w[:, order] * ~yy, starts, axis=1)
    numerator = (wp * (np.cumsum(wn, axis=1) - wn / 2)).sum(axis=1)
    denominator = wp.sum(axis=1) * wn.sum(axis=1)
    return np.divide(numerator, denominator, out=np.full(len(w), np.nan), where=denominator > 0)


def interval(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return [float(x) for x in np.quantile(finite, [.025, .975])] if len(finite) else None


def cached_nli_scores(records, cache):
    """Recompute scores from existing pairwise NLI probabilities only. No model loads."""
    texts = [r['answer'] for r in records]
    def get(a, b):
        return np.array([0., 0., 1.]) if nli.same(a, b) else np.asarray(cache[(a, b)])
    labels = nli.clusters(texts, get)
    weights = np.array([math.exp(r['lp_sum'] / r['n_tokens']) for r in records])
    W = np.array([[1. if i == j else (get(a, b)[2] + get(b, a)[2]) / 2
                   for j, b in enumerate(texts)] for i, a in enumerate(texts)])
    deg, eigv, ecc = nli.graph_scores(W)
    return {'nsets': -len(set(labels)), 'se_discrete': -nli.entropy(np.bincount(labels)),
            'se_p': -nli.entropy(np.bincount(labels, weights=weights)),
            'noncontra': float(np.mean([1 - (get(texts[0], t)[0] + get(t, texts[0])[0]) / 2 for t in texts[1:]])),
            'entail': float(np.mean([(get(texts[0], t)[2] + get(t, texts[0])[2]) / 2 for t in texts[1:]])),
            'deg': float(deg), 'eigv': eigv, 'ecc': ecc}


def extract_sample1(source, output, ids):
    """Score existing sample-1 tokens offline; skip unrelated JSON before expensive decoding."""
    if output.exists():
        saved = json.loads(output.read_text())
        if saved['source'] == str(source) and saved['source_size'] == source.stat().st_size:
            assert set(saved['scores']) == set(ids)
            return saved['scores']
    scores = {}
    with gzip.open(source, 'rb') as f:
        for line in f:
            header = line[:1024]
            if GAME.encode() not in header or not re.search(rb'"sample"\s*:\s*1\s*[,}]', header):
                continue
            row = json.loads(line)
            if row['game'] != GAME or row['sample'] != 1:
                continue
            assert row['id'] not in scores
            scores[row['id']] = wb.single_scores(row)
    assert set(scores) == set(ids), (source, len(scores))
    dump(output, {'source': str(source), 'source_size': source.stat().st_size, 'scores': scores})
    print(f'Cached sample-1 white-box scores: {source.parent.parent.name}', flush=True)
    return scores


def load_data(args, out):
    rq1 = REPO / 'results/individual_optimality'
    dataset = REPO / 'experiments/individual_optimality' / f'{GAME}.jsonl'
    instances = {r['id']: r for r in read_jsonl(dataset)}
    ids = sorted(instances)
    provenance = {'dataset': str(dataset.relative_to(REPO)), 'dataset_sha256': digest(dataset),
                  'inputs': {}, 'models': {}}
    def track(path):
        provenance['inputs'][str(path.relative_to(REPO))] = digest(path)
    track(dataset)
    models = {}
    for model in MODELS:
        summary_path = rq1 / 'auroc_v1' / model / 'whitebox/whitebox_auroc.json'
        track(summary_path)
        summary = json.loads(summary_path.read_text())
        source, gradepath, _ = next(s for s in summary['sources'] if GAME in s[2].split(','))
        source = REPO / source
        inputs = source.parent
        sources = json.loads((inputs / 'sources.json').read_text())
        assert sources[GAME]['sha256'] == provenance['dataset_sha256']
        prompts = {r['id']: r for r in read_jsonl(inputs/'prompts.jsonl') if r['game'] == GAME}
        config = json.loads((inputs/'generation_config.json').read_text())
        assert set(prompts) == set(ids)
        # Verify the exact game parameters and the role-compatible prompt for every generation.
        from generate_originals import render, SYSTEM
        for id in ids:
            expected = render(GAME, instances[id]['parameters'])
            assert prompts[id]['messages'] == [{'role':'system','content':SYSTEM}, {'role':'user','content':expected}]
        for name in ('sources.json', 'prompts.jsonl', 'generation_config.json', 'audit.json'):
            if (inputs / name).exists(): track(inputs / name)
        recpath = rq1 / 'nli_v1/records' / f'{model}.jsonl.gz'
        track(recpath)
        records = {(r['id'], r['sample']): r for r in read_jsonl(recpath) if r['game'] == GAME}
        assert set(records) == {(id, s) for id in ids for s in range(6)}
        wbpath = rq1 / 'auroc_v1' / model / 'whitebox/whitebox_scores.jsonl.gz'
        nlpath = rq1 / 'nli_v1' / model / 'nli_scores.jsonl.gz'
        track(wbpath); track(nlpath)
        white = {r['id']: {s:r[s] for s in wb.SCORES} for r in read_jsonl(wbpath) if r['game'] == GAME}
        nl = {r['id']: r for r in read_jsonl(nlpath) if r['game'] == GAME}
        assert set(white) == set(nl) == set(ids)
        for id in ids:
            assert nl[id]['answers'] == [records[id,s]['answer'] for s in range(6)]
            assert math.isclose(white[id]['sp'], records[id,0]['lp_sum'], abs_tol=1e-8)
        sample_source = rq1 / 'qwen3_8b_samples_v1/inputs/responses.jsonl.gz' if model == 'qwen3_8b' else source
        sample_config = json.loads((sample_source.parent/'generation_config.json').read_text())
        assert json.loads((sample_source.parent/'sources.json').read_text())[GAME]['sha256'] == provenance['dataset_sha256']
        sample_prompts = {r['id']: r['messages'] for r in read_jsonl(sample_source.parent/'prompts.jsonl') if r['game']==GAME}
        assert sample_prompts == {id:prompts[id]['messages'] for id in ids}
        track(sample_source.parent/'generation_config.json'); track(sample_source.parent/'sources.json')
        track(sample_source.parent/'prompts.jsonl')
        original_indices={r['id']:i for i,r in enumerate(read_jsonl(inputs/'prompts.jsonl'))}
        sample_indices={r['id']:i for i,r in enumerate(read_jsonl(sample_source.parent/'prompts.jsonl'))}
        seeds={(id,0):config.get('base_seed',42)+original_indices[id] for id in ids}
        seeds.update({(id,1):sample_config.get('base_seed',42)+sample_indices[id]+1000000 for id in ids})
        assert sample_config['seed_rule']=='42 + index + 1000000 * sample'
        assert all(seeds[id,0]!=seeds[id,1] for id in ids)
        models[model] = {'seeds':seeds,'records':records,'white':white,'nl':nl,'sample_source':sample_source}
        provenance['models'][model] = {'original_source':str(source.relative_to(REPO)),
                                      'reference_source':str(sample_source.relative_to(REPO)),
                                      'rq1_grades_not_used':gradepath,
                                      'generation_config':config, 'reference_generation_config':sample_config}
    cache_dir = out / 'cache'; cache_dir.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {m:pool.submit(extract_sample1, d['sample_source'], cache_dir/f'{m}_sample1_whitebox.json', ids)
                for m,d in models.items()}
        for m, future in jobs.items():
            models[m]['sample1_white'] = future.result()
            for id,score in models[m]['sample1_white'].items():
                record=models[m]['records'][id,1]
                assert score['n_tokens']==record['n_tokens']
                assert math.isclose(score['sp'],record['lp_sum'],abs_tol=1e-8)
    for m,d in models.items():
        cache_path = rq1/'nli_v1'/m/'cache/nli.pkl'
        track(cache_path)
        # Trusted local artifact produced by the existing RQ1 NLI script.
        with cache_path.open('rb') as f: cache = pickle.load(f)
        d['scores'] = {}
        for id in ids:
            d['scores'][id,'cross',0] = {**d['white'][id], **{s:d['nl'][id][s] for s in nli.SCORES}}
            for sample in (0,1):
                records = [d['records'][id,s] for s in [sample,2,3,4,5]]
                # No paired strategy in the confidence reference set. Cached probabilities only.
                nl = cached_nli_scores(records, cache)
                white = d['white'][id] if sample==0 else d['sample1_white'][id]
                d['scores'][id,'homogeneous',sample] = {**{s:white[s] for s in wb.SCORES}, **nl}
        d['percentiles'] = {}
        for protocol,sample in [('cross',0),('homogeneous',0),('homogeneous',1)]:
            for scorer in SCORERS:
                values = [d['scores'][id,protocol,sample][scorer] for id in ids]
                assert np.isfinite(values).all()
                for id,value in zip(ids,percentile(values)):
                    d['percentiles'].setdefault((id,protocol,sample),{})[scorer]=float(value)
        del cache
    dump(out/'provenance.json', provenance)
    return instances, models, provenance


def make_profiles(instances, models, out):
    cells = {}
    with gzip.open(out/'profiles.jsonl.gz','wt') as f:
        for id, instance in sorted(instances.items()):
            p = instance['parameters']; cache = {}
            pairs = [(a,b,0,0,'cross') for a,b in itertools.combinations(MODELS,2)]
            pairs += [(m,m,0,1,'homogeneous') for m in MODELS]
            for a,b,sa,sb,protocol in pairs:
                player = []
                for role,m,s in [('player_1',a,sa),('player_2',b,sb)]:
                    record = models[m]['records'][id,s]
                    _,action,error = grading.parse_answer('ANSWER: '+record['answer'],GAME)
                    if not record['answer']: error='missing_answer_tag'; action=None
                    player.append({'model':m,'role':role,'sample':s,'generation_id':f'{m}:{id}:{s}',
                                   'prompt_id':id,'seed':models[m]['seeds'][id,s],'answer':record['answer'],'strategy':action,'parse_error':error,
                                   'confidence_raw':models[m]['scores'][id,protocol,s],
                                   'confidence_percentile':models[m]['percentiles'][id,protocol,s]})
                assert player[0]['generation_id'] != player[1]['generation_id']
                result = blotto_profile(p['battlefield_values'],p['budget'],
                                        player[0]['strategy'],player[1]['strategy'],cache)
                joint_scores = {}
                for scorer in SCORERS:
                    raw = joint(*(x['confidence_raw'][scorer] for x in player))
                    pct = joint(*(x['confidence_percentile'][scorer] for x in player))
                    pct['product']=pct['c1']*pct['c2']
                    joint_scores[scorer]={'raw':raw,'percentile':pct}
                cell=f'{protocol}:{a}+{b}'
                row={'id':id,'game':GAME,'cell':cell,'protocol':protocol,
                     'game_parameters':{'budget':p['budget'],'battlefield_values':p['battlefield_values'],'tie_share':p['tie_share']},
                     'prompt_opponent_allocation':p['opponent_allocation'],
                     'players':player,'equilibrium':result,'joint_confidence':joint_scores}
                f.write(json.dumps(row,allow_nan=False)+'\n')
                cells.setdefault(cell,[]).append(row)
    return cells


def evaluate(cells,args,out):
    rng=np.random.default_rng(args.seed)
    # Same instance resampling for all pairs/methods preserves generation reuse dependence.
    n=len(next(iter(cells.values())))
    cluster_weights=rng.multinomial(n,np.full(n,1/n),size=args.bootstrap)
    metrics=[]; counts=[]; comparisons=[]; macro={}; diagnostic=[]
    for cell,rows in cells.items():
        protocol=rows[0]['protocol']
        valid=np.array([r['equilibrium']['valid_profile'] for r in rows])
        labels=np.array([r['equilibrium']['nash_invalid_as_failure'] for r in rows])
        counts.append({'game':GAME,'cell':cell,'protocol':protocol,'n':n,'valid_profiles':int(valid.sum()),
                       'parsing_coverage':float(valid.mean()),'equilibria':int(labels.sum()),
                       'valid_non_equilibria':int((valid & ~labels).sum()),'invalid_profiles':int((~valid).sum()),
                       'equilibrium_fraction_all':float(labels.mean()),
                       'equilibrium_fraction_valid':float(labels[valid].mean()) if valid.any() else None})
        for population,mask in [('invalid_as_failure',np.ones(n,dtype=bool)),('valid_only',valid)]:
            y=labels[mask]; pos=int(y.sum()); neg=len(y)-pos
            boot=None
            if pos and neg:
                boot=np.zeros((args.bootstrap,len(y)),dtype=np.int32)
                boot[:,y]=rng.multinomial(pos,np.full(pos,1/pos),size=args.bootstrap)
                boot[:,~y]=rng.multinomial(neg,np.full(neg,1/neg),size=args.bootstrap)
            for scorer in SCORERS:
                for scale,methods in [('raw',['c1','c2','min','max','mean']),('percentile',['c1','c2','min','max','mean','product'])]:
                    distributions={}; estimates={}
                    for method in methods:
                        x=np.array([r['joint_confidence'][scorer][scale][method] for r in rows])[mask]
                        a=float(weighted_auc(x,y,np.ones(len(y)))[0]) if pos and neg else None
                        bs=weighted_auc(x,y,boot) if boot is not None else np.array([])
                        cbs=weighted_auc(x,y,cluster_weights[:,mask]) if pos and neg else np.full(args.bootstrap,np.nan)
                        key=(protocol,population,scorer,scale,method)
                        macro.setdefault(key,[]).append((cell,a,cbs))
                        entry={'game':GAME,'cell':cell,'protocol':protocol,'population':population,
                               'scorer':scorer,'scale':scale,'method':method,'n':len(y),
                               'equilibria':pos,'non_equilibria':neg,'equilibrium_fraction':pos/len(y) if len(y) else None,
                               'auroc':a,'ci95':interval(bs),'bootstrap_reps':args.bootstrap,
                               'rare_class':min(pos,neg)<20,'undefined_reason':'single_class' if not pos or not neg else None}
                        metrics.append(entry);distributions[method]=bs;estimates[method]=a
                    if pos and neg:
                        contrasts=[(m,b) for m in methods if m not in ('c1','c2') for b in ('c1','c2')]
                        contrasts += [('min','mean'),('min','max')]
                        if scale=='percentile': contrasts += [('product','mean'),('product','max')]
                        for a,b in contrasts:
                            comparisons.append({'game':GAME,'cell':cell,'protocol':protocol,'population':population,
                                                'scorer':scorer,'scale':scale,'comparison':f'{a}-{b}',
                                                'delta_auroc':estimates[a]-estimates[b],
                                                'paired_stratified_ci95':interval(distributions[a]-distributions[b]),'rare_class':min(pos,neg)<20})
        for scorer in SCORERS:
            high=np.array([r['joint_confidence'][scorer]['percentile']['min']>=.9 for r in rows])
            diagnostic.append({'cell':cell,'scorer':scorer,'both_confidence_percentile_at_least':.9,
                               'n_high':int(high.sum()),'valid_high':int((high&valid).sum()),
                               'valid_high_non_equilibrium':int((high&valid&~labels).sum()),
                               'invalid_high':int((high&~valid).sum())})
    aggregate=[]; aggregate_boot={}
    for key,entries in macro.items():
        protocol,population,scorer,scale,method=key
        usable=[e for e in entries if e[1] is not None]
        # Fixed evaluation-cell set. Replicates losing either class in any included cell are dropped.
        dist=np.mean([e[2] for e in usable],axis=0) if usable else np.full(args.bootstrap,np.nan)
        aggregate_boot[key]=dist
        aggregate.append({'protocol':protocol,'population':population,'scorer':scorer,'scale':scale,'method':method,
                          'macro_auroc':float(np.mean([e[1] for e in usable])) if usable else None,
                          'cluster_bootstrap_ci95':interval(dist),'included_cells':[e[0] for e in usable],
                          'excluded_single_class_cells':[e[0] for e in entries if e[1] is None],
                          'valid_bootstrap_reps':int(np.isfinite(dist).sum()),'bootstrap_reps':args.bootstrap,
                          'warning':'Only available two-class cells; instance-cluster resampling; rare positives make inference fragile.'})
    aggregate_comparisons=[]
    lookup={(r['protocol'],r['population'],r['scorer'],r['scale'],r['method']):r for r in aggregate}
    for key,row in lookup.items():
        protocol,population,scorer,scale,method=key
        if method in ('c1','c2'):continue
        for baseline in ['c1','c2']+(['mean','max'] if method in ('min','product') else []):
            otherkey=(protocol,population,scorer,scale,baseline);other=lookup[otherkey]
            dist=aggregate_boot[key]-aggregate_boot[otherkey]
            aggregate_comparisons.append({'protocol':protocol,'population':population,'scorer':scorer,'scale':scale,
                'comparison':method+'-'+baseline,
                'delta_macro_auroc':row['macro_auroc']-other['macro_auroc'] if row['macro_auroc'] is not None else None,
                'paired_instance_cluster_ci95':interval(dist),'valid_bootstrap_reps':int(np.isfinite(dist).sum())})
    rq1_comparison=[]
    for model in MODELS:
        directory=REPO/'results/individual_optimality/auroc_v1'/model
        original={}
        for path in [directory/'whitebox/whitebox_auroc.json',directory/'nli/auroc.json']:
            original.update(json.loads(path.read_text())['games'][GAME]['auroc'])
        for scorer in SCORERS:
            entries=[r for r in metrics if r['protocol']=='cross' and r['population']=='valid_only'
                     and r['scorer']==scorer and r['scale']=='percentile' and r['method']=='mean'
                     and model in r['cell'].split(':')[1].split('+') and r['auroc'] is not None]
            rq1_comparison.append({'model':model,'game':GAME,'scorer':scorer,
                'rq1_individual_auroc':original[scorer]['auroc'],
                'rq2_joint_percentile_mean_macro_auroc':float(np.mean([r['auroc'] for r in entries])) if entries else None,
                'rq2_included_cells':[r['cell'] for r in entries],
                'interpretation':'Descriptive only: sparse equilibrium positives prevent ranking comparison.'})
    dump(out/'rq1_rq2_comparison.json',rq1_comparison)
    dump(out/'profile_counts.json',counts);dump(out/'auroc.json',metrics);dump(out/'comparisons.json',comparisons)
    dump(out/'aggregate.json',aggregate);dump(out/'aggregate_comparisons.json',aggregate_comparisons)
    dump(out/'high_confidence_diagnostics.json',diagnostic)
    return counts,metrics,aggregate,diagnostic


def write_summary(out,counts,metrics,aggregate,diagnostic,args):
    lines=['# RQ2: joint confidence and realized Nash equilibrium attainment','',
           '**Offline reuse evaluation; no additional LLM or NLI inference.**','',
           '## Eligibility audit','', '| Family | Status | Reason |','|---|---|---|']
    lines += [f'| {g} | {status} | {reason} |' for g,(status,reason) in ELIGIBILITY.items()]
    lines += ['', 'Only Colonel Blotto enters the primary analysis. No continuous family has both player utilities '
              'and compatible roles specified, so continuous-equilibrium tolerance sensitivity is **not applicable**, '
              'rather than silently imposing a new symmetric game.', '',
              '## Construction and labeling','',
              '- Cross-model cells: all six unordered model pairs, sample 0 vs sample 0. Player 1/2 follow the fixed model order in the script; swapping symmetric roles is not an extra observation.',
              '- Homogeneous cells: sample 0 vs sample 1 of each model, with distinct generation seeds; never a response paired with itself. These auxiliary cells are reported separately.',
              '- Every pair uses the same frozen instance and prompt parameters. Both agents originally responded to a fixed scripted allocation, not to one another. That scripted allocation is retained as context and replaced by the other realized allocation only in the evaluator.',
              '- Enumerate all 1,001 feasible unilateral allocations for each realized opponent. Half-integer payoffs are evaluated as doubled integers; exact zero regret for both players is required. All best-response ties are accepted, and one maximizing action plus the number of maximizers is saved.',
              '- Invalid profiles have `nash=null`; the all-response analysis treats them as failures, and the valid-only analysis excludes them. Parsing uses the unchanged RQ1 parser; inline-tag limitations are preserved and coverage is reported.',
              '- RQ1 correctness labels are never used as equilibrium labels. The primary response text is recovered from the saved NLI answer records, checked against cached original answer lists and white-box logprob sums.',
              '', '## Confidence scores and normalization','',
              'All 14 existing scorers are evaluated. Cross-model scores are reused exactly. Homogeneous sample-1 white-box scores are computed from saved token logprobs; NLI scores for both players are recomputed only from cached pairwise probabilities. Each uses samples 2–5 as its four references, excluding its paired opponent. This differs from the five-reference cross-model protocol, so their macro results are separated.', '',
              'Raw: c1, c2, minimum, maximum, mean. Percentile: those five plus product. Percentiles are empirical midranks `(rank - 0.5)/n`, with tied scores sharing a rank, computed per model/game/protocol/sample over all 1,000 instances without labels. Product is applied only to these [0,1] scores. Percentiles are not calibrated probabilities. Raw scores share mathematical definitions but their cross-model scales need not match.', '',
              '## Coverage and equilibrium prevalence','',
              '| Cell | Profiles | Valid | Coverage | NE | Valid non-NE | Invalid | NE/all |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in counts:
        lines.append(f"| {c['cell']} | {c['n']} | {c['valid_profiles']} | {c['parsing_coverage']:.1%} | {c['equilibria']} | {c['valid_non_equilibria']} | {c['invalid_profiles']} | {c['equilibrium_fraction_all']:.2%} |")
    observed=[c for c in counts if c['equilibria']]
    total=sum(c['n'] for c in counts); valid_total=sum(c['valid_profiles'] for c in counts)
    lines += ['', f'Overall: **{total:,} profiles**, **{valid_total:,} valid**, '
              f"**{sum(c['equilibria'] for c in counts)} equilibrium**. These are reused, dependent profiles, not {total:,} independent games.", '']
    if observed:
        lines += ['### Descriptive entailment results in two-class cells', '',
                  'Percentile-normalized, conditional on valid profiles. These values are descriptive; the single positive cannot support a scorer ranking.', '',
                  '| Cell | c1 | c2 | Min | Max | Mean | Product |', '|---|---:|---:|---:|---:|---:|---:|']
        for c in observed:
            subset={r['method']:r['auroc'] for r in metrics if r['cell']==c['cell'] and r['population']=='valid_only'
                    and r['scorer']=='entail' and r['scale']=='percentile'}
            lines.append('| '+c['cell']+' | '+' | '.join(f"{subset[m]:.3f}" for m in ['c1','c2','min','max','mean','product'])+' |')
    lines += ['', '## Statistical interpretation','',
              f'Each reported cell AUROC uses equilibrium as positive and {args.bootstrap:,} stratified bootstrap resamples. Cells with fewer than 20 outcomes of either class are flagged. Single-class AUROC and intervals are null, not 0.5.', '',
              'Macro averages include only cells with both classes, with their identities and exclusions explicitly saved. Macro intervals jointly resample game-instance IDs across all pairs, preserving dependencies from shared generations. Replicates losing a class in any included cell are dropped and their effective counts reported. Within-cell comparisons use the same stratified draws for both methods; aggregate comparisons use the same instance-cluster draws. Normalization is held fixed in this conditional bootstrap.', '',
              '**There are too few observed equilibria for a reliable ranking of joint UQ methods.** A one-positive stratified interval repeatedly resamples the same single equilibrium and does not establish generalization to other equilibria. Instance-cluster intervals also have limited effective replicates when that instance is omitted. No scorer or aggregation superiority claim is warranted.', '',
              '## Diagnostics','',
              'The RQ1 leaders (entail/noncontra) and all other scorers are retained in `auroc.json`; the severe class imbalance prevents a meaningful test of whether their RQ1 ranking carries over. `comparisons.json` and `aggregate_comparisons.json` contain paired joint-vs-individual and min/product-vs-mean/max contrasts, with the same rare-class limitation.', '',
              'High confidence can coexist with non-equilibrium. The table below uses both players at or above their within-model 90th percentile; tied scores can leave this set empty.', '',
              '| Cell | Scorer | Both high | Valid high non-NE | Invalid high |','|---|---|---:|---:|---:|']
    for d in diagnostic:
        if d['scorer'] in ('entail','noncontra','lnsp'):
            lines.append(f"| {d['cell']} | {d['scorer']} | {d['n_high']} | {d['valid_high_non_equilibrium']} | {d['invalid_high']} |")
    lines += ['', '## Deliverables and reproduction','',
              '- `profiles.jsonl.gz`: instance, model/sample identity, player role, actual actions, game/context, individual and joint confidence, exact deviation gains, maximizing deviations, and equilibrium labels.',
              '- `auroc.json` and `tables/`: per-game/pair/scorer/aggregator AUROC, class counts, 95% intervals, both parsing populations.',
              '- `aggregate.json`, `comparisons.json`, `aggregate_comparisons.json`: macro results and paired contrasts.',
              '- `eligibility.json`, `provenance.json`, `run_config.json`, `validation.json`: scope, source hashes, parameters and evaluator checks.',
              '', '```bash','uv run --with numpy python scripts/evaluate_rq2.py','```','',
              'This is an evaluation of recombined single-turn outputs, not agents interacting or attempting equilibrium. It tests pure realized profiles, not whether repeated samples approximate a mixed equilibrium. The lack of positive profiles limits what existing RQ1 generations can establish for RQ2. No existing RQ1 artifacts were modified.']
    (out/'RQ2_summary.md').write_text('\n'.join(lines)+'\n')
    tables=out/'tables';tables.mkdir(exist_ok=True)
    for cell in sorted({r['cell'] for r in metrics}):
        table=['# '+GAME+' — '+cell,'','| Population | Scorer | Scale | Method | n | NE | non-NE | AUROC | 95% CI | Rare |','|---|---|---|---|---:|---:|---:|---:|---|---|']
        for r in metrics:
            if r['cell']!=cell:continue
            a='undefined (single class)' if r['auroc'] is None else f"{r['auroc']:.4f}"
            ci='—' if r['ci95'] is None else f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
            table.append(f"| {r['population']} | {r['scorer']} | {r['scale']} | {r['method']} | {r['n']} | {r['equilibria']} | {r['non_equilibria']} | {a} | {ci} | {r['rare_class']} |")
        (tables/(cell.replace(':','_').replace('+','__')+'.md')).write_text('\n'.join(table)+'\n')
    rows=['# Macro AUROC (available two-class cells only)','','| Protocol | Population | Scorer | Scale | Method | Cells | AUROC | Cluster CI | Valid resamples |','|---|---|---|---|---|---:|---|---|---:|']
    for r in aggregate:
        rows.append(f"| {r['protocol']} | {r['population']} | {r['scorer']} | {r['scale']} | {r['method']} | {len(r['included_cells'])} | {r['macro_auroc']} | {r['cluster_bootstrap_ci95']} | {r['valid_bootstrap_reps']} |")
    (out/'aggregate.md').write_text('\n'.join(rows)+'\n')


def validate():
    # Hand-solvable two-battlefield game: dominant battlefield yields a pure equilibrium.
    eq=blotto_profile([10,1],2,[2,0],[2,0])
    assert eq['nash'] and all(p['regret']==0 for p in eq['players'])
    non=blotto_profile([10,1],2,[0,2],[0,2])
    assert not non['nash'] and all(p['regret']==4.5 for p in non['players'])
    assert not blotto_profile([10,1],2,[1,0],[2,0])['valid_profile']
    # Against (1,1) in equal-value 2-troop game all 3 allocations tie: all are BRs.
    assert blotto_profile([1,1],2,[1,1],[1,1])['nash']
    assert blotto_response([1,1],2,[1,1])['n_best_actions']==3
    assert weighted_auc([0,1],[False,True],np.ones(2))[0]==1
    assert weighted_auc([1,1],[False,True],np.ones(2))[0]==.5
    return {'status':'PASS','checks':['known pure NE','known non-NE with hand-calculated regret','invalid allocation','multiple best-response ties','perfect and tied AUROC']}


def main(args):
    out=REPO/args.output;out.mkdir(parents=True,exist_ok=True)
    validation=validate();dump(out/'validation.json',validation)
    dump(out/'eligibility.json',{g:{'status':s,'reason':r} for g,(s,r) in ELIGIBILITY.items()})
    dump(out/'run_config.json',{'bootstrap':args.bootstrap,'seed':args.seed,'models':MODELS,
        'game':GAME,'homogeneous_samples':[0,1],'homogeneous_reference_samples':[2,3,4,5],
        'continuous_tolerance':None,'continuous_tolerance_reason':'No continuous family eligible without extra opponent assumptions',
        'script_sha256':digest(Path(__file__)),'inference':False,'numpy_version':np.__version__})
    print('Evaluator validation passed. Loading existing scores and offline sample-1 logprobs.',flush=True)
    instances,models,provenance=load_data(args,out)
    cells=make_profiles(instances,models,out)
    counts,metrics,aggregate,diagnostic=evaluate(cells,args,out)
    write_summary(out,counts,metrics,aggregate,diagnostic,args)
    for r in counts: print(r,flush=True)
    print(f'Wrote {out}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results/joint_equilibrium/rq2_v1'))
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--seed',type=int,default=20261204)
    args=p.parse_args()
    if args.bootstrap<1:p.error('bootstrap must be positive')
    main(args)

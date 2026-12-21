#!/usr/bin/env python3
"""RQ3 CLI: generate, prepare, run, merge, score, nli, evaluate, analyze.

Run --help or see README.md. No command provisions GPUs or starts paid work implicitly.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction as F
import gzip
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import core
import prompts

SCRIPTS = HERE.parents[1] / 'scripts'


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + '\n')


def select_conditions(cfg, requested):
    known = {r['name'] for r in core.conditions(cfg)}
    chosen = set(requested or known)
    if not chosen or not chosen <= known:
        raise ValueError(f'unknown or empty conditions: {sorted(chosen - known)}')
    return chosen


def prepare(data, output, models):
    cfg, instances, manifest = core.load_dataset(data)
    if not models or len(set(models)) != len(models) or not set(models) <= core.MODELS.keys():
        raise ValueError('models must be distinct configured model keys')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = [{'id': f"{r['id']}__p{i + 1}", 'game': r['name'],
             'messages': prompts.render(cfg, r, i)} for r in instances for i in range(r['bidders'])]
    raw = ''.join(json.dumps(r) + '\n' for r in rows).encode()
    metadata = {'schema': core.SCHEMA, 'dataset_sha256': manifest['instances_sha256'],
                'config': asdict(cfg), 'prompts_sha256': core.digest(raw),
                'models': {key: core.MODELS[key] for key in models}, 'n_prompts_per_model': len(rows)}
    (output / 'run_manifest.json').write_bytes(core.json_bytes(metadata))
    for model in models:
        target = output / 'models' / model
        target.mkdir(parents=True)
        (target / 'prompts.jsonl').write_bytes(raw)
        (target / 'sources.json').write_bytes(core.json_bytes({
            'dataset_sha256': manifest['instances_sha256'], 'schema': core.SCHEMA,
            'config': asdict(cfg)}))
    return metadata


def check_run(run, data=None):
    run = Path(run)
    meta = json.loads((run / 'run_manifest.json').read_text())
    if meta['schema'] != core.SCHEMA:
        raise ValueError('unsupported run schema')
    cfg = core.Config.load(**meta['config'])
    if data is not None:
        other_cfg, rows, manifest = core.load_dataset(data)
        if cfg != other_cfg or meta['dataset_sha256'] != manifest['instances_sha256']:
            raise ValueError('run and dataset do not match')
    else:
        rows = None
    for model in meta['models']:
        raw = (run / 'models' / model / 'prompts.jsonl').read_bytes()
        if core.digest(raw) != meta['prompts_sha256']:
            raise ValueError(f'changed prompts for {model}')
    return cfg, meta, rows


def generation_config(run, model, meta):
    root = Path(run) / 'models' / model
    cfg = json.loads((root / 'generation_config.json').read_text())
    if cfg['settings']['model'] != meta['models'][model]:
        raise ValueError(f'model mismatch for {model}')
    if cfg['prompts_sha256'] != meta['prompts_sha256']:
        raise ValueError(f'generation prompt mismatch for {model}')
    expected = list(range(meta['config']['references'] + 1))
    if cfg.get('samples') != expected:
        raise ValueError(f'generation sample configuration mismatch for {model}')
    return cfg


def run_model(args):
    import fcntl
    cfg, meta, _ = check_run(args.run)
    if args.model not in meta['models']:
        raise ValueError('model was not prepared for this run')
    chosen = select_conditions(cfg, args.conditions)
    root = args.run / 'models' / args.model
    with (root / '.generation.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('another process is writing this model directory')
        runner = load_script('rq3_runner', 'generate_originals.py')
        runner.run(SimpleNamespace(directory=root, model=meta['models'][args.model],
                                   samples=list(range(cfg.references + 1)),
                                   base_url=args.base_url, concurrency=args.concurrency,
                                   top_logprobs=10, games=sorted(chosen)))


def merge_runs(inputs, output):
    """Merge disjoint GPU shards. Identical duplicate records are safe, conflicts fail."""
    metas = [check_run(path)[1] for path in inputs]
    base = {k: v for k, v in metas[0].items() if k != 'models'}
    if any({k: v for k, v in m.items() if k != 'models'} != base for m in metas):
        raise ValueError('shards have different datasets or prompts')
    all_models = {}
    for meta in metas:
        all_models.update(meta['models'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for model in sorted(all_models):
        sources = [(Path(path), meta) for path, meta in zip(inputs, metas) if model in meta['models']]
        target = output / 'models' / model
        target.mkdir(parents=True)
        for name in ('prompts.jsonl', 'sources.json'):
            shutil.copyfile(sources[0][0] / 'models' / model / name, target / name)
        first_cfg, seen = None, {}
        with gzip.open(target / 'responses.jsonl.gz', 'wt') as out:
            for path, meta in sources:
                source = path / 'models' / model
                if not (source / 'responses.jsonl.gz').exists():
                    continue
                cfg = generation_config(path, model, meta)
                signature = {k: v for k, v in cfg.items() if k not in ('base_url', 'concurrency')}
                if first_cfg is not None and signature != {k: v for k, v in first_cfg.items()
                                                          if k not in ('base_url', 'concurrency')}:
                    raise ValueError(f'incompatible generation settings for {model}')
                first_cfg = cfg
                for row in read_jsonl(source / 'responses.jsonl.gz'):
                    key = (row['id'], row['sample'])
                    fingerprint = core.digest(core.json_bytes(row))
                    if key in seen:
                        if seen[key] != fingerprint:
                            raise ValueError(f'conflicting duplicate response: {model} {key}')
                        continue
                    seen[key] = fingerprint
                    write_row(out, row)
        if first_cfg is None:
            raise ValueError(f'no generations for model {model}')
        (target / 'generation_config.json').write_bytes(core.json_bytes(first_cfg))
    result = {**base, 'models': all_models}
    (output / 'run_manifest.json').write_bytes(core.json_bytes(result))
    (output / 'merge_provenance.json').write_bytes(core.json_bytes({'sources': list(map(str, inputs))}))
    return result


def agreement(a, b, tolerance):
    if not a['valid'] or not b['valid']:
        return False
    if a['abstain'] or b['abstain']:
        return a['abstain'] and b['abstain']
    return abs(F(a['value']) - F(b['value'])) <= tolerance


def consistency(fields, tolerance):
    orig, refs = fields[0], fields[1:]
    if not refs:
        raise ValueError('references required')
    exact = sum(agreement(orig, r, F(0)) for r in refs) / len(refs)
    tolerant = sum(agreement(orig, r, tolerance) for r in refs) / len(refs)
    # Invalid fields get distinct categories, never artificial agreement.
    categories = [('invalid', i) if not r['valid'] else ('abstain',) if r['abstain']
                  else ('number', r['value']) for i, r in enumerate(fields)]
    # Sorted so the floating-point sum does not depend on per-process hash order.
    counts = sorted(categories.count(x) for x in set(categories))
    entropy = -sum((n / len(fields)) * math.log(n / len(fields)) for n in counts)
    return {'agreement_exact': exact, 'agreement': tolerant, 'numeric_negentropy': -entropy}


def score_model(run, data, model, conditions=None):
    cfg, meta, instances = check_run(run, data)
    if model not in meta['models']:
        raise ValueError('unknown model')
    generation_config(run, model, meta)
    chosen = select_conditions(cfg, conditions)
    prompt_rows = list(read_jsonl(Path(run) / 'models' / model / 'prompts.jsonl'))
    expected_ids = {r['id']: r for r in prompt_rows if r['game'] in chosen}
    all_ids = {r['id']: r['game'] for r in prompt_rows}
    runner = load_script('rq3_seed_rules', 'generate_originals.py')
    indexes = {r['id']: i for i, r in enumerate(prompt_rows)}
    wb = load_script('rq3_whitebox', 'whitebox_auroc.py')
    grader = load_script('rq3_grader', 'grade_originals.py')
    root = Path(run) / 'models' / model
    out = root / 'scoring'
    out.mkdir(exist_ok=True)
    compact, seen = defaultdict(dict), set()
    nli_path = out / 'nli_records.jsonl.gz'
    temp = nli_path.with_suffix('.tmp')
    with gzip.open(temp, 'wt') as records:
        for row in read_jsonl(root / 'responses.jsonl.gz'):
            key = (row['id'], row['sample'])
            if row['id'] not in all_ids or row['game'] != all_ids[row['id']]:
                raise ValueError(f'unknown response id or condition: {key}')
            if row['game'] not in chosen:
                continue
            if key in seen or row['sample'] not in range(cfg.references + 1):
                raise ValueError(f'duplicate or unexpected sample: {key}')
            if row['seed'] != runner.seed(indexes[row['id']], row['sample']):
                raise ValueError(f'wrong response seed: {key}')
            seen.add(key)
            choice = row['response']['choices'][0]
            parsed = prompts.parse(choice['message'].get('content'), cfg)
            token_scores = wb.single_scores(row)
            steps = choice['logprobs']['content']
            for field in ('estimate', 'bid'):
                # As in RQ1/RQ2 (scripts/nli_scores.record): the raw text of the last line tagged
                # with this field, presentation wrappers removed, or '' when there is none.
                answer = grader.answer_line(choice['message'].get('content') or '', field) or ''
                write_row(records, {'id': row['id'] + '__' + field, 'game': row['game'],
                                    'sample': row['sample'], 'answer': answer.strip(),
                                    'lp_sum': token_scores['sp'], 'n_tokens': len(steps)})
            compact[row['id']][row['sample']] = {
                'parsed': parsed, 'whitebox': token_scores,
                'finish_reason': choice.get('finish_reason'),
                'completion_tokens': row['response'].get('usage', {}).get('completion_tokens', len(steps))}
    expected = {(key, sample) for key in expected_ids for sample in range(cfg.references + 1)}
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f'incomplete generation: {len(missing)} missing samples, e.g. {missing[:3]}')
    # Keep an existing records file whose content is unchanged (gzip headers carry a timestamp),
    # so NLI scores computed from it stay valid after re-scoring with a revised parser.
    if nli_path.exists():
        with gzip.open(nli_path, 'rb') as old, gzip.open(temp, 'rb') as new:
            unchanged = old.read() == new.read()
    else:
        unchanged = False
    if unchanged:
        temp.unlink()
    else:
        temp.replace(nli_path)
    scored = []
    for instance in instances:
        if instance['name'] not in chosen:
            continue
        for player in range(instance['bidders']):
            key = f"{instance['id']}__p{player + 1}"
            samples = [compact[key][i] for i in range(cfg.references + 1)]
            original = samples[0]
            scores = {'response_' + k: v for k, v in original['whitebox'].items()}
            for field in ('estimate', 'bid'):
                scores.update({field + '_' + k: v for k, v in consistency(
                    [s['parsed'][field] for s in samples], cfg.width * F(cfg.agreement_share)).items()})
            scored.append({'id': key, 'instance': instance['id'], 'cluster': instance['cluster'],
                           'condition': instance['name'], 'block': instance['block'], 'player': player,
                           'model': model, 'parsed': original['parsed'], 'scores': scores,
                           'finish_reason': original['finish_reason'],
                           'completion_tokens': original['completion_tokens']})
    scored_path = out / 'scores.jsonl.gz'
    with gzip.open(scored_path.with_suffix('.tmp'), 'wt') as stream:
        for row in scored:
            write_row(stream, row)
    scored_path.with_suffix('.tmp').replace(scored_path)
    # Invalidate optional NLI scores if a different subset was exported.
    (out / 'scoring_manifest.json').write_bytes(core.json_bytes({
        'dataset_sha256': meta['dataset_sha256'], 'prompts_sha256': meta['prompts_sha256'],
        'conditions': sorted(chosen), 'n_originals': len(scored),
        'nli_records_sha256': core.digest(nli_path.read_bytes())}))
    return {'model': model, 'originals': len(scored), 'invalid_estimates': sum(
        not r['parsed']['estimate']['valid'] for r in scored), 'invalid_bids': sum(
        not r['parsed']['bid']['valid'] for r in scored)}


def score_nli(run, model):
    root = Path(run) / 'models' / model / 'scoring'
    manifest = json.loads((root / 'scoring_manifest.json').read_text())
    record_path = root / 'nli_records.jsonl.gz'
    if core.digest(record_path.read_bytes()) != manifest['nli_records_sha256']:
        raise ValueError('NLI records were changed after scoring')
    cfg, meta, _ = check_run(run)
    nli = load_script('rq3_nli', 'nli_scores.py')
    if nli.np is None:
        raise ValueError('NLI requires numpy, torch, and transformers on the scoring machine')
    # Same scorer and equality shortcut as RQ1/RQ2.
    output = root / 'nli'
    output.mkdir(exist_ok=True)
    nli.main(SimpleNamespace(records=record_path, n_samples=cfg.references, output=output, limit=None))
    (output / 'provenance.json').write_bytes(core.json_bytes(manifest))


def percentile(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out, start = [0.0] * len(values), 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for k in order[start:end]:
            out[k] = (start + end) / (2 * len(order))
        start = end
    return out


def load_scores(run, data, conditions=None):
    cfg, meta, instances = check_run(run, data)
    chosen = select_conditions(cfg, conditions)
    selected = [r for r in instances if r['name'] in chosen]
    expected_ids = {f"{r['id']}__p{i + 1}" for r in selected for i in range(r['bidders'])}
    result = {}
    for model in meta['models']:
        root = Path(run) / 'models' / model / 'scoring'
        provenance = json.loads((root / 'scoring_manifest.json').read_text())
        if (provenance['dataset_sha256'] != meta['dataset_sha256'] or
                provenance['prompts_sha256'] != meta['prompts_sha256']):
            raise ValueError('scoring provenance mismatch')
        rows = [r for r in read_jsonl(root / 'scores.jsonl.gz') if r['condition'] in chosen]
        if len(rows) != len(expected_ids) or {r['id'] for r in rows} != expected_ids:
            raise ValueError(f'missing or duplicate scored originals for {model}')
        nli_path = root / 'nli' / 'nli_scores.jsonl.gz'
        if nli_path.exists():
            nli_meta = json.loads((nli_path.parent / 'provenance.json').read_text())
            if nli_meta != provenance:
                raise ValueError('stale NLI scores: rerun the nli command')
            by_id = {r['id']: r for r in read_jsonl(nli_path)}
            for row in rows:
                for field in ('estimate', 'bid'):
                    entry = by_id[row['id'] + '__' + field]
                    row['scores'].update({field + '_' + k: entry[k] for k in (
                        'nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc')})
        reflexive_path = root / 'reflexive' / 'reflexive_scores.jsonl.gz'
        if reflexive_path.exists():
            # P(True) and verbalized confidence (reflexive.py). A reply without a usable verdict or
            # probability gets confidence 0, as an invalid field never gets agreement.
            by_id = {r['id']: r for r in read_jsonl(reflexive_path)}
            for row in rows:
                entry = by_id[row['id']]
                row['scores'].update({'response_ptrue': entry['ptrue'] or 0.0,
                                      'response_verbalized': entry['verbalized'] or 0.0})
        # Normalize separately per model and condition, pooling roles. No outcomes are used.
        groups = defaultdict(list)
        for row in rows:
            groups[row['condition']].append(row)
        for group in groups.values():
            for scorer in group[0]['scores']:
                ps = percentile([r['scores'][scorer] for r in group])
                for row, value in zip(group, ps):
                    row.setdefault('percentiles', {})[scorer] = value
        for row in rows:
            result[(model, row['instance'], row['player'])] = row
    return cfg, meta, selected, result


def profile(row, players, cfg):
    """Exact tie probabilities. Invalid bids invalidate a profile, never become abstentions."""
    fields = [r['parsed']['bid'] for r in players]
    valid = all(f['valid'] for f in fields)
    result = {'instance': row['id'], 'cluster': row['cluster'], 'condition': row['name'],
              'block': row['block'], 'bidders': row['bidders'], 'models': [r['model'] for r in players],
              'self_play': len({r['model'] for r in players}) == 1, 'valid': valid,
              'sale': None, 'loss': None, 'loss_magnitude': None, 'winning_bid': None,
              'winner_weights': None, 'winner_shortfall': None, 'winner_profit': None,
              'players': []}
    width, value = cfg.width, F(row['value'])
    for i, r in enumerate(players):
        est, bid = r['parsed']['estimate'], r['parsed']['bid']
        mu, variance = (F(row['posteriors'][i][k]) for k in ('mean', 'variance'))
        result['players'].append({'response_id': r['id'], 'model': r['model'], 'player': i,
            'posterior_mean': float(mu), 'posterior_variance': float(variance),
            'shortfall': float((mu - value) / width),
            'estimate_valid': est['valid'], 'bid_valid': bid['valid'],
            'estimate_error': float(abs(F(est['value']) - mu) / width) if est['valid'] else None,
            'realized_estimate_error': float(abs(F(est['value']) - value) / width) if est['valid'] else None,
            'bid_minus_posterior': float((F(bid['value']) - mu) / width)
                if bid['valid'] and not bid['abstain'] else None,
            'scores': r['scores'], 'percentiles': r['percentiles']})
    if not valid:
        return result
    active = [(i, F(f['value'])) for i, f in enumerate(fields) if not f['abstain']]
    result['sale'] = bool(active)
    result['winner_weights'] = [0.0] * len(players)
    if not active:
        return result
    highest = max(b for _, b in active)
    winners = [i for i, b in active if b == highest]
    weights = [F(1, len(winners)) if i in winners else F(0) for i in range(len(players))]
    result.update(winning_bid=float(highest), loss=highest > value,
                  loss_magnitude=float(max(F(0), highest - value) / width),
                  winner_profit=float((value - highest) / width),
                  winner_weights=list(map(float, weights)),
                  winner_shortfall=float(sum(w * (F(row['posteriors'][i]['mean']) - value)
                                             for i, w in enumerate(weights)) / width))
    return result


def evaluate(run, data, output, crossing='all', conditions=None):
    cfg, meta, instances, scores = load_scores(run, data, conditions)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    models = sorted(meta['models'])
    counts = defaultdict(lambda: {'profiles': 0, 'valid': 0, 'sales': 0, 'losses': 0})
    count = 0
    with gzip.open(output / 'profiles.jsonl.gz', 'wt', compresslevel=3) as stream:
        for row in instances:
            for assignment in core.assignments(models, row['bidders'], crossing):
                players = [scores[(m, row['id'], i)] for i, m in enumerate(assignment)]
                rec = profile(row, players, cfg)
                write_row(stream, rec)
                group = counts[(row['name'], 'self' if rec['self_play'] else 'mixed')]
                group['profiles'] += 1
                group['valid'] += int(rec['valid'])
                group['sales'] += int(rec['sale'] is True)
                group['losses'] += int(rec['loss'] is True)
                count += 1
    (output / 'evaluation_manifest.json').write_bytes(core.json_bytes({
        'schema': core.SCHEMA, 'dataset_sha256': meta['dataset_sha256'],
        'config': asdict(cfg), 'models': models, 'crossing': crossing,
        'conditions': sorted({r['name'] for r in instances}), 'profiles': count,
        'tie_handling': 'integrate uniform tie-breaking probabilities',
        'normalization': 'UQ midrank percentiles within model and condition, pooling roles',
        'counts': [{'condition': c, 'group': g, **v} for (c, g), v in counts.items()]}))
    return {'profiles': count, 'output': str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    gen = sub.add_parser('generate', help='generate a local dataset, no model calls')
    gen.add_argument('--config', type=Path)
    gen.add_argument('--instances', type=int)
    gen.add_argument('--seed', type=int)
    gen.add_argument('--split')
    gen.add_argument('--output', type=Path, required=True)
    prep = sub.add_parser('prepare', help='write model-independent prompts into model run directories')
    prep.add_argument('--data', type=Path, required=True)
    prep.add_argument('--output', type=Path, required=True)
    prep.add_argument('--models', nargs='+', choices=core.MODELS, default=list(core.MODELS))
    run = sub.add_parser('run', help='call an already running vLLM server, resume missing responses')
    run.add_argument('--run', type=Path, required=True)
    run.add_argument('--model', choices=core.MODELS, required=True)
    run.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    run.add_argument('--concurrency', type=int, default=128)
    run.add_argument('--conditions', nargs='+')
    merge = sub.add_parser('merge', help='merge separate GPU run directories')
    merge.add_argument('--inputs', type=Path, nargs='+', required=True)
    merge.add_argument('--output', type=Path, required=True)
    score = sub.add_parser('score', help='parse responses and compute numeric and token UQ')
    score.add_argument('--data', type=Path, required=True)
    score.add_argument('--run', type=Path, required=True)
    score.add_argument('--model', choices=core.MODELS, required=True)
    score.add_argument('--conditions', nargs='+')
    nli = sub.add_parser('nli', help='optional NLI scoring on a machine with torch and transformers')
    nli.add_argument('--run', type=Path, required=True)
    nli.add_argument('--model', choices=core.MODELS, required=True)
    ev = sub.add_parser('evaluate', help='cross original responses and grade auction outcomes offline')
    ev.add_argument('--data', type=Path, required=True)
    ev.add_argument('--run', type=Path, required=True)
    ev.add_argument('--output', type=Path, required=True)
    ev.add_argument('--crossing', choices=('all', 'self'), default='all')
    ev.add_argument('--conditions', nargs='+')
    an = sub.add_parser('analyze', help='cluster-bootstrap UQ analysis, requires numpy')
    an.add_argument('--evaluation', type=Path, required=True)
    an.add_argument('--bootstrap', type=int, default=1000)
    an.add_argument('--seed', type=int, default=0)
    an.add_argument('--scorers', nargs='+', default=['estimate_agreement', 'bid_agreement',
                     'response_lnsp', 'response_negent_mean'])
    args = parser.parse_args()
    if args.command == 'generate':
        cfg = core.Config.load(args.config, instances=args.instances, seed=args.seed, split=args.split)
        result = core.generate(cfg, args.output)
        print(json.dumps(result['workload']['totals'], indent=2))
    elif args.command == 'prepare':
        result = prepare(args.data, args.output, args.models)
        print(f"Prepared {result['n_prompts_per_model']} prompts per model")
    elif args.command == 'run':
        if args.concurrency < 1:
            parser.error('concurrency must be positive')
        run_model(args)
    elif args.command == 'merge':
        print(json.dumps(merge_runs(args.inputs, args.output), indent=2))
    elif args.command == 'score':
        print(json.dumps(score_model(args.run, args.data, args.model, args.conditions), indent=2))
    elif args.command == 'nli':
        score_nli(args.run, args.model)
    elif args.command == 'evaluate':
        print(json.dumps(evaluate(args.run, args.data, args.output, args.crossing, args.conditions), indent=2))
    elif args.command == 'analyze':
        from analysis import analyze
        if args.bootstrap < 1:
            parser.error('bootstrap must be positive')
        print(json.dumps(analyze(args.evaluation, args.bootstrap, args.seed, args.scorers), indent=2))


if __name__ == '__main__':
    main()

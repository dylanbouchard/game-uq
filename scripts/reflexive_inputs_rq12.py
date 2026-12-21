#!/usr/bin/env python3
"""Reflexive (P(True), verbalized confidence) inputs for every RQ1 and RQ2 original response.

  python3 scripts/reflexive_inputs_rq12.py [--models KEY ...]

Writes results/uq_audit/reflexive/<model>/inputs.jsonl.gz in the format of
experiments/common_value_auctions/reflexive.py (run it there with `run`), one row per original
and task. Ids:
  rq1|<id>                         RQ1 originals (sample 0 of the sources in auroc_v1 whitebox)
  rq2s|<id>                        RQ2 single-turn originals (merged singleturn slim, sample 0)
  rq2m|<trajectory>|<turn>|<player>  RQ2 multi-turn self-play originals (sample 0)
Multi-turn prompts are rebuilt by replaying each trajectory from its stored originals exactly as
multiturn.py did; every rebuilt prompt must match the stored messages_sha256.
"""
import argparse
import gzip
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RQ1 = ROOT / 'results' / 'individual_optimality'
RQ2 = ROOT / 'results' / 'equilibrium_attainment' / 'full_v1'
OUT = ROOT / 'results' / 'uq_audit' / 'reflexive'
MODELS = {'qwen3_8b': 'Qwen/Qwen3-8B', 'gpt_oss_20b': 'openai/gpt-oss-20b', 'gemma_4_12b_it': 'google/gemma-4-12B-it',
          'nemotron_nano_9b_v2': 'nvidia/NVIDIA-Nemotron-Nano-9B-v2', 'phi_4': 'microsoft/phi-4'}

spec = importlib.util.spec_from_file_location('rq3_reflexive', ROOT / 'experiments/common_value_auctions/reflexive.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
sys.path.insert(0, str(ROOT / 'experiments' / 'equilibrium_attainment'))
sys.path.insert(0, str(ROOT / 'scripts'))
import games as G  # noqa: E402
import prompts as P  # noqa: E402
from multiturn import msg_hash, realize  # noqa: E402
from singleturn import load_instances  # noqa: E402


def gz(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def content(row):
    return row['response']['choices'][0]['message'].get('content') or ''


def rq1(key):
    src = json.loads((RQ1 / 'auroc_v1' / key / 'whitebox' / 'whitebox_auroc.json').read_text())['sources']
    out = []
    for responses, _, games in src:
        games = set(games.split(','))
        prompts = {r['id']: r['messages'] for r in map(json.loads, open(ROOT / Path(responses).parent / 'prompts.jsonl'))}
        for r in gz(ROOT / responses):
            if r.get('sample', 0) == 0 and r['game'] in games:
                out.append(('rq1|' + r['id'], prompts[r['id']], content(r)))
    ids = {x[0] for x in out}
    want = {'rq1|' + r['id'] for r in gz(RQ1 / 'auroc_v1' / key / 'whitebox' / 'whitebox_scores.jsonl.gz')}
    assert len(ids) == len(out) and ids == want, (key, len(ids), len(want))
    return out


def rq2_single(key):
    prompts = {}
    for path in (RQ2 / 'parts').glob('*/singleturn/*/prompts.jsonl'):
        for r in map(json.loads, open(path)):
            assert prompts.setdefault(r['id'], r['messages']) == r['messages']
    out = [('rq2s|' + r['id'], prompts[r['id']], content(r))
           for r in gz(RQ2 / 'merged' / 'singleturn' / key / 'slim.jsonl.gz') if int(r['sample']) == 0]
    assert len({x[0] for x in out}) == len(out)
    return out


def rq2_multi(key):
    d = RQ2 / 'merged' / 'multiturn' / f'{key}__{key}'
    cfg = json.loads((d / 'generation_config.json').read_text())
    instances, _ = load_instances(ROOT / cfg['data'])
    seen, kept = {}, []
    for r in instances:
        seen[r['family']] = seen.get(r['family'], 0) + 1
        if seen[r['family']] <= cfg['limit_per_family']:
            kept.append(r)
    store = {(r['trajectory'], int(r['turn']), int(r['player'])): r
             for r in gz(d / 'slim.jsonl.gz') if int(r['sample']) == 0}
    out = []
    for inst in kept:
        dec = G.decode_instance(inst)
        a0 = dec['initial_profile']
        history = [{'profile': a0, 'payoffs': [G.payoff(inst['family'], inst['parameters'], i, a0) for i in range(2)], 'kept': []}]
        for turn in range(1, cfg['horizon'] + 1):
            parsed = []
            for player in range(2):
                msgs = P.multi_turn(inst['family'], inst['parameters'], player, history, turn, cfg['horizon'])
                row = store[(inst['id'], turn, player)]
                if msg_hash(msgs) != row['messages_sha256']:
                    raise ValueError(f'rebuilt prompt differs: {key} {inst["id"]} {turn} {player}')
                text = content(row)
                out.append((f'rq2m|{inst["id"]}|{turn}|{player}', msgs, text))
                raw, strategy, err = P.parse(inst['family'], inst['parameters'], player, text)
                parsed.append({'answer': raw, 'strategy': strategy, 'error': err})
            profile, payoffs, kept_players = realize(inst['family'], inst['parameters'], history[-1]['profile'], parsed)
            history.append({'profile': profile, 'payoffs': payoffs, 'kept': kept_players})
    assert len(out) == len(store), (key, len(out), len(store))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=list(MODELS))
    args = ap.parse_args()
    for key in args.models:
        model = MODELS[key]
        items = rq1(key) + rq2_single(key) + rq2_multi(key)
        path = OUT / key / 'inputs.jsonl.gz'
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path.with_suffix('.tmp'), 'wt') as f:
            for index, (rid, messages, answer) in enumerate(items):
                for task in R.TASKS:
                    f.write(json.dumps({'id': rid, 'task': task, 'index': index, 'seed': R.TASK_SEED[task] + index,
                                        'model': model, 'max_tokens': R.TASKS[task],
                                        'messages': R.task_messages(task, messages, answer, model)}) + '\n')
        path.with_suffix('.tmp').replace(path)
        counts = {p: sum(x[0].startswith(p + '|') for x in items) for p in ('rq1', 'rq2s', 'rq2m')}
        print(json.dumps({'model': key, 'originals': len(items), **counts, 'calls': 2 * len(items)}), flush=True)


if __name__ == '__main__':
    main()

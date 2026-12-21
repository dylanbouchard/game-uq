#!/usr/bin/env python3
"""Score the RQ1/RQ2 reflexive responses: P(True) and verbalized confidence per original.

  python3 scripts/reflexive_scores_rq12.py [--models KEY ...]

Reads results/uq_audit/reflexive/<model>/{inputs,responses}.jsonl.gz (scripts/reflexive_inputs_rq12.py,
then experiments/common_value_auctions/reflexive.py run) and writes
results/uq_audit/reflexive/<model>/scores.jsonl.gz with one row per original id:
ptrue, verbalized (None when the reply has no usable verdict or probability), and the reply texts.
The score definitions are those of the RQ3 pass (reflexive.ptrue_score, reflexive.verbalized_score).
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'uq_audit' / 'reflexive'
spec = importlib.util.spec_from_file_location('rq3_reflexive', ROOT / 'experiments/common_value_auctions/reflexive.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
MODELS = ['qwen3_8b', 'gpt_oss_20b', 'gemma_4_12b_it', 'nemotron_nano_9b_v2', 'phi_4']


def gz(path):
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)


def load(key):
    """{id: {'ptrue': float, 'verbalized': float or None}} for one model."""
    return {r['id']: r for r in gz(OUT / key / 'scores.jsonl.gz')}


def score(key):
    d = OUT / key
    expected = {(r['id'], r['task']) for r in gz(d / 'inputs.jsonl.gz')}
    records = {}
    for r in gz(d / 'responses.jsonl.gz'):
        k = (r['id'], r['task'])
        if k in records:
            raise ValueError(f'duplicate reflexive response {k}')
        records[k] = r
    if set(records) != expected:
        raise ValueError(f'{key}: {len(expected - set(records))} reflexive responses missing')
    ids = sorted({k[0] for k in expected})
    missing = {'ptrue': 0, 'verbalized': 0}
    with gzip.open(d / 'scores.jsonl.tmp', 'wt') as f:
        for i in ids:
            row = {'id': i, 'ptrue': R.ptrue_score(records[(i, 'ptrue')]),
                   'verbalized': R.verbalized_score(records[(i, 'verbalized')]['text']),
                   'ptrue_text': records[(i, 'ptrue')]['text'], 'verbalized_text': records[(i, 'verbalized')]['text']}
            for t in missing:
                missing[t] += row[t] is None
            f.write(json.dumps(row) + '\n')
    (d / 'scores.jsonl.tmp').replace(d / 'scores.jsonl.gz')
    prov = {'inputs_sha256': hashlib.sha256((d / 'inputs.jsonl.gz').read_bytes()).hexdigest(),
            'responses_sha256': hashlib.sha256((d / 'responses.jsonl.gz').read_bytes()).hexdigest(),
            'originals': len(ids), 'missing': missing}
    (d / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    return {'model': key, **prov}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=MODELS)
    for key in ap.parse_args().models:
        print(json.dumps(score(key)), flush=True)


if __name__ == '__main__':
    main()

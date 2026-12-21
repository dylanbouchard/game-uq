"""Merge reflexive response files that pods wrote for parts of one model's inputs.

Usage: python3 scripts/reflexive_merge_parts.py MODEL_KEY PART.jsonl.gz [PART.jsonl.gz ...]
Writes results/uq_audit/reflexive/<MODEL_KEY>/responses.jsonl.gz in input order, one record per
(id, task). A part cut off while being written (its run was stopped) is read up to its last
whole record. Fails if any input has no response.
"""
import gzip
import json
import sys
from pathlib import Path

key, parts = sys.argv[1], sys.argv[2:]
d = Path('results/uq_audit/reflexive') / key
inputs = [json.loads(line) for line in gzip.open(d / 'inputs.jsonl.gz', 'rt')]
want = {(r['id'], r['task']) for r in inputs}
got = {}
for p in parts:
    n = 0
    with gzip.open(p, 'rt') as f:
        try:
            for line in f:
                r = json.loads(line)
                k = (r['id'], r['task'])
                if k in want:
                    got.setdefault(k, r)
                    n += 1
        except (EOFError, json.JSONDecodeError):
            print(f'{p}: cut-off end ignored', file=sys.stderr)
    print(f'{p}: {n} records', file=sys.stderr)
missing = [k for k in [(r['id'], r['task']) for r in inputs] if k not in got]
if missing:
    sys.exit(f'{len(missing)} inputs without a response, e.g. {missing[:3]}')
with gzip.open(d / 'responses.jsonl.gz', 'wt') as f:
    for r in inputs:
        f.write(json.dumps(got[r['id'], r['task']]) + '\n')
print(f'wrote {len(inputs)} records to {d / "responses.jsonl.gz"}', file=sys.stderr)

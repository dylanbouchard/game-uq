#!/usr/bin/env python3
"""Stream and validate the raw generation artifact; retain failed/truncated answers."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def audit(root):
    config = json.loads((root / 'generation_config.json').read_text())
    prompt_bytes = (root / 'prompts.jsonl').read_bytes()
    assert hashlib.sha256(prompt_bytes).hexdigest() == config['prompts_sha256']
    prompts = {r['id']: (i, r['game']) for i, r in enumerate(
        json.loads(l) for l in prompt_bytes.splitlines())}
    samples = config.get('samples', [config.get('sample', 0)])
    expected = {(pid, s): v for pid, v in prompts.items() for s in samples}
    seen, games, finishes = set(), Counter(), Counter()
    tokens_total, missing_answer = 0, 0
    coverage = Counter()
    with gzip.open(root / 'responses.jsonl.gz', 'rt') as f:
        for line in f:
            r = json.loads(line)
            key = (r['id'], r['sample'])
            assert key in expected and key not in seen
            index, game = expected[key]
            assert r['game'] == game and r['seed'] == 42 + index + 1_000_000 * r['sample']
            assert r['response']['model'] == config['settings']['model']
            choice = r['response']['choices'][0]
            tokens = choice['logprobs']['content']
            assert tokens and all(t['logprob'] is not None and len(t['top_logprobs']) >= r.get('requested_top_logprobs', 50)
                                  for t in tokens)
            assert all(a.get('logprob') is not None for t in tokens for a in t['top_logprobs'])
            seen.add(key); games[game] += 1; finishes[choice['finish_reason']] += 1
            tokens_total += len(tokens)
            coverage[min(len(t['top_logprobs']) for t in tokens)] += 1
            missing_answer += 'ANSWER:' not in (choice['message'].get('content') or '')
    digest = hashlib.sha256()
    with (root / 'responses.jsonl.gz').open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    report = {'expected': len(expected), 'saved': len(seen), 'counts': dict(games),
              'finish_reasons': dict(finishes), 'missing_answer_tag': missing_answer,
              'tokens_with_logprobs': tokens_total, 'responses_by_min_top_logprobs': dict(coverage),
              'samples': samples, 'missing_ids': sorted(f'{i}#{s}' for i, s in set(expected) - seen),
              'responses_sha256': digest.hexdigest(), 'complete': len(seen) == len(expected)}
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    if not audit(args.directory)['complete']:
        raise SystemExit(1)

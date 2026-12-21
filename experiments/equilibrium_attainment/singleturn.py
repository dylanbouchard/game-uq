"""Prepare RQ2 single-turn prompts: one per (instance, player role).

  python3 experiments/equilibrium_attainment/singleturn.py --data experiments/equilibrium_attainment/pilot \
      --output results/equilibrium_attainment/pilot_v1/singleturn/prompts

Then generate with the RQ1 runner, one directory per model (copy prompts.jsonl and sources.json in):

  python3 scripts/generate_originals.py run --directory DIR --model MODEL --samples 0 [1 2 3 4 5]

Prompt ids are '<instance id>__p1' and '<instance id>__p2'; the 'game' field is the family.
Seeds follow the RQ1 rule (42 + prompt index + 1000000 * sample), so the two roles of an
instance, and every model, are generated independently.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import games as G  # noqa: E402
import prompts as P  # noqa: E402


def load_instances(data):
    manifest = json.loads((data / 'manifest.json').read_text())
    out, sources = [], {}
    for family in G.FAMILIES:
        raw = (data / f'{family}.jsonl').read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != manifest['families'][family]['sha256']:
            raise ValueError(f'dataset hash mismatch: {family}')
        rows = [json.loads(line) for line in raw.splitlines()]
        assert len(rows) == manifest['families'][family]['count']
        out += rows
        sources[family] = {'sha256': digest, 'count': len(rows)}
    return out, sources


def main(args):
    instances, sources = load_instances(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [{'id': f"{r['id']}__p{i + 1}", 'game': r['family'],
             'messages': P.single_turn(r['family'], r['parameters'], i)}
            for r in instances for i in range(2)]
    assert len({r['id'] for r in rows}) == len(rows)
    (args.output / 'prompts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (args.output / 'sources.json').write_text(json.dumps(
        {'data': str(args.data), 'families': sources}, indent=2) + '\n')
    print(f'{len(rows)} prompts in {args.output}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    main(ap.parse_args())

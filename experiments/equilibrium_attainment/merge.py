"""Assemble the full RQ2 run from the per-pod parts, by the frozen ownership table.

  python3 experiments/equilibrium_attainment/merge.py [--parts PARTS] [--output RUN] [--allow-missing]

Generation was split across pods by (model, game family). Each part directory holds slim files
(extract.py) whose rows may include families owned by another part (e.g. 1,000 Qwen normal-form
single-turn responses generated on pod1 before the split). This script copies, for every
(setting, model, family), only the rows of the part that owns it into
<RUN>/{singleturn/KEY, multiturn/KEY__KEY}/slim.jsonl.gz, plus the multi-turn
trajectories.jsonl (filtered the same way) and generation_config.json. The raw files stay in
the parts. A manifest (merge_manifest.json) records source files, their sha256 and row counts.
Ownership never depends on results.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

MODELS = ['qwen3_8b', 'gpt_oss_20b', 'gemma_4_12b_it', 'nemotron_nano_9b_v2', 'phi_4']
FAMILIES = ['cournot', 'bertrand', 'normal_form']
# OWNER[model][family] -> part folder under PARTS (same for single-turn and multi-turn).
OWNER = {
    'qwen3_8b': {'normal_form': 'pod2', 'cournot': 'pod1', 'bertrand': 'pod1'},
    'gpt_oss_20b': {'normal_form': 'pod2', 'cournot': 'pod2_cb', 'bertrand': 'pod2_cb'},
    'nemotron_nano_9b_v2': {'normal_form': 'pod2', 'cournot': 'pod2_cb', 'bertrand': 'pod2_cb'},
    'phi_4': {'normal_form': 'pod2', 'cournot': 'redo_pod2', 'bertrand': 'redo_pod2'},
    'gemma_4_12b_it': {f: 'redo_pod1' for f in FAMILIES},
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def family_of(r):
    return r.get('family') or r.get('game')


def main(a):
    manifest = {'ownership': OWNER, 'units': {}}
    missing = []
    for setting in ('singleturn', 'multiturn'):
        for m in MODELS:
            unit = m if setting == 'singleturn' else f'{m}__{m}'
            out_dir = a.output / setting / unit
            sources = {}
            for fam in FAMILIES:
                src = a.parts / OWNER[m][fam] / setting / unit
                if not (src / 'slim.jsonl.gz').exists():
                    missing.append(f'{setting}/{unit}/{fam} ({src})')
                    continue
                sources.setdefault(src, []).append(fam)
            if not sources:
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            counts, files = {}, {}
            tmp = out_dir / 'slim.jsonl.tmp'
            with gzip.open(tmp, 'wt', compresslevel=3) as fout:
                for src, fams in sources.items():
                    f = src / 'slim.jsonl.gz'
                    files[str(f)] = {'sha256': sha(f), 'families': fams}
                    with gzip.open(f, 'rt') as fin:
                        for line in fin:
                            fam = family_of(json.loads(line))
                            if fam in fams:
                                fout.write(line)
                                counts[fam] = counts.get(fam, 0) + 1
            tmp.replace(out_dir / 'slim.jsonl.gz')
            if setting == 'multiturn':
                cfgs = {(s / 'generation_config.json').read_text() for s in sources}
                cfg = json.loads(next(iter(cfgs)))
                (out_dir / 'generation_config.json').write_text(json.dumps(
                    {**cfg, 'families': sorted(f for fs in sources.values() for f in fs),
                     'merged_from': [str(s) for s in sources]}, indent=2))
                with open(out_dir / 'trajectories.jsonl', 'w') as fout:
                    for src, fams in sources.items():
                        for line in open(src / 'trajectories.jsonl'):
                            if json.loads(line)['family'] in fams:
                                fout.write(line)
            manifest['units'][f'{setting}/{unit}'] = {'rows_by_family': counts, 'sources': files}
            print(f'{setting}/{unit}: {counts}')
    manifest['missing'] = missing
    (a.output / 'merge_manifest.json').write_text(json.dumps(manifest, indent=2))
    if missing:
        print('MISSING (not yet available):\n  ' + '\n  '.join(missing))
        if not a.allow_missing:
            raise SystemExit(1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', type=Path, default=Path('results/equilibrium_attainment/full_v1/parts'))
    ap.add_argument('--output', type=Path, default=Path('results/equilibrium_attainment/full_v1/merged'))
    ap.add_argument('--allow-missing', action='store_true')
    main(ap.parse_args())

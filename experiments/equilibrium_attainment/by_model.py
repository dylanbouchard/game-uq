"""Per-model macro AUROC for multi-turn (repeated) equilibrium attainment, for the main RQ2 table.

  uv run --with numpy python experiments/equilibrium_attainment/by_model.py \
      --run results/equilibrium_attainment/full_v1/merged [--bootstrap 1000] [--seed 0]

For each model, the macro over its three self-play cells (one per game family) of outcome rq2b,
for every scorer and joint aggregation. Intervals use the same paired cluster-bootstrap draws as
joint.py and paper_analysis.py (same seed, per-family multinomial draws over game instances), so
the 15-cell macro reproduces <run>/evaluation/auroc_macro.json; this is checked before writing.
A cell with a single class is undefined and left out of its model's macro; cells with fewer than
J.MIN_CLASS observations in either class are flagged. Writes <run>/evaluation/paper/rq2b_by_model.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint as J  # noqa: E402
import paper_analysis as PA  # noqa: E402

OUTCOME = 'rq2b'


def main(args):
    ev = args.run / 'evaluation'
    scores = J.read_scores(ev / 'response_scores.jsonl.gz')
    profiles = J.read(ev / 'singleturn_profiles.jsonl.gz')
    turns = J.read(ev / 'multiturn_turns.jsonl.gz')
    obs, available = PA.build(scores, profiles, turns)
    E = PA.Evaluator(obs, PA.make_draws(obs, args.bootstrap, args.seed))
    stored = {(m['outcome'], m['scorer'], m['score']): m
              for m in json.loads((ev / 'auroc_macro.json').read_text())['macro']}

    units = sorted({u for o, f, u in E.cells if o == OUTCOME})
    fams = sorted({f for o, f, u in E.cells if o == OUTCOME})
    by_model, worst = {}, 0.0
    for unit in units:
        model = unit.split('__')[0]
        rows = {f: E.cells[(OUTCOME, f, unit)] for f in fams}
        n = sum(len(r) for r in rows.values())
        pos = sum(sum(bool(x['y']) for x in r) for r in rows.values())
        k_pos = {f: sum(bool(x['y']) for x in r) for f, r in rows.items()}
        defined = [f for f in fams if 0 < k_pos[f] < len(rows[f])]
        flagged = [f for f in defined if min(k_pos[f], len(rows[f]) - k_pos[f]) < J.MIN_CLASS]
        entry = {'unit': unit, 'n': n, 'positives': pos, 'cells': len(fams), 'defined_cells': len(defined),
                 'flagged_cells': len(flagged), 'scores': {}}
        for scorer in available:
            for kind in PA.JOINT_KINDS:
                cs = [E.cell(OUTCOME, f, unit, scorer, kind) for f in fams if rows[f]]
                cs = [c for c in cs if c['auroc'] is not None]
                if not cs:
                    entry['scores'][f'{scorer}|{kind}'] = {'auroc': None, 'ci95': None, 'defined_cells': 0,
                                                          'flagged_cells': 0}
                    continue
                mat = np.vstack([c['boot'] for c in cs])
                entry['scores'][f'{scorer}|{kind}'] = {
                    'auroc': float(np.mean([c['auroc'] for c in cs])),
                    'ci95': J.interval(np.nanmean(mat, axis=0)),
                    'defined_cells': len(cs), 'flagged_cells': sum(c['flag'] for c in cs)}
        by_model[model] = entry
    # Check: the macro over all defined cells reproduces joint.py.
    for scorer in available:
        for kind in PA.JOINT_KINDS:
            m, ref = E.macro(OUTCOME, scorer, kind), stored.get((OUTCOME, scorer, kind))
            if m and ref:
                worst = max(worst, abs(m['auroc'] - ref['auroc']), abs(m['ci95'][0] - ref['ci95'][0]),
                            abs(m['ci95'][1] - ref['ci95'][1]))
    assert worst < 1e-9, f'15-cell macro does not reproduce auroc_macro.json (max abs diff {worst})'
    out = ev / 'paper' / 'rq2b_by_model.json'
    out.write_text(json.dumps({'outcome': OUTCOME, 'bootstrap': args.bootstrap, 'seed': args.seed,
                               'min_class': J.MIN_CLASS, 'reproduction_max_abs_diff': worst,
                               'by_model': by_model}, indent=1) + '\n')
    print(f'{len(by_model)} models, reproduction max abs diff {worst:.2e} -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

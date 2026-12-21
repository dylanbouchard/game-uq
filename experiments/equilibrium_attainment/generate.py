"""Generate frozen RQ2 game instances (standard library only).

  python3 experiments/equilibrium_attainment/generate.py --split pilot   # 100 per family
  python3 experiments/equilibrium_attainment/generate.py --split full    # 500 per family (multi-turn: first 300)

The two splits use different fixed seeds, so the full dataset is generated independently of the
pilot. Run the full split only after the design is frozen (see experiment_plan.md). Each record:
id, family, parameters, nash (exact), nash_payoffs, initial_profile (multi-turn start, never an
equilibrium), with exact values as ints or 'p/q' strings. Every instance is validated
independently of the closed-form solver before it is written; see validate().
"""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import games as G  # noqa: E402

ROOT = Path(__file__).resolve().parent
# Full experiment (frozen 2026-12-04 after the pilot review): 500 instances per family for
# single-turn; multi-turn uses the first 300 instances of each family in generation order (a rule
# fixed before generation, independent of any model behaviour).
SPLITS = {'pilot': {'n': 100, 'seed': 20261204, 'multiturn_n': 100},
          'full': {'n': 500, 'seed': 20261205, 'multiturn_n': 300}}


def validate(family, p, eq):
    """Checks that do not trust the closed-form best responses or equilibrium."""
    if family == 'normal_form':
        M = p['payoffs']
        cells = [(x, s) for x in range(4) for s in range(4)
                 if all(M[0][x][s] > M[0][z][s] for z in range(4) if z != x)
                 and all(M[1][x][s] > M[1][x][t] for t in range(4) if t != s)]
        assert cells == [tuple(eq)], 'enumeration disagrees with the solver'
        return
    lo, hi = G.bounds(family, p)
    # Unique equilibrium: best-response maps are contractions (|slope| < 1).
    if family == 'cournot':
        slopes = [F(p['b'], 2 * (p['b'] + p['d'][i])) for i in range(2)]
    else:
        slopes = [F(p['gamma'], 2 * p['beta'][i]) for i in range(2)]
    assert max(slopes) < 1
    for i in range(2):
        # Equilibrium is a mutual best response, checked against a dense grid of deviations.
        u_eq = G.payoff(family, p, i, eq)
        assert u_eq > 0
        grid = [lo + (hi - lo) * F(k, 2000) for k in range(2001)]
        for x in grid:
            dev = (x, eq[1]) if i == 0 else (eq[0], x)
            assert G.payoff(family, p, i, dev) <= u_eq, 'grid deviation beats the equilibrium'
        # Best responses to the strategy-space ends lie inside the strategy space.
        for other in (lo, hi):
            br = G.best_response(family, p, i, other)
            assert lo <= br <= hi
        assert G.best_response(family, p, i, eq[1 - i]) == eq[i]


def generate(split):
    cfg = SPLITS[split]
    out = ROOT / split
    out.mkdir(exist_ok=True)
    manifest = {'split': split, 'seed': cfg['seed'], 'per_family': cfg['n'],
                'multiturn_per_family': cfg['multiturn_n'],
                'multiturn_rule': f"first {cfg['multiturn_n']} instances of each family in generation order",
                'primary_tolerance': str(G.PRIMARY_TOLERANCE),
                'tolerances': [str(t) for t in G.TOLERANCES], 'families': {}}
    for k, family in enumerate(G.FAMILIES):
        r = random.Random(f"{cfg['seed']}-{family}")
        rejected, rows, seen = Counter(), [], set()
        while len(rows) < cfg['n']:
            p, reason = G.GENERATORS[family](r)
            key = json.dumps(p, sort_keys=True)
            if reason is None and key in seen:
                reason = 'duplicate'
            if reason:
                rejected[reason] += 1
                continue
            seen.add(key)
            eq = G.nash(family, p)
            validate(family, p, eq)
            eq_pay = tuple(G.payoff(family, p, i, eq) for i in range(2))
            init = G.initial_profile(family, p, eq_pay, r, eq)
            rows.append({'id': f'{family}_{split}_{len(rows):04d}', 'family': family,
                         'parameters': p, 'nash': G.enc(eq), 'nash_payoffs': G.enc(eq_pay),
                         'initial_profile': G.enc(init)})
        data = ''.join(json.dumps(x) + '\n' for x in rows).encode()
        (out / f'{family}.jsonl').write_bytes(data)
        manifest['families'][family] = {'count': len(rows), 'rejections': dict(rejected),
                                        'sha256': hashlib.sha256(data).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', choices=SPLITS, required=True)
    generate(ap.parse_args().split)

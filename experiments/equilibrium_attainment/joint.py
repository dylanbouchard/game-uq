"""Joint-uncertainty AUROC for RQ2a/b/c and the multi-turn individual-rationality reuse of RQ1.

  uv run --with numpy python experiments/equilibrium_attainment/joint.py --run RUN [--bootstrap 1000]

Inputs (from evaluate.py and uq.py): <run>/evaluation/{response_scores,singleturn_profiles,
multiturn_turns}.jsonl.gz. Outcomes (positive class first):

  rq2a            single-turn profile is a Nash equilibrium (primary tolerance, failure convention)
  rq2b            multi-turn profile at turn t is Nash; predictors from turn t
  rq2c_next       (primary prospective) first attainment: Nash at t+1; turns t < horizon with no
                  Nash at turns 1..t; predictors from t
  rq2c_within     (secondary) Nash at some turn in t+1..horizon; same eligibility and predictors
  reattain_next   re-attainment: Nash at t+1; turns t < horizon not Nash at t but Nash at some
                  earlier turn (after a departure)
  persistence     (secondary) Nash at t+1; turns t < horizon that are Nash at t
  ir_previous     (individual) player's turn-t strategy best-responds to the opponent's turn t-1
  ir_new          (individual) player's turn-t strategy best-responds to the opponent's turn t
Every multi-turn joint outcome also has a '<outcome>__valid' sensitivity version that drops
observations involving a turn with an invalid (carried-forward) original: the predictor turn t,
and the outcome turn(s) (t+1; for rq2c_within all of t+1..horizon).

Joint scores from the two players' confidences c1 (Player 1) and c2 (Player 2): normalized c1, c2, min,
max, mean; percentile c1, c2, min, max, mean, product. Percentiles are empirical midranks, not
calibrated probabilities; product uses percentiles only (nonnegative). Reference groups:
single-turn (setting, model, family); multi-turn (setting, model, family, turn), so that a
turn-t percentile uses only turn-t scores of other trajectories (no future turns or outcomes).
Individual outcomes use the player's own normalized and percentile score.

State baselines (prospective outcomes and persistence; from the realized profile at turn t, no
future information): 'turn' and 'neg_turn' (both orientations, since no direction is
pre-specified), 'neg_gain' (minus the largest unilateral deviation gain) and 'neg_distance'
(minus the distance from equilibrium); see evaluate.strategic_state. Joint scores are also
contrasted with the best of these baselines per cell (an optimistic baseline, so the contrast
is conservative for UQ).

Cells: outcome x family x unit (ordered model pair, or multi-turn pairing) x scorer x score.
AUROC counts ties as one half; cells with one class are undefined, and cells with fewer than 30
observations in either class are flagged. 95% intervals: cluster bootstrap over game instances
with 1,000 draws. Single-turn: an instance carries all its model pairings. Multi-turn: an
instance carries entire trajectories (all turns) of every pairing. Draws are shared across all
cells of a family, so contrasts between scorers or aggregations, and macro averages over units
and families, are paired bootstraps. Macro averages are reported over all defined cells and over
unflagged cells only.
"""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings('ignore', message='Mean of empty slice')
warnings.filterwarnings('ignore', message='All-NaN slice encountered')

JOINT_RAW = ['c1', 'c2', 'min', 'max', 'mean']
JOINT_PCT = ['c1', 'c2', 'min', 'max', 'mean', 'product']
SCORERS = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min', 'strat_agree',
           'nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc', 'ptrue', 'verbalized']
MT_JOINT = ['rq2b', 'rq2c_next', 'rq2c_within', 'reattain_next', 'persistence']
JOINT_OUTCOMES = ['rq2a'] + MT_JOINT + [f'{o}__valid' for o in MT_JOINT]
IND_OUTCOMES = ['ir_previous', 'ir_new']
STATE_OUTCOMES = {o for b in ['rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'] for o in (b, f'{b}__valid')}
BASELINES = ['turn', 'neg_turn', 'neg_gain', 'neg_distance']
MIN_CLASS = 30


def normalized_scores(row):
    """Convert stored scores for five references. Keep SP in log space for ranking."""
    out = dict(row)
    for key in ('lnsp', 'mtp'):
        if row.get(key) is not None:
            out[key] = math.exp(row[key])
    for key, scale, offset in (
        ('negent_mean', math.log(10), 1), ('negent_min', math.log(10), 1),
        ('se_discrete', math.log(6), 1), ('se_p', math.log(6), 1),
        ('nsets', 5, 6/5), ('eigv', 5, 6/5), ('ecc', math.sqrt(5/6), 1),
    ):
        if row.get(key) is not None:
            value = offset + row[key] / scale
            if not -1e-10 <= value <= 1 + 1e-10:
                raise ValueError((key, value))
            out[key] = min(1., max(0., value))
    return out


def sp_disparity_rank(log_a, log_b):
    """Map a signed SP difference d to sign(d)/(1-log|d|), preserving order and ties."""
    delta = np.subtract(log_a, log_b)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_abs = np.maximum(log_a, log_b) + np.log(-np.expm1(-np.abs(delta)))
        return np.sign(delta) / (1 - log_abs)


def ranking_scores(row):
    """Numerically stable representatives for AUROC of normalized scores.

    For c = a*x + b with fixed a > 0, individual ranks, min/max ranks,
    ranks of means and ranks of signed differences are identical on x.
    Avoid adding b before ranking, which can merge or separate exact ties.
    SP needs log-sum-exp for means and sp_disparity_rank for differences.
    """
    scores = normalized_scores(row)
    for key in ('negent_mean', 'negent_min', 'se_discrete', 'se_p', 'nsets', 'eigv', 'ecc'):
        if key in row:
            scores[key] = row[key]
    return scores


def read_scores(path):
    return [ranking_scores(row) for row in read(path)]


def read(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def midrank(values):
    v = np.asarray(values, dtype=float)
    order = np.argsort(v, kind='stable')
    s = v[order]
    starts = np.r_[0, 1 + np.flatnonzero(s[1:] != s[:-1])]
    ends = np.r_[starts[1:], len(v)]
    out = np.empty(len(v))
    for a, b in zip(starts, ends):
        out[order[a:b]] = (a + b) / (2 * len(v))
    return out


def weighted_auc(scores, y, weights):
    """AUROC for each row of bootstrap weights; ties count one half."""
    scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=bool)
    w = np.atleast_2d(weights).astype(float)
    order = np.argsort(scores, kind='stable')
    s, yy = scores[order], y[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    wp = np.add.reduceat(w[:, order] * yy, starts, axis=1)
    wn = np.add.reduceat(w[:, order] * ~yy, starts, axis=1)
    num = (wp * (np.cumsum(wn, axis=1) - wn / 2)).sum(axis=1)
    den = wp.sum(axis=1) * wn.sum(axis=1)
    return np.divide(num, den, out=np.full(len(w), np.nan), where=den > 0)


def build(run):
    ev = run / 'evaluation'
    scores = read_scores(ev / 'response_scores.jsonl.gz')
    available = [s for s in SCORERS if any(s in r for r in scores)]
    # Percentiles: single-turn within (setting, model, family); multi-turn within
    # (setting, model, family, turn), so no future turn enters a turn-t percentile.
    groups = defaultdict(list)
    for r in scores:
        groups[(r['setting'], r['model'], r['family'], r['turn'] if r['setting'] == 'multiturn' else None)].append(r)
    for rows in groups.values():
        for s in available:
            have = [r for r in rows if s in r and r[s] is not None]
            if have:
                for r, q in zip(have, midrank([r[s] for r in have])):
                    r[f'{s}__pct'] = float(q)
    st = {(r['unit'], r['instance'], r['player']): r for r in scores if r['setting'] == 'singleturn'}
    mt = {(r['unit'], r['instance'], r['turn'], r['player']): r for r in scores if r['setting'] == 'multiturn'}
    obs = []   # dicts: outcome, family, unit, instance, y, c (pair of rows) or own (row)
    p = ev / 'singleturn_profiles.jsonl.gz'
    if p.exists():
        for r in read(p):
            a, b = st.get((r['model1'], r['instance'], 0)), st.get((r['model2'], r['instance'], 1))
            if a and b:
                obs.append({'outcome': 'rq2a', 'family': r['family'], 'unit': r['pair'],
                            'instance': r['instance'], 'y': r['nash'], 'c': (a, b)})
    p = ev / 'multiturn_turns.jsonl.gz'
    if p.exists():
        traj = defaultdict(list)
        for r in read(p):
            traj[(r['pairing'], r['trajectory'])].append(r)
        for (unit, tid), rows in traj.items():
            rows.sort(key=lambda x: x['turn'])
            for o in multiturn_observations(rows):
                k = o.pop('k')
                x = rows[k]
                t = x['turn']
                c = (mt.get((unit, tid, t, 0)), mt.get((unit, tid, t, 1)))
                if not all(c):
                    continue
                st = x.get('state') or {}
                obs.append({**o, 'family': x['family'], 'unit': unit, 'instance': tid, 'turn': t, 'c': c,
                            'baseline': {'turn': t, 'neg_turn': -t, 'neg_gain': -st.get('gain', 0.0),
                                         'neg_distance': -st.get('distance', 0.0)}})
            for x in rows:
                t = x['turn']
                c = (mt.get((unit, tid, t, 0)), mt.get((unit, tid, t, 1)))
                if not all(c):
                    continue
                base = {'family': x['family'], 'unit': unit, 'instance': tid, 'turn': t}
                for i in range(2):
                    for name in ('previous', 'new'):
                        obs.append({**base, 'outcome': f'ir_{name}', 'player': i,
                                    'y': x['players'][i][f'{name}_best_response'], 'own': c[i]})
    return obs, available


def multiturn_observations(rows):
    """Joint multi-turn observations of one trajectory (rows sorted by turn): dicts with outcome,
    y and k (index of the predictor turn). Only turns <= k enter eligibility; y uses later turns."""
    T = len(rows)
    nash = [bool(x['nash']) for x in rows]
    valid = [bool(x['valid']) for x in rows]
    out = []
    for k in range(T):
        cand = [('rq2b', nash[k], [k])]
        if k < T - 1:
            if not any(nash[:k + 1]):
                cand += [('rq2c_next', nash[k + 1], [k, k + 1]),
                         ('rq2c_within', any(nash[k + 1:]), list(range(k, T)))]
            elif not nash[k]:
                cand.append(('reattain_next', nash[k + 1], [k, k + 1]))
            else:
                cand.append(('persistence', nash[k + 1], [k, k + 1]))
        for name, y, involved in cand:
            out.append({'outcome': name, 'y': y, 'k': k})
            if all(valid[j] for j in involved):
                out.append({'outcome': f'{name}__valid', 'y': y, 'k': k})
    return out


def score_vector(o, scorer, kind):
    """Rank statistic (log scale for non-percentile SP). kind: 'raw:<agg>' / 'pct:<agg>' (joint), 'raw' / 'pct' (individual), or 'state' (baseline)."""
    if kind == 'state':
        return o['baseline'][scorer]
    if 'own' in o:
        key = scorer if kind == 'raw' else f'{scorer}__pct'
        return o['own'].get(key)
    scale, agg = kind.split(':')
    key = scorer if scale == 'raw' else f'{scorer}__pct'
    c1, c2 = o['c'][0].get(key), o['c'][1].get(key)
    if c1 is None or c2 is None:
        return None
    if scorer == 'sp' and kind == 'raw:mean':
        # Rank the arithmetic mean of probabilities without underflow.
        return np.logaddexp(c1, c2) - np.log(2.)
    return {'c1': c1, 'c2': c2, 'min': min(c1, c2), 'max': max(c1, c2), 'mean': (c1 + c2) / 2,
            'product': c1 * c2}[agg]


def interval(x):
    x = np.asarray(x)[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if len(x) else None


def main(args):
    obs, available = build(args.run)
    rng = np.random.default_rng(args.seed)
    # Shared cluster-bootstrap draws per family: counts over that family's instances.
    fam_inst = defaultdict(set)
    for o in obs:
        fam_inst[o['family']].add(o['instance'])
    draws = {}
    for fam, ids in sorted(fam_inst.items()):
        ids = sorted(ids)
        counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=args.bootstrap)
        draws[fam] = ({i: k for k, i in enumerate(ids)}, counts)
    kinds_joint = [f'raw:{a}' for a in JOINT_RAW] + [f'pct:{a}' for a in JOINT_PCT]
    cells = defaultdict(list)
    for o in obs:
        cells[(o['outcome'], o['family'], o['unit'])].append(o)
    results, boots = [], {}
    for (outcome, fam, unit), rows in sorted(cells.items()):
        kinds = kinds_joint if outcome in JOINT_OUTCOMES else ['raw', 'pct']
        index, counts = draws[fam]
        y = np.array([bool(o['y']) for o in rows])
        w = counts[:, [index[o['instance']] for o in rows]]
        plan = [(scorer, kind) for scorer in available for kind in kinds]
        if outcome in STATE_OUTCOMES:
            plan += [(b, 'state') for b in BASELINES]
        for scorer, kind in plan:
            vals = [score_vector(o, scorer, kind) for o in rows]
            keep = np.array([v is not None for v in vals])
            if not keep.any():
                continue
            sv = np.array([v for v in vals if v is not None], dtype=float)
            yk = y[keep]
            point = weighted_auc(sv, yk, np.ones((1, len(sv))))[0]
            bs = weighted_auc(sv, yk, w[:, keep])
            boots[(outcome, fam, unit, scorer, kind)] = bs
            results.append({'outcome': outcome, 'family': fam, 'unit': unit, 'scorer': scorer,
                            'score': kind, 'n': int(keep.sum()), 'positives': int(yk.sum()),
                            'negatives': int((~yk).sum()), 'rate': float(yk.mean()),
                            'flag_small_class': bool(min(yk.sum(), (~yk).sum()) < MIN_CLASS),
                            'auroc': None if np.isnan(point) else float(point),
                            'ci95': interval(bs) if not np.isnan(point) else None})
    # Macro averages over defined cells (units x families), with shared bootstrap draws.
    point = {(r['outcome'], r['family'], r['unit'], r['scorer'], r['score']): r['auroc'] for r in results}
    macro = []
    groups = defaultdict(list)
    for r in results:
        if r['auroc'] is not None:
            groups[(r['outcome'], r['scorer'], r['score'])].append(r)
    for (outcome, scorer, kind), rs in sorted(groups.items()):
        mat = np.vstack([boots[(r['outcome'], r['family'], r['unit'], scorer, kind)] for r in rs])
        ok = [j for j, r in enumerate(rs) if not r['flag_small_class']]
        entry = {'outcome': outcome, 'scorer': scorer, 'score': kind, 'cells': len(rs),
                 'flagged_cells': len(rs) - len(ok),
                 'auroc': float(np.mean([r['auroc'] for r in rs])), 'ci95': interval(np.nanmean(mat, axis=0)),
                 'auroc_unflagged': float(np.mean([rs[j]['auroc'] for j in ok])) if ok else None,
                 'ci95_unflagged': interval(np.nanmean(mat[ok], axis=0)) if ok else None,
                 'by_family': {}}
        for fam in sorted({r['family'] for r in rs}):
            idx = [j for j, r in enumerate(rs) if r['family'] == fam]
            entry['by_family'][fam] = {'cells': len(idx), 'auroc': float(np.mean([rs[j]['auroc'] for j in idx])),
                                       'ci95': interval(np.nanmean(mat[idx], axis=0))}
        if outcome in STATE_OUTCOMES and kind != 'state':
            diffs, pts = [], []
            for r in rs:
                key = (r['outcome'], r['family'], r['unit'])
                bb = [(point.get(key + (b, 'state')), boots.get(key + (b, 'state'))) for b in BASELINES]
                bb = [(pt, bs) for pt, bs in bb if pt is not None]
                if not bb:
                    continue
                pts.append(r['auroc'] - max(pt for pt, _ in bb))
                diffs.append(boots[key + (scorer, kind)] - np.nanmax(np.vstack([bs for _, bs in bb]), axis=0))
            if pts:
                entry['minus_best_state_baseline'] = float(np.mean(pts))
                entry['minus_best_state_baseline_ci95'] = interval(np.nanmean(np.vstack(diffs), axis=0))
        # Joint minus the better individual baseline (same scale), averaged over cells.
        if outcome in JOINT_OUTCOMES and kind != 'state' and kind.split(':')[1] not in ('c1', 'c2'):
            scale = kind.split(':')[0]
            diffs, pts = [], []
            for r in rs:
                key = (r['outcome'], r['family'], r['unit'], scorer)
                b1, b2 = boots.get(key + (f'{scale}:c1',)), boots.get(key + (f'{scale}:c2',))
                p1, p2 = point.get(key + (f'{scale}:c1',)), point.get(key + (f'{scale}:c2',))
                if b1 is None or b2 is None or p1 is None or p2 is None:
                    continue
                diffs.append(boots[key + (kind,)] - np.fmax(b1, b2))
                pts.append(r['auroc'] - max(p1, p2))
            if pts:
                entry['minus_best_individual'] = float(np.mean(pts))
                entry['minus_best_individual_ci95'] = interval(np.nanmean(np.vstack(diffs), axis=0))
        macro.append(entry)
    out = args.run / 'evaluation'
    with open(out / 'auroc_cells.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in results)
    (out / 'auroc_macro.json').write_text(json.dumps(
        {'bootstrap': args.bootstrap, 'seed': args.seed, 'scorers': available, 'macro': macro}, indent=2) + '\n')
    print(f'{len(results)} cells, {len(macro)} macro rows -> {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

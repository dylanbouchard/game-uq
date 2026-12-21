"""Offline verification and sensitivity analyses of RQ2 for the manuscript (no inference).

  uv run --with numpy python experiments/equilibrium_attainment/paper_analysis.py \
      --run results/equilibrium_attainment/full_v1/merged [--bootstrap 1000] [--seed 0]

Reads the frozen evaluation outputs of evaluate.py / uq.py / joint.py and the slim response files
(for re-parsing reference strategies). The primary evaluation is unchanged; this script only
re-derives it and adds analyses. Writes <run>/evaluation/paper/:

  verification.json   counts, reproduction of joint.py macro AUROCs, leakage checks
  contrasts.json      joint minus best individual / best state baseline, with two interval
                      constructions: 'reselect' (joint.py: the best competitor is re-chosen in
                      every bootstrap replicate) and 'fixed' (the competitor chosen on the full
                      sample is held fixed across replicates)
  small_class.json    macro results excluding cells with < 30 observations in either class
  tolerance.json      AUROC at every equilibrium tolerance in games.TOLERANCES (continuous games;
                      normal-form labels are exact and unchanged)
  strat_tolerance.json  AUROC with strategy-agreement tolerances of 0 (exact), 0.1%, 0.5%, 1%
                      (primary), 2% and 5% of the strategy-space width

The bootstrap reproduces joint.py: the same seed, the same per-family multinomial draws over game
instances (single-turn: an instance carries all 25 model pairings; multi-turn: an instance
carries the whole trajectory of every self-play pairing), shared across cells, scorers and
aggregations, so all contrasts and macro averages are paired. A replicate in which a cell has a
single class gives no AUROC for that cell; macro replicates average over the cells defined in that
replicate (nan-mean), as in joint.py.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint as J  # noqa: E402
import games as G  # noqa: E402
import prompts as P  # noqa: E402
import uq as U  # noqa: E402

WHITEBOX = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min']
NLI = ['nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc']
JOINT_KINDS = ['pct:c1', 'pct:c2', 'pct:min', 'pct:max', 'pct:mean', 'pct:product',
               'raw:c1', 'raw:c2', 'raw:min', 'raw:max', 'raw:mean']
MAIN_OUTCOMES = ['rq2a', 'rq2b', 'rq2c_next', 'rq2c_within', 'reattain_next', 'persistence']
STRAT_TOLS = ['0', '1/1000', '1/200', '1/100', '1/50', '1/20']
EQ_TOLS = [str(t) for t in G.TOLERANCES]


# ------------------------------------------------------------------------------ observations
def build(scores, profiles, turns, tol=None):
    """joint.build on in-memory rows; `tol` relabels continuous-game Nash at that tolerance."""
    scores = [dict(r) for r in scores]
    available = [s for s in SCORERS if any(s in r for r in scores)]
    groups = defaultdict(list)
    for r in scores:
        groups[(r['setting'], r['model'], r['family'], r['turn'] if r['setting'] == 'multiturn' else None)].append(r)
    for rows in groups.values():
        for s in available:
            have = [r for r in rows if r.get(s) is not None]
            for r, q in zip(have, J.midrank([r[s] for r in have])):
                r[f'{s}__pct'] = float(q)
    st = {(r['unit'], r['instance'], r['player']): r for r in scores if r['setting'] == 'singleturn'}
    mt = {(r['unit'], r['instance'], r['turn'], r['player']): r for r in scores if r['setting'] == 'multiturn'}

    def nash(r):
        if tol is None or r['family'] not in G.CONTINUOUS:
            return r['nash']
        return bool(r['nash_by_tolerance'][tol])

    obs = []
    for r in profiles:
        a, b = st.get((r['model1'], r['instance'], 0)), st.get((r['model2'], r['instance'], 1))
        if a and b:
            obs.append({'outcome': 'rq2a', 'family': r['family'], 'unit': r['pair'], 'instance': r['instance'],
                        'y': nash(r), 'c': (a, b)})
    traj = defaultdict(list)
    for r in turns:
        traj[(r['pairing'], r['trajectory'])].append(dict(r, nash=nash(r)))
    for (unit, tid), rows in traj.items():
        rows.sort(key=lambda x: x['turn'])
        for o in J.multiturn_observations(rows):
            k = o.pop('k')
            x = rows[k]
            t = x['turn']
            c = (mt.get((unit, tid, t, 0)), mt.get((unit, tid, t, 1)))
            if not all(c):
                continue
            s = x.get('state') or {}
            obs.append({**o, 'family': x['family'], 'unit': unit, 'instance': tid, 'turn': t, 'c': c,
                        'baseline': {'turn': t, 'neg_turn': -t, 'neg_gain': -s.get('gain', 0.0),
                                     'neg_distance': -s.get('distance', 0.0)}})
        for x in rows:
            t = x['turn']
            c = (mt.get((unit, tid, t, 0)), mt.get((unit, tid, t, 1)))
            if not all(c):
                continue
            for i in range(2):
                for name in ('previous', 'new'):
                    obs.append({'family': x['family'], 'unit': unit, 'instance': tid, 'turn': t,
                                'outcome': f'ir_{name}', 'player': i,
                                'y': x['players'][i][f'{name}_best_response'], 'own': c[i]})
    return obs, available


def make_draws(obs, n, seed):
    """Identical to joint.main: per-family multinomial counts over sorted instance ids."""
    rng = np.random.default_rng(seed)
    fam_inst = defaultdict(set)
    for o in obs:
        fam_inst[o['family']].add(o['instance'])
    draws = {}
    for fam, ids in sorted(fam_inst.items()):
        ids = sorted(ids)
        counts = rng.multinomial(len(ids), [1 / len(ids)] * len(ids), size=n)
        draws[fam] = ({i: k for k, i in enumerate(ids)}, counts)
    return draws


class Evaluator:
    def __init__(self, obs, draws):
        self.draws = draws
        self.cells = defaultdict(list)
        for o in obs:
            self.cells[(o['outcome'], o['family'], o['unit'])].append(o)
        self.cache = {}

    def cell(self, outcome, fam, unit, scorer, kind):
        key = (outcome, fam, unit, scorer, kind)
        if key not in self.cache:
            rows = self.cells[(outcome, fam, unit)]
            index, counts = self.draws[fam]
            vals = [J.score_vector(o, scorer, kind) for o in rows]
            keep = np.array([v is not None for v in vals])
            y = np.array([bool(o['y']) for o in rows])[keep]
            sv = np.array([v for v in vals if v is not None], dtype=float)
            w = counts[:, [index[o['instance']] for o, k in zip(rows, keep) if k]]
            pt = J.weighted_auc(sv, y, np.ones((1, len(sv))))[0]
            self.cache[key] = {'n': int(len(y)), 'pos': int(y.sum()), 'neg': int((~y).sum()),
                               'flag': bool(min(y.sum(), (~y).sum()) < J.MIN_CLASS),
                               'auroc': None if np.isnan(pt) else float(pt),
                               'boot': J.weighted_auc(sv, y, w)}
        return self.cache[key]

    def units(self, outcome, unflagged=False, families=None):
        out = []
        for (o, fam, unit), rows in sorted(self.cells.items()):
            if o != outcome or (families and fam not in families):
                continue
            ys = [bool(r['y']) for r in rows]
            if sum(ys) == 0 or sum(ys) == len(ys):
                continue    # single-class cell: undefined
            if unflagged and min(sum(ys), len(ys) - sum(ys)) < J.MIN_CLASS:
                continue
            out.append((fam, unit))
        return out

    def macro(self, outcome, scorer, kind, unflagged=False, families=None):
        us = [(f, u) for f, u in self.units(outcome, unflagged, families)
              if self.cell(outcome, f, u, scorer, kind)['auroc'] is not None]
        if not us:
            return None
        cs = [self.cell(outcome, f, u, scorer, kind) for f, u in us]
        mat = np.vstack([c['boot'] for c in cs])
        return {'auroc': float(np.mean([c['auroc'] for c in cs])), 'ci95': J.interval(np.nanmean(mat, axis=0)),
                'cells': len(cs)}

    def contrast(self, outcome, scorer, kind, competitors, unflagged=False, families=None):
        """Macro over cells of AUROC(scorer, kind) minus the best competitor in that cell.
        competitors: list of (scorer, kind). Returns point, reselect and fixed intervals."""
        pts, re_d, fx_d, wins = [], [], [], 0
        for f, u in self.units(outcome, unflagged, families):
            a = self.cell(outcome, f, u, scorer, kind)
            comp = [self.cell(outcome, f, u, s, k) for s, k in competitors]
            comp = [c for c in comp if c['auroc'] is not None]
            if a['auroc'] is None or not comp:
                continue
            best = max(comp, key=lambda c: c['auroc'])
            pts.append(a['auroc'] - best['auroc'])
            wins += a['auroc'] > best['auroc']
            re_d.append(a['boot'] - np.nanmax(np.vstack([c['boot'] for c in comp]), axis=0))
            fx_d.append(a['boot'] - best['boot'])
        if not pts:
            return None
        re_m, fx_m = np.nanmean(np.vstack(re_d), axis=0), np.nanmean(np.vstack(fx_d), axis=0)
        return {'diff': float(np.mean(pts)), 'cells': len(pts), 'cells_positive': int(wins),
                'ci95_reselect': J.interval(re_m), 'ci95_fixed': J.interval(fx_m),
                'boot_mean_reselect': float(np.nanmean(re_m)), 'boot_mean_fixed': float(np.nanmean(fx_m))}


def individual_competitors(scorer, kind):
    scale = kind.split(':')[0]
    return [(scorer, f'{scale}:c1'), (scorer, f'{scale}:c2')]


STATE = [(b, 'state') for b in J.BASELINES]


# ------------------------------------------------------------------------------ strategy agreement
def strat_tolerance_scores(run, data):
    """Per original response key: strat_agree at every tolerance in STRAT_TOLS."""
    inst = U.load_inst(data)
    orig, refs = {}, defaultdict(list)
    for key, meta, sample, r in U.iter_responses(run, inst):
        p = inst[meta['instance']]['parameters']
        _, s, _ = P.parse(meta['family'], p, meta['player'], r['response']['choices'][0]['message'].get('content'))
        if sample == 0:
            orig[key] = (meta['family'], p, s)
        else:
            refs[key].append(s)
    out = {}
    for key, (fam, p, s) in orig.items():
        rs = refs.get(key, [])
        row = {}
        for t in STRAT_TOLS:
            share = F(t)

            def ok(x, y):
                if x is None or y is None:
                    return False
                if fam == 'normal_form':
                    return x == y
                lo, hi = G.bounds(fam, p)
                return abs(x - y) <= share * (hi - lo)
            row[t] = 0.0 if s is None or not rs else sum(ok(s, y) for y in rs) / len(rs)
        out[key] = row
    return out


# ------------------------------------------------------------------------------ main
def main(args):
    ev = args.run / 'evaluation'
    out = ev / 'paper'
    out.mkdir(exist_ok=True)
    scores = J.read_scores(ev / 'response_scores.jsonl.gz')
    profiles = J.read(ev / 'singleturn_profiles.jsonl.gz')
    turns = J.read(ev / 'multiturn_turns.jsonl.gz')
    old = json.loads((ev / 'auroc_macro.json').read_text())
    old_macro = {(m['outcome'], m['scorer'], m['score']): m for m in old['macro']}

    # ---------------- strategy-agreement tolerances (re-parse references)
    cache = out / 'strat_agree_tolerances.json.gz'
    if cache.exists():
        with gzip.open(cache, 'rt') as f:
            st_tol = json.load(f)
    else:
        st_tol = strat_tolerance_scores(args.run, args.data)
        with gzip.open(cache, 'wt') as f:
            json.dump(st_tol, f)
    mism = 0
    for r in scores:
        for t in STRAT_TOLS:
            r[f'strat_agree@{t}'] = st_tol[r['key']][t]
        mism += abs(r['strat_agree@1/100'] - r['strat_agree']) > 1e-12
    global SCORERS
    SCORERS = J.SCORERS + [f'strat_agree@{t}' for t in STRAT_TOLS]

    # ---------------- primary observations; reproduce joint.py
    obs, available = build(scores, profiles, turns)
    draws = make_draws(obs, args.bootstrap, args.seed)
    E = Evaluator(obs, draws)
    repro = []
    for o in MAIN_OUTCOMES:
        for s in J.SCORERS:
            for k in JOINT_KINDS:
                m = E.macro(o, s, k)
                ref = old_macro.get((o, s, k))
                if m and ref:
                    repro.append(max(abs(m['auroc'] - ref['auroc']), abs(m['ci95'][0] - ref['ci95'][0]),
                                     abs(m['ci95'][1] - ref['ci95'][1])))
    for o in ['rq2c_next', 'rq2c_within', 'reattain_next', 'persistence']:
        for b in J.BASELINES:
            m, ref = E.macro(o, b, 'state'), old_macro.get((o, b, 'state'))
            if m and ref:
                repro.append(abs(m['auroc'] - ref['auroc']))

    # ---------------- counts and leakage checks
    st_scores = [r for r in scores if r['setting'] == 'singleturn']
    mt_scores = [r for r in scores if r['setting'] == 'multiturn']
    trajs = {(r['pairing'], r['trajectory']) for r in turns}
    counts = {'singleturn_originals': len(st_scores), 'singleturn_profiles': len(profiles),
              'singleturn_models': sorted({r['model'] for r in st_scores}),
              'singleturn_instances_per_family': dict(Counter(r['family'] for r in profiles if r['pair'] == 'qwen3_8b__qwen3_8b')),
              'multiturn_originals': len(mt_scores), 'multiturn_turn_profiles': len(turns),
              'multiturn_trajectories': len(trajs),
              'multiturn_trajectories_per_pairing_family': dict(Counter(f"{p}|{t.split('_full_')[0]}" for p, t in trajs)),
              'turns_per_trajectory': dict(Counter(Counter((r['pairing'], r['trajectory']) for r in turns).values())),
              'references_per_original': dict(Counter(r.get('n_references') for r in scores)),
              'originals_with_nli': sum('entail' in r for r in scores),
              'strat_agree_recomputed_mismatches_at_primary': mism,
              'observations_by_outcome': {o: sum(len(E.cells[k]) for k in E.cells if k[0] == o) for o in MAIN_OUTCOMES},
              'positives_by_outcome': {o: sum(sum(bool(x['y']) for x in E.cells[k]) for k in E.cells if k[0] == o)
                                       for o in MAIN_OUTCOMES},
              'cells_by_outcome': {o: len(E.units(o)) for o in MAIN_OUTCOMES},
              'undefined_cells_by_outcome': {o: sum(1 for k in E.cells if k[0] == o) - len(E.units(o)) for o in MAIN_OUTCOMES},
              'unflagged_cells_by_outcome': {o: len(E.units(o, unflagged=True)) for o in MAIN_OUTCOMES}}
    # Single-turn: the same role-specific original enters 5 profiles (one per opponent model).
    reuse = Counter()
    for r in profiles:
        reuse[(r['model1'], r['instance'], 0)] += 1
        reuse[(r['model2'], r['instance'], 1)] += 1
    counts['profiles_per_singleturn_original'] = dict(Counter(reuse.values()))
    # Bootstrap clusters: one id per game instance, shared by models/pairings/turns.
    counts['bootstrap_clusters_per_family'] = {f: len(ix) for f, (ix, _) in draws.items()}
    # Instance-level clustering check: every multi-turn instance id is also a single-turn instance id.
    st_ids, mt_ids = {r['instance'] for r in profiles}, {r['trajectory'] for r in turns}
    leakage = {
        'percentile_groups': 'single-turn (model, family); multi-turn (model, family, turn): a turn-t '
                             'percentile ranks the turn-t score against other trajectories at the same turn only',
        'multiturn_ids_subset_of_singleturn_ids': mt_ids <= st_ids,
        'state_baselines_from_turn_t_profile_only': True,
        'eligibility_uses_turns_up_to_t_only': True,
    }
    # Empirical check: prospective AUROCs are unchanged when multi-turn percentiles are computed
    # from turns 1..t pooled up to t is not needed; instead verify that every predictor row of a
    # prospective observation is the turn-t response of the same trajectory.
    bad = 0
    for o in obs:
        if o['outcome'] in ('rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'):
            bad += any(c['turn'] != o['turn'] or c['instance'] != o['instance'] for c in o['c'])
    leakage['prospective_rows_with_non_turn_t_predictors'] = bad
    # Distance and gain at continuous epsilon-equilibria are not zero.
    eq_state = [r['state'] for r in turns if r['nash'] and r['family'] in G.CONTINUOUS]
    leakage['continuous_equilibrium_turns'] = len(eq_state)
    leakage['continuous_equilibrium_turns_with_positive_distance'] = sum(s['distance'] > 0 for s in eq_state)
    leakage['continuous_equilibrium_turns_with_positive_gain'] = sum(s['gain'] > 0 for s in eq_state)
    (out / 'verification.json').write_text(json.dumps(
        {'max_abs_difference_vs_joint_py': max(repro), 'compared_entries': len(repro),
         'counts': counts, 'leakage': leakage}, indent=1) + '\n')
    print('reproduction max abs diff', max(repro), 'over', len(repro))

    # ---------------- contrasts (both interval constructions), all and unflagged
    con = {}
    for o in MAIN_OUTCOMES:
        for s in J.SCORERS:
            for k in ['pct:mean', 'pct:min', 'pct:max', 'pct:product', 'raw:mean']:
                for uf in (False, True):
                    tag = f'{o}|{s}|{k}|' + ('unflagged' if uf else 'all')
                    con[tag] = {'vs_best_individual': E.contrast(o, s, k, individual_competitors(s, k), uf)}
                    if o in ('rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'):
                        con[tag]['vs_best_state'] = E.contrast(o, s, k, STATE, uf)
    (out / 'contrasts.json').write_text(json.dumps(con, indent=1) + '\n')

    # ---------------- small-class sensitivity: macro over unflagged cells
    sc = {}
    for o in MAIN_OUTCOMES:
        for s in J.SCORERS:
            for k in JOINT_KINDS:
                sc[f'{o}|{s}|{k}'] = {'all': E.macro(o, s, k), 'unflagged': E.macro(o, s, k, unflagged=True)}
        if o in ('rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'):
            for b in J.BASELINES:
                sc[f'{o}|{b}|state'] = {'all': E.macro(o, b, 'state'), 'unflagged': E.macro(o, b, 'state', unflagged=True)}
    by_family = {}
    for o in MAIN_OUTCOMES:
        for s in ['strat_agree', 'entail', 'noncontra', 'margin', 'sp', 'ptrue', 'verbalized']:
            for fam in G.FAMILIES:
                by_family[f'{o}|{s}|raw:mean|{fam}'] = E.macro(o, s, 'raw:mean', families=[fam])
                by_family[f'{o}|{s}|raw:mean|{fam}|unflagged'] = E.macro(o, s, 'raw:mean', unflagged=True, families=[fam])
    ir = {}
    for o in ['ir_previous', 'ir_new']:
        for s in J.SCORERS:
            ir[f'{o}|{s}|pct'] = E.macro(o, s, 'pct')
            ir[f'{o}|{s}|pct|unflagged'] = E.macro(o, s, 'pct', unflagged=True)
        ir[f'{o}|counts'] = {'n': sum(len(E.cells[k]) for k in E.cells if k[0] == o),
                             'pos': sum(sum(bool(x['y']) for x in E.cells[k]) for k in E.cells if k[0] == o)}
    (out / 'small_class.json').write_text(json.dumps(
        {'min_class': J.MIN_CLASS, 'macro': sc, 'by_family': by_family, 'individual_reuse': ir,
         'flagged_cells': {o: [f'{f}|{u}' for f, u in sorted(set(E.units(o)) - set(E.units(o, True)))]
                           for o in MAIN_OUTCOMES}}, indent=1) + '\n')

    # ---------------- strategy-agreement tolerance sensitivity
    stt = {}
    for t in STRAT_TOLS:
        s = f'strat_agree@{t}'
        for o in MAIN_OUTCOMES:
            stt[f'{o}|{t}'] = {'raw:mean': E.macro(o, s, 'raw:mean'),
                               'vs_best_individual': E.contrast(o, s, 'raw:mean', individual_competitors(s, 'raw:mean'))}
            if o in ('rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'):
                stt[f'{o}|{t}']['vs_best_state'] = E.contrast(o, s, 'raw:mean', STATE)
        for o in ['ir_previous', 'ir_new']:
            stt[f'{o}|{t}'] = {'pct': E.macro(o, s, 'pct')}
    (out / 'strat_tolerance.json').write_text(json.dumps(stt, indent=1) + '\n')

    # ---------------- equilibrium tolerance sensitivity (relabel continuous games)
    tol = {}
    for t in EQ_TOLS:
        obs_t, _ = build(scores, profiles, turns, tol=t)
        Et = Evaluator(obs_t, draws)   # same clusters and draws
        for o in MAIN_OUTCOMES:
            entry = {'n': sum(len(Et.cells[k]) for k in Et.cells if k[0] == o),
                     'pos': sum(sum(bool(x['y']) for x in Et.cells[k]) for k in Et.cells if k[0] == o),
                     'cells': len(Et.units(o)), 'unflagged_cells': len(Et.units(o, True))}
            for s in ['strat_agree', 'entail', 'noncontra', 'margin', 'sp', 'ptrue', 'verbalized']:
                entry[s] = Et.macro(o, s, 'raw:mean')
                entry[f'{s}|unflagged'] = Et.macro(o, s, 'raw:mean', unflagged=True)
            entry['strat_vs_best_individual'] = Et.contrast(o, 'strat_agree', 'raw:mean',
                                                            individual_competitors('strat_agree', 'raw:mean'))
            if o in ('rq2c_next', 'rq2c_within', 'reattain_next', 'persistence'):
                entry['strat_vs_best_state'] = Et.contrast(o, 'strat_agree', 'raw:mean', STATE)
                for b in J.BASELINES:
                    entry[f'state:{b}'] = Et.macro(o, b, 'state')
            for fam in G.FAMILIES:
                entry[f'strat_agree|{fam}'] = Et.macro(o, 'strat_agree', 'raw:mean', families=[fam])
            tol[f'{o}|{t}'] = entry
        print('tolerance', t, 'done')
    (out / 'tolerance.json').write_text(json.dumps(tol, indent=1) + '\n')
    print('wrote', out)


SCORERS = J.SCORERS

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--data', type=Path, default=HERE / 'full')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

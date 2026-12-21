"""RQ2 multi-turn self-play: AUROC by round, history baselines and conditional AUROC.

  uv run --with numpy python analysis/rq2_individual/rq2_history.py

No inference and no fitted maps. Reuses rq2_individual.py: the same E_i labels, scorers, AUROC
conventions (ties one half; single-class cells excluded; cells with fewer than 30 observations
in a class flagged) and bootstrap draws (1,000 per-family multinomial resamples of instance ids,
seed 0, shared by all cells, scorers, rounds and subsets, so all differences are paired).

Step 6, each round r = 1..5 separately: joint (mean of normalized scores; profile equilibrium
label), individual (c_i for E_i), cross-player (c_{-i} for E_i), and the paired difference joint
minus the mean of the two individual AUROCs (same cell matching as rq2_individual.py).

Step 7, history indicators for round r >= 1:
  prev_eq    the round r-1 profile is a Nash equilibrium (failure convention); 0 for r = 1, since
             the round-0 starting profile is a non-equilibrium by construction (asserted)
  prev_E_i   player i played its equilibrium strategy in round r-1; round 0 uses the starting
             profile, rounds >= 1 use E_i as defined in rq2_individual.py (0 for invalid originals)
(a) Baselines, rounds 1..5 pooled: prev_eq for the profile label; prev_E_i and prev_E_{-i} for E_i.
(b) Conditional AUROC: subset A = rounds with prev_eq = 0 (round 1 included); subset B = rounds
    2..5 with prev_eq = 1. Within each subset: joint, individual, cross-player, paired difference.

Writes to analysis/rq2_individual/: by_round_cells.csv, history_cells.csv, summary_history.md,
summary_history_tables.tex, results_history.json.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rq2_individual as RI  # noqa: E402  (also puts the experiment modules on sys.path)
from rq2_individual import G, J, PA, FAM, FAMS, GROUPS, SNAME, macro, paired_diff, row_block, fmt_md, fmt_tex  # noqa: E402
from singleturn import load_instances  # noqa: E402

OUT = RI.OUT
ROUNDS = [1, 2, 3, 4, 5]
SUBSETS = {'A': 'Subset A: previous profile not an equilibrium (prev_eq = 0; round 1 included)',
           'B': 'Subset B: rounds 2-5, previous profile an equilibrium (prev_eq = 1)'}
SHOW = ['strat_agree', 'entail']
ANALYSES = [('joint', 'mt_joint', 'raw:mean'), ('individual', 'mt_ind', 'raw'), ('cross', 'mt_cross', 'raw')]
BASE = [('prev_eq', 'mt_joint_all', 'prev_eq predicts profile equilibrium'),
        ('prev_E_own', 'mt_ind_all', 'prev_E_i predicts E_i'),
        ('prev_E_opp', 'mt_ind_all', 'prev_E_{-i} predicts E_i')]


def build(args):
    ev = args.run / 'evaluation'
    rows, _ = load_instances(args.data)
    inst = {}
    for r in rows:
        d = G.decode_instance(r)
        inst[r['id']] = {**r, 'eq': d['nash'], 'eq_pay': d['nash_payoffs'], 'initial': d['initial_profile']}
    scores = J.read_scores(ev / 'response_scores.jsonl.gz')
    turns = J.read(ev / 'multiturn_turns.jsonl.gz')
    obs_all, available = J.build(args.run)
    draws = PA.make_draws(obs_all, args.bootstrap, args.seed)
    scorers = [s for g in GROUPS for s in g if s in available]
    Emt, _, _ = RI.multiturn_labels(turns, inst)

    # Round-0 labels from the starting profile, which must not be an equilibrium.
    nash = {(r['pairing'], r['trajectory'], r['turn']): bool(r['nash']) for r in turns}
    E0 = {}
    for tid in {r['trajectory'] for r in turns}:
        x = inst[tid]
        fam, a0 = x['family'], x['initial']
        assert not G.label_profile(fam, x['parameters'], a0, x['eq_pay'])['nash'], tid
        for i in range(2):
            E0[(tid, i)] = RI.eq_label(x, fam, i, a0[i])
    for r in turns:
        if r['turn'] == 1:
            assert G.enc(inst[r['trajectory']]['initial']) == r['previous_profile']

    def prevE(u, tid, t, i):
        return E0[(tid, i)] if t == 1 else Emt[(u, tid, t - 1, i)]

    mt = {(r['unit'], r['instance'], r['turn'], r['player']): r for r in scores if r['setting'] == 'multiturn'}
    obs = []
    for r in turns:
        u, tid, t, fam = r['pairing'], r['trajectory'], r['turn'], r['family']
        c = (mt.get((u, tid, t, 0)), mt.get((u, tid, t, 1)))
        assert all(c)
        pe = False if t == 1 else nash[(u, tid, t - 1)]
        tags = [f'r{t}', 'all', 'B' if pe else 'A']
        assert not (pe and t == 1)
        for tag in tags:
            obs.append({'outcome': f'mt_joint_{tag}', 'family': fam, 'unit': u, 'instance': tid, 'turn': t,
                        'y': bool(r['nash']), 'c': c, 'baseline': {'prev_eq': float(pe)}})
        for i in range(2):
            y = Emt[(u, tid, t, i)]
            b = {'prev_E_own': float(prevE(u, tid, t, i)), 'prev_E_opp': float(prevE(u, tid, t, 1 - i))}
            for tag in tags:
                obs.append({'outcome': f'mt_ind_{tag}', 'family': fam, 'unit': f'{u}|p{i + 1}', 'instance': tid,
                            'turn': t, 'y': y, 'own': c[i], 'baseline': b})
                if tag != 'all':
                    obs.append({'outcome': f'mt_cross_{tag}', 'family': fam, 'unit': f'{u}|d{i + 1}',
                                'instance': tid, 'turn': t, 'y': y, 'own': c[1 - i]})
    for o in obs:
        assert o['instance'] in draws[o['family']][0]
    return PA.Evaluator(obs, draws), scorers


def counts(E, outcome):
    keys = [k for k in E.cells if k[0] == outcome]
    ys = [[bool(o['y']) for o in E.cells[k]] for k in keys]
    n, pos = sum(map(len, ys)), sum(map(sum, ys))

    def fam_rate(f):
        yy = [y for k, y in zip(keys, ys) if k[1] == f]
        m = sum(map(len, yy))
        return sum(map(sum, yy)) / m if m else None
    return {'cells': len(keys), 'defined': sum(0 < sum(y) < len(y) for y in ys),
            'flagged': sum(0 < sum(y) < len(y) and min(sum(y), len(y) - sum(y)) < J.MIN_CLASS for y in ys),
            'observations': n, 'positives': pos, 'negatives': n - pos, 'rate': pos / n if n else None,
            'rate_by_family': {f: fam_rate(f) for f in FAMS}}


def block(E, tag, scorers):
    out = {'counts': {a: counts(E, f'{o}_{tag}') for a, o, _ in ANALYSES}}
    for a, o, k in ANALYSES:
        out[a] = {s: row_block(E, f'{o}_{tag}', s, k) for s in scorers}
    out['paired_diff'] = {s: {**{f: paired_diff(E, f'mt_joint_{tag}', f'mt_ind_{tag}', s, [f]) for f in FAMS},
                              'overall': paired_diff(E, f'mt_joint_{tag}', f'mt_ind_{tag}', s)} for s in scorers}
    return out


def write_csv(E, path, plan, label):
    """plan: list of (analysis, group, outcome, kind, scorers)."""
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['analysis', label, 'family', 'unit', 'scorer', 'auroc', 'ci95_low', 'ci95_high',
                    'n', 'positives', 'negatives', 'flag_small_class', 'defined'])
        for analysis, group, outcome, kind, ss in plan:
            for (o, fam, unit) in sorted(E.cells):
                if o != outcome:
                    continue
                for s in ss:
                    c = E.cell(o, fam, unit, s, kind)
                    ci = J.interval(c['boot']) if c['auroc'] is not None else None
                    w.writerow([analysis, group, fam, unit, s, '' if c['auroc'] is None else f'{c["auroc"]:.6f}',
                                '' if not ci else f'{ci[0]:.6f}', '' if not ci else f'{ci[1]:.6f}',
                                c['n'], c['pos'], c['neg'], int(c['flag']), int(c['auroc'] is not None)])


def main(args):
    E, scorers = build(args)

    # Pooled over rounds, joint and individual must reproduce rq2_individual.py's multi-turn results.
    ref = json.loads((OUT / 'results.json').read_text())['tables']
    for s in scorers:
        for name, outcome, kind in (('joint', 'mt_joint_all', 'raw:mean'), ('individual', 'mt_ind_all', 'raw')):
            a, b = macro(E, outcome, s, kind), ref[f'multiturn|{name}'][s]['overall']
            assert abs(a['auroc'] - b['auroc']) < 1e-12 and \
                max(abs(x - y) for x, y in zip(a['ci95'], b['ci95'])) < 1e-12, (name, s)

    R = {'scorers': scorers, 'bootstrap': args.bootstrap, 'seed': args.seed,
         'rounds': {r: block(E, f'r{r}', scorers) for r in ROUNDS},
         'subsets': {k: block(E, k, scorers) for k in SUBSETS},
         'baselines': {b: {'auroc': row_block(E, o, b, 'state'), 'counts': counts(E, o)} for b, o, _ in BASE}}
    # Subsets A and B partition the pooled observations.
    for a, o, _ in ANALYSES[:2]:
        n = counts(E, f'{o}_all')['observations']
        assert R['subsets']['A']['counts'][a]['observations'] + R['subsets']['B']['counts'][a]['observations'] == n

    write_csv(E, OUT / 'by_round_cells.csv',
              [(a, r, f'{o}_r{r}', k, scorers) for a, o, k in ANALYSES for r in ROUNDS], 'round')
    write_csv(E, OUT / 'history_cells.csv',
              [('baseline', 'pooled', 'mt_joint_all', 'state', ['prev_eq']),
               ('baseline', 'pooled', 'mt_ind_all', 'state', ['prev_E_own', 'prev_E_opp'])]
              + [(a, k_, f'{o}_{k_}', k, scorers) for k_ in SUBSETS for a, o, k in ANALYSES], 'subset')
    (OUT / 'results_history.json').write_text(json.dumps(R, indent=1) + '\n')
    write_md(R)
    write_tex(R)
    print('written to', OUT)


COLS = FAMS + ['overall', 'unflagged']
CN = {**FAM, 'overall': 'Overall', 'unflagged': 'Unflagged'}
AN = {'joint': 'Joint', 'individual': 'Individual', 'cross': 'Cross-player'}


def dmd(d):
    return '--' if not d else f'{d["diff"]:+.3f} [{d["ci95"][0]:+.2f}, {d["ci95"][1]:+.2f}]'


def pct(x):
    return '--' if x is None else f'{100 * x:.1f}%'


def groups_md(L, R, key, label):
    """Per scorer: joint / individual / cross tables and the paired difference, rows = rounds or subsets."""
    items = list(R[key].items())
    for s in SHOW:
        L += [f'### {SNAME[s]}', '']
        for a in ('joint', 'individual', 'cross'):
            L += [f'**{AN[a]}**', '', f'| {label} | ' + ' | '.join(CN[c] for c in COLS) + ' |',
                  '|---|' + '---|' * len(COLS)]
            for g, x in items:
                L.append(f'| {g} | ' + ' | '.join(fmt_md(x[a][s][c]) for c in COLS) + ' |')
            L.append('')
        L += ['**Paired difference: joint minus mean of the two individual AUROCs**', '',
              f'| {label} | ' + ' | '.join(CN[c] for c in FAMS + ['overall']) + ' | Cells |', '|---|' + '---|' * 5]
        for g, x in items:
            d = x['paired_diff'][s]
            L.append(f'| {g} | ' + ' | '.join(dmd(d[c]) for c in FAMS + ['overall'])
                     + f' | {d["overall"]["cells"] if d["overall"] else 0} |')
        L.append('')


def write_md(R):
    L = ['# RQ2 multi-turn self-play: AUROC by round, history baselines and conditional AUROC', '',
         f'Same E_i, scorers, AUROC conventions and bootstrap draws as `summary.md` ({R["bootstrap"]} per-family '
         f'multinomial resamples of instance ids, seed {R["seed"]}, shared across all cells, scorers, rounds and '
         'subsets). Pooled over rounds, the joint and individual values reproduce the multi-turn results in '
         '`summary.md` to 1e-12. Overall = macro over all defined cells; Unflagged = macro over unflagged cells. '
         'All scorers per cell are in `by_round_cells.csv` and `history_cells.csv`.', '',
         '## Step 6: by round', '', '### Counts and equilibrium rates', '',
         '| Round | Joint obs. | Joint pos. | Eq. rate | Cournot | Bertrand | Normal form | Joint cells defined/total (flagged) '
         '| Ind. obs. | Ind. pos. | E_i rate | Ind. cells defined/total (flagged) |',
         '|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|']
    for r, x in R['rounds'].items():
        j, i = x['counts']['joint'], x['counts']['individual']
        L.append(f'| {r} | {j["observations"]:,} | {j["positives"]:,} | {pct(j["rate"])} | '
                 + ' | '.join(pct(j['rate_by_family'][f]) for f in FAMS)
                 + f' | {j["defined"]}/{j["cells"]} ({j["flagged"]}) | {i["observations"]:,} | {i["positives"]:,} | '
                   f'{pct(i["rate"])} | {i["defined"]}/{i["cells"]} ({i["flagged"]}) |')
    L += ['', 'Cross-player cells have the same outcomes as individual cells, hence the same counts.', '']
    groups_md(L, R, 'rounds', 'Round')

    L += ['## Step 7(a): history baselines, rounds 1-5 pooled', '', 'Binary predictors; ties count one half.', '',
          '| Predictor | ' + ' | '.join(CN[c] for c in COLS) + ' | Obs. | Pos. | Cells defined/total (flagged) |',
          '|---|' + '---|' * (len(COLS) + 3)]
    for b, _, desc in BASE:
        x, c = R['baselines'][b]['auroc'], R['baselines'][b]['counts']
        L.append(f'| {desc} | ' + ' | '.join(fmt_md(x[k]) for k in COLS)
                 + f' | {c["observations"]:,} | {c["positives"]:,} | {c["defined"]}/{c["cells"]} ({c["flagged"]}) |')
    L += ['', '## Step 7(b): conditional AUROC', '']
    for k, desc in SUBSETS.items():
        L.append(f'- **{k}**: {desc}')
    L += ['', '### Counts', '',
          '| Subset | Analysis | Obs. | Pos. | Neg. | Rate | Cournot | Bertrand | Normal form | Cells defined/total (flagged) |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for k, x in R['subsets'].items():
        for a, name in (('joint', 'Joint (profile eq.)'), ('individual', 'Individual / cross (E_i)')):
            c = x['counts'][a]
            L.append(f'| {k} | {name} | {c["observations"]:,} | {c["positives"]:,} | {c["negatives"]:,} | {pct(c["rate"])} | '
                     + ' | '.join(pct(c['rate_by_family'][f]) for f in FAMS)
                     + f' | {c["defined"]}/{c["cells"]} ({c["flagged"]}) |')
    L += ['', 'Undefined cells (single class) and flagged cells per subset are listed per cell in `history_cells.csv`.', '']
    groups_md(L, R, 'subsets', 'Subset')
    (OUT / 'summary_history.md').write_text('\n'.join(L) + '\n')


def groups_tex(L, R, key, label):
    items = list(R[key].items())
    for s in SHOW:
        L += ['', f'% {SNAME[s]} by {label.lower()}', '\\begin{tabular}{@{}ll' + 'c' * len(COLS) + '@{}}', '\\toprule',
              f'Analysis & {label} & ' + ' & '.join(CN[c] for c in COLS) + ' \\\\', '\\midrule']
        for ai, a in enumerate(('joint', 'individual', 'cross')):
            if ai:
                L.append('\\midrule')
            for n, (g, x) in enumerate(items):
                L.append(f'{AN[a] if n == 0 else ""} & {g} & ' + ' & '.join(fmt_tex(x[a][s][c]) for c in COLS) + ' \\\\')
        L.append('\\midrule')
        for n, (g, x) in enumerate(items):
            d = x['paired_diff'][s]
            L.append(f'{"Joint $-$ ind." if n == 0 else ""} & {g} & ' + ' & '.join(
                '--' if not d[c] else f'{RI.sgn_tex(d[c]["diff"])} {RI.sgn_ci_tex(d[c]["ci95"])}'
                for c in FAMS + ['overall']) + ' & -- \\\\')
        L += ['\\bottomrule', '\\end{tabular}']


def write_tex(R):
    L = ['% Generated by analysis/rq2_individual/rq2_history.py; do not edit by hand.',
         '', '% Counts and equilibrium rates by round', '\\begin{tabular}{@{}lrrrcrrc@{}}', '\\toprule',
         'Round & Obs. & Pos. & Eq.\\ rate & Cells (flagged) & Ind.\\ obs. & $E_i$ rate & Ind.\\ cells (flagged) \\\\',
         '\\midrule']
    for r, x in R['rounds'].items():
        j, i = x['counts']['joint'], x['counts']['individual']
        L.append(f'{r} & {j["observations"]:,} & {j["positives"]:,} & {100 * j["rate"]:.1f}\\% & '
                 f'{j["defined"]} ({j["flagged"]}) & {i["observations"]:,} & {100 * i["rate"]:.1f}\\% & '
                 f'{i["defined"]} ({i["flagged"]}) \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    groups_tex(L, R, 'rounds', 'Round')
    names = {'prev_eq': 'Prev.\\ eq.\\ (profile)', 'prev_E_own': 'Prev.\\ $E_i$ (own)',
             'prev_E_opp': 'Prev.\\ $E_{-i}$ (opponent)'}
    L += ['', '% History baselines, rounds 1-5 pooled', '\\begin{tabular}{@{}l' + 'c' * len(COLS) + '@{}}', '\\toprule',
          'Predictor & ' + ' & '.join(CN[c] for c in COLS) + ' \\\\', '\\midrule']
    for b, _, _ in BASE:
        L.append(f'{names[b]} & ' + ' & '.join(fmt_tex(R['baselines'][b]['auroc'][c]) for c in COLS) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}',
          '', '% Conditional subsets: counts', '\\begin{tabular}{@{}llrrrrc@{}}', '\\toprule',
          'Subset & Outcome & Obs. & Pos. & Neg. & Rate & Cells (flagged) \\\\', '\\midrule']
    for n, (k, x) in enumerate(R['subsets'].items()):
        if n:
            L.append('\\midrule')
        for m, (a, name) in enumerate((('joint', 'Profile eq.'), ('individual', '$E_i$'))):
            c = x['counts'][a]
            L.append(f'{k if m == 0 else ""} & {name} & {c["observations"]:,} & {c["positives"]:,} & {c["negatives"]:,} & '
                     f'{100 * c["rate"]:.1f}\\% & {c["defined"]} ({c["flagged"]}) \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    groups_tex(L, R, 'subsets', 'Subset')
    (OUT / 'summary_history_tables.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=RI.ROOT / 'results/equilibrium_attainment/full_v1/normalized')
    ap.add_argument('--data', type=Path, default=RI.EA / 'full')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

"""Individual and cross-player AUROC for RQ2 equilibrium play (no inference, no fitted maps).

  uv run --with numpy python analysis/rq2_individual/rq2_individual.py \
      [--run results/equilibrium_attainment/full_v1/normalized] \
      [--data experiments/equilibrium_attainment/full] [--bootstrap 1000] [--seed 0]

Individual label E_i of an original response: the player's parsed strategy s_i is a best
response to the opponent's equilibrium strategy s*_{-i} (normal form: s_i equals the
equilibrium action; continuous: normalized deviation gain against s*_{-i} at most 1e-3),
computed with games.deviation / games.is_best_response. Invalid originals have E_i = 0.

  individual    cell = model x family x role; outcome E_i; predictor the player's own score
  cross-player  cell = ordered pairing x family x direction; d1: E_1 from c_2, d2: E_2 from c_1
  joint         the existing profile-level equilibrium outcome with the mean of the two
                normalized scores (reproduced from joint.py)

Single-turn uses all 25 ordered pairings; multi-turn uses the five self-play pairings with all
turns pooled, E_i defined per turn against s*_{-i} of the stage game. AUROC conventions, the
cluster bootstrap (per-family multinomial draws over instance ids, seed 0, shared by all cells,
scorers and analyses) and macro averaging are those of joint.py / paper_analysis.py.

Writes to analysis/rq2_individual/: individual_cells.csv, cross_player_cells.csv, summary.md,
summary_tables.tex, results.json.
"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EA = ROOT / 'experiments' / 'equilibrium_attainment'
sys.path.insert(0, str(EA))
import games as G  # noqa: E402
import joint as J  # noqa: E402
import paper_analysis as PA  # noqa: E402
from singleturn import load_instances  # noqa: E402
from paper_tables import MODELS, MSHORT, FAM, WB, NLI, REFL, SNAME  # noqa: E402

OUT = Path(__file__).resolve().parents[3] / 'analysis' / 'rq2_individual'
OUT.mkdir(parents=True, exist_ok=True)
FAMS = list(FAM)
GROUPS = [WB, NLI, ['strat_agree'], REFL]
EXPECTED = {'overall': 0.811, 'cournot': 0.812, 'bertrand': 0.799, 'normal_form': 0.821}


def dec(fam, x):
    if x is None:
        return None
    return x if fam == 'normal_form' else F(x)


def eq_label(inst, fam, i, s):
    """E_i: s best-responds to the opponent's equilibrium strategy (primary tolerance)."""
    r = inst
    if s is None or not G.feasible(fam, r['parameters'], i, s):
        return False
    a = (s, r['eq'][1]) if i == 0 else (r['eq'][0], s)
    return bool(G.is_best_response(fam, G.deviation(fam, r['parameters'], i, a, r['eq_pay'])))


# ------------------------------------------------------------------------------ labels
def singleturn_labels(profiles, inst):
    """E[(model, instance, role)] and the sanity check against the profile label."""
    strat, E = {}, {}
    for r in profiles:
        fam = r['family']
        for i, m in ((0, r['model1']), (1, r['model2'])):
            s = dec(fam, r['profile'][i])
            key = (m, r['instance'], i)
            assert strat.setdefault(key, s) == s, ('inconsistent parsed strategy', key)
    for (m, iid, i), s in strat.items():
        E[(m, iid, i)] = eq_label(inst[iid], inst[iid]['family'], i, s)
    check, examples = {}, defaultdict(list)
    for fam in FAMS:
        rows = [r for r in profiles if r['family'] == fam]
        dis = [r for r in rows if bool(r['nash']) != (E[(r['model1'], r['instance'], 0)] and E[(r['model2'], r['instance'], 1)])]
        old = sum(list(r['plays_equilibrium_strategy']) != [E[(r['model1'], r['instance'], 0)], E[(r['model2'], r['instance'], 1)]]
                  for r in rows)
        check[fam] = {'profiles': len(rows), 'disagreements': len(dis), 'share': len(dis) / len(rows),
                      'nash_not_both': sum(bool(r['nash']) for r in dis),
                      'both_not_nash': sum(not r['nash'] for r in dis),
                      'mismatch_with_stored_plays_equilibrium_strategy': old}
        for r in dis[:5]:
            examples[fam].append({'pair': r['pair'], 'instance': r['instance'], 'profile': r['profile'],
                                  'nash': r['nash'], 'max_normalized_regret': r.get('max_normalized_regret'),
                                  'E': [E[(r['model1'], r['instance'], 0)], E[(r['model2'], r['instance'], 1)]]})
    assert check['normal_form']['disagreements'] == 0, check['normal_form']
    return E, check, dict(examples)


def multiturn_labels(turns, inst):
    """E[(pairing, trajectory, turn, role)]; a turn's E_i is 0 if that player's original is invalid."""
    E = {}
    for r in turns:
        fam = r['family']
        for i in range(2):
            s = dec(fam, r['profile'][i]) if r['players'][i]['valid'] else None
            E[(r['pairing'], r['trajectory'], r['turn'], i)] = eq_label(inst[r['trajectory']], fam, i, s)
    check, examples = {}, defaultdict(list)
    for fam in FAMS:
        rows = [r for r in turns if r['family'] == fam]
        k = lambda r, i: E[(r['pairing'], r['trajectory'], r['turn'], i)]
        dis = [r for r in rows if bool(r['nash']) != (k(r, 0) and k(r, 1))]
        check[fam] = {'profiles': len(rows), 'disagreements': len(dis), 'share': len(dis) / len(rows),
                      'nash_not_both': sum(bool(r['nash']) for r in dis),
                      'both_not_nash': sum(not r['nash'] for r in dis)}
        for r in dis[:5]:
            examples[fam].append({'pairing': r['pairing'], 'trajectory': r['trajectory'], 'turn': r['turn'],
                                  'profile': r['profile'], 'nash': r['nash'],
                                  'max_normalized_regret': r.get('max_normalized_regret'), 'E': [k(r, 0), k(r, 1)]})
    assert check['normal_form']['disagreements'] == 0, check['normal_form']
    return E, check, dict(examples)


# ------------------------------------------------------------------------------ observations
def new_observations(scores, profiles, turns, Est, Emt):
    st = {(r['unit'], r['instance'], r['player']): r for r in scores if r['setting'] == 'singleturn'}
    mt = {(r['unit'], r['instance'], r['turn'], r['player']): r for r in scores if r['setting'] == 'multiturn'}
    obs = []
    for (m, iid, i), row in st.items():
        obs.append({'outcome': 'st_ind', 'family': row['family'], 'unit': f'{m}|p{i + 1}', 'instance': iid,
                    'y': Est[(m, iid, i)], 'own': row})
    for r in profiles:
        m1, m2, iid = r['model1'], r['model2'], r['instance']
        obs.append({'outcome': 'st_cross', 'family': r['family'], 'unit': f'{r["pair"]}|d1', 'instance': iid,
                    'y': Est[(m1, iid, 0)], 'own': st[(m2, iid, 1)]})
        obs.append({'outcome': 'st_cross', 'family': r['family'], 'unit': f'{r["pair"]}|d2', 'instance': iid,
                    'y': Est[(m2, iid, 1)], 'own': st[(m1, iid, 0)]})
    for r in turns:
        u, tid, t = r['pairing'], r['trajectory'], r['turn']
        c = (mt.get((u, tid, t, 0)), mt.get((u, tid, t, 1)))
        if not all(c):
            continue
        for i in range(2):
            obs.append({'outcome': 'mt_ind', 'family': r['family'], 'unit': f'{u}|p{i + 1}', 'instance': tid,
                        'y': Emt[(u, tid, t, i)], 'own': c[i]})
            obs.append({'outcome': 'mt_cross', 'family': r['family'], 'unit': f'{u}|d{i + 1}', 'instance': tid,
                        'y': Emt[(u, tid, t, i)], 'own': c[1 - i]})
    return obs


# ------------------------------------------------------------------------------ macro helpers
def defined(E, outcome, fam, unit, scorer, kind):
    rows = E.cells.get((outcome, fam, unit))
    if not rows:
        return None
    c = E.cell(outcome, fam, unit, scorer, kind)
    return c if c['auroc'] is not None else None


def macro(E, outcome, scorer, kind, unit_filter=None, families=None, unflagged=False):
    cs = []
    for (o, fam, unit) in sorted(E.cells):
        if o != outcome or (families and fam not in families) or (unit_filter and not unit_filter(unit)):
            continue
        c = defined(E, o, fam, unit, scorer, kind)
        if c is None or (unflagged and c['flag']):
            continue
        cs.append(c)
    if not cs:
        return None
    mat = np.vstack([c['boot'] for c in cs])
    return {'auroc': float(np.mean([c['auroc'] for c in cs])), 'ci95': J.interval(np.nanmean(mat, axis=0)),
            'cells': len(cs), 'flagged': sum(c['flag'] for c in cs)}


def row_block(E, outcome, scorer, kind, unit_filter=None):
    out = {fam: macro(E, outcome, scorer, kind, unit_filter, [fam]) for fam in FAMS}
    out['overall'] = macro(E, outcome, scorer, kind, unit_filter)
    out['unflagged'] = macro(E, outcome, scorer, kind, unit_filter, unflagged=True)
    return out


def paired_diff(E, joint_outcome, ind_outcome, scorer, families=None):
    """Macro over joint cells of joint AUROC minus the mean of the two players' individual AUROCs."""
    pts, boots = [], []
    for (o, fam, unit) in sorted(E.cells):
        if o != joint_outcome or (families and fam not in families):
            continue
        m1, m2 = unit.split('__')
        u1, u2 = (f'{m1}|p1', f'{m2}|p2') if ind_outcome == 'st_ind' else (f'{unit}|p1', f'{unit}|p2')
        j = defined(E, o, fam, unit, scorer, 'raw:mean')
        a, b = defined(E, ind_outcome, fam, u1, scorer, 'raw'), defined(E, ind_outcome, fam, u2, scorer, 'raw')
        if j is None or a is None or b is None:
            continue
        pts.append(j['auroc'] - (a['auroc'] + b['auroc']) / 2)
        boots.append(j['boot'] - (a['boot'] + b['boot']) / 2)
    if not pts:
        return None
    return {'diff': float(np.mean(pts)), 'ci95': J.interval(np.nanmean(np.vstack(boots), axis=0)), 'cells': len(pts)}


# ------------------------------------------------------------------------------ output
def write_cells(E, path, outcomes, scorers, parse_unit):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['setting', 'family', *parse_unit(None), 'scorer', 'auroc', 'ci95_low', 'ci95_high',
                    'n', 'positives', 'negatives', 'flag_small_class', 'defined'])
        for setting, outcome in outcomes:
            for (o, fam, unit) in sorted(E.cells):
                if o != outcome:
                    continue
                for s in scorers:
                    c = E.cell(o, fam, unit, s, 'raw')
                    ci = J.interval(c['boot']) if c['auroc'] is not None else None
                    w.writerow([setting, fam, *parse_unit(unit), s,
                                '' if c['auroc'] is None else f'{c["auroc"]:.6f}',
                                '' if not ci else f'{ci[0]:.6f}', '' if not ci else f'{ci[1]:.6f}',
                                c['n'], c['pos'], c['neg'], int(c['flag']), int(c['auroc'] is not None)])


def ind_unit(u):
    if u is None:
        return ['unit', 'model', 'role']
    head, role = u.split('|')
    return [u, head.split('__')[0], role]


def cross_unit(u):
    if u is None:
        return ['unit', 'model1', 'model2', 'self_play', 'direction', 'outcome_player', 'predictor_player']
    pair, d = u.split('|')
    m1, m2 = pair.split('__')
    return [u, m1, m2, int(m1 == m2), d, 'P1' if d == 'd1' else 'P2', 'P2' if d == 'd1' else 'P1']


COLS = FAMS + ['overall', 'unflagged']
CNAME = {**FAM, 'overall': 'Overall', 'unflagged': 'Unflagged'}


def fmt_md(m):
    return '--' if not m else f'{m["auroc"]:.3f} [{m["ci95"][0]:.2f}, {m["ci95"][1]:.2f}]'


def fmt_tex(m):
    return '--' if not m else f'{m["auroc"]:.3f} {{\\scriptsize[{m["ci95"][0]:.2f}, {m["ci95"][1]:.2f}]}}'


def sgn_tex(x):
    return ('$+$' if x >= 0 else '$-$') + f'{abs(x):.3f}'


def sgn_ci_tex(c):
    f = lambda v: ('$+$' if v >= 0 else '$-$') + f'{abs(v):.2f}'
    return f'{{\\scriptsize[{f(c[0])}, {f(c[1])}]}}'


def main(args):
    ev = args.run / 'evaluation'
    rows, _ = load_instances(args.data)
    inst = {}
    for r in rows:
        d = G.decode_instance(r)
        inst[r['id']] = {**r, 'eq': d['nash'], 'eq_pay': d['nash_payoffs']}
    scores = J.read_scores(ev / 'response_scores.jsonl.gz')
    profiles = J.read(ev / 'singleturn_profiles.jsonl.gz')
    turns = J.read(ev / 'multiturn_turns.jsonl.gz')
    ref_macro = {(m['outcome'], m['scorer'], m['score']): m
                 for m in json.loads((ev / 'auroc_macro.json').read_text())['macro']}
    ref_fam = json.loads((ev / 'paper' / 'small_class.json').read_text())['by_family']

    # Joint observations and bootstrap draws exactly as in joint.py.
    obs, available = J.build(args.run)
    draws = PA.make_draws(obs, args.bootstrap, args.seed)
    scorers = [s for g in GROUPS for s in g if s in available]

    Est, st_check, st_ex = singleturn_labels(profiles, inst)
    Emt, mt_check, mt_ex = multiturn_labels(turns, inst)
    new = new_observations(scores, profiles, turns, Est, Emt)
    for o in new:   # every new observation must fall in a family's shared draw
        assert o['instance'] in draws[o['family']][0]
    E = PA.Evaluator([o for o in obs if o['outcome'] in ('rq2a', 'rq2b')] + new, draws)

    # ---------------- reproduction of the existing joint results (stop on mismatch)
    repro = {}
    for outcome in ('rq2a', 'rq2b'):
        for s in scorers:
            m, ref = macro(E, outcome, s, 'raw:mean'), ref_macro[(outcome, s, 'raw:mean')]
            err = max(abs(m['auroc'] - ref['auroc']), *(abs(a - b) for a, b in zip(m['ci95'], ref['ci95'])))
            assert err < 1e-12, ('joint macro mismatch', outcome, s, m, ref)
            for fam in FAMS:
                rf = ref_fam.get(f'{outcome}|{s}|raw:mean|{fam}')
                if rf:
                    mf = macro(E, outcome, s, 'raw:mean', families=[fam])
                    assert abs(mf['auroc'] - rf['auroc']) < 1e-12 and \
                        max(abs(a - b) for a, b in zip(mf['ci95'], rf['ci95'])) < 1e-12, ('by-family mismatch', outcome, s, fam)
        repro[outcome] = {'strat_agree': macro(E, outcome, 'strat_agree', 'raw:mean'),
                          **{fam: macro(E, outcome, 'strat_agree', 'raw:mean', families=[fam]) for fam in FAMS}}
    got = {'overall': repro['rq2a']['strat_agree']['auroc'], **{f: repro['rq2a'][f]['auroc'] for f in FAMS}}
    for k, v in EXPECTED.items():
        assert round(got[k], 3) == v, ('table value mismatch', k, got[k], v)
    print('reproduced joint StratCons (single-turn):', {k: round(v, 3) for k, v in got.items()})

    # ---------------- tables
    selfp = lambda u: u.split('|')[0].split('__')[0] == u.split('|')[0].split('__')[1]
    crossm = lambda u: not selfp(u)
    specs = {
        'singleturn': [('joint', 'Joint (mean of normalized scores), profile equilibrium', 'rq2a', 'raw:mean', None),
                       ('individual', 'Individual: E_i from own score c_i', 'st_ind', 'raw', None),
                       ('cross', 'Cross-player: E_i from opponent score c_{-i}, all pairings', 'st_cross', 'raw', None),
                       ('cross_self', 'Cross-player, self-play pairings', 'st_cross', 'raw', selfp),
                       ('cross_model', 'Cross-player, cross-model pairings', 'st_cross', 'raw', crossm)],
        'multiturn': [('joint', 'Joint (mean of normalized scores), profile equilibrium', 'rq2b', 'raw:mean', None),
                      ('individual', 'Individual: E_i from own score c_i', 'mt_ind', 'raw', None),
                      ('cross', 'Cross-player: E_i from opponent score c_{-i}', 'mt_cross', 'raw', None)]}
    results = {'scorers': scorers, 'bootstrap': args.bootstrap, 'seed': args.seed,
               'sanity': {'singleturn': st_check, 'multiturn': mt_check},
               'sanity_examples': {'singleturn': st_ex, 'multiturn': mt_ex},
               'reproduction': repro, 'tables': {}, 'paired_diff': {}, 'cell_counts': {}}
    for setting, ss in specs.items():
        for name, _, outcome, kind, filt in ss:
            results['tables'][f'{setting}|{name}'] = {s: row_block(E, outcome, s, kind, filt) for s in scorers}
            keys = [k for k in E.cells if k[0] == outcome and (filt is None or filt(k[2]))]
            ys = [[bool(o['y']) for o in E.cells[k]] for k in keys]
            results['cell_counts'][f'{setting}|{name}'] = {
                'cells': len(keys), 'defined': sum(0 < sum(y) < len(y) for y in ys),
                'flagged': sum(0 < sum(y) < len(y) and min(sum(y), len(y) - sum(y)) < J.MIN_CLASS for y in ys),
                'observations': sum(len(y) for y in ys), 'positives': sum(sum(y) for y in ys)}
    for setting, (jo, io) in {'singleturn': ('rq2a', 'st_ind'), 'multiturn': ('rq2b', 'mt_ind')}.items():
        for s in ['strat_agree', 'entail']:
            results['paired_diff'][f'{setting}|{s}'] = {
                **{fam: paired_diff(E, jo, io, s, [fam]) for fam in FAMS}, 'overall': paired_diff(E, jo, io, s)}

    write_cells(E, OUT / 'individual_cells.csv', [('singleturn', 'st_ind'), ('multiturn', 'mt_ind')], scorers, ind_unit)
    write_cells(E, OUT / 'cross_player_cells.csv', [('singleturn', 'st_cross'), ('multiturn', 'mt_cross')], scorers, cross_unit)
    (OUT / 'results.json').write_text(json.dumps(results, indent=1, default=str) + '\n')
    write_md(results, specs)
    write_tex(results, specs)
    print('written to', OUT)


def plain(s):
    return SNAME[s].replace('$', '').replace('_{\\mathrm{', '_').replace('}}', '')


def write_md(R, specs):
    L = ['# RQ2 individual and cross-player AUROC', '',
         f'Cluster bootstrap: {R["bootstrap"]} per-family multinomial resamples of instance ids, seed {R["seed"]}, '
         'shared across all cells, scorers and analyses. Cells: AUROC with ties as one half; single-class cells '
         'excluded; cells with fewer than 30 observations in a class are flagged. "Unflagged" = macro over unflagged '
         'cells only. Individual and cross-player predictors are the player\'s normalized score.', '',
         '## Sanity check: profile equilibrium label vs E_1 AND E_2', '']
    for setting, label in (('singleturn', 'Single-turn (37,500 profiles)'), ('multiturn', 'Multi-turn self-play (22,500 turn profiles)')):
        L += [f'### {label}', '', '| Game | Profiles | Disagreements | Share | Nash, not both E_i | Both E_i, not Nash |',
              '|---|---:|---:|---:|---:|---:|']
        for fam in FAMS:
            c = R['sanity'][setting][fam]
            L.append(f'| {FAM[fam]} | {c["profiles"]:,} | {c["disagreements"]} | {100 * c["share"]:.2f}% | '
                     f'{c["nash_not_both"]} | {c["both_not_nash"]} |')
        L.append('')
        ex = R['sanity_examples'][setting]
        if any(ex.values()):
            L += ['Example disagreements:', '', '```']
            for fam, xs in ex.items():
                for x in xs[:3]:
                    L.append(json.dumps(x))
            L += ['```', '']
    st = R['sanity']['singleturn']
    L += ['Stored `plays_equilibrium_strategy` flags vs recomputed E_i (single-turn profiles, mismatches): '
          + ', '.join(f'{FAM[f]} {st[f]["mismatch_with_stored_plays_equilibrium_strategy"]}' for f in FAMS), '',
          '## Reproduction of the existing joint result', '',
          'Joint StratCons, single-turn: ' + ', '.join(
              f'{k} {fmt_md(R["reproduction"]["rq2a"][k if k != "overall" else "strat_agree"])}'
              for k in ['overall'] + FAMS)
          + '. All joint macro values (all scorers, overall and per family, both settings) match '
          '`auroc_macro.json` / `small_class.json` to 1e-12, intervals included.', '']
    for setting, title in (('singleturn', 'Single-turn'), ('multiturn', 'Multi-turn self-play (turns pooled)')):
        L += [f'## {title}', '']
        for name, desc, *_ in specs[setting]:
            key = f'{setting}|{name}'
            cc = R['cell_counts'][key]
            L += [f'### {desc}', '',
                  f'Cells: {cc["cells"]}, defined {cc["defined"]}, flagged {cc["flagged"]}; '
                  f'observations {cc["observations"]:,}, positives {cc["positives"]:,}.', '',
                  '| Scorer | ' + ' | '.join(CNAME[c] for c in COLS) + ' |', '|---|' + '---|' * len(COLS)]
            for s in R['scorers']:
                L.append(f'| {plain(s)} | '
                         + ' | '.join(fmt_md(R['tables'][key][s][c]) for c in COLS) + ' |')
            L.append('')
        L += ['### Paired difference: joint minus mean of the two individual AUROCs', '',
              'Macro over joint cells (pairing x family) whose joint and both individual cells are defined.', '',
              '| Scorer | ' + ' | '.join(CNAME[c] for c in FAMS + ['overall']) + ' |', '|---|' + '---|' * 4]
        for s in ['strat_agree', 'entail']:
            d = R['paired_diff'][f'{setting}|{s}']
            L.append(f'| {SNAME[s]} | ' + ' | '.join(
                '--' if not d[c] else f'{d[c]["diff"]:+.3f} [{d[c]["ci95"][0]:+.2f}, {d[c]["ci95"][1]:+.2f}] ({d[c]["cells"]} cells)'
                for c in FAMS + ['overall']) + ' |')
        L.append('')
    (OUT / 'summary.md').write_text('\n'.join(L) + '\n')


def write_tex(R, specs):
    L = ['% Generated by analysis/rq2_individual/rq2_individual.py; do not edit by hand.']
    for setting in specs:
        for name, desc, *_ in specs[setting]:
            key = f'{setting}|{name}'
            cc = R['cell_counts'][key]
            L += ['', f'% {setting}: {desc}',
                  '\\begin{tabular}{@{}l' + 'c' * len(COLS) + '@{}}', '\\toprule',
                  'Scorer & ' + ' & '.join(CNAME[c] for c in COLS) + ' \\\\', '\\midrule']
            for gi, g in enumerate(GROUPS):
                g = [s for s in g if s in R['scorers']]
                if gi:
                    L.append('\\midrule')
                for s in g:
                    L.append(f'{SNAME[s]} & ' + ' & '.join(fmt_tex(R['tables'][key][s][c]) for c in COLS) + ' \\\\')
            t = R['tables'][key]['strat_agree']
            L += ['\\midrule', 'Defined cells (flagged) & ' + ' & '.join(
                f'{t[c]["cells"]} ({t[c]["flagged"]})' if t[c] else '--' for c in COLS) + ' \\\\',
                  '\\bottomrule', '\\end{tabular}']
    L += ['', '% Paired difference: joint AUROC minus mean of the two individual AUROCs',
          '\\begin{tabular}{@{}ll' + 'c' * 4 + '@{}}', '\\toprule',
          'Setting & Scorer & ' + ' & '.join(CNAME[c] for c in FAMS + ['overall']) + ' \\\\', '\\midrule']
    for si, (setting, sname) in enumerate((('singleturn', 'Single-turn'), ('multiturn', 'Multi-turn'))):
        if si:
            L.append('\\midrule')
        for k, s in enumerate(['strat_agree', 'entail']):
            d = R['paired_diff'][f'{setting}|{s}']
            L.append(f'{sname if k == 0 else ""} & {SNAME[s]} & ' + ' & '.join(
                '--' if not d[c] else f'{sgn_tex(d[c]["diff"])} {sgn_ci_tex(d[c]["ci95"])}' for c in FAMS + ['overall']) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    L += ['', '% Sanity check: profile equilibrium label vs E_1 and E_2',
          '\\begin{tabular}{@{}llrrr@{}}', '\\toprule',
          'Setting & Game & Profiles & Disagreements & Share \\\\', '\\midrule']
    for si, (setting, sname) in enumerate((('singleturn', 'Single-turn'), ('multiturn', 'Multi-turn'))):
        if si:
            L.append('\\midrule')
        for k, fam in enumerate(FAMS):
            c = R['sanity'][setting][fam]
            L.append(f'{sname if k == 0 else ""} & {FAM[fam]} & {c["profiles"]:,} & {c["disagreements"]:,} & '
                     f'{100 * c["share"]:.2f}\\% \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'summary_tables.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, default=ROOT / 'results/equilibrium_attainment/full_v1/normalized')
    ap.add_argument('--data', type=Path, default=EA / 'full')
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

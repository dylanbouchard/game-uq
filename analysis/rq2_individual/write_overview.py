"""Compact markdown overview of the RQ2 individual / cross-player analysis.

  python3 analysis/rq2_individual/write_overview.py

Reads analysis/rq2_individual/results.json (written by rq2_individual.py) and writes
analysis/rq2_individual/overview.md. All numbers come from results.json.
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / 'analysis' / 'rq2_individual'
OUT.mkdir(parents=True, exist_ok=True)
FAMS = ['cournot', 'bertrand', 'normal_form']
FAM = {'cournot': 'Cournot', 'bertrand': 'Bertrand', 'normal_form': 'Normal form'}
NAME = {'sp': 'SP', 'lnsp': 'LNSP', 'mtp': 'MTP', 'margin': 'Margin', 'negent_mean': 'NegEnt_mean',
        'negent_min': 'NegEnt_min', 'nsets': 'NumSets', 'se_discrete': 'SE', 'se_p': 'SE_p',
        'noncontra': 'NonContra', 'entail': 'Entail', 'deg': 'Deg', 'eigv': 'EigV', 'ecc': 'Ecc',
        'strat_agree': 'StratCons', 'ptrue': 'P(True)', 'verbalized': 'VerbConf'}


def ci(m):
    return '--' if not m else f'{m["auroc"]:.3f} [{m["ci95"][0]:.2f}, {m["ci95"][1]:.2f}]'


def pt(m):
    return '--' if not m else f'{m["auroc"]:.3f}'


def dif(d):
    return '--' if not d else f'{d["diff"]:+.3f} [{d["ci95"][0]:+.2f}, {d["ci95"][1]:+.2f}]'


def main():
    R = json.loads((OUT / 'results.json').read_text())
    T, C, S = R['tables'], R['cell_counts'], R['scorers']
    L = ['# RQ2 individual and cross-player AUROC: overview', '',
         'Numbers only. Full per-family tables for every scorer and analysis are in `summary.md` and '
         '`summary_tables.tex`; per-cell values are in `individual_cells.csv` and `cross_player_cells.csv`.', '',
         '## Definitions', '',
         '- **E_i (individual equilibrium label):** player i\'s parsed strategy best-responds to the opponent\'s '
         'equilibrium strategy s*_{-i}. Normal form: the action equals the equilibrium action. Continuous games: '
         'normalized deviation gain against s*_{-i} is at most 1e-3. Invalid originals: E_i = 0.',
         '- **Joint:** profile-level equilibrium label predicted by the mean of the two players\' normalized scores.',
         '- **Individual:** E_i predicted by the player\'s own normalized score c_i. Cells: model x family x role.',
         '- **Cross-player:** E_1 predicted by c_2 (d1) and E_2 predicted by c_1 (d2). Cells: ordered pairing x '
         'family x direction.',
         '- **Paired difference:** per joint cell, joint AUROC minus the mean of the two players\' individual AUROCs '
         '(same responses), macro-averaged over joint cells.',
         f'- **Uncertainty:** cluster bootstrap, {R["bootstrap"]} per-family multinomial resamples of instance ids, '
         f'seed {R["seed"]}, shared across all cells, scorers and analyses; 95% percentile intervals.',
         '- **AUROC conventions:** ties count one half; single-class cells excluded; cells with fewer than 30 '
         'observations in a class flagged. "Unflagged" = macro over unflagged cells.', '',
         '## Reproduction of the existing joint result', '',
         'Single-turn joint StratCons: ' + ', '.join(
             [f'overall {ci(R["reproduction"]["rq2a"]["strat_agree"])}']
             + [f'{FAM[f]} {ci(R["reproduction"]["rq2a"][f])}' for f in FAMS]) + '.',
         f'Multi-turn joint StratCons: overall {ci(R["reproduction"]["rq2b"]["strat_agree"])}.',
         'All joint macro values (17 scorers, overall and per family, both settings) match the stored results '
         'to 1e-12, intervals included.', '',
         '## Sanity check: profile equilibrium label vs E_1 AND E_2', '',
         '| Setting | Game | Profiles | Disagreements | Share | Nash but not both E_i | Both E_i but not Nash |',
         '|---|---|---:|---:|---:|---:|---:|']
    for setting, sname in (('singleturn', 'Single-turn'), ('multiturn', 'Multi-turn')):
        for fam in FAMS:
            c = R['sanity'][setting][fam]
            L.append(f'| {sname} | {FAM[fam]} | {c["profiles"]:,} | {c["disagreements"]} | {100 * c["share"]:.2f}% | '
                     f'{c["nash_not_both"]} | {c["both_not_nash"]} |')
    L += ['', 'Normal-form disagreements are zero by assertion. Recomputed single-turn E_i match the stored '
          '`plays_equilibrium_strategy` flags in every profile.', '',
          '## Cell counts', '',
          '| Setting | Analysis | Cells | Defined | Flagged | Observations | Positives |',
          '|---|---|---:|---:|---:|---:|---:|']
    AN = {'joint': 'Joint', 'individual': 'Individual', 'cross': 'Cross-player (all)',
          'cross_self': 'Cross-player (self-play)', 'cross_model': 'Cross-player (cross-model)'}
    for k, c in C.items():
        setting, name = k.split('|')
        L.append(f'| {"Single-turn" if setting == "singleturn" else "Multi-turn"} | {AN[name]} | {c["cells"]} | '
                 f'{c["defined"]} | {c["flagged"]} | {c["observations"]:,} | {c["positives"]:,} |')
    L.append('')

    def overall_table(setting, names):
        out = ['| Scorer | ' + ' | '.join(AN[n] for n in names) + ' |', '|---|' + '---|' * len(names)]
        for s in S:
            out.append(f'| {NAME[s]} | ' + ' | '.join(ci(T[f"{setting}|{n}"][s]["overall"]) for n in names) + ' |')
        return out

    def unflagged_table(setting, names):
        out = ['| Scorer | ' + ' | '.join(AN[n] for n in names) + ' |', '|---|' + '---|' * len(names)]
        for s in S:
            out.append(f'| {NAME[s]} | ' + ' | '.join(ci(T[f"{setting}|{n}"][s]["unflagged"]) for n in names) + ' |')
        return out

    st = ['joint', 'individual', 'cross', 'cross_self', 'cross_model']
    mt = ['joint', 'individual', 'cross']
    L += ['## Single-turn: overall macro AUROC (all defined cells)', ''] + overall_table('singleturn', st) + ['']
    L += ['## Single-turn: macro AUROC over unflagged cells', ''] + unflagged_table('singleturn', st) + ['']
    L += ['## Single-turn: StratCons and Entail by family', '',
          '| Scorer | Analysis | ' + ' | '.join(FAM[f] for f in FAMS) + ' |', '|---|---|' + '---|' * 3]
    for s in ['strat_agree', 'entail']:
        for n in st:
            L.append(f'| {NAME[s]} | {AN[n]} | ' + ' | '.join(ci(T[f"singleturn|{n}"][s][f]) for f in FAMS) + ' |')
    L += ['', '## Multi-turn self-play (turns pooled): overall macro AUROC (all defined cells)', '']
    L += overall_table('multiturn', mt) + ['']
    L += ['## Multi-turn self-play: macro AUROC over unflagged cells', ''] + unflagged_table('multiturn', mt) + ['']
    L += ['## Multi-turn self-play: StratCons and Entail by family', '',
          '| Scorer | Analysis | ' + ' | '.join(FAM[f] for f in FAMS) + ' |', '|---|---|' + '---|' * 3]
    for s in ['strat_agree', 'entail']:
        for n in mt:
            L.append(f'| {NAME[s]} | {AN[n]} | ' + ' | '.join(ci(T[f"multiturn|{n}"][s][f]) for f in FAMS) + ' |')
    L += ['', '## Paired difference: joint minus mean of the two individual AUROCs', '',
          '| Setting | Scorer | ' + ' | '.join(FAM[f] for f in FAMS) + ' | Overall | Cells |',
          '|---|---|' + '---|' * 5]
    for setting, sname in (('singleturn', 'Single-turn'), ('multiturn', 'Multi-turn')):
        for s in ['strat_agree', 'entail']:
            d = R['paired_diff'][f'{setting}|{s}']
            L.append(f'| {sname} | {NAME[s]} | ' + ' | '.join(dif(d[f]) for f in FAMS + ['overall'])
                     + f' | {d["overall"]["cells"]} |')
    L += ['', '## Files', '',
          '- `rq2_individual.py`: full analysis (labels, sanity check, reproduction, AUROC, bootstrap, outputs).',
          '- `write_overview.py`: writes this file from `results.json`.',
          '- `individual_cells.csv`, `cross_player_cells.csv`: one row per cell and scorer.',
          '- `summary.md`, `summary_tables.tex`: per-family tables for all scorers and analyses.',
          '- `results.json`: all macro values, intervals, sanity counts and disagreement examples.', '',
          'Rerun from the repo root:', '', '```',
          'uv run --with numpy python analysis/rq2_individual/rq2_individual.py',
          'python3 analysis/rq2_individual/write_overview.py', '```']
    (OUT / 'overview.md').write_text('\n'.join(L) + '\n')
    print('written', OUT / 'overview.md')


if __name__ == '__main__':
    main()

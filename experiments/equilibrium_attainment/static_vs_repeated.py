"""Static vs repeated equilibrium prediction on matched data (figure for the RQ2 section).

  uv run --with numpy --with matplotlib python experiments/equilibrium_attainment/static_vs_repeated.py \
      --run results/equilibrium_attainment/full_v1/merged [--bootstrap 1000] [--seed 0]

Matched static subset: single-turn (rq2a) profiles of the five self-play pairings (each model with
itself) on the instances used in repeated games (the first 300 per family; checked below), giving
5 models x 3 families = 15 cells, the same cells as repeated games (rq2b, all five turns pooled).

Joint confidence is the mean of both players' normalized scores. Mean AUROC averages defined cells.

Intervals: the same 1,000 per-family cluster-bootstrap draws over game instances as joint.py and
paper_analysis.py (same seed; draws built from the full observation set, so the indices are
identical). Repeated-game instances are the static instances of the same id, so both settings use
the same draw for an instance and the paired difference (repeated minus matched static) is the
difference of the two macro replicates. The repeated macro is checked against auroc_macro.json.

Writes <run>/evaluation/paper/static_vs_repeated.csv and ../latex/figures/rq2_static_vs_repeated.pdf.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint as J  # noqa: E402
import paper_analysis as PA  # noqa: E402

ROOT = HERE.parents[1]
FIG = ROOT.parent / 'latex' / 'figures' / 'rq2_static_vs_repeated.pdf'
KIND = 'raw:mean'
# Table 2 scorers, order and labels (paper_tables.MAIN / SNAME).
SCORERS = [('sp', 'SP'), ('lnsp', 'LNSP'), ('negent_min', 'NegEnt$_{\\mathrm{min}}$'), ('se_discrete', 'SE'),
           ('deg', 'Deg'), ('noncontra', 'NonContra'), ('entail', 'Entail'), ('strat_agree', 'StratCons')]
CSV_LABEL = {'negent_min': 'NegEnt_min'}
STATIC_COLOR, REPEATED_COLOR = '#1757ac', '#f47230'   # CVD-checked pair, lightness gap for grayscale


def macro(E, outcome, scorer):
    """Point macro over defined cells, bootstrap replicate vector, cells used, flagged cells."""
    cells = [(f, u, E.cell(outcome, f, u, scorer, KIND)) for f, u in E.units(outcome)]
    cells = [(f, u, c) for f, u, c in cells if c['auroc'] is not None]
    reps = np.nanmean(np.vstack([c['boot'] for _, _, c in cells]), axis=0)
    flagged = [(f, u, c['pos'], c['neg']) for f, u, c in cells if c['flag']]
    return float(np.mean([c['auroc'] for _, _, c in cells])), reps, len(cells), flagged


def main(args):
    ev = args.run / 'evaluation'
    scores = J.read_scores(ev / 'response_scores.jsonl.gz')
    profiles = J.read(ev / 'singleturn_profiles.jsonl.gz')
    turns = J.read(ev / 'multiturn_turns.jsonl.gz')
    obs, _ = PA.build(scores, profiles, turns)
    draws = PA.make_draws(obs, args.bootstrap, args.seed)   # identical to the existing RQ2 analysis

    rep_inst = {}
    for o in obs:
        if o['outcome'] == 'rq2b':
            rep_inst.setdefault(o['family'], set()).add(o['instance'])
    selfplay = {o['unit'] for o in obs if o['outcome'] == 'rq2b'}
    assert all(u.split('__')[0] == u.split('__')[1] for u in selfplay) and len(selfplay) == 5
    static = [o for o in obs if o['outcome'] == 'rq2a' and o['unit'] in selfplay
              and o['instance'] in rep_inst[o['family']]]
    st_inst = {}
    for o in static:
        st_inst.setdefault(o['family'], set()).add(o['instance'])
    assert st_inst == rep_inst, 'matched static instances differ from repeated-game instances'
    E_static = PA.Evaluator(static, draws)
    E_rep = PA.Evaluator([o for o in obs if o['outcome'] == 'rq2b'], draws)
    stored = {(m['outcome'], m['scorer'], m['score']): m
              for m in json.loads((ev / 'auroc_macro.json').read_text())['macro']}

    rows = []
    for s, label in SCORERS:
        a, ra, na, fa = macro(E_static, 'rq2a', s)
        b, rb, nb, fb = macro(E_rep, 'rq2b', s)
        ref = stored[('rq2b', s, KIND)]
        assert abs(b - ref['auroc']) < 1e-12 and np.allclose(J.interval(rb), ref['ci95']), s
        d = rb - ra
        note = '; '.join(f'{tag} {u.split("__")[0]}/{f} ({p} pos, {n} neg)'
                         for tag, fl in (('static', fa), ('repeated', fb)) for f, u, p, n in fl)
        rows.append({'scorer': CSV_LABEL.get(s, label), 'label': label,
                     'static_auroc': a, 'static_lo': J.interval(ra)[0], 'static_hi': J.interval(ra)[1],
                     'repeated_auroc': b, 'repeated_lo': J.interval(rb)[0], 'repeated_hi': J.interval(rb)[1],
                     'diff': b - a, 'diff_lo': J.interval(d)[0], 'diff_hi': J.interval(d)[1],
                     'static_cells': na, 'repeated_cells': nb,
                     'flagged_cells_lt30_in_a_class': note})
    out = ev / 'paper' / 'static_vs_repeated.csv'
    cols = [k for k in rows[0] if k != 'label']
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    plot(rows)
    print(f'-> {out}\n-> {FIG}')


def plot(rows):
    import matplotlib
    matplotlib.use('pdf')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times'],
                         'mathtext.fontset': 'stix', 'font.size': 8, 'axes.labelsize': 8,
                         'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                         'pdf.fonttype': 42, 'axes.linewidth': 0.6})
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    n, off = len(rows), 0.15
    ys = np.arange(n)[::-1]          # first scorer (SP) at the top, as in Table 2
    ax.axvline(0.5, color='#6f6f6f', lw=0.7, ls=(0, (3, 2)), zorder=1.5)   # chance; above the grid
    for y, r in zip(ys, rows):
        ax.plot([r['static_auroc'], r['repeated_auroc']], [y + off, y - off], color='#b5b5b5', lw=0.7, zorder=1)
    for key, color, marker, dy, name in (('static', STATIC_COLOR, 'o', off, 'Static (matched)'),
                                         ('repeated', REPEATED_COLOR, 'D', -off, 'Repeated')):
        x = np.array([r[f'{key}_auroc'] for r in rows])
        err = np.array([[r[f'{key}_auroc'] - r[f'{key}_lo'] for r in rows],
                        [r[f'{key}_hi'] - r[f'{key}_auroc'] for r in rows]])
        ax.errorbar(x, ys + dy, xerr=err, fmt=marker, color=color, ms=4.2 if marker == 'o' else 3.8,
                    mec='white', mew=0.5, elinewidth=0.9, capsize=0, zorder=3, label=name)
    ax.set_yticks(ys, [r['label'] for r in rows])
    ax.set_ylim(-0.6, n - 0.4)
    lo = min(min(r['static_lo'], r['repeated_lo']) for r in rows)
    hi = max(max(r['static_hi'], r['repeated_hi']) for r in rows)
    ax.set_xlim(min(lo, 0.5) - 0.03, hi + 0.02)   # keep the chance line clear of the frame
    ax.set_xlabel('Mean AUROC')
    ax.grid(axis='x', color='#e6e6e6', lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    ax.legend(loc='lower center', bbox_to_anchor=(0.42, 1.0), ncol=2, frameon=False,
              handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--bootstrap', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())

"""Write an RQ2 results summary (Markdown) from a run's evaluation outputs.

  python3 experiments/equilibrium_attainment/report.py --run RUN --output FILE [--title TITLE] [--note TEXT]

Reads <run>/evaluation/{summary.json, auroc_cells.jsonl, auroc_macro.json} as written by
evaluate.py and joint.py. Every number in the report comes from those files; nothing is
recomputed here. Tables: coverage and parsing; single-turn equilibrium rates by ordered model
pair; multi-turn attainment, persistence and best-response rates; macro AUROC for each scorer
and outcome; joint aggregations against the better individual player; state baselines for the
prospective outcomes; per-pair RQ2a; valid-turn sensitivity; the RQ1 best-response reuse.
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import MODEL_ORDER  # noqa: E402

NAMES = {'qwen3_8b': 'Qwen3-8B', 'gpt_oss_20b': 'gpt-oss-20b', 'gemma_4_12b_it': 'Gemma-4-12B',
         'nemotron_nano_9b_v2': 'Nemotron-9B', 'phi_4': 'Phi-4'}
FAMILY_NAMES = {'cournot': 'Cournot', 'bertrand': 'Bertrand', 'normal_form': 'Normal form'}
WHITEBOX = ['sp', 'lnsp', 'mtp', 'margin', 'negent_mean', 'negent_min']
NLI = ['nsets', 'se_discrete', 'se_p', 'noncontra', 'entail', 'deg', 'eigv', 'ecc']
OUTCOMES = [('rq2a', 'RQ2a single-turn'), ('rq2b', 'RQ2b same turn'),
            ('rq2c_next', 'RQ2c next turn (first attainment, primary)'),
            ('rq2c_within', 'RQ2c within horizon (secondary)'),
            ('reattain_next', 'Re-attainment next turn'), ('persistence', 'Persistence (secondary)')]
SHORT = {'rq2a': 'RQ2a', 'rq2b': 'RQ2b', 'rq2c_next': 'RQ2c next', 'rq2c_within': 'RQ2c within',
         'reattain_next': 'Re-attain', 'persistence': 'Persist'}
AGGS = ['pct:c1', 'pct:c2', 'pct:min', 'pct:max', 'pct:mean', 'pct:product', 'raw:min', 'raw:max', 'raw:mean']
BASELINES = [('turn', 'turn number'), ('neg_turn', 'minus turn number'),
             ('neg_gain', 'minus current deviation gain'), ('neg_distance', 'minus distance from equilibrium')]


def name(m):
    return NAMES.get(m, m)


def pair_name(p):
    a, b = p.split('__')
    return name(a) if a == b else f'{name(a)} × {name(b)}'


def pct(x):
    return '—' if x is None else f'{100 * x:.1f}%'


def auc(x, ci=None):
    if x is None:
        return '—'
    return f'{x:.3f}' + (f' [{ci[0]:.2f}, {ci[1]:.2f}]' if ci else '')


def order(keys):
    return sorted(keys, key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else 99)


def main(args):
    ev = args.run / 'evaluation'
    S = json.loads((ev / 'summary.json').read_text())
    M = json.loads((ev / 'auroc_macro.json').read_text())
    cells = [json.loads(line) for line in open(ev / 'auroc_cells.jsonl')]
    macro = {(x['outcome'], x['scorer'], x['score']): x for x in M['macro']}
    scorers = [s for s in M['scorers'] if s != 'n_tokens']
    families = sorted({k.split('|')[1] for k in S['singleturn']['parsing']},
                      key=lambda f: list(FAMILY_NAMES).index(f))
    models = order({k.split('|')[0] for k in S['singleturn']['parsing']})
    L = [f'# {args.title}', '']
    if args.note:
        L += [args.note, '']

    # Coverage.
    st_profiles = sum(e['nash']['n'] for e in S['singleturn']['equilibrium'].values())
    mt = S['multiturn']['cells']
    L += ['## Coverage', '',
          f"- Games: {', '.join(FAMILY_NAMES[f] for f in families)}.",
          f"- Models: {', '.join(name(m) for m in models)}.",
          f"- Single-turn: {sum(e['n'] for e in S['singleturn']['parsing'].values()):,} original responses "
          f"(each with 5 references), {st_profiles:,} strategy profiles over "
          f"{len(S['singleturn']['equilibrium']) // max(1, len(families))} ordered model pairs.",
          f"- Multi-turn self-play: {sum(e['trajectories'] for e in mt.values()):,} trajectories x 5 turns, "
          f"{sum(e['n'] for e in S['multiturn']['parsing'].values()):,} original responses (each with 5 "
          'references generated from the same history).',
          f"- Scorers: white-box ({', '.join(s for s in WHITEBOX if s in scorers)}), strategy agreement "
          f"(strat_agree){', NLI (' + ', '.join(s for s in NLI if s in scorers) + ')' if any(s in scorers for s in NLI) else ''}. "
          'All oriented so that larger means more confident.',
          f"- Intervals: 95% cluster bootstrap over game instances, {M['bootstrap']:,} draws, shared across cells "
          '(paired contrasts). Single-turn clusters carry all model pairings of an instance; multi-turn clusters '
          'carry whole trajectories.', '']

    # Parsing.
    L += ['## Parsing and validity', '',
          '| Model | Game | Single-turn valid | Single-turn errors | Multi-turn valid (originals) | Turns with a carried-forward strategy |',
          '|---|---|---:|---|---:|---:|']
    for f in families:
        for m in models:
            e = S['singleturn']['parsing'].get(f'{m}|{f}')
            me = S['multiturn']['parsing'].get(f'{m}__{m}|{f}')
            c = mt.get(f'{m}__{m}|{f}')
            if not e:
                continue
            err = ', '.join(f'{k} {v}' for k, v in sorted(e['errors'].items())) or 'none'
            L.append(f"| {name(m)} | {FAMILY_NAMES[f]} | {pct(e['valid'] / e['n'])} | {err} | "
                     f"{pct(me['valid'] / me['n']) if me else '—'} | "
                     f"{c['turns_with_carried_forward'] if c else '—'} of {c['trajectories'] * c['turns'] if c else '—'} |")
    L.append('')

    # Single-turn equilibrium rates.
    L += ['## Single-turn equilibrium rates', '', 'Nash equilibrium rate (failure convention: an invalid answer '
          'makes the profile non-equilibrium). Rows: Player 1 model; columns: Player 2 model.', '']
    for f in families:
        L += [f'### {FAMILY_NAMES[f]}', '', '| P1 \\ P2 | ' + ' | '.join(name(m) for m in models) + ' |',
              '|---|' + '---:|' * len(models)]
        for m1 in models:
            L.append(f'| {name(m1)} | ' + ' | '.join(
                pct((S['singleturn']['equilibrium'].get(f'{m1}__{m2}|{f}') or {}).get('nash', {}).get('rate'))
                for m2 in models) + ' |')
        L.append('')

    # Multi-turn dynamics.
    L += ['## Multi-turn dynamics (self-play)', '',
          '| Model | Game | Nash by turn 1→5 | Ever | Persistence | First entry | Re-entry | Stays after first | Best response to previous / new |',
          '|---|---|---|---:|---:|---:|---:|---:|---|']
    for key, e in mt.items():
        pairing, f = key.split('|')
        m = pairing.split('__')[0]
        L.append(f"| {name(m)} | {FAMILY_NAMES[f]} | {' → '.join(f'{100 * x:.0f}' for x in e['nash_by_turn'])} | "
                 f"{pct(e['nash_any_turn']['rate'])} | {pct(e['persistence_next_turn']['rate'])} | "
                 f"{pct(e['first_entry_next_turn']['rate'])} | {pct(e['reentry_next_turn']['rate'])} | "
                 f"{pct(e['stays_after_first_nash']['rate'])} | "
                 f"{pct(e['ir_previous']['rate'])} / {pct(e['ir_new']['rate'])} |")
    L += ['', 'Nash by turn in percent. Persistence: P(Nash at t+1 | Nash at t). First entry: P(Nash at t+1 | '
          'never Nash up to t). Re-entry: P(Nash at t+1 | not Nash at t, Nash earlier). Stays: share of '
          'trajectories at Nash every turn after first reaching it.', '']

    # Main AUROC table.
    L += ['## UQ scoring performance: joint confidence (macro AUROC)', '',
          'Joint score = mean of the two players\' percentile-normalised confidences (`pct:mean`). Macro '
          'average over cells (game x model pair); 95% intervals in brackets.', '',
          '| Scorer | ' + ' | '.join(SHORT[o] for o, _ in OUTCOMES) + ' |', '|---|' + '---:|' * len(OUTCOMES)]
    for s in scorers:
        row = []
        for o, _ in OUTCOMES:
            x = macro.get((o, s, 'pct:mean'))
            row.append(auc(x['auroc'], x['ci95']) if x else '—')
        L.append(f'| {s} | ' + ' | '.join(row) + ' |')
    L.append('')
    cnt = {}
    for c in cells:
        if c['scorer'] == scorers[0] and c['score'] == 'pct:mean':
            cnt.setdefault(c['outcome'], []).append(c)
    L += ['Observations per outcome (summed over cells): ' + '; '.join(
        f"{SHORT[o]} n={sum(c['n'] for c in cnt.get(o, [])):,} ({sum(c['positives'] for c in cnt.get(o, [])):,} positive, "
        f"{len(cnt.get(o, []))} cells, {sum(c['flag_small_class'] for c in cnt.get(o, []))} flagged <30 in a class)"
        for o, _ in OUTCOMES if o in cnt) + '.', '']

    # Aggregations vs individuals.
    L += ['## Joint aggregation vs individual confidence', '',
          '`pct:c1` / `pct:c2` are Player 1\'s / Player 2\'s own confidence (individual baselines). '
          '"Joint − best individual" is the macro average, over cells, of the joint AUROC minus the better of the '
          'two individual AUROCs in that cell (same scale), with a paired-bootstrap interval.', '']
    for o, label in OUTCOMES[:2] + OUTCOMES[5:6]:
        L += [f'### {label}', '', '| Scorer | ' + ' | '.join(AGGS) + ' | Joint mean − best individual |',
              '|---|' + '---:|' * (len(AGGS) + 1)]
        for s in scorers:
            xs = [macro.get((o, s, a)) for a in AGGS]
            jm = macro.get((o, s, 'pct:mean'))
            d = (f"{jm['minus_best_individual']:+.3f} [{jm['minus_best_individual_ci95'][0]:+.2f}, "
                 f"{jm['minus_best_individual_ci95'][1]:+.2f}]") if jm and 'minus_best_individual' in jm else '—'
            L.append(f'| {s} | ' + ' | '.join(f"{x['auroc']:.3f}" if x else '—' for x in xs) + f' | {d} |')
        L.append('')

    # State baselines.
    L += ['## Prospective outcomes: UQ vs the current strategic state', '',
          'State baselines use only the realized profile at turn t. "Joint − best state" is the macro '
          'difference between the joint score and the best baseline in each cell (paired bootstrap), which is '
          'conservative for UQ.', '',
          '| Outcome | ' + ' | '.join(lbl for _, lbl in BASELINES) + ' | strat_agree pct:mean | Joint − best state |',
          '|---|' + '---:|' * (len(BASELINES) + 2)]
    for o, label in OUTCOMES[2:]:
        bs = [macro.get((o, b, 'state')) for b, _ in BASELINES]
        sa = macro.get((o, 'strat_agree', 'pct:mean'))
        d = (f"{sa['minus_best_state_baseline']:+.3f} [{sa['minus_best_state_baseline_ci95'][0]:+.2f}, "
             f"{sa['minus_best_state_baseline_ci95'][1]:+.2f}]") if sa and 'minus_best_state_baseline' in sa else '—'
        L.append(f'| {label} | ' + ' | '.join(auc(x['auroc'], x['ci95']) if x else '—' for x in bs)
                 + f" | {auc(sa['auroc'], sa['ci95']) if sa else '—'} | {d} |")
    L.append('')

    # Per-pair RQ2a.
    L += ['## RQ2a by model pair (strat_agree and best white-box, pct:mean)', '']
    best_wb = max((s for s in scorers if s in WHITEBOX),
                  key=lambda s: (macro.get(('rq2a', s, 'pct:mean')) or {'auroc': 0})['auroc'], default=None)
    L += [f'| Game | Pair | n | Nash rate | strat_agree | {best_wb} |', '|---|---|---:|---:|---:|---:|']
    idx = {(c['outcome'], c['family'], c['unit'], c['scorer'], c['score']): c for c in cells}
    for f in families:
        for m1 in models:
            for m2 in models:
                u = f'{m1}__{m2}'
                a = idx.get(('rq2a', f, u, 'strat_agree', 'pct:mean'))
                b = idx.get(('rq2a', f, u, best_wb, 'pct:mean'))
                if a:
                    L.append(f"| {FAMILY_NAMES[f]} | {name(m1)} × {name(m2)} | {a['n']} | {pct(a['rate'])} | "
                             f"{auc(a['auroc'], a['ci95'])} | {auc(b['auroc'], b['ci95']) if b else '—'} |")
    L.append('')

    # Multi-turn per pairing.
    L += ['## Multi-turn outcomes by model (strat_agree pct:mean)', '',
          '| Game | Model | ' + ' | '.join(SHORT[o] for o, _ in OUTCOMES[1:]) + ' |', '|---|---|' + '---:|' * 5]
    for f in families:
        for m in models:
            u = f'{m}__{m}'
            row = []
            for o, _ in OUTCOMES[1:]:
                c = idx.get((o, f, u, 'strat_agree', 'pct:mean'))
                row.append('—' if not c else (auc(c['auroc']) + f" (n={c['n']}, pos={c['positives']}"
                                              + (', flagged' if c['flag_small_class'] else '') + ')'))
            if any(r != '—' for r in row):
                L.append(f'| {FAMILY_NAMES[f]} | {name(m)} | ' + ' | '.join(row) + ' |')
    L.append('')

    # Sensitivity.
    L += ['## Sensitivity: excluding turns with invalid (carried-forward) originals', '',
          '| Outcome | strat_agree all turns | strat_agree valid only | sp all | sp valid only |',
          '|---|---:|---:|---:|---:|']
    for o, label in OUTCOMES[1:]:
        r = [macro.get((oo, s, 'pct:mean')) for s in ('strat_agree', 'sp') for oo in (o, f'{o}__valid')]
        L.append(f'| {label} | ' + ' | '.join(auc(x['auroc'], x['ci95']) if x else '—' for x in r) + ' |')
    L.append('')

    # RQ1 reuse.
    L += ['## Additional RQ1 analysis: individual confidence and best-response optimality (multi-turn)', '',
          'Individual percentile score of the responding player. "Previous": best response to the opponent\'s '
          'strategy in the previous round (what the player saw); "new": best response to the opponent\'s '
          'simultaneous choice. Neither definition by itself establishes irrationality.', '',
          '| Scorer | Best response to previous | Best response to new |', '|---|---:|---:|']
    for s in scorers:
        a, b = macro.get(('ir_previous', s, 'pct')), macro.get(('ir_new', s, 'pct'))
        L.append(f"| {s} | {auc(a['auroc'], a['ci95']) if a else '—'} | {auc(b['auroc'], b['ci95']) if b else '—'} |")
    L.append('')
    args.output.write_text('\n'.join(L) + '\n')
    print(f'wrote {args.output}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--title', default='RQ2 results')
    ap.add_argument('--note')
    main(ap.parse_args())
